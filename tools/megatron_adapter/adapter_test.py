"""Numerical gate for the Megatron MoK adapter at the exact Qwen3.5-35B-A3B geometry.

Validates the pieces the adapter actually owns, against MoK's own EP-aware PyTorch
reference (`tests/utils.run_reference_bf16`, which performs a real all-to-all):

  * routed output and d_x,
  * per-expert FC1/FC2 gradients unpacked back into Megatron's original parameter layout,
  * the dense router-probability gradient, which is what keeps Megatron's global
    auxiliary-loss autograd attachment alive,
  * the gated shared expert that Megatron keeps in its ordinary PyTorch graph.

Reference weights are generated in MoK layout and then repacked into Megatron layout, so
both paths see bit-identical parameter values.
"""

import argparse
import os
import sys

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mok_backend import (  # noqa: E402
    MoKBackendConfig,
    MoKRoutedExpertsFunction,
    topk_from_routing_map,
    unstack_expert_grads,
)

from tests.utils import generate_inputs, run_reference_bf16  # noqa: E402

BF16_TOLERANCE = (0.5, 0.01)
MXFP8_TOLERANCE = (1.0, 0.1)


def stats(reference: torch.Tensor, actual: torch.Tensor) -> tuple[float, float]:
    ref, act = reference.float(), actual.float()
    abs_err = (ref - act).abs()
    denom = ref.abs().sum().item()
    return abs_err.max().item(), (abs_err.sum().item() / denom if denom > 0 else 0.0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--precision", required=True, choices=("bf16", "mxfp8"))
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size, device_id=device)

    hidden, inter, topk, num_local_tokens = 2048, 512, 8, 512
    num_local_experts = 8
    num_experts = world_size * num_local_experts

    (x, topk_experts, router_weights,
     w_shared_gate, w_shared_up, w_shared_down,
     w_routed_gate, w_routed_up, w_routed_down, d_output) = generate_inputs(
        rank, device, num_experts, num_local_experts, topk, num_local_tokens, hidden, inter)

    # Routed-only reference (shared expert zeroed) via MoK's EP-aware all-to-all reference.
    ref_out, ref_dx, ref_d_router_w, ref_d_gate, ref_d_up, ref_d_down = run_reference_bf16(
        x, topk_experts, router_weights,
        torch.zeros_like(w_shared_gate), torch.zeros_like(w_shared_up), torch.zeros_like(w_shared_down),
        w_routed_gate, w_routed_up, w_routed_down, d_output,
    )[:6]
    ref_d_fc1, ref_d_fc2 = unstack_expert_grads(ref_d_gate, ref_d_up, ref_d_down)

    # Repack MoK-layout weights into Megatron's per-expert [2I, H] / [H, I] parameters.
    fc1 = [torch.cat((w_routed_gate[i], w_routed_up[i]), dim=0).detach().clone().requires_grad_(True)
           for i in range(num_local_experts)]
    fc2 = [w_routed_down[i].detach().clone().requires_grad_(True)
           for i in range(num_local_experts)]

    # Megatron's dense router outputs, reconstructed from the same routing decisions.
    routing_map = torch.zeros(num_local_tokens, num_experts, dtype=torch.bool, device=device)
    routing_map.scatter_(1, topk_experts, True)
    dense_probs = torch.zeros(num_local_tokens, num_experts, dtype=torch.float32, device=device)
    dense_probs.scatter_(1, topk_experts, router_weights)
    probs = dense_probs.clone().requires_grad_(True)

    x_in = x.detach().clone().requires_grad_(True)
    topk_ids, topk_weights = topk_from_routing_map(probs, routing_map, topk)

    backend_config = MoKBackendConfig(
        fwd_num_comm_sms=2, bwd_num_comm_sms=2,
        minibatch_size=2048, macrobatch_size=4096,
        use_mxfp8=(args.precision == "mxfp8"),
        recompute_forward_context=args.recompute,
    )

    routed = MoKRoutedExpertsFunction.apply(
        x_in, topk_ids, topk_weights, backend_config, dist.group.WORLD,
        num_local_experts, inter, *fc1, *fc2,
    )
    routed.backward(d_output)

    tolerance = MXFP8_TOLERANCE if args.precision == "mxfp8" else BF16_TOLERANCE
    abs_tol, rel_tol = tolerance
    checks = [("routed_output", ref_out, routed.detach()),
              ("d_x", ref_dx, x_in.grad)]
    for i in range(num_local_experts):
        checks.append((f"d_fc1[{i}] (Megatron [2I,H] layout)", ref_d_fc1[i], fc1[i].grad))
        checks.append((f"d_fc2[{i}] (Megatron [H,I] layout)", ref_d_fc2[i], fc2[i].grad))

    # The dense probability gradient must carry MoK's d_router_weights at exactly the
    # selected positions and be zero everywhere else.
    ref_dense_d_probs = torch.zeros_like(dense_probs)
    ref_dense_d_probs.scatter_(1, topk_experts, ref_d_router_w)
    checks.append(("d_probs (dense, aux-loss attachment)", ref_dense_d_probs, probs.grad))
    nonselected = probs.grad.masked_select(~routing_map)
    checks.append(("d_probs non-selected entries are zero",
                   torch.zeros_like(nonselected), nonselected))

    # The gated shared expert stays in the ordinary PyTorch graph.
    shared_gate_weight = (torch.randn(1, hidden, device=device, dtype=torch.bfloat16) * 0.02
                          ).requires_grad_(True)
    xs = x.detach().clone().requires_grad_(True)
    gate_s = torch.nn.functional.linear(xs, w_shared_gate)
    up_s = torch.nn.functional.linear(xs, w_shared_up)
    shared = torch.nn.functional.linear(torch.nn.functional.silu(gate_s) * up_s, w_shared_down)
    score = torch.sigmoid(torch.nn.functional.linear(xs, shared_gate_weight))
    (shared * score).backward(d_output)
    manual_score = torch.sigmoid(x.float() @ shared_gate_weight.float().T)
    manual_shared = (torch.nn.functional.silu(x.float() @ w_shared_gate.float().T)
                     * (x.float() @ w_shared_up.float().T)) @ w_shared_down.float().T
    d_score = (d_output.float() * manual_shared).sum(dim=-1, keepdim=True)
    d_logit = d_score * manual_score * (1 - manual_score)
    checks.append(("d_shared_gate_weight (learned Qwen gate)",
                   d_logit.T @ x.float(), shared_gate_weight.grad))

    failures = []
    for name, expected, got in checks:
        max_abs, rel = stats(expected, got)
        ok = max_abs <= abs_tol and rel <= rel_tol
        if rank == 0 and (not ok or "d_fc1[0]" in name or "d_fc2[0]" in name
                          or name.startswith(("routed_output", "d_x", "d_probs", "d_shared"))):
            print(f"    {name:42s} max_abs={max_abs:8.4f} rel={rel:9.6f} {'ok' if ok else 'FAIL'}",
                  flush=True)
        if not ok:
            failures.append(name)

    dist.barrier()
    if rank == 0:
        tag = f"adapter/{args.precision}" + ("/recompute" if args.recompute else "")
        if failures:
            print(f"[{tag}] RESULT FAIL: {failures}", flush=True)
        else:
            print(f"[{tag}] RESULT PASS all {len(checks)} checks "
                  f"(routed output, d_x, {2 * num_local_experts} Megatron-layout expert grads, "
                  f"dense d_probs, shared gate)", flush=True)
    dist.destroy_process_group()
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
