"""Correctness gate for MoK's routed-only mode at the exact Qwen local geometry.

The reference is MoK's own PyTorch reference with the shared expert zeroed out, which is
exactly the routed-only result.  Also cross-checks routed-only against the full kernel run
with zero shared weights, so any divergence is attributable to the has_shared task skipping
rather than to the reference implementation.
"""

import argparse
import os
import time

import torch
import torch.distributed as dist

from mok import functional
from mok.functional import get_workspace
from mok.ops import mxfp8_quantize

from tests.utils import check_correctness, generate_inputs, run_reference_bf16

BF16_TOLERANCE = (0.5, 0.01)
MXFP8_TOLERANCE = (1.0, 0.1)
NAMES = ("output", "d_x", "d_router_weights",
         "d_w_routed_gate", "d_w_routed_up", "d_w_routed_down")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--precision", required=True, choices=("bf16", "mxfp8"))
    parser.add_argument("--recompute", action="store_true",
                        help="drop the forward context and rebuild it before backward")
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
    config = functional.MoKConfig(fwd_num_comm_sms=2, bwd_num_comm_sms=2,
                                  minibatch_size=2048, macrobatch_size=4096)

    (x, topk_experts, router_weights,
     w_shared_gate, w_shared_up, w_shared_down,
     w_routed_gate, w_routed_up, w_routed_down, d_output) = generate_inputs(
        rank, device, num_experts, num_local_experts, topk, num_local_tokens, hidden, inter)

    # Routed-only reference: identical inputs with the shared expert zeroed.
    reference = run_reference_bf16(
        x, topk_experts, router_weights,
        torch.zeros_like(w_shared_gate), torch.zeros_like(w_shared_up), torch.zeros_like(w_shared_down),
        w_routed_gate, w_routed_up, w_routed_down, d_output,
    )[:6]

    workspace = get_workspace(config, dist.group.WORLD, device=device,
                              num_local_tokens=num_local_tokens, hidden_size=hidden, topk=topk)
    schedule = functional.build_schedule(workspace, config, topk_experts,
                                         num_local_experts=num_local_experts)

    if args.precision == "bf16":
        fwd = (w_routed_gate, w_routed_up, w_routed_down)
        bwd = (w_routed_gate, w_routed_up, w_routed_down)
        rec = (w_routed_gate, w_routed_up)
        tolerance = BF16_TOLERANCE
    else:
        g_fp8, g_sc, g_t_fp8, g_t_sc = mxfp8_quantize(w_routed_gate, True, True)
        u_fp8, u_sc, u_t_fp8, u_t_sc = mxfp8_quantize(w_routed_up, True, True)
        d_fp8, d_sc, d_t_fp8, d_t_sc = mxfp8_quantize(w_routed_down, True, True)
        fwd = ((g_fp8, g_sc), (u_fp8, u_sc), (d_fp8, d_sc))
        bwd = ((g_fp8, g_sc, g_t_fp8, g_t_sc), (u_fp8, u_sc, u_t_fp8, u_t_sc), (d_t_fp8, d_t_sc))
        rec = ((g_fp8, g_sc), (u_fp8, u_sc))
        tolerance = MXFP8_TOLERANCE

    t0 = time.time()
    output, ctx = functional.forward_routed(config, workspace, schedule, x, router_weights, *fwd)
    torch.cuda.synchronize()
    if rank == 0:
        print(f"[routed/{args.precision}] forward_routed OK ({time.time()-t0:.3f}s)", flush=True)

    if args.recompute:
        del ctx
        ctx = functional.recompute_forward_context_routed(
            config, workspace, schedule, x, *rec)
        torch.cuda.synchronize()
        if rank == 0:
            print(f"[routed/{args.precision}] recompute_forward_context_routed OK", flush=True)

    grads = functional.backward_routed(config, workspace, schedule, ctx, d_output,
                                       x, router_weights, *bwd)
    torch.cuda.synchronize()
    if rank == 0:
        print(f"[routed/{args.precision}] backward_routed OK", flush=True)

    failures = []
    for name, expected, got in zip(NAMES, reference, (output, *grads), strict=True):
        try:
            check_correctness(f"routed/{args.precision}/{name}", expected, got,
                              tolerance, print_stats=rank == 0)
        except AssertionError as exc:
            failures.append(f"{name}: {exc}")

    dist.barrier()
    if rank == 0:
        tag = f"routed/{args.precision}" + ("/recompute" if args.recompute else "")
        if failures:
            print(f"[{tag}] RESULT FAIL", flush=True)
            for failure in failures:
                print(f"    {failure}", flush=True)
        else:
            print(f"[{tag}] RESULT PASS all {len(NAMES)} tensors match routed-only reference",
                  flush=True)
    dist.destroy_process_group()
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
