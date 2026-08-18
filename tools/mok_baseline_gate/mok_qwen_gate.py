"""Validation-ladder gate 1: untouched MoK forward+backward at the exact Qwen local geometry.

Compares the full MoK result against the repo's own PyTorch reference, in BF16 and MXFP8.
Geometry mirrors the saved Qwen3.5-35B-A3B run: H=2048, D=512, top-k=8, 8 local experts,
M=512 local tokens. Run one precision per process.
"""

import argparse
import os

import torch
import torch.distributed as dist

from mok import functional
from mok.functional import get_workspace
from mok.ops import mxfp8_quantize

from tests.utils import check_correctness, generate_inputs, run_reference_bf16

BF16_TOLERANCE = (0.5, 0.01)
MXFP8_TOLERANCE = (1.0, 0.1)

RESULT_NAMES = (
    "output", "d_x", "d_router_weights",
    "d_w_routed_gate", "d_w_routed_up", "d_w_routed_down",
    "d_w_shared_gate", "d_w_shared_up", "d_w_shared_down",
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--precision", required=True, choices=("bf16", "mxfp8"))
    parser.add_argument("--minibatch", type=int, default=2048)
    parser.add_argument("--macrobatch", type=int, default=4096)
    parser.add_argument("--mult", type=float, default=0.5)
    args = parser.parse_args()

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size, device_id=device)

    # Exact Qwen3.5-35B-A3B MoE local geometry.
    hidden, inter, topk, num_local_tokens = 2048, 512, 8, 512
    num_local_experts = 8
    num_experts = world_size * num_local_experts

    config = functional.MoKConfig(
        fwd_num_comm_sms=2, bwd_num_comm_sms=2,
        minibatch_size=args.minibatch, macrobatch_size=args.macrobatch,
        schedule_capacity_multiplier=args.mult,
    )

    (
        x, topk_experts, router_weights,
        w_shared_gate, w_shared_up, w_shared_down,
        w_routed_gate, w_routed_up, w_routed_down, d_output,
    ) = generate_inputs(
        rank, device, num_experts, num_local_experts, topk,
        num_local_tokens, hidden, inter,
    )

    reference = run_reference_bf16(
        x, topk_experts, router_weights,
        w_shared_gate, w_shared_up, w_shared_down,
        w_routed_gate, w_routed_up, w_routed_down, d_output,
    )

    workspace = get_workspace(
        config, dist.group.WORLD, device=device,
        num_local_tokens=num_local_tokens, hidden_size=hidden, topk=topk,
    )
    schedule = functional.build_schedule(
        workspace, config, topk_experts, num_local_experts=num_local_experts
    )

    if args.precision == "bf16":
        fwd_gate, fwd_up, fwd_down = w_routed_gate, w_routed_up, w_routed_down
        bwd_gate, bwd_up, bwd_down = w_routed_gate, w_routed_up, w_routed_down
        tolerance = BF16_TOLERANCE
    else:
        g_fp8, g_sc, g_t_fp8, g_t_sc = mxfp8_quantize(w_routed_gate, True, True)
        u_fp8, u_sc, u_t_fp8, u_t_sc = mxfp8_quantize(w_routed_up, True, True)
        d_fp8, d_sc, d_t_fp8, d_t_sc = mxfp8_quantize(w_routed_down, True, True)
        fwd_gate, fwd_up, fwd_down = (g_fp8, g_sc), (u_fp8, u_sc), (d_fp8, d_sc)
        bwd_gate = (g_fp8, g_sc, g_t_fp8, g_t_sc)
        bwd_up = (u_fp8, u_sc, u_t_fp8, u_t_sc)
        bwd_down = (d_t_fp8, d_t_sc)
        tolerance = MXFP8_TOLERANCE

    output, ctx = functional.forward(
        config, workspace, schedule, x, router_weights,
        w_shared_gate, w_shared_up, w_shared_down,
        fwd_gate, fwd_up, fwd_down,
    )
    torch.cuda.synchronize()
    if rank == 0:
        print(f"[{args.precision}] forward completed", flush=True)

    gradients = functional.backward(
        config, workspace, schedule, ctx, d_output, x, router_weights,
        w_shared_gate, w_shared_up, w_shared_down,
        bwd_gate, bwd_up, bwd_down,
    )
    torch.cuda.synchronize()
    if rank == 0:
        print(f"[{args.precision}] backward completed", flush=True)

    actual = (output, *gradients)
    failures = []
    for name, expected, got in zip(RESULT_NAMES, reference, actual, strict=True):
        try:
            check_correctness(f"{args.precision}/{name}", expected, got, tolerance,
                              print_stats=rank == 0)
        except AssertionError as exc:
            failures.append(f"{name}: {exc}")

    dist.barrier()
    if rank == 0:
        if failures:
            print(f"[{args.precision}] RESULT FAIL", flush=True)
            for failure in failures:
                print(f"    {failure}", flush=True)
        else:
            print(f"[{args.precision}] RESULT PASS all {len(RESULT_NAMES)} tensors match reference",
                  flush=True)
    dist.destroy_process_group()
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
