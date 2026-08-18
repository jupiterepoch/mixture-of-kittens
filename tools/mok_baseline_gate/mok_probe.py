"""Isolate which (geometry, MoKConfig) combinations complete an untouched MoK forward.

Runs exactly one case per process so a device-side hang cannot mask later cases.
Uses only the pinned upstream `mok` package in this worktree.
"""

import argparse
import os
import time

import torch
import torch.distributed as dist

from mok import functional
from mok.functional import get_workspace

from tests.utils import generate_inputs


# name -> (hidden, intermediate, local_experts, topk, mult, fwd_sms, bwd_sms, minibatch, macrobatch)
CASES = {
    # Upstream's own "All minimums" shape with upstream "Default" params.
    "upstream_min_default": (256, 256, 1, 1, 0.5, 40, 28, 4096, 131072),
    # Same geometry, only schedule_capacity_multiplier changed to the value the
    # previous diagnostic used.
    "upstream_min_mult1.5": (256, 256, 1, 1, 1.5, 40, 28, 4096, 131072),
    # Previous diagnostic's "Qwen matrix" case verbatim.
    "diag_qwen_k1_mult1.5": (2048, 512, 1, 1, 1.5, 40, 28, 4096, 131072),
    # Same as above but with the default multiplier.
    "diag_qwen_k1_default": (2048, 512, 1, 1, 0.5, 40, 28, 4096, 131072),
    # Real Qwen local geometry (8 local experts, top-8) with upstream-style params.
    "qwen_real_smallbatch": (2048, 512, 8, 8, 0.5, 2, 2, 2048, 4096),
    # Real Qwen local geometry with upstream "Default" params.
    "qwen_real_default": (2048, 512, 8, 8, 0.5, 40, 28, 4096, 131072),
    # Real Qwen local geometry at the multiplier the diagnostic used.
    "qwen_real_mult1.5": (2048, 512, 8, 8, 1.5, 40, 28, 4096, 131072),
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True, choices=sorted(CASES))
    args = parser.parse_args()

    hidden, inter, local_experts, topk, mult, fwd_sms, bwd_sms, minibatch, macrobatch = CASES[args.case]

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size, device_id=device)

    num_local_tokens = 512
    num_experts = world_size * local_experts
    config = functional.MoKConfig(
        fwd_num_comm_sms=fwd_sms,
        bwd_num_comm_sms=bwd_sms,
        minibatch_size=minibatch,
        macrobatch_size=macrobatch,
        schedule_capacity_multiplier=mult,
    )

    (
        x, topk_experts, router_weights,
        w_shared_gate, w_shared_up, w_shared_down,
        w_routed_gate, w_routed_up, w_routed_down, d_output,
    ) = generate_inputs(
        rank, device, num_experts, local_experts, topk,
        num_local_tokens, hidden, inter,
    )

    workspace = get_workspace(
        config, dist.group.WORLD, device=device,
        num_local_tokens=num_local_tokens, hidden_size=hidden, topk=topk,
    )
    schedule = functional.build_schedule(
        workspace, config, topk_experts, num_local_experts=local_experts
    )
    torch.cuda.synchronize()

    capacity = workspace.schedule_capacity
    num_tokens = int(schedule.num_tokens.item())
    if rank == 0:
        print(
            f"[{args.case}] capacity={capacity} num_tokens={num_tokens} "
            f"minibatch={minibatch} macrobatch={macrobatch} "
            f"capacity%minibatch={capacity % minibatch} "
            f"host_routed_row_blocks={capacity // 256} "
            f"device_row_blocks={-(-num_tokens // minibatch) * (minibatch // 256)}",
            flush=True,
        )

    dist.barrier()
    t0 = time.time()
    output, ctx = functional.forward(
        config, workspace, schedule, x, router_weights,
        w_shared_gate, w_shared_up, w_shared_down,
        w_routed_gate, w_routed_up, w_routed_down,
    )
    torch.cuda.synchronize()
    if rank == 0:
        print(f"[{args.case}] FORWARD OK in {time.time() - t0:.2f}s", flush=True)

    t1 = time.time()
    grads = functional.backward(
        config, workspace, schedule, ctx, d_output, x, router_weights,
        w_shared_gate, w_shared_up, w_shared_down,
        w_routed_gate, w_routed_up, w_routed_down,
    )
    torch.cuda.synchronize()
    if rank == 0:
        print(f"[{args.case}] BACKWARD OK in {time.time() - t1:.2f}s", flush=True)
        finite = all(torch.isfinite(g).all().item() for g in grads)
        print(
            f"[{args.case}] RESULT PASS output_finite={torch.isfinite(output).all().item()} "
            f"grads_finite={finite}",
            flush=True,
        )

    dist.barrier()
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
