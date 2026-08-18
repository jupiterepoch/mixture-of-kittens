"""Direct correctness check for the routed-only epilogue ops (no pytest dependency)."""

import os

import torch
import torch.distributed as dist

from mok.ops import bwd_epilogue_routed, fwd_epilogue_routed


def main() -> int:
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size, device_id=device)

    num_local_tokens, hidden_size, topk = 512, 2048, 8
    generator = torch.Generator(device=device).manual_seed(1234 + rank)
    combine_buffer = torch.randn(num_local_tokens * topk, hidden_size,
                                 dtype=torch.bfloat16, device=device, generator=generator)
    topk_weights = torch.softmax(
        torch.randn(num_local_tokens, topk, dtype=torch.float32, device=device, generator=generator),
        dim=-1,
    )

    fwd = fwd_epilogue_routed(combine_buffer, topk_weights)
    fwd_ref = (
        combine_buffer.float().view(num_local_tokens, topk, hidden_size)
        * topk_weights.unsqueeze(-1)
    ).sum(dim=1).to(torch.bfloat16)

    bwd = bwd_epilogue_routed(combine_buffer, num_local_tokens)
    bwd_ref = combine_buffer.view(num_local_tokens, topk, hidden_size).sum(dim=1)

    torch.cuda.synchronize()
    if rank == 0:
        for name, ref, got in (("fwd_epilogue_routed", fwd_ref, fwd),
                               ("bwd_epilogue_routed", bwd_ref, bwd)):
            err = (ref.float() - got.float()).abs()
            rel = err.sum().item() / ref.float().abs().sum().item()
            print(f"[{name}] max_abs_err={err.max().item():.4f} rel_err={rel:.6f} "
                  f"{'PASS' if err.max().item() <= 1.0 and rel <= 0.01 else 'FAIL'}", flush=True)
    dist.barrier()
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
