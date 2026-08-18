"""Profiles a Qwen3.5-35B-A3B-shaped Megatron MoELayer on the MoK backend vs all-to-all.

Runs warmup + timed steps of forward+backward on both backends, reports per-step wall time,
and optionally emits a PyTorch profiler trace or an Nsight Systems capture range.
"""

import argparse
import os
import statistics
import time

import torch
import torch.distributed as dist

from megatron.core import parallel_state
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.transformer_config import TransformerConfig


def build_layer(backend, ep_size, device, seq, batch, minibatch=2048, macrobatch=8192, comm_sms=8):
    num_experts = ep_size * 8
    spec = get_gpt_layer_with_transformer_engine_spec(
        num_experts=num_experts, moe_grouped_gemm=True
    )
    config = TransformerConfig(
        num_layers=1,
        hidden_size=2048,
        num_attention_heads=16,
        ffn_hidden_size=8192,
        moe_ffn_hidden_size=512,
        moe_shared_expert_intermediate_size=512,
        moe_shared_expert_gate=True,
        num_moe_experts=num_experts,
        moe_router_topk=8,
        moe_router_score_function="softmax",
        moe_router_pre_softmax=False,
        moe_router_load_balancing_type="none",
        moe_grouped_gemm=True,
        moe_token_dispatcher_type="alltoall",
        add_bias_linear=False,
        gated_linear_unit=True,
        activation_func=torch.nn.functional.silu,
        bf16=True,
        params_dtype=torch.bfloat16,
        expert_model_parallel_size=ep_size,
        expert_tensor_parallel_size=1,
        tensor_model_parallel_size=1,
        sequence_parallel=False,
        moe_megakernel_backend=backend,
        moe_megakernel_fwd_num_comm_sms=comm_sms,
        moe_megakernel_bwd_num_comm_sms=comm_sms,
        moe_megakernel_minibatch_size=minibatch,
        moe_megakernel_macrobatch_size=macrobatch,
    )
    torch.manual_seed(4321)
    model_parallel_cuda_manual_seed(1234)
    mlp = spec.submodules.mlp
    if hasattr(mlp, "submodules"):
        return MoELayer(config, mlp.submodules).to(device)
    return mlp(config=config, pg_collection=None).to(device)


def step(layer, x, grad_out):
    for p in layer.parameters():
        p.grad = None
    if x.grad is not None:
        x.grad = None
    out, _ = layer(x)
    out.backward(grad_out)


def timed(layer, x, grad_out, iters):
    torch.cuda.synchronize()
    dist.barrier()
    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        step(layer, x, grad_out)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
    return times


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profiler", choices=("none", "torch", "nsys"), default="none")
    parser.add_argument("--backend", choices=("both", "mok", "alltoall"), default="both")
    parser.add_argument("--outdir", default=".")
    parser.add_argument("--seq", type=int, default=4096)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=15)
    parser.add_argument("--minibatch", type=int, default=2048)
    parser.add_argument("--macrobatch", type=int, default=8192)
    parser.add_argument("--comm-sms", type=int, default=8)
    args = parser.parse_args()

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size, device_id=device)
    parallel_state.initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        expert_model_parallel_size=world_size,
    )
    model_parallel_cuda_manual_seed(1234)

    hidden = 2048
    backends = {"mok": "mok", "alltoall": None}
    if args.backend != "both":
        backends = {args.backend: backends[args.backend]}

    summary = {}
    for label, backend in backends.items():
        layer = build_layer(backend, world_size, device, args.seq, args.batch,
                            args.minibatch, args.macrobatch, args.comm_sms)
        torch.manual_seed(999)
        x = (torch.randn(args.seq, args.batch, hidden, device=device, dtype=torch.bfloat16)
             * 0.1).requires_grad_(True)
        grad_out = torch.randn(args.seq, args.batch, hidden, device=device,
                               dtype=torch.bfloat16) * 0.1

        for _ in range(args.warmup):
            step(layer, x, grad_out)
        torch.cuda.synchronize()
        dist.barrier()

        if args.profiler == "torch":
            trace = os.path.join(args.outdir, f"torch_trace_{label}_rank{rank}.json")
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA],
                record_shapes=True,
                with_stack=False,
            ) as prof:
                for _ in range(args.iters):
                    step(layer, x, grad_out)
                torch.cuda.synchronize()
            if rank == 0:
                prof.export_chrome_trace(trace)
                print(f"\n===== {label}: top CUDA ops =====", flush=True)
                print(prof.key_averages().table(
                    sort_by="self_cuda_time_total", row_limit=15), flush=True)
        elif args.profiler == "nsys":
            torch.cuda.cudart().cudaProfilerStart()
            for _ in range(args.iters):
                step(layer, x, grad_out)
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()

        times = timed(layer, x, grad_out, args.iters)
        peak = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        summary[label] = (statistics.median(times), min(times), peak)
        del layer, x, grad_out
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    dist.barrier()
    if rank == 0:
        cap = args.seq * args.batch * 8 * max(2, -(-world_size // 2))
        print(f"\n===== M={args.seq * args.batch} EP={world_size} "
              f"minibatch={args.minibatch} macrobatch={args.macrobatch} "
              f"comm_sms={args.comm_sms} capacity~{cap} wraps~{max(1, cap // args.macrobatch)} =====",
              flush=True)
        for label, (median, best, peak) in summary.items():
            print(f"  {label:10s} median={median:8.3f} ms  best={best:8.3f} ms  "
                  f"peak_alloc={peak:6.2f} GiB", flush=True)
        if len(summary) == 2:
            speedup = summary["alltoall"][0] / summary["mok"][0]
            print(f"  MoK speedup vs all-to-all (median): {speedup:.2f}x", flush=True)
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
