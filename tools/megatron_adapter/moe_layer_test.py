"""End-to-end check that a real Megatron MoELayer runs on the MoK backend.

Builds two identical Qwen3.5-35B-A3B-shaped MoE layers on the same parameters -- one with
`moe_megakernel_backend='mok'` and one with the stock all-to-all dispatcher -- runs both
forward and backward on the same inputs, and compares outputs and every gradient.
"""

import os

import torch
import torch.distributed as dist

from megatron.core import parallel_state
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed


def build_config(backend, ep_size):
    spec = get_gpt_layer_with_transformer_engine_spec(
        num_experts=ep_size * 8, moe_grouped_gemm=True
    )
    return TransformerConfig(
        num_layers=1,
        hidden_size=2048,
        num_attention_heads=16,
        ffn_hidden_size=8192,
        moe_ffn_hidden_size=512,
        moe_shared_expert_intermediate_size=512,
        moe_shared_expert_gate=True,
        num_moe_experts=ep_size * 8,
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
        moe_megakernel_fwd_num_comm_sms=2,
        moe_megakernel_bwd_num_comm_sms=2,
        moe_megakernel_minibatch_size=2048,
        moe_megakernel_macrobatch_size=4096,
    ), spec


def main() -> int:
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

    seq, batch, hidden = 512, 1, 2048
    torch.manual_seed(4321)

    results = {}
    for backend in ("mok", None):
        config, spec = build_config(backend, world_size)
        torch.manual_seed(4321)  # identical parameter init for both layers
        model_parallel_cuda_manual_seed(1234)
        layer = MoELayer(config, spec.submodules.mlp.submodules).to(device)
        if rank == 0:
            print(f"  built MoELayer backend={backend!r} "
                  f"mok_active={getattr(layer, 'mok_backend_config', None) is not None}",
                  flush=True)
        torch.manual_seed(999)
        x = (torch.randn(seq, batch, hidden, device=device, dtype=torch.bfloat16) * 0.1
             ).requires_grad_(True)
        grad_out = torch.randn(seq, batch, hidden, device=device, dtype=torch.bfloat16) * 0.1
        out, _ = layer(x)
        out.backward(grad_out)
        results[backend] = {
            "output": out.detach().float().clone(),
            "d_x": x.grad.detach().float().clone(),
            **{f"grad::{n}": p.grad.detach().float().clone()
               for n, p in layer.named_parameters() if p.grad is not None},
        }
        del layer
        torch.cuda.empty_cache()

    mok, ref = results["mok"], results[None]
    common = sorted(set(mok) & set(ref))
    failures = []
    for name in common:
        err = (mok[name] - ref[name]).abs()
        denom = ref[name].abs().sum().item()
        rel = err.sum().item() / denom if denom > 0 else 0.0
        ok = err.max().item() <= 0.5 and rel <= 0.02
        if rank == 0 and (not ok or name in ("output", "d_x") or "shared" in name):
            print(f"    {name:52s} max_abs={err.max().item():8.4f} rel={rel:9.6f} "
                  f"{'ok' if ok else 'FAIL'}", flush=True)
        if not ok:
            failures.append(name)

    if rank == 0:
        missing = sorted(set(mok) ^ set(ref))
        if missing:
            print(f"    parameters present in only one backend: {missing}", flush=True)
        if failures:
            print(f"[moe_layer] RESULT FAIL: {failures}", flush=True)
        else:
            print(f"[moe_layer] RESULT PASS: MoK backend matches the all-to-all dispatcher "
                  f"on {len(common)} tensors (output, d_x, and every parameter gradient)",
                  flush=True)
    dist.barrier()
    dist.destroy_process_group()
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
