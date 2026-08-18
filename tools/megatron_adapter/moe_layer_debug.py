"""Staged diagnosis of the Megatron MoELayer + MoK integration, with full tracebacks.

Each stage prints STAGE-OK or the complete exception, so one job pinpoints the break.
"""

import os
import traceback

import torch
import torch.distributed as dist


def stage(name):
    def deco(fn):
        def wrapper(*a, **kw):
            rank = int(os.environ.get("RANK", 0))
            try:
                out = fn(*a, **kw)
                if rank == 0:
                    print(f"STAGE-OK   {name}", flush=True)
                return out
            except BaseException:
                if rank == 0:
                    print(f"STAGE-FAIL {name}", flush=True)
                    traceback.print_exc()
                raise
        return wrapper
    return deco


rank = int(os.environ["RANK"])
world_size = int(os.environ["WORLD_SIZE"])
local_rank = int(os.environ["LOCAL_RANK"])
device = torch.device("cuda", local_rank)
torch.cuda.set_device(device)
dist.init_process_group(backend="nccl", rank=rank, world_size=world_size, device_id=device)

from megatron.core import parallel_state  # noqa: E402
from megatron.core.models.gpt.gpt_layer_specs import (  # noqa: E402
    get_gpt_layer_with_transformer_engine_spec,
)
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed  # noqa: E402
from megatron.core.transformer.moe.moe_layer import MoELayer  # noqa: E402
from megatron.core.transformer.transformer_config import TransformerConfig  # noqa: E402

parallel_state.initialize_model_parallel(
    tensor_model_parallel_size=1,
    pipeline_model_parallel_size=1,
    expert_model_parallel_size=world_size,
)
model_parallel_cuda_manual_seed(1234)
if rank == 0:
    print(f"STAGE-OK   0 parallel_state (ep={world_size})", flush=True)

SEQ, BATCH, HIDDEN = 512, 1, 2048

def make_moe_layer(config, spec):
    """Builds a MoELayer from a layer spec.

    `spec.submodules.mlp` is a `functools.partial(MoELayer, submodules=MoESubmodules(...))`
    builder in this Megatron version, not a ModuleSpec. Handle both shapes.
    """
    mlp = spec.submodules.mlp
    if hasattr(mlp, "submodules"):
        return MoELayer(config, mlp.submodules)
    return mlp(config=config, pg_collection=None)



@stage("1 build TransformerConfig")
def build_config(backend):
    return TransformerConfig(
        num_layers=1,
        hidden_size=HIDDEN,
        num_attention_heads=16,
        ffn_hidden_size=8192,
        moe_ffn_hidden_size=512,
        moe_shared_expert_intermediate_size=512,
        moe_shared_expert_gate=True,
        num_moe_experts=world_size * 8,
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
        expert_model_parallel_size=world_size,
        expert_tensor_parallel_size=1,
        tensor_model_parallel_size=1,
        sequence_parallel=False,
        moe_megakernel_backend=backend,
        moe_megakernel_fwd_num_comm_sms=2,
        moe_megakernel_bwd_num_comm_sms=2,
        moe_megakernel_minibatch_size=2048,
        moe_megakernel_macrobatch_size=4096,
    )


@stage("2 build layer spec")
def build_spec():
    return get_gpt_layer_with_transformer_engine_spec(
        num_experts=world_size * 8, moe_grouped_gemm=True
    )


@stage("3 construct MoELayer")
def construct(config, spec):
    torch.manual_seed(4321)
    model_parallel_cuda_manual_seed(1234)
    layer = make_moe_layer(config, spec).to(device)
    if rank == 0:
        print(f"           mok_active={getattr(layer, 'mok_backend_config', None) is not None}",
              flush=True)
        exp = layer.experts
        print(f"           experts={type(exp).__name__} "
              f"fc1_has_weight0={hasattr(exp.linear_fc1, 'weight0')} "
              f"fc2_has_weight0={hasattr(exp.linear_fc2, 'weight0')}", flush=True)
        if hasattr(exp.linear_fc1, "weight0"):
            print(f"           fc1.weight0 {tuple(exp.linear_fc1.weight0.shape)} "
                  f"fc2.weight0 {tuple(exp.linear_fc2.weight0.shape)} "
                  f"num_local_experts={layer.num_local_experts}", flush=True)
        print(f"           ep_group size={dist.get_world_size(layer.ep_group)} "
              f"name={layer.ep_group.group_name!r}", flush=True)
    return layer


@stage("4 forward")
def fwd(layer, x):
    out, _ = layer(x)
    return out


@stage("5 backward")
def bwd(out, grad_out):
    out.backward(grad_out)


def run(backend):
    if rank == 0:
        print(f"\n===== backend={backend!r} =====", flush=True)
    config = build_config(backend)
    spec = build_spec()
    layer = construct(config, spec)
    torch.manual_seed(999)
    x = (torch.randn(SEQ, BATCH, HIDDEN, device=device, dtype=torch.bfloat16) * 0.1
         ).requires_grad_(True)
    grad_out = torch.randn(SEQ, BATCH, HIDDEN, device=device, dtype=torch.bfloat16) * 0.1
    out = fwd(layer, x)
    bwd(out, grad_out)
    grads = {n: p.grad.detach().float().clone()
             for n, p in layer.named_parameters() if p.grad is not None}
    if rank == 0:
        print(f"           {len(grads)} parameter grads produced", flush=True)
    result = {"output": out.detach().float().clone(),
              "d_x": x.grad.detach().float().clone(), **{f"grad::{k}": v for k, v in grads.items()}}
    del layer, x, grad_out, out
    torch.cuda.empty_cache()
    return result


results = {}
for backend in ("mok", None):
    try:
        results[backend] = run(backend)
    except BaseException:
        if rank == 0:
            print(f"backend={backend!r} aborted", flush=True)
        break

if len(results) == 2 and rank == 0:
    mok, ref = results["mok"], results[None]
    common = sorted(set(mok) & set(ref))
    failures = []
    for name in common:
        err = (mok[name] - ref[name]).abs()
        denom = ref[name].abs().sum().item()
        rel = err.sum().item() / denom if denom > 0 else 0.0
        ok = err.max().item() <= 0.5 and rel <= 0.02
        if not ok or name in ("output", "d_x") or "shared" in name or "router" in name:
            print(f"    {name:60s} max_abs={err.max().item():8.4f} rel={rel:9.6f} "
                  f"{'ok' if ok else 'FAIL'}", flush=True)
        if not ok:
            failures.append(name)
    only = sorted(set(mok) ^ set(ref))
    if only:
        print(f"    present in only one backend: {only}", flush=True)
    print(f"[moe_layer] RESULT {'FAIL: ' + str(failures) if failures else 'PASS'} "
          f"({len(common)} tensors compared)", flush=True)

dist.barrier()
dist.destroy_process_group()
