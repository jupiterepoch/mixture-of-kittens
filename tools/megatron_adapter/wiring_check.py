"""Verifies the Megatron wiring without importing Megatron (its TE install is broken here).

1. Parses the patched sources and asserts the new config fields, the MoELayer method, and
   the custom_forward branch are present and syntactically valid.
2. Asserts every Megatron attribute the adapter depends on actually exists in the source.
3. Unit-tests the adapter's pure logic: compatibility guards, no-sync routing metadata, and
   the weight pack/unpack round trip against Megatron's exact parameter layout.
"""

import ast
import re
import sys

import torch

MCORE = "/lustre/fsw/coreai_devtech_all/chenshuz/Megatron-Bridge/3rdparty/Megatron-LM"
MOE_LAYER = f"{MCORE}/megatron/core/transformer/moe/moe_layer.py"
CONFIG = f"{MCORE}/megatron/core/transformer/transformer_config.py"
EXPERTS = f"{MCORE}/megatron/core/transformer/moe/experts.py"
TE_GROUPED = "/lustre/fsw/coreai_devtech_all/chenshuz/TransformerEngine/transformer_engine/pytorch/module/grouped_linear.py"

sys.path.insert(0, f"{MCORE}/megatron/core/transformer/moe")
import mok_backend  # noqa: E402

failures: list[str] = []


def check(condition: bool, message: str) -> None:
    print(f"  [{'ok  ' if condition else 'FAIL'}] {message}")
    if not condition:
        failures.append(message)


print("1. patched sources parse and contain the new members")
moe_src = open(MOE_LAYER).read()
cfg_src = open(CONFIG).read()
ast.parse(moe_src)
ast.parse(cfg_src)
for field in ("moe_megakernel_backend", "moe_megakernel_fwd_num_comm_sms",
              "moe_megakernel_minibatch_size", "moe_megakernel_macrobatch_size",
              "moe_megakernel_schedule_capacity_multiplier",
              "moe_megakernel_recompute_forward_context"):
    check(re.search(rf"^    {field}:", cfg_src, re.M) is not None,
          f"TransformerConfig.{field} declared")
check("def mok_routed_compute" in moe_src, "MoELayer.mok_routed_compute defined")
check("self.mok_backend_config = None" in moe_src, "MoELayer.__init__ initializes the backend")
check("if self.mok_backend_config is not None:" in moe_src,
      "custom_forward branches on the MoK backend")
check(moe_src.index("if self.mok_backend_config is not None:")
      < moe_src.index("            try:"), "MoK branch precedes the stock dispatcher path")

print("2. Megatron attributes the adapter depends on exist")
check("self.ep_group = pg_collection.ep" in moe_src, "MoELayer.ep_group")
check(re.search(r"self\.num_local_experts", moe_src) is not None, "MoELayer.num_local_experts")
check("def shared_experts_compute" in moe_src, "MoELayer.shared_experts_compute")
check("def route" in moe_src, "MoELayer.route")
check("self.linear_fc1 = submodules.linear_fc1(" in open(EXPERTS).read(),
      "TEGroupedMLP.linear_fc1")
check('f"weight{i}"' in open(TE_GROUPED).read(),
      "TE GroupedLinear registers per-expert weight<i> parameters")

print("3. compatibility guards reject unsupported configurations")


class Cfg:
    tensor_model_parallel_size = 1
    expert_tensor_parallel_size = 1
    moe_expert_capacity_factor = None
    moe_pad_expert_input_to_capacity = False
    moe_router_enable_expert_bias = False
    gated_linear_unit = True
    moe_mlp_glu_interleave_size = 0
    moe_shared_expert_intermediate_size = 512
    moe_ffn_hidden_size = 512
    hidden_size = 2048
    num_moe_experts = 256


def expect_reject(mutate: dict, needle: str) -> None:
    cfg = Cfg()
    for key, value in mutate.items():
        setattr(cfg, key, value)
    try:
        mok_backend.check_compatibility(cfg, 32, 512)
    except ValueError as exc:
        check(needle in str(exc), f"rejects {list(mutate)[0]}={list(mutate.values())[0]!r}")
        return
    check(False, f"rejects {list(mutate)[0]} (did NOT raise)")


mok_backend.check_compatibility(Cfg(), 32, 512)
print("  [ok  ] accepts the real Qwen3.5-35B-A3B configuration (EP32, M=512)")
expect_reject({"tensor_model_parallel_size": 2}, "tensor_model_parallel_size must be 1")
expect_reject({"moe_expert_capacity_factor": 1.0}, "token dropping")
expect_reject({"moe_router_enable_expert_bias": True}, "expert bias")
expect_reject({"moe_mlp_glu_interleave_size": 32}, "glu_interleave")
expect_reject({"moe_shared_expert_intermediate_size": 1024}, "intermediate sizes to match")
expect_reject({"gated_linear_unit": False}, "SwiGLU")
try:
    mok_backend.check_compatibility(Cfg(), 3, 512)
    check(False, "rejects unsupported EP size (did NOT raise)")
except ValueError as exc:
    check("expert_model_parallel_size=3" in str(exc), "rejects unsupported EP size 3")

print("4. routing metadata is exact and introduces no host synchronization")
m, e, k = 512, 256, 8
torch.manual_seed(0)
logits = torch.randn(m, e)
vals, idx = logits.topk(k, dim=1)
routing_map = torch.zeros(m, e, dtype=torch.bool)
routing_map.scatter_(1, idx, True)
probs = torch.zeros(m, e)
probs.scatter_(1, idx, torch.softmax(vals, dim=-1))
topk_ids, topk_weights = mok_backend.topk_from_routing_map(probs, routing_map, k)
check(topk_ids.dtype == torch.int64 and topk_ids.is_contiguous(), "topk_ids is contiguous int64")
check(topk_weights.dtype == torch.float32, "topk_weights is float32")
check(bool((torch.sort(topk_ids, 1).values == torch.sort(idx, 1).values).all()),
      "selected expert set matches the router exactly")
check(torch.allclose(topk_weights.sort(1).values, probs.gather(1, idx).sort(1).values),
      "selected weights match the router exactly")
_calls = {
    node.func.attr
    for node in ast.walk(ast.parse(open(mok_backend.__file__).read()))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
}
check("nonzero" not in _calls,
      "adapter never calls .nonzero() (which would force a device-to-host sync)")
check("item" not in _calls and "cpu" not in _calls and "tolist" not in _calls,
      "adapter performs no .item()/.cpu()/.tolist() host sync in the layer path")

print("5. weight pack/unpack round trip in Megatron's exact layout")
num_local_experts, inter, hidden = 8, 512, 2048
fc1 = [torch.randn(2 * inter, hidden) for _ in range(num_local_experts)]
fc2 = [torch.randn(hidden, inter) for _ in range(num_local_experts)]
gate, up, down = mok_backend.stack_expert_weights(fc1, fc2, inter)
check(tuple(gate.shape) == (num_local_experts, inter, hidden), "gate is [E, I, H]")
check(tuple(up.shape) == (num_local_experts, inter, hidden), "up is [E, I, H]")
check(tuple(down.shape) == (num_local_experts, hidden, inter), "down is [E, H, I]")
d_fc1, d_fc2 = mok_backend.unstack_expert_grads(gate, up, down)
check(all(torch.equal(a, b) for a, b in zip(d_fc1, fc1)), "FC1 [2I,H] round trip is exact")
check(all(torch.equal(a, b) for a, b in zip(d_fc2, fc2)), "FC2 [H,I] round trip is exact")

print()
if failures:
    print(f"WIRING CHECK FAIL ({len(failures)}): {failures}")
    raise SystemExit(1)
print("WIRING CHECK PASS: all assertions hold")
