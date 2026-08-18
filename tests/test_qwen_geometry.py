"""Small isolated regressions for the Qwen backward scheduler geometry."""

import torch
import torch.distributed as dist

from mok import functional
from mok.functional import get_workspace

from .utils import generate_inputs


def _run_full_bf16_smoke(
    context: tuple[int, int, torch.device],
    *,
    hidden_size: int,
    intermediate_size: int,
    num_local_experts: int,
    topk: int,
    balanced: bool = False,
) -> None:
    rank, world_size, device = context
    inputs = generate_inputs(
        rank,
        device,
        world_size * num_local_experts,
        num_local_experts,
        topk,
        512,
        hidden_size,
        intermediate_size,
    )
    (
        x,
        topk_experts,
        router_weights,
        w_shared_gate,
        w_shared_up,
        w_shared_down,
        w_routed_gate,
        w_routed_up,
        w_routed_down,
        d_output,
    ) = inputs
    if balanced:
        num_experts = world_size * num_local_experts
        token_ids = torch.arange(512, device=device).unsqueeze(1)
        route_slots = torch.arange(topk, device=device).unsqueeze(0)
        topk_experts = (
            token_ids * topk + route_slots + rank * 512 * topk
        ).remainder(num_experts)
    config = functional.MoKConfig(schedule_capacity_multiplier=1.5)
    workspace = get_workspace(
        config,
        dist.group.WORLD,
        device=device,
        num_local_tokens=512,
        hidden_size=hidden_size,
        topk=topk,
    )
    schedule = functional.build_schedule(
        workspace,
        config,
        topk_experts,
        num_local_experts=num_local_experts,
    )
    num_scheduled = int(schedule.num_tokens.item())
    scheduled_ranks = schedule.peer_rank[:num_scheduled]
    scheduled_indices = schedule.peer_token_idx[:num_scheduled]
    valid = scheduled_ranks >= 0
    valid_ranks = scheduled_ranks[valid]
    valid_indices = scheduled_indices[valid]
    global_valid_routes = torch.tensor(valid_ranks.numel(), device=device)
    dist.all_reduce(global_valid_routes)
    assert int(global_valid_routes.item()) == world_size * 512 * topk
    assert int(valid_ranks.min().item()) >= 0
    assert int(valid_ranks.max().item()) < world_size
    assert int(valid_indices.min().item()) >= 0
    assert int(valid_indices.max().item()) < 512 * topk
    print("qwen-geometry: schedule validated", flush=True)
    output, forward_context = functional.forward(
        config,
        workspace,
        schedule,
        x,
        router_weights,
        w_shared_gate,
        w_shared_up,
        w_shared_down,
        w_routed_gate,
        w_routed_up,
        w_routed_down,
    )
    torch.cuda.synchronize()
    print("qwen-geometry: forward completed", flush=True)
    gradients = functional.backward(
        config,
        workspace,
        schedule,
        forward_context,
        d_output,
        x,
        router_weights,
        w_shared_gate,
        w_shared_up,
        w_shared_down,
        w_routed_gate,
        w_routed_up,
        w_routed_down,
    )
    torch.cuda.synchronize()
    print("qwen-geometry: backward completed", flush=True)
    assert output.shape == x.shape
    assert gradients[0].shape == x.shape


def test_minimum_geometry(context: tuple[int, int, torch.device]) -> None:
    _run_full_bf16_smoke(
        context,
        hidden_size=256,
        intermediate_size=256,
        num_local_experts=1,
        topk=1,
    )


def test_qwen_matrix_geometry(context: tuple[int, int, torch.device]) -> None:
    _run_full_bf16_smoke(
        context,
        hidden_size=2048,
        intermediate_size=512,
        num_local_experts=1,
        topk=1,
    )


def test_qwen_matrix_balanced(context: tuple[int, int, torch.device]) -> None:
    _run_full_bf16_smoke(
        context,
        hidden_size=2048,
        intermediate_size=512,
        num_local_experts=1,
        topk=1,
        balanced=True,
    )


def test_qwen_eight_local_experts(context: tuple[int, int, torch.device]) -> None:
    _run_full_bf16_smoke(
        context,
        hidden_size=2048,
        intermediate_size=512,
        num_local_experts=8,
        topk=1,
    )


def test_qwen_top8(context: tuple[int, int, torch.device]) -> None:
    _run_full_bf16_smoke(
        context,
        hidden_size=2048,
        intermediate_size=512,
        num_local_experts=8,
        topk=8,
    )
