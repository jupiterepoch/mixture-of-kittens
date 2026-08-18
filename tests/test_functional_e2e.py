import itertools

import torch
import torch.distributed as dist

from mok import functional
from mok.functional import get_workspace
from mok.ops import mxfp8_quantize

from .utils import (
    check_correctness,
    generate_inputs,
    mok_params,
    run_reference_bf16,
    shapes,
)

BF16_TOLERANCE = (0.5, 0.01)
MXFP8_TOLERANCE = (1.0, 0.1)
RESULT_NAMES = (
    "output",
    "d_x",
    "d_router_weights",
    "d_w_routed_gate",
    "d_w_routed_up",
    "d_w_routed_down",
    "d_w_shared_gate",
    "d_w_shared_up",
    "d_w_shared_down",
)

ROUTED_RESULT_NAMES = RESULT_NAMES[:6]


def test_qwen_full_bf16_smoke(context: tuple[int, int, torch.device]) -> None:
    """Checks whether the baseline shared+routed backward supports Qwen geometry."""
    rank, world_size, device = context
    num_local_experts = 8
    inputs = generate_inputs(rank, device, world_size * num_local_experts, num_local_experts, 8, 512, 2048, 512)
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
    config = functional.MoKConfig(schedule_capacity_multiplier=1.5)
    workspace = get_workspace(
        config,
        dist.group.WORLD,
        device=device,
        num_local_tokens=512,
        hidden_size=2048,
        topk=8,
    )
    schedule = functional.build_schedule(workspace, config, topk_experts, num_local_experts=num_local_experts)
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
    assert output.shape == x.shape
    assert gradients[0].shape == x.shape


def test_qwen_routed_only_bf16(context: tuple[int, int, torch.device]) -> None:
    """Checks routed-only forward/backward at Qwen's exact local geometry."""
    rank, world_size, device = context
    num_local_experts = 8
    num_experts = world_size * num_local_experts
    hidden_dim, intermediate_dim, topk, num_local_tokens = 2048, 512, 8, 512
    inputs = generate_inputs(
        rank,
        device,
        num_experts,
        num_local_experts,
        topk,
        num_local_tokens,
        hidden_dim,
        intermediate_dim,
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
    reference = run_reference_bf16(
        x,
        topk_experts,
        router_weights,
        torch.zeros_like(w_shared_gate),
        torch.zeros_like(w_shared_up),
        torch.zeros_like(w_shared_down),
        w_routed_gate,
        w_routed_up,
        w_routed_down,
        d_output,
    )[:6]

    config = functional.MoKConfig(schedule_capacity_multiplier=1.5)
    workspace = get_workspace(
        config,
        dist.group.WORLD,
        device=device,
        num_local_tokens=num_local_tokens,
        hidden_size=hidden_dim,
        topk=topk,
    )
    schedule = functional.build_schedule(
        workspace,
        config,
        topk_experts,
        num_local_experts=num_local_experts,
    )
    output, forward_context = functional.forward_routed(
        config,
        workspace,
        schedule,
        x,
        router_weights,
        w_routed_gate,
        w_routed_up,
        w_routed_down,
    )
    gradients = functional.backward_routed(
        config,
        workspace,
        schedule,
        forward_context,
        d_output,
        x,
        router_weights,
        w_routed_gate,
        w_routed_up,
        w_routed_down,
    )
    actual = (output, *gradients)
    for name, expected, result in zip(ROUTED_RESULT_NAMES, reference, actual, strict=True):
        check_correctness(
            f"Qwen routed-only BF16/{name}",
            expected,
            result,
            BF16_TOLERANCE,
            print_stats=rank == 0,
        )


def test_qwen_routed_only_mxfp8(context: tuple[int, int, torch.device]) -> None:
    """Checks the production-precision routed path at Qwen's local geometry."""
    rank, world_size, device = context
    num_local_experts = 8
    inputs = generate_inputs(rank, device, world_size * num_local_experts, num_local_experts, 8, 512, 2048, 512)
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
    reference = run_reference_bf16(
        x,
        topk_experts,
        router_weights,
        torch.zeros_like(w_shared_gate),
        torch.zeros_like(w_shared_up),
        torch.zeros_like(w_shared_down),
        w_routed_gate,
        w_routed_up,
        w_routed_down,
        d_output,
    )[:6]
    config = functional.MoKConfig(schedule_capacity_multiplier=1.5)
    workspace = get_workspace(
        config,
        dist.group.WORLD,
        device=device,
        num_local_tokens=512,
        hidden_size=2048,
        topk=8,
    )
    schedule = functional.build_schedule(workspace, config, topk_experts, num_local_experts=num_local_experts)
    gate_fp8, gate_sc, gate_t_fp8, gate_t_sc = mxfp8_quantize(w_routed_gate, True, True)
    up_fp8, up_sc, up_t_fp8, up_t_sc = mxfp8_quantize(w_routed_up, True, True)
    down_fp8, down_sc, down_t_fp8, down_t_sc = mxfp8_quantize(w_routed_down, True, True)
    output, forward_context = functional.forward_routed(
        config,
        workspace,
        schedule,
        x,
        router_weights,
        (gate_fp8, gate_sc),
        (up_fp8, up_sc),
        (down_fp8, down_sc),
    )
    gradients = functional.backward_routed(
        config,
        workspace,
        schedule,
        forward_context,
        d_output,
        x,
        router_weights,
        (gate_fp8, gate_sc, gate_t_fp8, gate_t_sc),
        (up_fp8, up_sc, up_t_fp8, up_t_sc),
        (down_t_fp8, down_t_sc),
    )
    for name, expected, result in zip(ROUTED_RESULT_NAMES, reference, (output, *gradients), strict=True):
        check_correctness(
            f"Qwen routed-only MXFP8/{name}",
            expected,
            result,
            MXFP8_TOLERANCE,
            print_stats=rank == 0,
        )


def test_e2e_bf16(context: tuple[int, int, torch.device]) -> None:
    rank, world_size, device = context
    for shape, params in itertools.product(shapes(world_size), mok_params()):
        shape_name, num_experts, hidden_dim, intermediate_dim, topk, num_local_tokens = shape
        params_name, fwd_num_comm_sms, bwd_num_comm_sms, minibatch_size, macrobatch_size = params
        assert num_experts % world_size == 0
        num_local_experts = num_experts // world_size
        inputs = generate_inputs(
            rank,
            device,
            num_experts,
            num_local_experts,
            topk,
            num_local_tokens,
            hidden_dim,
            intermediate_dim,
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

        reference_results = run_reference_bf16(*inputs)
        config = functional.MoKConfig(
            fwd_num_comm_sms=fwd_num_comm_sms,
            bwd_num_comm_sms=bwd_num_comm_sms,
            minibatch_size=minibatch_size,
            macrobatch_size=macrobatch_size,
            schedule_capacity_multiplier=1.5,  # must be lower for production
        )
        workspace = get_workspace(
            config,
            dist.group.WORLD,
            device=device,
            num_local_tokens=num_local_tokens,
            hidden_size=hidden_dim,
            topk=topk,
        )
        schedule = functional.build_schedule(
            workspace,
            config,
            topk_experts,
            num_local_experts=num_local_experts,
        )

        bf16_output, forward_context = functional.forward(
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
        bf16_gradients = functional.backward(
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
        bf16_results = (bf16_output, *bf16_gradients)

        for name, reference, actual in zip(RESULT_NAMES, reference_results, bf16_results, strict=True):
            check_correctness(
                f"{shape_name}/{params_name}/{name}",
                reference,
                actual,
                BF16_TOLERANCE,
                print_stats=rank == 0,
            )


def test_e2e_bf16_recomputed_forward_context(
    context: tuple[int, int, torch.device],
) -> None:
    rank, world_size, device = context
    for shape, params in itertools.product(shapes(world_size), mok_params()):
        shape_name, num_experts, hidden_dim, intermediate_dim, topk, num_local_tokens = shape
        params_name, fwd_num_comm_sms, bwd_num_comm_sms, minibatch_size, macrobatch_size = params
        assert num_experts % world_size == 0
        num_local_experts = num_experts // world_size
        inputs = generate_inputs(
            rank,
            device,
            num_experts,
            num_local_experts,
            topk,
            num_local_tokens,
            hidden_dim,
            intermediate_dim,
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

        reference_results = run_reference_bf16(*inputs)
        config = functional.MoKConfig(
            fwd_num_comm_sms=fwd_num_comm_sms,
            bwd_num_comm_sms=bwd_num_comm_sms,
            minibatch_size=minibatch_size,
            macrobatch_size=macrobatch_size,
            schedule_capacity_multiplier=1.5,
        )
        workspace = get_workspace(
            config,
            dist.group.WORLD,
            device=device,
            num_local_tokens=num_local_tokens,
            hidden_size=hidden_dim,
            topk=topk,
        )
        schedule = functional.build_schedule(
            workspace,
            config,
            topk_experts,
            num_local_experts=num_local_experts,
        )

        bf16_output, discarded_forward_context = functional.forward(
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
        del discarded_forward_context
        forward_context = functional.recompute_forward_context(
            config,
            workspace,
            schedule,
            x,
            w_shared_gate,
            w_shared_up,
            w_routed_gate,
            w_routed_up,
        )
        bf16_gradients = functional.backward(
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
        bf16_results = (bf16_output, *bf16_gradients)

        for name, reference, actual in zip(
            RESULT_NAMES,
            reference_results,
            bf16_results,
            strict=True,
        ):
            check_correctness(
                f"{shape_name}/{params_name}/{name}",
                reference,
                actual,
                BF16_TOLERANCE,
                print_stats=rank == 0,
            )


def test_e2e_mxfp8(context: tuple[int, int, torch.device]) -> None:
    rank, world_size, device = context
    for shape, params in itertools.product(shapes(world_size), mok_params()):
        shape_name, num_experts, hidden_dim, intermediate_dim, topk, num_local_tokens = shape
        params_name, fwd_num_comm_sms, bwd_num_comm_sms, minibatch_size, macrobatch_size = params
        assert num_experts % world_size == 0
        num_local_experts = num_experts // world_size
        inputs = generate_inputs(
            rank,
            device,
            num_experts,
            num_local_experts,
            topk,
            num_local_tokens,
            hidden_dim,
            intermediate_dim,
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

        reference_results = run_reference_bf16(*inputs)
        config = functional.MoKConfig(
            fwd_num_comm_sms=fwd_num_comm_sms,
            bwd_num_comm_sms=bwd_num_comm_sms,
            minibatch_size=minibatch_size,
            macrobatch_size=macrobatch_size,
            schedule_capacity_multiplier=1.5,  # must be lower for production
        )
        workspace = get_workspace(
            config,
            dist.group.WORLD,
            device=device,
            num_local_tokens=num_local_tokens,
            hidden_size=hidden_dim,
            topk=topk,
        )
        schedule = functional.build_schedule(
            workspace,
            config,
            topk_experts,
            num_local_experts=num_local_experts,
        )

        (
            w_routed_gate_fp8,
            w_routed_gate_sc,
            w_routed_gate_t_fp8,
            w_routed_gate_t_sc,
        ) = mxfp8_quantize(w_routed_gate, True, True)
        (
            w_routed_up_fp8,
            w_routed_up_sc,
            w_routed_up_t_fp8,
            w_routed_up_t_sc,
        ) = mxfp8_quantize(w_routed_up, True, True)
        (
            w_routed_down_fp8,
            w_routed_down_sc,
            w_routed_down_t_fp8,
            w_routed_down_t_sc,
        ) = mxfp8_quantize(w_routed_down, True, True)

        mxfp8_output, forward_context = functional.forward(
            config,
            workspace,
            schedule,
            x,
            router_weights,
            w_shared_gate,
            w_shared_up,
            w_shared_down,
            (w_routed_gate_fp8, w_routed_gate_sc),
            (w_routed_up_fp8, w_routed_up_sc),
            (w_routed_down_fp8, w_routed_down_sc),
        )
        mxfp8_gradients = functional.backward(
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
            (
                w_routed_gate_fp8,
                w_routed_gate_sc,
                w_routed_gate_t_fp8,
                w_routed_gate_t_sc,
            ),
            (
                w_routed_up_fp8,
                w_routed_up_sc,
                w_routed_up_t_fp8,
                w_routed_up_t_sc,
            ),
            (
                w_routed_down_t_fp8,
                w_routed_down_t_sc,
            ),
        )
        mxfp8_results = (mxfp8_output, *mxfp8_gradients)

        for name, reference, actual in zip(RESULT_NAMES, reference_results, mxfp8_results, strict=True):
            check_correctness(
                f"{shape_name}/{params_name}/{name}",
                reference,
                actual,
                MXFP8_TOLERANCE,
                print_stats=rank == 0,
            )


def test_e2e_mxfp8_recomputed_forward_context(
    context: tuple[int, int, torch.device],
) -> None:
    rank, world_size, device = context
    for shape, params in itertools.product(shapes(world_size), mok_params()):
        shape_name, num_experts, hidden_dim, intermediate_dim, topk, num_local_tokens = shape
        params_name, fwd_num_comm_sms, bwd_num_comm_sms, minibatch_size, macrobatch_size = params
        assert num_experts % world_size == 0
        num_local_experts = num_experts // world_size
        inputs = generate_inputs(
            rank,
            device,
            num_experts,
            num_local_experts,
            topk,
            num_local_tokens,
            hidden_dim,
            intermediate_dim,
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

        reference_results = run_reference_bf16(*inputs)
        config = functional.MoKConfig(
            fwd_num_comm_sms=fwd_num_comm_sms,
            bwd_num_comm_sms=bwd_num_comm_sms,
            minibatch_size=minibatch_size,
            macrobatch_size=macrobatch_size,
            schedule_capacity_multiplier=1.5,
        )
        workspace = get_workspace(
            config,
            dist.group.WORLD,
            device=device,
            num_local_tokens=num_local_tokens,
            hidden_size=hidden_dim,
            topk=topk,
        )
        schedule = functional.build_schedule(
            workspace,
            config,
            topk_experts,
            num_local_experts=num_local_experts,
        )

        (
            w_routed_gate_fp8,
            w_routed_gate_sc,
            w_routed_gate_t_fp8,
            w_routed_gate_t_sc,
        ) = mxfp8_quantize(w_routed_gate, True, True)
        (
            w_routed_up_fp8,
            w_routed_up_sc,
            w_routed_up_t_fp8,
            w_routed_up_t_sc,
        ) = mxfp8_quantize(w_routed_up, True, True)
        (
            w_routed_down_fp8,
            w_routed_down_sc,
            w_routed_down_t_fp8,
            w_routed_down_t_sc,
        ) = mxfp8_quantize(w_routed_down, True, True)

        mxfp8_output, discarded_forward_context = functional.forward(
            config,
            workspace,
            schedule,
            x,
            router_weights,
            w_shared_gate,
            w_shared_up,
            w_shared_down,
            (w_routed_gate_fp8, w_routed_gate_sc),
            (w_routed_up_fp8, w_routed_up_sc),
            (w_routed_down_fp8, w_routed_down_sc),
        )
        del discarded_forward_context
        forward_context = functional.recompute_forward_context(
            config,
            workspace,
            schedule,
            x,
            w_shared_gate,
            w_shared_up,
            (w_routed_gate_fp8, w_routed_gate_sc),
            (w_routed_up_fp8, w_routed_up_sc),
        )
        mxfp8_gradients = functional.backward(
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
            (
                w_routed_gate_fp8,
                w_routed_gate_sc,
                w_routed_gate_t_fp8,
                w_routed_gate_t_sc,
            ),
            (
                w_routed_up_fp8,
                w_routed_up_sc,
                w_routed_up_t_fp8,
                w_routed_up_t_sc,
            ),
            (
                w_routed_down_t_fp8,
                w_routed_down_t_sc,
            ),
        )
        mxfp8_results = (mxfp8_output, *mxfp8_gradients)

        for name, reference, actual in zip(
            RESULT_NAMES,
            reference_results,
            mxfp8_results,
            strict=True,
        ):
            check_correctness(
                f"{shape_name}/{params_name}/{name}",
                reference,
                actual,
                MXFP8_TOLERANCE,
                print_stats=rank == 0,
            )
