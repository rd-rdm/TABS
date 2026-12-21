# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import pytest
import torch
import torch.distributed as dist

from megatron.core import parallel_state
from megatron.core.optimizer.muon import apply_muon_update, compute_muon_update_and_lr
from megatron.core.optimizer.muon_owner_route import (
    _batch_route_full_from_owners,
    _batch_route_shards_to_owners,
    _route_full_from_owner,
    _route_shard_to_owner,
)
from tests.test_tools.dist_test import DistributedTest


def _accelerator_device():
    if hasattr(torch, "npu") and torch.npu.is_available():
        return torch.device("npu", torch.npu.current_device())
    return torch.device("cuda", torch.cuda.current_device())


def _even_ranges(total_numel, world_size):
    assert total_numel % world_size == 0
    shard_numel = total_numel // world_size
    return tuple(
        (rank * shard_numel, (rank + 1) * shard_numel) for rank in range(world_size)
    )


def _run_ownerroute_numerical_case(
    *,
    full_local_grad,
    metadata_param,
    dp_group,
    owner_rank,
    tp_mode,
    split_qkv,
):
    dp_rank = dist.get_rank(dp_group)
    dp_world_size = dist.get_world_size(dp_group)
    dp_global_ranks = tuple(dist.get_process_group_ranks(dp_group))
    ranges = _even_ranges(full_local_grad.numel(), dp_world_size)
    start, end = ranges[dp_rank]
    local_grad = full_local_grad.reshape(-1)[start:end].contiguous()
    full_reference_param = torch.linspace(
        -0.5,
        0.5,
        full_local_grad.numel(),
        dtype=torch.float32,
        device=full_local_grad.device,
    ).view_as(full_local_grad)
    local_main_param = full_reference_param.reshape(-1)[start:end].clone()

    reference_momentum = torch.zeros_like(full_local_grad, dtype=torch.float32)
    reference_update, reference_adjusted_lr = compute_muon_update_and_lr(
        full_local_grad,
        reference_momentum,
        metadata_param,
        momentum=0.95,
        nesterov=True,
        ns_steps=5,
        ns_fused_qkv=not split_qkv,
        tp_mode=tp_mode,
        lr=1.0e-3,
    )

    owner_grad = _route_shard_to_owner(
        local_grad,
        shard_ranges=ranges,
        owner_rank=owner_rank,
        dp_group=dp_group,
        dp_global_ranks=dp_global_ranks,
    )
    owner_update = None
    owner_momentum = None
    if dp_rank == owner_rank:
        owner_momentum = torch.zeros_like(full_local_grad, dtype=torch.float32)
        owner_update, owner_adjusted_lr = compute_muon_update_and_lr(
            owner_grad.view_as(full_local_grad),
            owner_momentum,
            metadata_param,
            momentum=0.95,
            nesterov=True,
            ns_steps=5,
            ns_fused_qkv=not split_qkv,
            tp_mode=tp_mode,
            lr=1.0e-3,
        )
        assert owner_adjusted_lr == reference_adjusted_lr

    local_update = _route_full_from_owner(
        None
        if owner_update is None
        else owner_update.reshape(-1).to(local_grad.dtype).contiguous(),
        reference=local_grad,
        shard_ranges=ranges,
        owner_rank=owner_rank,
        dp_group=dp_group,
        dp_global_ranks=dp_global_ranks,
    )
    torch.testing.assert_close(
        local_update,
        reference_update.reshape(-1)[start:end].to(local_update.dtype),
        rtol=0,
        atol=0,
    )
    apply_muon_update(
        full_reference_param,
        reference_update,
        lr=1.0e-3,
        weight_decay=0.1,
        adjusted_lr=reference_adjusted_lr,
    )
    apply_muon_update(
        local_main_param,
        local_update,
        lr=1.0e-3,
        weight_decay=0.1,
        adjusted_lr=reference_adjusted_lr,
    )
    torch.testing.assert_close(
        local_main_param,
        full_reference_param.reshape(-1)[start:end],
        rtol=0,
        atol=0,
    )

    # Checkpoint representation is element-wise and reconstructs the same
    # persistent owner-local full momentum exactly.
    local_momentum = _route_full_from_owner(
        None if owner_momentum is None else owner_momentum.reshape(-1).contiguous(),
        reference=local_grad,
        shard_ranges=ranges,
        owner_rank=owner_rank,
        dp_group=dp_group,
        dp_global_ranks=dp_global_ranks,
    )
    reconstructed_momentum = _route_shard_to_owner(
        local_momentum,
        shard_ranges=ranges,
        owner_rank=owner_rank,
        dp_group=dp_group,
        dp_global_ranks=dp_global_ranks,
    )
    if dp_rank == owner_rank:
        torch.testing.assert_close(reconstructed_momentum, owner_momentum.reshape(-1))

    # The first step above is the checkpoint boundary.  Reuse only the
    # reconstructed momentum for a second step and compare against continuous
    # baseline training.
    second_full_grad = full_local_grad.mul(0.5).add(0.25)
    second_reference_update, second_reference_adjusted_lr = compute_muon_update_and_lr(
        second_full_grad,
        reference_momentum,
        metadata_param,
        momentum=0.95,
        nesterov=True,
        ns_steps=5,
        ns_fused_qkv=not split_qkv,
        tp_mode=tp_mode,
        lr=1.0e-3,
    )
    second_local_grad = second_full_grad.reshape(-1)[start:end].contiguous()
    second_owner_grad = _route_shard_to_owner(
        second_local_grad,
        shard_ranges=ranges,
        owner_rank=owner_rank,
        dp_group=dp_group,
        dp_global_ranks=dp_global_ranks,
    )
    second_owner_update = None
    if dp_rank == owner_rank:
        second_owner_update, second_owner_adjusted_lr = compute_muon_update_and_lr(
            second_owner_grad.view_as(second_full_grad),
            reconstructed_momentum.view_as(second_full_grad),
            metadata_param,
            momentum=0.95,
            nesterov=True,
            ns_steps=5,
            ns_fused_qkv=not split_qkv,
            tp_mode=tp_mode,
            lr=1.0e-3,
        )
        assert second_owner_adjusted_lr == second_reference_adjusted_lr
        torch.testing.assert_close(reconstructed_momentum, reference_momentum.reshape(-1))

    second_local_update = _route_full_from_owner(
        None
        if second_owner_update is None
        else second_owner_update.reshape(-1).to(second_local_grad.dtype).contiguous(),
        reference=second_local_grad,
        shard_ranges=ranges,
        owner_rank=owner_rank,
        dp_group=dp_group,
        dp_global_ranks=dp_global_ranks,
    )
    torch.testing.assert_close(
        second_local_update,
        second_reference_update.reshape(-1)[start:end].to(second_local_update.dtype),
        rtol=0,
        atol=0,
    )
    apply_muon_update(
        full_reference_param,
        second_reference_update,
        lr=1.0e-3,
        weight_decay=0.1,
        adjusted_lr=second_reference_adjusted_lr,
    )
    apply_muon_update(
        local_main_param,
        second_local_update,
        lr=1.0e-3,
        weight_decay=0.1,
        adjusted_lr=second_reference_adjusted_lr,
    )
    torch.testing.assert_close(
        local_main_param,
        full_reference_param.reshape(-1)[start:end],
        rtol=0,
        atol=0,
    )


class TestMuonOwnerRouteDP(DistributedTest):
    world_size = 4

    def test_batched_routes_match_full_tensors(self):
        device = _accelerator_device()
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        full_tensors = [
            torch.arange(16, dtype=torch.float32, device=device),
            torch.arange(24, dtype=torch.float32, device=device).add_(100),
        ]
        ranges = [_even_ranges(tensor.numel(), world_size) for tensor in full_tensors]
        owners = [1, 3]
        local_shards = [
            tensor[ranges[idx][rank][0] : ranges[idx][rank][1]].contiguous()
            for idx, tensor in enumerate(full_tensors)
        ]

        owner_tensors = _batch_route_shards_to_owners(
            local_shards,
            shard_ranges=ranges,
            owner_ranks=owners,
            dp_group=dist.group.WORLD,
            dp_global_ranks=tuple(range(world_size)),
        )
        for idx, owner in enumerate(owners):
            if rank == owner:
                torch.testing.assert_close(owner_tensors[idx], full_tensors[idx])
            else:
                assert owner_tensors[idx] is None

        owner_updates = [
            tensor.mul(2) if rank == owners[idx] else None
            for idx, tensor in enumerate(owner_tensors)
        ]
        local_updates = _batch_route_full_from_owners(
            owner_updates,
            references=local_shards,
            shard_ranges=ranges,
            owner_ranks=owners,
            dp_group=dist.group.WORLD,
            dp_global_ranks=tuple(range(world_size)),
        )
        for idx, local_update in enumerate(local_updates):
            start, end = ranges[idx][rank]
            torch.testing.assert_close(local_update, full_tensors[idx][start:end].mul(2))

    def test_dense_and_split_qkv_match_full_matrix_baseline(self):
        device = _accelerator_device()
        full_grad = torch.arange(1, 25, dtype=torch.float32, device=device).view(6, 4)
        metadata_param = torch.nn.Parameter(torch.zeros_like(full_grad))

        _run_ownerroute_numerical_case(
            full_local_grad=full_grad,
            metadata_param=metadata_param,
            dp_group=dist.group.WORLD,
            owner_rank=2,
            tp_mode="blockwise",
            split_qkv=False,
        )

        metadata_param.is_qkv = True
        metadata_param.qkv_split_shapes = (2, 2, 2)
        _run_ownerroute_numerical_case(
            full_local_grad=full_grad,
            metadata_param=metadata_param,
            dp_group=dist.group.WORLD,
            owner_rank=1,
            tp_mode="blockwise",
            split_qkv=True,
        )


@pytest.mark.parametrize("tp_mode", ["blockwise", "duplicated"])
class TestMuonOwnerRouteTP(DistributedTest):
    world_size = 4

    def test_same_dp_owner_index_preserves_existing_tp_semantics(self, tp_mode):
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=2,
            pipeline_model_parallel_size=1,
            create_gloo_process_groups=False,
        )
        try:
            device = _accelerator_device()
            tp_rank = parallel_state.get_tensor_model_parallel_rank()
            dp_group = parallel_state.get_data_parallel_group(with_context_parallel=True)
            # TP-local shards differ by TP coordinate and are replicated over DP.
            full_local_grad = (
                torch.arange(1, 17, dtype=torch.float32, device=device).view(4, 4)
                + 100 * tp_rank
            )
            metadata_param = torch.nn.Parameter(torch.zeros_like(full_local_grad))
            metadata_param.tensor_model_parallel = True
            metadata_param.partition_dim = 1
            metadata_param.allreduce = True

            _run_ownerroute_numerical_case(
                full_local_grad=full_local_grad,
                metadata_param=metadata_param,
                dp_group=dp_group,
                owner_rank=1,
                tp_mode=tp_mode,
                split_qkv=False,
            )

            metadata_param.is_qkv = True
            metadata_param.qkv_split_shapes = (1, 1, 2)
            metadata_param.partition_dim = 0
            _run_ownerroute_numerical_case(
                full_local_grad=full_local_grad,
                metadata_param=metadata_param,
                dp_group=dp_group,
                owner_rank=1,
                tp_mode=tp_mode,
                split_qkv=True,
            )
        finally:
            parallel_state.destroy_model_parallel()
