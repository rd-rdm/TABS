# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import pytest
import torch

from megatron.core.optimizer.muon_layer_wise import (
    _compute_muon_layer_wise_layout,
    _get_muon_layer_wise_owner_map,
    _is_muon_layer_wise_param,
)
from megatron.core.optimizer.optimizer_config import OptimizerConfig


def _param(rows, cols):
    return torch.nn.Parameter(torch.zeros(rows, cols))


def _assert_whole_params_within_owner_shards(layout):
    owners = _get_muon_layer_wise_owner_map(layout)
    for param, (start, end, bucket_id) in layout.param_index_map.items():
        bucket_start, bucket_end = layout.bucket_indices[bucket_id]
        shard_size = (bucket_end - bucket_start) // layout.num_optimizer_shards
        owner = owners[param]
        owner_start = bucket_start + owner * shard_size
        owner_end = owner_start + shard_size
        assert start % 64 == 0
        assert end - start == param.numel()
        assert owner_start <= start < end <= owner_end


@pytest.mark.parametrize("pad_for_high_nccl_busbw", [False, True])
def test_layout_is_dp_divisible_aligned_and_never_splits_a_param(
    pad_for_high_nccl_busbw,
):
    params = [_param(2, 5), _param(2, 4), _param(1, 7), _param(2, 3)]
    layout = _compute_muon_layer_wise_layout(
        params,
        bucket_size=None,
        data_parallel_world_size=2,
        pad_for_high_nccl_busbw=pad_for_high_nccl_busbw,
        param_indices=[3, 5, 8, 13],
    )

    assert set(layout.param_index_map) == set(params)
    assert layout.param_indices == [3, 5, 8, 13]
    assert sum(layout.per_bucket_numel_unpadded) == sum(p.numel() for p in params)
    for start, end in layout.bucket_indices:
        assert (end - start) % 2 == 0
        assert start % 128 == 0
        assert end % 128 == 0
    _assert_whole_params_within_owner_shards(layout)


def test_stable_lpt_matches_muon_zero_v2_owner_assignment_and_tie_order():
    params = [_param(2, 5), _param(2, 4), _param(1, 7), _param(2, 3)]
    layout = _compute_muon_layer_wise_layout(
        params,
        bucket_size=None,
        data_parallel_world_size=2,
        pad_for_high_nccl_busbw=False,
    )
    owners = _get_muon_layer_wise_owner_map(layout)
    assert [owners[param] for param in params] == [0, 1, 1, 0]

    first, second, third = [_param(2, 2) for _ in range(3)]
    tie_layout = _compute_muon_layer_wise_layout(
        [first, second, third],
        bucket_size=None,
        data_parallel_world_size=2,
        pad_for_high_nccl_busbw=False,
    )
    tie_owners = _get_muon_layer_wise_owner_map(tie_layout)
    # Backprop order is third, second, first. Stable sorting retains that
    # order, and owner ties choose the lowest DP index.
    assert [tie_owners[first], tie_owners[second], tie_owners[third]] == [0, 1, 0]


def test_tp_coordinates_get_identical_owner_indices():
    tp0 = [_param(8, 4), _param(4, 4), _param(3, 4), _param(2, 4)]
    tp1 = [_param(8, 4), _param(4, 4), _param(3, 4), _param(2, 4)]
    for params in (tp0, tp1):
        for param in params:
            param.tensor_model_parallel = True
            param.partition_dim = 1

    def owner_sequence(params):
        layout = _compute_muon_layer_wise_layout(
            params,
            bucket_size=48,
            data_parallel_world_size=4,
            pad_for_high_nccl_busbw=False,
        )
        owners = _get_muon_layer_wise_owner_map(layout)
        return [owners[param] for param in params]

    assert owner_sequence(tp0) == owner_sequence(tp1)


def test_shared_embedding_is_isolated_and_has_deterministic_owner_zero():
    tail = _param(4, 4)
    shared = _param(5, 7)
    shared.shared_embedding = True
    head = _param(3, 3)
    layout = _compute_muon_layer_wise_layout(
        [head, shared, tail],
        bucket_size=None,
        data_parallel_world_size=4,
        pad_for_high_nccl_busbw=False,
    )
    owners = _get_muon_layer_wise_owner_map(layout)

    assert layout.param_index_map[shared][2] == 1
    assert owners[shared] == 0
    assert len(layout.bucket_indices) == 3
    _assert_whole_params_within_owner_shards(layout)


def test_padding_floor_extends_a_bucket_dominated_by_one_large_matrix():
    big = _param(10, 10)
    small = [_param(2, 5) for _ in range(30)]
    # Reverse/backprop order starts with the big matrix.
    layout = _compute_muon_layer_wise_layout(
        small + [big],
        bucket_size=64,
        data_parallel_world_size=4,
        pad_for_high_nccl_busbw=False,
    )

    assert layout.per_bucket_numel_unpadded[0] >= int(4 * big.numel() * 0.9)
    _assert_whole_params_within_owner_shards(layout)


def test_layer_wise_param_rule_matches_muon_adam_split_boundary():
    matrix = _param(4, 4)
    embedding = _param(4, 4)
    embedding.is_embedding_or_output_parameter = True
    bias = torch.nn.Parameter(torch.zeros(4))
    expert = _param(4, 4)
    expert.allreduce = False

    assert _is_muon_layer_wise_param(matrix)
    assert not _is_muon_layer_wise_param(embedding)
    assert not _is_muon_layer_wise_param(bias)
    assert _is_muon_layer_wise_param(expert, apply_to_expert_parallel=True)
    assert not _is_muon_layer_wise_param(expert, apply_to_expert_parallel=False)


def test_layer_wise_mode_is_opt_in_and_validates_muon_zero_boundaries():
    assert OptimizerConfig().use_layer_wise_distributed_optimizer is False
    with pytest.raises(ValueError, match="requires use_distributed_optimizer"):
        OptimizerConfig(
            optimizer="muon", use_layer_wise_distributed_optimizer=True
        )
    with pytest.raises(ValueError, match="mutually exclusive"):
        OptimizerConfig(
            optimizer="muon",
            use_distributed_optimizer=True,
            use_layer_wise_distributed_optimizer=True,
            muon_owner_route=True,
        )
    with pytest.raises(ValueError, match="requires muon_ns_steps=5"):
        OptimizerConfig(
            optimizer="muon",
            use_distributed_optimizer=True,
            use_layer_wise_distributed_optimizer=True,
            muon_ns_steps=4,
        )
    with pytest.raises(ValueError, match="requires muon_zeropower_mode='ns'"):
        OptimizerConfig(
            optimizer="muon",
            use_distributed_optimizer=True,
            use_layer_wise_distributed_optimizer=True,
            muon_zeropower_mode="gram_ns",
        )
