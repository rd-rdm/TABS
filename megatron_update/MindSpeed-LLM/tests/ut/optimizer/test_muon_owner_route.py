# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import pytest
import torch

from megatron.core.optimizer import _split_param_groups_for_muon
from megatron.core.optimizer.muon_owner_route import (
    _build_lpt_owner_assignment,
    _build_param_shard_ranges,
    _estimate_ns_cost,
    _owner_plan_digest,
)
from megatron.core.optimizer.optimizer_config import OptimizerConfig


def test_lpt_owner_assignment_matches_nvidia_stable_greedy_rule():
    assignment, loads = _build_lpt_owner_assignment(
        [("p0", 10), ("p1", 8), ("p2", 7), ("p3", 6)], owner_count=2
    )

    assert assignment == {"p0": 0, "p1": 1, "p2": 1, "p3": 0}
    assert loads == (16, 15)


def test_lpt_ties_follow_deterministic_bucket_order():
    assignment, loads = _build_lpt_owner_assignment(
        [("first", 4), ("second", 4), ("third", 4)], owner_count=2
    )

    assert assignment == {"first": 0, "second": 1, "third": 0}
    assert loads == (8, 4)


def test_tp_coordinates_compute_the_same_dp_owner_indices():
    # A logical parameter has the same stable identity and TP-local numel at
    # every TP coordinate.  No Python object identity or TP-local rank enters
    # the NVIDIA-LPT calculation.
    tp0_assignment, _ = _build_lpt_owner_assignment(
        [("0:0:decoder.qkv.weight", 96), ("0:0:decoder.proj.weight", 32)],
        owner_count=4,
    )
    tp1_assignment, _ = _build_lpt_owner_assignment(
        [("0:0:decoder.qkv.weight", 96), ("0:0:decoder.proj.weight", 32)],
        owner_count=4,
    )

    assert tp0_assignment == tp1_assignment


def test_elementwise_shard_ranges_cover_parameter_without_gaps():
    ranges = _build_param_shard_ranges(
        param_start=105,
        param_end=128,
        bucket_offset=100,
        bucket_numel=40,
        dp_world_size=4,
    )

    assert ranges == ((0, 5), (5, 15), (15, 23), (23, 23))


def test_ns_cost_uses_five_complete_inner_iterations():
    assert _estimate_ns_cost((4, 8), ns_steps=5) == 5 * (4 * 4 * 4 * 8 + 2 * 4 * 4 * 4)


def test_owner_plan_digest_is_canonical_and_metadata_sensitive():
    left = [{"key": "p", "shape": (4, 8), "owner": 1}]
    same_with_different_dict_order = [{"owner": 1, "shape": (4, 8), "key": "p"}]
    different_owner = [{"key": "p", "shape": (4, 8), "owner": 0}]

    assert _owner_plan_digest(left) == _owner_plan_digest(same_with_different_dict_order)
    assert _owner_plan_digest(left) != _owner_plan_digest(different_owner)


def test_owner_route_is_opt_in_and_requires_distributed_zero():
    assert OptimizerConfig().muon_owner_route is False
    with pytest.raises(ValueError, match="requires use_distributed_optimizer"):
        OptimizerConfig(optimizer="muon", muon_owner_route=True)


def test_owner_route_muon_zero_v2_accounting_requires_five_ns_steps():
    with pytest.raises(ValueError, match="requires muon_ns_steps=5"):
        OptimizerConfig(
            optimizer="muon",
            use_distributed_optimizer=True,
            muon_owner_route=True,
            muon_ns_steps=4,
        )


def test_owner_route_muon_zero_v2_rejects_nonstandard_zeropower():
    with pytest.raises(ValueError, match="requires muon_zeropower_mode='ns'"):
        OptimizerConfig(
            optimizer="muon",
            use_distributed_optimizer=True,
            muon_owner_route=True,
            muon_zeropower_mode="gram_ns",
        )


def test_mixed_muon_and_adam_parameter_split_is_unchanged():
    matrix = torch.nn.Parameter(torch.zeros(4, 4))
    bias = torch.nn.Parameter(torch.zeros(4))
    original_group = {"params": [matrix, bias], "lr": 1.0e-3}

    muon_groups, adam_groups = _split_param_groups_for_muon([original_group])

    assert len(muon_groups[0]["params"]) == 1
    assert muon_groups[0]["params"][0] is matrix
    assert len(adam_groups[0]["params"]) == 1
    assert adam_groups[0]["params"][0] is bias
    assert original_group["params"][0] is matrix
    assert original_group["params"][1] is bias
