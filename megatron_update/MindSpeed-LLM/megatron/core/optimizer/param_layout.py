# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Parameter-layout metadata shared by distributed optimizer implementations.

This is the small, version-adapted subset of NVIDIA Megatron's
``optimizer/param_layout.py`` needed by the muon_zero_v3 layer-wise layout.
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch


def pad_to_divisor(value: int, divisor: int) -> int:
    """Round ``value`` up to a multiple of ``divisor``."""
    if divisor <= 0:
        raise ValueError(f"divisor must be positive, got {divisor}.")
    return int(math.ceil(value / divisor) * divisor)


def pad_param_start(param_start_index: int) -> int:
    """Align a parameter start to NVIDIA's 64-element boundary."""
    return pad_to_divisor(param_start_index, 64)


def bucket_end_divisor(
    data_parallel_world_size: int, pad_for_high_nccl_busbw: bool
) -> int:
    """Return the distributed-optimizer bucket-end alignment divisor."""
    if pad_for_high_nccl_busbw:
        return math.lcm(data_parallel_world_size, 128, 2**16)
    return math.lcm(data_parallel_world_size, 128)


@dataclass
class PerBufferParamLayout:
    """Precomputed layout for one homogeneous DDP parameter buffer."""

    param_index_map: Dict[torch.nn.Parameter, Tuple[int, int, int]] = field(
        default_factory=dict
    )
    bucket_indices: List[Tuple[int, int]] = field(default_factory=list)
    per_bucket_numel_unpadded: List[int] = field(default_factory=list)
    param_indices: List[int] = field(default_factory=list)
    num_optimizer_shards: Optional[int] = None
