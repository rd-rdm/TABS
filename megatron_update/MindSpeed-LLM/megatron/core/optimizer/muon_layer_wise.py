# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""NVIDIA-compatible shard-aligned parameter layout for muon_zero_v3.

The algorithm is adapted from NVIDIA Megatron's
``LayerWiseDistributedOptimizer._compute_per_buffer_param_layout``.  It keeps
each TP-local Muon parameter wholly within one equal-size DP shard, uses stable
size-LPT assignment inside backprop-contiguous buckets, and preserves the
standard DDP ReduceScatter/parameter-AllGather data path.
"""

import math
from typing import Dict, List, Optional, Tuple

import torch

from .param_layout import (
    PerBufferParamLayout,
    bucket_end_divisor,
    pad_param_start,
    pad_to_divisor,
)


def _is_muon_layer_wise_param(
    param: torch.nn.Parameter, *, apply_to_expert_parallel: bool = True
) -> bool:
    """Mirror the active Muon-vs-Adam parameter routing rule."""
    if param.ndim != 2:
        return False
    if getattr(param, "is_embedding_or_output_parameter", False):
        return False
    if not apply_to_expert_parallel and getattr(param, "allreduce", True) is False:
        return False
    return True


def _layer_wise_shard_divisor(
    data_parallel_world_size: int, pad_for_high_nccl_busbw: bool
) -> int:
    bucket_divisor = bucket_end_divisor(
        data_parallel_world_size, pad_for_high_nccl_busbw
    )
    return math.lcm(64, bucket_divisor // data_parallel_world_size)


def _compute_muon_layer_wise_layout(
    params: List[torch.nn.Parameter],
    bucket_size: Optional[int],
    data_parallel_world_size: int,
    *,
    pad_for_high_nccl_busbw: bool,
    param_indices: Optional[List[int]] = None,
) -> PerBufferParamLayout:
    """Compute NVIDIA stable-LPT owner-aligned buckets for one Muon buffer."""
    if data_parallel_world_size <= 0:
        raise ValueError(
            f"data_parallel_world_size must be positive, got {data_parallel_world_size}."
        )
    if len(params) != len(set(params)):
        raise ValueError("Muon layer-wise layout requires unique parameter objects.")
    if param_indices is not None and len(param_indices) != len(params):
        raise ValueError(
            "Muon layer-wise param_indices must align one-to-one with params: "
            f"params={len(params)}, indices={len(param_indices)}."
        )

    dp_size = int(data_parallel_world_size)
    shard_divisor = _layer_wise_shard_divisor(
        dp_size, pad_for_high_nccl_busbw
    )
    param_index_map: Dict[torch.nn.Parameter, Tuple[int, int, int]] = {}
    bucket_indices: List[Tuple[int, int]] = []
    per_bucket_numel_unpadded: List[int] = []
    buffer_cursor = 0
    bucket_id = 0

    def emit_bucket(
        chunk_params: List[torch.nn.Parameter], *, shared_embedding: bool = False
    ) -> None:
        nonlocal buffer_cursor, bucket_id
        if not chunk_params:
            return

        shard_assignments: List[List[Tuple[Optional[torch.nn.Parameter], int]]] = [
            [] for _ in range(dp_size)
        ]
        shard_cursors = [0] * dp_size
        if shared_embedding:
            if len(chunk_params) != 1:
                raise ValueError("A shared-embedding bucket must contain exactly one param.")
            param = chunk_params[0]
            numel = int(param.numel())
            shard_assignments[0].append((param, numel))
            shard_cursors[0] = numel
            for shard_id in range(1, dp_size):
                shard_assignments[shard_id].append((None, numel))
                shard_cursors[shard_id] = numel
        else:
            # Python sorting is stable, so equal-size ties retain deterministic
            # backprop order.  Rank ties choose the lowest DP owner index.
            for param in sorted(chunk_params, key=lambda value: -int(value.numel())):
                owner = min(range(dp_size), key=lambda rank: shard_cursors[rank])
                placement = pad_param_start(shard_cursors[owner])
                numel = int(param.numel())
                shard_assignments[owner].append((param, numel))
                shard_cursors[owner] = placement + numel

        padded_shard_size = pad_to_divisor(max(shard_cursors), shard_divisor)
        if padded_shard_size <= 0:
            raise ValueError("Muon layer-wise buckets cannot be empty.")
        bucket_start = buffer_cursor
        for shard_id, assignments in enumerate(shard_assignments):
            cursor = bucket_start + shard_id * padded_shard_size
            for param, numel in assignments:
                cursor = pad_param_start(cursor)
                if param is not None:
                    param_index_map[param] = (cursor, cursor + numel, bucket_id)
                cursor += numel
            shard_end = bucket_start + (shard_id + 1) * padded_shard_size
            if cursor > shard_end:
                raise RuntimeError(
                    "Muon layer-wise layout crossed a DP shard boundary: "
                    f"bucket={bucket_id}, shard={shard_id}, cursor={cursor}, "
                    f"shard_end={shard_end}."
                )

        bucket_end = bucket_start + dp_size * padded_shard_size
        bucket_indices.append((bucket_start, bucket_end))
        per_bucket_numel_unpadded.append(sum(int(param.numel()) for param in chunk_params))
        buffer_cursor = bucket_end
        bucket_id += 1

    # Match NVIDIA's padding-floor chunking so a single large matrix does not
    # create a bucket dominated by empty owner shards.
    padding_floor = 0.9
    chunk_params: List[torch.nn.Parameter] = []
    chunk_numel = 0
    chunk_max_param = 0
    for param in reversed(params):
        param_numel = int(param.numel())
        if param_numel <= 0:
            raise ValueError("Muon layer-wise parameters must be non-empty.")
        if getattr(param, "shared_embedding", False):
            emit_bucket(chunk_params)
            chunk_params = []
            chunk_numel = 0
            chunk_max_param = 0
            emit_bucket([param], shared_embedding=True)
            continue
        chunk_params.append(param)
        chunk_numel += param_numel
        chunk_max_param = max(chunk_max_param, param_numel)
        if bucket_size is not None:
            threshold = max(
                int(bucket_size), int(dp_size * chunk_max_param * padding_floor)
            )
            if chunk_numel >= threshold:
                emit_bucket(chunk_params)
                chunk_params = []
                chunk_numel = 0
                chunk_max_param = 0
    emit_bucket(chunk_params)

    if len(param_index_map) != len(params):
        raise RuntimeError(
            "Muon layer-wise layout lost parameters: "
            f"planned={len(param_index_map)}, expected={len(params)}."
        )
    return PerBufferParamLayout(
        param_index_map=param_index_map,
        bucket_indices=bucket_indices,
        per_bucket_numel_unpadded=per_bucket_numel_unpadded,
        param_indices=list(param_indices) if param_indices is not None else [],
        num_optimizer_shards=dp_size,
    )


def _get_muon_layer_wise_owner_map(
    layout: PerBufferParamLayout,
) -> Dict[torch.nn.Parameter, int]:
    """Resolve and validate the DP owner index for every planned parameter."""
    if layout.num_optimizer_shards is None or layout.num_optimizer_shards <= 0:
        raise ValueError("Muon layer-wise layout is missing num_optimizer_shards.")
    owners = {}
    for param, (start, end, bucket_id) in layout.param_index_map.items():
        if not 0 <= bucket_id < len(layout.bucket_indices):
            raise ValueError(f"Invalid Muon layer-wise bucket_id={bucket_id}.")
        bucket_start, bucket_end = layout.bucket_indices[bucket_id]
        bucket_numel = bucket_end - bucket_start
        if bucket_numel % layout.num_optimizer_shards != 0:
            raise ValueError(
                f"Bucket {bucket_id} size {bucket_numel} is not DP divisible."
            )
        shard_size = bucket_numel // layout.num_optimizer_shards
        owner = (start - bucket_start) // shard_size
        shard_start = bucket_start + owner * shard_size
        shard_end = shard_start + shard_size
        if not (shard_start <= start < end <= shard_end):
            raise ValueError(
                "Muon parameter crosses an owner shard: "
                f"param_shape={tuple(param.shape)}, range=[{start}, {end}), "
                f"owner={owner}, shard=[{shard_start}, {shard_end})."
            )
        owners[param] = owner
    return owners
