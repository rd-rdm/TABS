# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Internal planning and transport helpers for Muon DP owner routing.

muon_zero_v2 owner routing deliberately keeps the existing element-wise distributed
optimizer layout.  These helpers assign complete matrices to deterministic DP
compute owners and move only the element-wise shards needed by those owners.
They do not define a second optimizer API or a layer-wise parameter layout.
"""

import hashlib
import json
from typing import Dict, List, Optional, Sequence, Tuple

import torch


_ShardRanges = Tuple[Tuple[int, int], ...]


def _build_lpt_owner_assignment(
    items: Sequence[Tuple[str, int]], owner_count: int
) -> Tuple[Dict[str, int], Tuple[int, ...]]:
    """Assign items with NVIDIA's stable greedy LPT/bin-packing rule.

    ``items`` must be in their deterministic bucket order.  Python's stable
    sort preserves that order for equal-sized parameters, matching the
    LayerWise layout reference implementation.
    """
    if owner_count <= 0:
        raise ValueError(f"owner_count must be positive, got {owner_count}.")

    keys = [key for key, _ in items]
    if len(keys) != len(set(keys)):
        raise ValueError("Muon owner planning requires unique parameter identities per bucket.")
    if any(int(numel) <= 0 for _, numel in items):
        raise ValueError("Muon owner planning requires every parameter to contain elements.")

    owner_loads = [0] * owner_count
    assignment: Dict[str, int] = {}
    for key, numel in sorted(items, key=lambda item: -int(item[1])):
        owner = min(range(owner_count), key=lambda rank: owner_loads[rank])
        assignment[key] = owner
        owner_loads[owner] += int(numel)
    return assignment, tuple(owner_loads)


def _build_param_shard_ranges(
    *,
    param_start: int,
    param_end: int,
    bucket_offset: int,
    bucket_numel: int,
    dp_world_size: int,
) -> _ShardRanges:
    """Return each DP rank's half-open range in a flattened parameter."""
    if dp_world_size <= 0:
        raise ValueError(f"dp_world_size must be positive, got {dp_world_size}.")
    if bucket_numel % dp_world_size != 0:
        raise ValueError(
            f"bucket_numel={bucket_numel} is not divisible by dp_world_size={dp_world_size}."
        )
    if not bucket_offset <= param_start < param_end <= bucket_offset + bucket_numel:
        raise ValueError(
            "Parameter range must be non-empty and contained in its bucket: "
            f"param=[{param_start}, {param_end}), "
            f"bucket=[{bucket_offset}, {bucket_offset + bucket_numel})."
        )

    shard_size = bucket_numel // dp_world_size
    ranges = []
    for rank in range(dp_world_size):
        world_start = bucket_offset + rank * shard_size
        world_end = world_start + shard_size
        overlap_start = max(param_start, world_start)
        overlap_end = min(param_end, world_end)
        if overlap_end <= overlap_start:
            param_offset = max(0, min(param_end - param_start, world_start - param_start))
            ranges.append((param_offset, param_offset))
        else:
            ranges.append((overlap_start - param_start, overlap_end - param_start))

    _validate_shard_ranges(tuple(ranges), param_end - param_start)
    return tuple(ranges)


def _validate_shard_ranges(shard_ranges: _ShardRanges, total_numel: int) -> None:
    """Fail early if ranges do not form one ordered, gap-free parameter."""
    cursor = 0
    for rank, (start, end) in enumerate(shard_ranges):
        if start != cursor or end < start:
            raise ValueError(
                "Muon owner-route shard ranges must be ordered and gap-free; "
                f"rank={rank}, expected_start={cursor}, got=[{start}, {end})."
            )
        cursor = end
    if cursor != total_numel:
        raise ValueError(
            "Muon owner-route shard ranges do not cover the parameter; "
            f"covered={cursor}, expected={total_numel}."
        )


def _estimate_ns_cost(shape: Sequence[int], ns_steps: int = 5) -> int:
    """Estimate NS work as ``k * (4*s^2*l + 2*s^3)`` for ``s <= l``."""
    if len(shape) != 2:
        raise ValueError(f"Muon NS cost expects a 2D shape, got {tuple(shape)}.")
    rows, cols = (int(shape[0]), int(shape[1]))
    if rows <= 0 or cols <= 0 or ns_steps < 0:
        raise ValueError(f"Invalid Muon NS cost inputs: shape={tuple(shape)}, steps={ns_steps}.")
    short, long = min(rows, cols), max(rows, cols)
    return int(ns_steps) * (4 * short * short * long + 2 * short * short * short)


def _owner_plan_digest(entries: Sequence[Dict[str, object]]) -> str:
    """Hash a canonical owner plan/metadata representation."""
    payload = json.dumps(list(entries), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _route_shard_to_owner(
    local_shard: torch.Tensor,
    *,
    shard_ranges: _ShardRanges,
    owner_rank: int,
    dp_group: torch.distributed.ProcessGroup,
    dp_global_ranks: Sequence[int],
) -> Optional[torch.Tensor]:
    """Route one element-wise shard per rank to a single matrix owner.

    The owner receives a flattened, rank-ordered full tensor.  Other ranks
    return ``None`` and never allocate the full matrix.
    """
    dp_world_size = len(shard_ranges)
    if len(dp_global_ranks) != dp_world_size:
        raise ValueError(
            f"Expected {dp_world_size} DP global ranks, got {len(dp_global_ranks)}."
        )
    if not 0 <= owner_rank < dp_world_size:
        raise ValueError(f"Invalid owner_rank={owner_rank} for DP size {dp_world_size}.")

    dp_rank = torch.distributed.get_rank(dp_group)
    start, end = shard_ranges[dp_rank]
    expected_numel = end - start
    if local_shard.ndim != 1 or local_shard.numel() != expected_numel:
        raise ValueError(
            "Muon gradient/momentum shard size mismatch: "
            f"rank={dp_rank}, expected={expected_numel}, got={tuple(local_shard.shape)}."
        )
    if not local_shard.is_contiguous():
        local_shard = local_shard.contiguous()

    total_numel = shard_ranges[-1][1]
    full_tensor = local_shard.new_empty(total_numel) if dp_rank == owner_rank else None
    ops = []
    if dp_rank == owner_rank:
        if expected_numel:
            full_tensor[start:end].copy_(local_shard)
        for source_rank, (source_start, source_end) in enumerate(shard_ranges):
            if source_rank == owner_rank or source_end == source_start:
                continue
            ops.append(
                torch.distributed.P2POp(
                    torch.distributed.irecv,
                    full_tensor[source_start:source_end],
                    int(dp_global_ranks[source_rank]),
                    group=dp_group,
                )
            )
    elif expected_numel:
        ops.append(
            torch.distributed.P2POp(
                torch.distributed.isend,
                local_shard,
                int(dp_global_ranks[owner_rank]),
                group=dp_group,
            )
        )

    if ops:
        for request in torch.distributed.batch_isend_irecv(ops):
            request.wait()
    return full_tensor


def _route_full_from_owner(
    full_tensor: Optional[torch.Tensor],
    *,
    reference: torch.Tensor,
    shard_ranges: _ShardRanges,
    owner_rank: int,
    dp_group: torch.distributed.ProcessGroup,
    dp_global_ranks: Sequence[int],
) -> torch.Tensor:
    """Route slices of an owner-local full tensor back to ZeRO shard owners."""
    dp_world_size = len(shard_ranges)
    if len(dp_global_ranks) != dp_world_size:
        raise ValueError(
            f"Expected {dp_world_size} DP global ranks, got {len(dp_global_ranks)}."
        )
    if not 0 <= owner_rank < dp_world_size:
        raise ValueError(f"Invalid owner_rank={owner_rank} for DP size {dp_world_size}.")

    dp_rank = torch.distributed.get_rank(dp_group)
    start, end = shard_ranges[dp_rank]
    local_numel = end - start
    local_shard = reference.new_empty(local_numel)
    ops = []

    if dp_rank == owner_rank:
        total_numel = shard_ranges[-1][1]
        if full_tensor is None or full_tensor.ndim != 1 or full_tensor.numel() != total_numel:
            got = None if full_tensor is None else tuple(full_tensor.shape)
            raise ValueError(
                f"Muon owner full tensor mismatch: expected=({total_numel},), got={got}."
            )
        if not full_tensor.is_contiguous():
            full_tensor = full_tensor.contiguous()
        if local_numel:
            local_shard.copy_(full_tensor[start:end])
        for destination_rank, (destination_start, destination_end) in enumerate(shard_ranges):
            if destination_rank == owner_rank or destination_end == destination_start:
                continue
            ops.append(
                torch.distributed.P2POp(
                    torch.distributed.isend,
                    full_tensor[destination_start:destination_end],
                    int(dp_global_ranks[destination_rank]),
                    group=dp_group,
                )
            )
    elif local_numel:
        ops.append(
            torch.distributed.P2POp(
                torch.distributed.irecv,
                local_shard,
                int(dp_global_ranks[owner_rank]),
                group=dp_group,
            )
        )

    if ops:
        for request in torch.distributed.batch_isend_irecv(ops):
            request.wait()
    return local_shard


def _batch_route_shards_to_owners(
    local_shards: Sequence[torch.Tensor],
    *,
    shard_ranges: Sequence[_ShardRanges],
    owner_ranks: Sequence[int],
    dp_group: torch.distributed.ProcessGroup,
    dp_global_ranks: Sequence[int],
) -> Tuple[Optional[torch.Tensor], ...]:
    """Route many element-wise tensors with one grouped P2P launch.

    This is equivalent to calling :func:`_route_shard_to_owner` in entry
    order, but avoids one HCCL/NCCL launch and synchronization per parameter.
    """
    route_count = len(local_shards)
    if len(shard_ranges) != route_count or len(owner_ranks) != route_count:
        raise ValueError("Batched Muon shard routes must have equal-length metadata.")
    dp_world_size = len(dp_global_ranks)
    dp_rank = torch.distributed.get_rank(dp_group)
    full_tensors: List[Optional[torch.Tensor]] = []
    ops = []

    for local_shard, ranges, owner_rank in zip(
        local_shards, shard_ranges, owner_ranks
    ):
        if len(ranges) != dp_world_size or not 0 <= owner_rank < dp_world_size:
            raise ValueError("Invalid batched Muon shard-route DP metadata.")
        start, end = ranges[dp_rank]
        if local_shard.ndim != 1 or local_shard.numel() != end - start:
            raise ValueError(
                "Batched Muon local shard length mismatch: "
                f"expected={end - start}, got={tuple(local_shard.shape)}."
            )
        local_shard = local_shard.contiguous()
        if dp_rank == owner_rank:
            full_tensor = local_shard.new_empty(ranges[-1][1])
            if end > start:
                full_tensor[start:end].copy_(local_shard)
            for source_rank, (source_start, source_end) in enumerate(ranges):
                if source_rank == owner_rank or source_end == source_start:
                    continue
                ops.append(
                    torch.distributed.P2POp(
                        torch.distributed.irecv,
                        full_tensor[source_start:source_end],
                        int(dp_global_ranks[source_rank]),
                        group=dp_group,
                    )
                )
            full_tensors.append(full_tensor)
        else:
            full_tensors.append(None)
            if end > start:
                ops.append(
                    torch.distributed.P2POp(
                        torch.distributed.isend,
                        local_shard,
                        int(dp_global_ranks[owner_rank]),
                        group=dp_group,
                    )
                )

    if ops:
        for request in torch.distributed.batch_isend_irecv(ops):
            request.wait()
    return tuple(full_tensors)


def _batch_route_full_from_owners(
    full_tensors: Sequence[Optional[torch.Tensor]],
    *,
    references: Sequence[torch.Tensor],
    shard_ranges: Sequence[_ShardRanges],
    owner_ranks: Sequence[int],
    dp_group: torch.distributed.ProcessGroup,
    dp_global_ranks: Sequence[int],
) -> Tuple[torch.Tensor, ...]:
    """Return many owner-local full tensors to ZeRO shards in one launch."""
    route_count = len(full_tensors)
    if not (
        len(references) == route_count
        and len(shard_ranges) == route_count
        and len(owner_ranks) == route_count
    ):
        raise ValueError("Batched Muon full routes must have equal-length metadata.")
    dp_world_size = len(dp_global_ranks)
    dp_rank = torch.distributed.get_rank(dp_group)
    local_shards = []
    ops = []

    for full_tensor, reference, ranges, owner_rank in zip(
        full_tensors, references, shard_ranges, owner_ranks
    ):
        if len(ranges) != dp_world_size or not 0 <= owner_rank < dp_world_size:
            raise ValueError("Invalid batched Muon full-route DP metadata.")
        start, end = ranges[dp_rank]
        local_shard = reference.new_empty(end - start)
        if dp_rank == owner_rank:
            total_numel = ranges[-1][1]
            if (
                full_tensor is None
                or full_tensor.ndim != 1
                or full_tensor.numel() != total_numel
            ):
                got = None if full_tensor is None else tuple(full_tensor.shape)
                raise ValueError(
                    "Batched Muon owner full tensor mismatch: "
                    f"expected=({total_numel},), got={got}."
                )
            full_tensor = full_tensor.contiguous()
            if end > start:
                local_shard.copy_(full_tensor[start:end])
            for destination_rank, (destination_start, destination_end) in enumerate(
                ranges
            ):
                if destination_rank == owner_rank or destination_end == destination_start:
                    continue
                ops.append(
                    torch.distributed.P2POp(
                        torch.distributed.isend,
                        full_tensor[destination_start:destination_end],
                        int(dp_global_ranks[destination_rank]),
                        group=dp_group,
                    )
                )
        elif end > start:
            ops.append(
                torch.distributed.P2POp(
                    torch.distributed.irecv,
                    local_shard,
                    int(dp_global_ranks[owner_rank]),
                    group=dp_group,
                )
            )
        local_shards.append(local_shard)

    if ops:
        for request in torch.distributed.batch_isend_irecv(ops):
            request.wait()
    return tuple(local_shards)
