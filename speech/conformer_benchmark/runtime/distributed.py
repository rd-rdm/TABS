"""HCCL/Gloo initialization and rank-safe reductions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import os
from typing import Iterator, Sized

import torch
import torch.distributed as dist
from torch.utils.data import Sampler

from .device import DeviceRuntime


class DistributedError(RuntimeError):
    pass


@dataclass(frozen=True)
class RankInfo:
    rank: int
    world_size: int
    local_rank: int
    local_world_size: int
    node_rank: int

    @property
    def is_primary(self) -> bool:
        return self.rank == 0

    @classmethod
    def from_environment(cls) -> "RankInfo":
        rank = int(os.environ.get("RANK", "0"))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
        node_rank = int(os.environ.get("GROUP_RANK", os.environ.get("NODE_RANK", "0")))
        if world_size <= 0 or not 0 <= rank < world_size:
            raise DistributedError("invalid RANK/WORLD_SIZE environment")
        if local_world_size <= 0 or not 0 <= local_rank < local_world_size:
            raise DistributedError("invalid LOCAL_RANK/LOCAL_WORLD_SIZE environment")
        return cls(rank, world_size, local_rank, local_world_size, node_rank)


def initialize_distributed(
    runtime: DeviceRuntime,
    rank: RankInfo,
    *,
    timeout_seconds: int = 600,
) -> None:
    if rank.world_size == 1:
        return
    if not dist.is_available():
        raise DistributedError("torch.distributed is unavailable")
    if dist.is_initialized():
        raise DistributedError("process group is already initialized")
    backend = "hccl" if runtime.kind == "npu" else "gloo"
    dist.init_process_group(
        backend=backend,
        init_method="env://",
        rank=rank.rank,
        world_size=rank.world_size,
        timeout=timedelta(seconds=timeout_seconds),
    )


def destroy_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def broadcast_primary_decision(value: int, runtime: DeviceRuntime) -> int:
    """Use rank zero's control decision on every rank, on the backend device.

    Per-rank clocks need not cross an evaluation or timeout boundary on the
    same training step. Every rank must call this in the same collective order.
    Integer control values avoid converting the measured training time to a
    lower-precision device tensor.
    """

    if not (dist.is_available() and dist.is_initialized()):
        return int(value)
    decision = torch.tensor([value], dtype=torch.int32, device=runtime.device)
    dist.broadcast(decision, src=0)
    return int(decision.item())


def distributed_normalized_loss(
    local_sum: torch.Tensor,
    local_denominator: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return a DDP-correct local loss plus detached global logging totals."""

    global_sum = local_sum.detach().clone()
    global_denominator = local_denominator.detach().clone()
    world_size = 1
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(global_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(global_denominator, op=dist.ReduceOp.SUM)
        world_size = dist.get_world_size()
    if global_denominator.item() <= 0:
        raise DistributedError("global loss denominator is zero")
    loss = local_sum * world_size / global_denominator
    return loss, global_sum, global_denominator


def reduce_metric_totals(values: torch.Tensor) -> torch.Tensor:
    result = values.detach().clone()
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(result, op=dist.ReduceOp.SUM)
    return result


class DistributedEvalSampler(Sampler[int]):
    """Partition evaluation without padding or duplicated examples."""

    def __init__(self, dataset: Sized, *, num_replicas: int, rank: int) -> None:
        if num_replicas <= 0 or not 0 <= rank < num_replicas:
            raise ValueError("invalid evaluation sampler rank")
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank

    def __iter__(self) -> Iterator[int]:
        return iter(range(self.rank, len(self.dataset), self.num_replicas))

    def __len__(self) -> int:
        total = len(self.dataset)
        return max(0, (total - 1 - self.rank) // self.num_replicas + 1)
