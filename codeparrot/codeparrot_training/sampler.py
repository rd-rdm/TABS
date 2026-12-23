"""Constant-memory deterministic sampling for sharded token streams."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Iterator, Sequence

from torch.utils.data import Sampler


def _hash_integer(*parts: object) -> int:
    payload = "\x1f".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest(), "big")


def permutation_parameters(
    size: int,
    seed: int,
    epoch: int,
    fingerprint: str,
) -> tuple[int, int]:
    if size <= 0:
        raise ValueError("permutation size must be positive")
    if size == 1:
        return 1, 0
    multiplier = _hash_integer("multiplier", seed, epoch, fingerprint) % size
    if multiplier == 0:
        multiplier = 1
    while math.gcd(multiplier, size) != 1:
        multiplier = (multiplier + 1) % size
        if multiplier == 0:
            multiplier = 1
    offset = _hash_integer("offset", seed, epoch, fingerprint) % size
    return multiplier, offset


def sample_id_digest(sample_ids: Sequence[int]) -> str:
    digest = hashlib.sha256()
    for sample_id in sample_ids:
        if sample_id < 0:
            raise ValueError("sample IDs must be non-negative")
        digest.update(int(sample_id).to_bytes(8, "little", signed=False))
    return digest.hexdigest()


@dataclass(frozen=True)
class SamplerState:
    epoch: int
    cursor: int
    rank: int
    world_size: int


class DeterministicDistributedSampler(Sampler[int]):
    """Rank-strided affine permutation with an explicit consumed cursor.

    The sampler itself never owns the authoritative cursor. Training code must
    advance its persisted cursor only after it has actually consumed a batch;
    DataLoader prefetch therefore cannot move checkpoint state forward.
    """

    def __init__(
        self,
        size: int,
        *,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 0,
        epoch: int = 0,
        cursor: int = 0,
        fingerprint: str = "",
        shuffle: bool = True,
        drop_world_remainder: bool = True,
    ) -> None:
        if size < 0:
            raise ValueError("size must be non-negative")
        if world_size <= 0:
            raise ValueError("world_size must be positive")
        if not 0 <= rank < world_size:
            raise ValueError("rank must satisfy 0 <= rank < world_size")
        if cursor < 0:
            raise ValueError("cursor must be non-negative")
        self.size = int(size)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.cursor = int(cursor)
        self.fingerprint = str(fingerprint)
        self.shuffle = bool(shuffle)
        self.drop_world_remainder = bool(drop_world_remainder)
        if self.cursor > self.local_size:
            raise ValueError(
                f"cursor {self.cursor} exceeds local epoch size {self.local_size}"
            )

    @property
    def global_epoch_size(self) -> int:
        if self.drop_world_remainder:
            return self.size - (self.size % self.world_size)
        return self.size

    @property
    def local_size(self) -> int:
        if self.drop_world_remainder:
            return self.global_epoch_size // self.world_size
        if self.rank >= self.size:
            return 0
        return ((self.size - 1 - self.rank) // self.world_size) + 1

    @property
    def dropped_samples(self) -> int:
        return self.size - self.global_epoch_size

    def sample_at(self, local_position: int) -> int:
        if not 0 <= local_position < self.local_size:
            raise IndexError(local_position)
        global_position = self.rank + local_position * self.world_size
        if not self.shuffle:
            return global_position
        multiplier, offset = permutation_parameters(
            self.size,
            self.seed,
            self.epoch,
            self.fingerprint,
        )
        return (multiplier * global_position + offset) % self.size

    def __iter__(self) -> Iterator[int]:
        for position in range(self.cursor, self.local_size):
            yield self.sample_at(position)

    def __len__(self) -> int:
        return self.local_size - self.cursor

    def state(self, consumed_cursor: int) -> SamplerState:
        if not self.cursor <= consumed_cursor <= self.local_size:
            raise ValueError("consumed cursor is outside this sampler")
        return SamplerState(
            epoch=self.epoch,
            cursor=consumed_cursor,
            rank=self.rank,
            world_size=self.world_size,
        )
