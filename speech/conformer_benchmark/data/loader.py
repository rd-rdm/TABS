"""Deterministic distributed loaders over the frozen materialized dataset."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Iterator, Mapping

import torch

from ..runtime.distributed import DistributedEvalSampler, RankInfo
from .librispeech import IndexedLibriSpeechDataset, history_collate
from .manifest import verify_data_manifest
from .materialize import load_materialized_audio
from .tokenizer import SentencePieceTokenizer


@dataclass(frozen=True)
class PreparedData:
    root: Path
    manifest: Mapping[str, object]
    tokenizer: SentencePieceTokenizer
    datasets: Mapping[str, IndexedLibriSpeechDataset]


def load_prepared_data(manifest_path: str | Path) -> PreparedData:
    path = Path(manifest_path).resolve()
    manifest = verify_data_manifest(path)
    root = path.parent
    tokenizer = SentencePieceTokenizer(root / manifest["tokenizer"]["path"])
    datasets = {
        name: IndexedLibriSpeechDataset(root / split["index_path"])
        for name, split in manifest["splits"].items()
    }
    return PreparedData(root, manifest, tokenizer, datasets)


def _loader_options(
    *, workers: int, pin_memory: bool, prefetch_factor: int, persistent_workers: bool
) -> dict[str, object]:
    options: dict[str, object] = {
        "num_workers": workers,
        "pin_memory": pin_memory,
    }
    if workers > 0:
        options.update(
            {
                "prefetch_factor": prefetch_factor,
                "persistent_workers": persistent_workers,
            }
        )
    return options


def build_train_loader(
    prepared: PreparedData,
    *,
    rank: RankInfo,
    global_batch_size: int,
    seed: int,
    workers: int,
    pin_memory: bool,
    prefetch_factor: int,
    persistent_workers: bool,
) -> tuple[torch.utils.data.DataLoader, torch.utils.data.DistributedSampler]:
    if global_batch_size % rank.world_size:
        raise ValueError("global batch size must be divisible by world size")
    local_batch_size = global_batch_size // rank.world_size
    dataset = prepared.datasets["train"]
    sampler = torch.utils.data.DistributedSampler(
        dataset,
        num_replicas=rank.world_size,
        rank=rank.rank,
        shuffle=True,
        seed=seed,
        drop_last=False,
    )
    collate = partial(
        history_collate,
        audio_loader=partial(load_materialized_audio, data_root=prepared.root),
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=local_batch_size,
        sampler=sampler,
        drop_last=True,
        collate_fn=collate,
        **_loader_options(
            workers=workers,
            pin_memory=pin_memory,
            prefetch_factor=prefetch_factor,
            persistent_workers=persistent_workers,
        ),
    )
    return loader, sampler


def build_eval_loader(
    prepared: PreparedData,
    split: str,
    *,
    rank: RankInfo,
    global_batch_size: int,
    workers: int,
    pin_memory: bool,
    prefetch_factor: int,
    persistent_workers: bool,
) -> torch.utils.data.DataLoader:
    if global_batch_size % rank.world_size:
        raise ValueError("global batch size must be divisible by world size")
    dataset = prepared.datasets[split]
    sampler = DistributedEvalSampler(
        dataset, num_replicas=rank.world_size, rank=rank.rank
    )
    collate = partial(
        history_collate,
        audio_loader=partial(load_materialized_audio, data_root=prepared.root),
    )
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=global_batch_size // rank.world_size,
        sampler=sampler,
        drop_last=False,
        collate_fn=collate,
        **_loader_options(
            workers=workers,
            pin_memory=pin_memory,
            prefetch_factor=prefetch_factor,
            persistent_workers=persistent_workers,
        ),
    )


class CyclingTrainIterator:
    def __init__(
        self,
        loader: torch.utils.data.DataLoader,
        sampler: torch.utils.data.DistributedSampler,
    ) -> None:
        self.loader = loader
        self.sampler = sampler
        self.epoch = 0
        self.batches_in_epoch = 0
        self.sampler.set_epoch(0)
        self._iterator = iter(loader)

    def __iter__(self) -> "CyclingTrainIterator":
        return self

    def __next__(self):
        try:
            batch = next(self._iterator)
        except StopIteration:
            self.epoch += 1
            self.batches_in_epoch = 0
            self.sampler.set_epoch(self.epoch)
            self._iterator = iter(self.loader)
            batch = next(self._iterator)
        self.batches_in_epoch += 1
        return batch

    def state_dict(self) -> dict[str, int]:
        return {
            "epoch": self.epoch,
            "batches_in_epoch": self.batches_in_epoch,
        }

    def load_state_dict(self, state: Mapping[str, int]) -> None:
        if set(state) != {"epoch", "batches_in_epoch"}:
            raise ValueError("invalid train iterator state")
        epoch = int(state["epoch"])
        consumed = int(state["batches_in_epoch"])
        if epoch < 0 or not 0 <= consumed <= len(self.loader):
            raise ValueError("invalid train iterator position")
        self.epoch = epoch
        self.batches_in_epoch = consumed
        self.sampler.set_epoch(epoch)
        self._iterator = iter(self.loader)
        for _ in range(consumed):
            try:
                next(self._iterator)
            except StopIteration as exc:
                raise ValueError("train iterator checkpoint exceeds epoch") from exc
