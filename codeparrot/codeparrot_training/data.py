"""Read-only sharded uint16 memmap dataset and structural validation."""

from __future__ import annotations

import bisect
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .reporting import load_json, sha256_file


EXPECTED_DATASET_VERSION = "tokenized_v1"
EXPECTED_TOKEN_DTYPE = "<u2"
EXPECTED_INDEX_DTYPE = "<u8"


@dataclass(frozen=True)
class TokenShard:
    split: str
    shard_index: int
    bin_path: Path
    idx_path: Path
    records: int
    total_tokens: int
    contexts: int
    bin_sha256: str
    idx_sha256: str


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_tokenized_manifest(path: Path) -> dict[str, Any]:
    manifest = load_json(path)
    _require(manifest.get("schema_version") == 1, "unsupported manifest schema")
    _require(
        manifest.get("dataset_version") == EXPECTED_DATASET_VERSION,
        "dataset_version must be tokenized_v1",
    )
    data_format = manifest.get("format", {})
    _require(data_format.get("token_dtype") == EXPECTED_TOKEN_DTYPE, "token dtype")
    _require(data_format.get("index_dtype") == EXPECTED_INDEX_DTYPE, "index dtype")
    _require(data_format.get("context_length") == 1024, "context length")
    _require(data_format.get("eos_token_id") == 0, "EOS token ID")
    _require(data_format.get("padding") is False, "padding must be disabled")
    _require(data_format.get("truncation") is False, "truncation must be disabled")
    _require(
        data_format.get("packing") == "continuous_per_clean_shard",
        "unexpected packing policy",
    )
    return manifest


def build_shards(
    input_dir: Path,
    manifest: dict[str, Any],
    split: str,
    context_length: int = 1024,
) -> list[TokenShard]:
    if split not in {"train", "validation"}:
        raise ValueError(f"invalid split: {split}")
    shards: list[TokenShard] = []
    seen: set[int] = set()
    for entry in manifest.get("output_shards", []):
        if entry.get("split") != split:
            continue
        index = int(entry["shard_index"])
        _require(index not in seen, f"duplicate {split} shard index {index}")
        seen.add(index)
        bin_info = entry["bin"]
        idx_info = entry["idx"]
        total_tokens = int(entry["total_tokens"])
        contexts = max((total_tokens - 1) // context_length, 0)
        shards.append(
            TokenShard(
                split=split,
                shard_index=index,
                bin_path=input_dir / bin_info["file"],
                idx_path=input_dir / idx_info["file"],
                records=int(entry["records"]),
                total_tokens=total_tokens,
                contexts=contexts,
                bin_sha256=str(bin_info["sha256"]),
                idx_sha256=str(idx_info["sha256"]),
            )
        )
    shards.sort(key=lambda item: item.shard_index)
    _require(len(shards) == 54, f"{split} must contain 54 shards")
    _require([item.shard_index for item in shards] == list(range(1, 55)), "shard order")
    expected_contexts = int(manifest["splits"][split]["usable_nonoverlap_contexts"])
    actual_contexts = sum(item.contexts for item in shards)
    _require(
        actual_contexts == expected_contexts,
        f"{split} contexts {actual_contexts} != manifest {expected_contexts}",
    )
    return shards


class MemmapTokenDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        input_dir: Path | str,
        manifest_path: Path | str,
        split: str,
        *,
        context_length: int = 1024,
        verify_sizes: bool = True,
    ) -> None:
        self.input_dir = Path(input_dir)
        self.manifest_path = Path(manifest_path)
        self.split = split
        self.context_length = int(context_length)
        self.manifest = load_tokenized_manifest(self.manifest_path)
        _require(
            self.manifest["format"]["context_length"] == self.context_length,
            "requested context length differs from manifest",
        )
        self.manifest_sha256 = sha256_file(self.manifest_path)
        self.shards = build_shards(
            self.input_dir,
            self.manifest,
            split,
            self.context_length,
        )
        self._prefix_ends: list[int] = []
        running = 0
        for shard in self.shards:
            if verify_sizes:
                _require(shard.bin_path.is_file(), f"missing {shard.bin_path}")
                _require(shard.idx_path.is_file(), f"missing {shard.idx_path}")
                _require(
                    shard.bin_path.stat().st_size == shard.total_tokens * 2,
                    f"bin size mismatch: {shard.bin_path}",
                )
                _require(
                    shard.idx_path.stat().st_size == (shard.records + 1) * 8,
                    f"idx size mismatch: {shard.idx_path}",
                )
            running += shard.contexts
            self._prefix_ends.append(running)
        self._length = running
        self._memmaps: dict[int, np.memmap] = {}
        self._memmap_pid = os.getpid()

    def __len__(self) -> int:
        return self._length

    def locate(self, sample_id: int) -> tuple[TokenShard, int]:
        if not 0 <= sample_id < self._length:
            raise IndexError(sample_id)
        shard_position = bisect.bisect_right(self._prefix_ends, sample_id)
        prior = self._prefix_ends[shard_position - 1] if shard_position else 0
        return self.shards[shard_position], sample_id - prior

    def _memmap(self, shard: TokenShard) -> np.memmap:
        current_pid = os.getpid()
        if current_pid != self._memmap_pid:
            self._memmaps = {}
            self._memmap_pid = current_pid
        value = self._memmaps.get(shard.shard_index)
        if value is None:
            value = np.memmap(shard.bin_path, dtype=EXPECTED_TOKEN_DTYPE, mode="r")
            self._memmaps[shard.shard_index] = value
        return value

    def __getitem__(self, sample_id: int) -> dict[str, torch.Tensor]:
        sample_id = int(sample_id)
        shard, local_id = self.locate(sample_id)
        start = local_id * self.context_length
        stop = start + self.context_length + 1
        window = np.array(
            self._memmap(shard)[start:stop],
            dtype=np.int64,
            copy=True,
        )
        if window.shape != (self.context_length + 1,):
            raise RuntimeError(f"short token window for sample {sample_id}")
        return {
            "input_ids": torch.from_numpy(window[:-1].copy()),
            "targets": torch.from_numpy(window[1:].copy()),
            "sample_id": torch.tensor(sample_id, dtype=torch.int64),
        }

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_memmaps"] = {}
        state["_memmap_pid"] = -1
        return state

    def close(self) -> None:
        self._memmaps = {}


def validate_shard(shard: TokenShard, eos_token_id: int = 0) -> dict[str, Any]:
    _require(shard.bin_path.is_file(), f"missing {shard.bin_path}")
    _require(shard.idx_path.is_file(), f"missing {shard.idx_path}")
    _require(
        shard.bin_path.stat().st_size == shard.total_tokens * 2,
        f"bin size mismatch: {shard.bin_path}",
    )
    _require(
        shard.idx_path.stat().st_size == (shard.records + 1) * 8,
        f"idx size mismatch: {shard.idx_path}",
    )
    actual_bin_sha = sha256_file(shard.bin_path)
    actual_idx_sha = sha256_file(shard.idx_path)
    _require(actual_bin_sha == shard.bin_sha256, f"bin SHA mismatch: {shard.bin_path}")
    _require(actual_idx_sha == shard.idx_sha256, f"idx SHA mismatch: {shard.idx_path}")
    index = np.memmap(shard.idx_path, dtype=EXPECTED_INDEX_DTYPE, mode="r")
    _require(len(index) == shard.records + 1, f"idx length: {shard.idx_path}")
    _require(int(index[0]) == 0, f"idx first offset: {shard.idx_path}")
    _require(
        int(index[-1]) == shard.total_tokens, f"idx final offset: {shard.idx_path}"
    )
    if shard.records:
        _require(
            bool(np.all(index[1:] > index[:-1])),
            f"idx not increasing: {shard.idx_path}",
        )
    tokens = (
        np.memmap(shard.bin_path, dtype=EXPECTED_TOKEN_DTYPE, mode="r")
        if shard.total_tokens
        else None
    )
    maximum = int(tokens.max()) if tokens is not None else -1
    _require(maximum < 32768, f"token out of vocabulary: {shard.bin_path}")
    if shard.records:
        terminal_positions = np.asarray(index[1:] - 1, dtype=np.int64)
        _require(
            bool(np.all(tokens[terminal_positions] == eos_token_id)),
            f"document boundary EOS mismatch: {shard.bin_path}",
        )
    unused_targets = max(shard.total_tokens - 1, 0) % 1024
    return {
        "split": shard.split,
        "shard_index": shard.shard_index,
        "records": shard.records,
        "total_tokens": shard.total_tokens,
        "contexts": shard.contexts,
        "unused_tail_targets": unused_targets,
        "max_token_id": maximum,
        "bin_sha256": actual_bin_sha,
        "idx_sha256": actual_idx_sha,
    }
