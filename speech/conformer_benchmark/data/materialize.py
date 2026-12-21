"""Materialize the historical per-utterance NumPy representation."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Sequence

import numpy as np

from .librispeech import SampleRecord, load_pcm16


def materialize_record(
    record: SampleRecord, *, raw_root: str | Path, output_root: str | Path
) -> SampleRecord:
    output = Path(output_root)
    split_dir = output / "processed" / record.split
    split_dir.mkdir(parents=True, exist_ok=True)
    audio_path = split_dir / f"{record.utterance_id}_audio.npy"
    target_path = split_dir / f"{record.utterance_id}_targets.npy"
    audio_exists = audio_path.exists()
    target_exists = target_path.exists()
    if audio_exists != target_exists:
        raise FileExistsError(
            f"incomplete materialized sample {record.utterance_id}; "
            "refusing an implicit repair"
        )
    if audio_exists:
        existing_audio = np.load(audio_path, allow_pickle=False)
        existing_targets = np.load(target_path, allow_pickle=False)
        expected_targets = np.asarray(record.token_ids, dtype=np.int32)
        if (
            existing_audio.dtype != np.int64
            or existing_audio.ndim != 1
            or len(existing_audio) != record.num_samples
        ):
            raise ValueError(
                f"materialized audio mismatch for {record.utterance_id}"
            )
        if (
            existing_targets.dtype != np.int32
            or not np.array_equal(existing_targets, expected_targets)
        ):
            raise ValueError(
                f"materialized targets mismatch for {record.utterance_id}"
            )
        return replace(record, audio_path=audio_path.relative_to(output).as_posix())

    wave = load_pcm16(record, raw_root).astype(np.int64, copy=False)
    with audio_path.open("xb") as handle:
        np.save(handle, wave, allow_pickle=False)
    with target_path.open("xb") as handle:
        np.save(handle, np.asarray(record.token_ids, dtype=np.int32), allow_pickle=False)
    return replace(record, audio_path=audio_path.relative_to(output).as_posix())


def materialize_records(
    records: Sequence[SampleRecord],
    *,
    raw_root: str | Path,
    output_root: str | Path,
    workers: int = 32,
) -> list[SampleRecord]:
    if workers <= 0:
        raise ValueError("workers must be positive")

    def convert(record: SampleRecord) -> SampleRecord:
        return materialize_record(record, raw_root=raw_root, output_root=output_root)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(convert, records))


def load_materialized_audio(record: SampleRecord, data_root: str | Path) -> np.ndarray:
    wave = np.load(Path(data_root) / record.audio_path, allow_pickle=False)
    result = np.asarray(wave)
    if result.ndim != 1 or len(result) != record.num_samples:
        raise ValueError(f"invalid materialized audio for {record.utterance_id}")
    return result

