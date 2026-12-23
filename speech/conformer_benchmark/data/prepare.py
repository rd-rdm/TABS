"""End-to-end preparation of the frozen LibriSpeech benchmark dataset."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from ..config import SplitSpec, canonical_hash, load_workload
from .download import REQUIRED_ARCHIVES, download_and_extract_required, md5_file
from .librispeech import (
    FilterLimits,
    SampleRecord,
    ScanResult,
    read_split_index,
    scan_split,
    write_split_index,
)
from .manifest import SplitAccumulator, verify_data_manifest, write_data_manifest
from .materialize import materialize_records
from .tokenizer import SentencePieceTokenizer, train_historical_tokenizer


@dataclass(frozen=True)
class CombinedSplit:
    records: tuple[SampleRecord, ...]
    rejections: dict[str, int]
    observed_examples: int


def combine_scan_results(
    logical_name: str,
    spec: SplitSpec,
    scans: Mapping[str, ScanResult],
) -> CombinedSplit:
    records: list[SampleRecord] = []
    rejections: Counter[str] = Counter()
    observed = 0
    seen: set[str] = set()
    for physical_name in spec.names:
        if physical_name not in scans:
            raise ValueError(
                f"{logical_name}: missing scan result for {physical_name}"
            )
        result = scans[physical_name]
        observed += result.observed_examples
        rejections.update(result.rejections)
        for record in result.records:
            if record.utterance_id in seen:
                raise ValueError(
                    f"{logical_name}: duplicate utterance {record.utterance_id}"
                )
            seen.add(record.utterance_id)
            records.append(record)
    if observed != spec.raw_examples:
        raise ValueError(
            f"{logical_name}: observed {observed} raw examples; "
            f"expected {spec.raw_examples}"
        )
    if len(records) != spec.effective_examples:
        raise ValueError(
            f"{logical_name}: retained {len(records)} examples; "
            f"expected {spec.effective_examples}"
        )
    if len(records) + sum(rejections.values()) != observed:
        raise ValueError(f"{logical_name}: accepted/rejected accounting mismatch")
    return CombinedSplit(tuple(records), dict(sorted(rejections.items())), observed)


def write_or_verify_index(
    path: str | Path, records: Sequence[SampleRecord]
) -> None:
    output = Path(path)
    if not output.exists():
        write_split_index(output, records)
        return
    if read_split_index(output) != list(records):
        raise ValueError(f"existing index does not match prepared records: {output}")


def _archive_evidence(download_dir: Path) -> tuple[list[dict[str, object]], bool]:
    entries: list[dict[str, object]] = []
    all_verified = True
    for archive in REQUIRED_ARCHIVES:
        path = download_dir / archive.filename
        actual = md5_file(path) if path.is_file() else None
        verified = actual == archive.md5
        all_verified = all_verified and verified
        entries.append(
            {
                "filename": archive.filename,
                "url": archive.url,
                "expected_md5": archive.md5,
                "actual_md5": actual,
                "verified": verified,
            }
        )
    return entries, all_verified


def prepare_librispeech(
    *,
    workload_path: str | Path,
    data_root: str | Path,
    raw_librispeech_root: str | Path | None = None,
    workers: int = 32,
) -> Path:
    """Prepare and freeze one data root; never overwrite conflicting artifacts."""

    workload_file = Path(workload_path).resolve()
    workload = load_workload(workload_file)
    root = Path(data_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "data_manifest.json"
    if manifest_path.exists():
        manifest = verify_data_manifest(manifest_path)
        if manifest["source"].get("workload_config_hash") != canonical_hash(
            workload
        ):
            raise ValueError("existing data manifest belongs to another workload")
        return manifest_path

    download_dir = root / "downloads"
    if raw_librispeech_root is None:
        raw_root = download_and_extract_required(download_dir, root / "raw")
    else:
        raw_root = Path(raw_librispeech_root).resolve()
        if not raw_root.is_dir():
            raise FileNotFoundError(f"missing LibriSpeech root: {raw_root}")

    tokenizer_dir = root / "tokenizer"
    tokenizer_path = tokenizer_dir / "spm_model.vocab"
    if not tokenizer_path.exists():
        tokenizer_path = train_historical_tokenizer(
            raw_root / workload.tokenizer.training_split,
            tokenizer_dir,
            vocab_size=workload.tokenizer.vocab_size,
            max_characters=workload.tokenizer.max_corpus_characters,
        )
    tokenizer = SentencePieceTokenizer(
        tokenizer_path, add_eos=workload.tokenizer.add_eos
    )
    if tokenizer.eos_id < 0:
        raise ValueError("tokenizer has no EOS id")

    limits = FilterLimits(
        max_audio_samples=workload.filtering.max_audio_samples,
        max_transcript_characters=workload.filtering.max_transcript_characters,
        max_target_tokens=workload.filtering.max_target_tokens,
        sample_rate=workload.sample_rate_hz,
    )
    physical_names = tuple(
        dict.fromkeys(
            name
            for logical in ("train", "validation", "test")
            for name in workload.splits[logical].names
        )
    )
    scans = {
        name: scan_split(raw_root, name, tokenizer, limits)
        for name in physical_names
    }
    combined = {
        name: combine_scan_results(name, workload.splits[name], scans)
        for name in ("train", "validation", "test")
    }

    summaries = []
    for logical_name in ("train", "validation", "test"):
        result = combined[logical_name]
        materialized = materialize_records(
            result.records,
            raw_root=raw_root,
            output_root=root,
            workers=workers,
        )
        index_path = root / "indexes" / f"{logical_name}.jsonl"
        write_or_verify_index(index_path, materialized)
        accumulator = SplitAccumulator(
            logical_name, workload.splits[logical_name].raw_examples
        )
        for record in materialized:
            accumulator.accept(record)
        for reason, count in result.rejections.items():
            for _ in range(count):
                accumulator.reject(reason)
        summaries.append(
            accumulator.finish(index_path=index_path, root=root)
        )

    archives, archives_verified = _archive_evidence(download_dir)
    write_data_manifest(
        manifest_path,
        source={
            "dataset": "LibriSpeech ASR corpus",
            "license": "CC BY 4.0",
            "openslr_resource": 12,
            "source_snapshot": workload.source_snapshot,
            "workload_config_hash": canonical_hash(workload),
            "archives": archives,
            "archives_verified": archives_verified,
            "raw_root": str(raw_root),
        },
        tokenizer_path=tokenizer_path,
        root=root,
        splits=summaries,
    )
    return manifest_path
