"""Deterministic LibriSpeech indexing and historical fixed-shape collation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Callable, Iterable, Protocol, Sequence

import numpy as np
import torch


class Tokenizer(Protocol):
    def encode(self, text: str) -> tuple[int, ...]: ...


@dataclass(frozen=True)
class FilterLimits:
    max_audio_samples: int
    max_transcript_characters: int
    max_target_tokens: int
    sample_rate: int


@dataclass(frozen=True)
class SampleRecord:
    utterance_id: str
    split: str
    audio_path: str
    transcript: str
    num_samples: int
    sample_rate: int
    token_ids: tuple[int, ...]

    def to_json(self) -> dict[str, object]:
        value = asdict(self)
        value["token_ids"] = list(self.token_ids)
        return value

    @classmethod
    def from_json(cls, value: dict[str, object]) -> "SampleRecord":
        return cls(
            utterance_id=str(value["utterance_id"]),
            split=str(value["split"]),
            audio_path=str(value["audio_path"]),
            transcript=str(value["transcript"]),
            num_samples=int(value["num_samples"]),
            sample_rate=int(value["sample_rate"]),
            token_ids=tuple(int(item) for item in value["token_ids"]),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class ScanResult:
    records: tuple[SampleRecord, ...]
    rejections: dict[str, int]
    observed_examples: int


def parse_transcript_lines(lines: Iterable[str]) -> list[tuple[str, str]]:
    parsed: list[tuple[str, str]] = []
    seen: set[str] = set()
    for line_number, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            utterance_id, transcript = line.split(" ", 1)
        except ValueError as exc:
            raise ValueError(f"malformed transcript at line {line_number}") from exc
        if utterance_id in seen:
            raise ValueError(f"duplicate utterance id: {utterance_id}")
        if not transcript:
            raise ValueError(f"empty transcript for {utterance_id}")
        seen.add(utterance_id)
        parsed.append((utterance_id, transcript))
    return parsed


def filter_reason(record: SampleRecord, limits: FilterLimits) -> str | None:
    if record.sample_rate != limits.sample_rate:
        return "sample_rate_mismatch"
    if record.num_samples > limits.max_audio_samples:
        return "audio_too_long"
    if len(record.transcript) > limits.max_transcript_characters:
        return "transcript_too_long"
    if len(record.token_ids) > limits.max_target_tokens:
        return "target_too_long"
    return None


def _soundfile_info(path: Path) -> tuple[int, int, int]:
    try:
        import soundfile as sf
    except ImportError as exc:
        raise RuntimeError("soundfile is required to scan LibriSpeech FLAC files") from exc
    info = sf.info(str(path))
    return int(info.frames), int(info.samplerate), int(info.channels)


def load_pcm16(record: SampleRecord, audio_root: str | Path) -> np.ndarray:
    try:
        import soundfile as sf
    except ImportError as exc:
        raise RuntimeError("soundfile is required to read LibriSpeech FLAC files") from exc
    path = Path(audio_root) / record.audio_path
    wave, sample_rate = sf.read(str(path), dtype="int16", always_2d=False)
    if sample_rate != record.sample_rate:
        raise ValueError(f"sample rate changed for {record.utterance_id}")
    result = np.asarray(wave)
    if result.ndim != 1:
        raise ValueError(f"expected mono audio for {record.utterance_id}")
    if len(result) != record.num_samples:
        raise ValueError(f"sample count changed for {record.utterance_id}")
    return result


def scan_split(
    librispeech_root: str | Path,
    split: str,
    tokenizer: Tokenizer,
    limits: FilterLimits,
    *,
    info_reader: Callable[[Path], tuple[int, int, int]] = _soundfile_info,
) -> ScanResult:
    root = Path(librispeech_root).resolve()
    split_root = root / split
    if not split_root.is_dir():
        raise FileNotFoundError(f"missing LibriSpeech split: {split_root}")
    records: list[SampleRecord] = []
    rejections: dict[str, int] = {}
    observed = 0
    seen_global: set[str] = set()
    for transcript_path in sorted(split_root.rglob("*.trans.txt")):
        pairs = parse_transcript_lines(transcript_path.read_text(encoding="utf-8").splitlines())
        for utterance_id, transcript in pairs:
            observed += 1
            if utterance_id in seen_global:
                raise ValueError(f"duplicate utterance id across files: {utterance_id}")
            seen_global.add(utterance_id)
            audio_path = transcript_path.parent / f"{utterance_id}.flac"
            if not audio_path.is_file():
                reason = "missing_audio"
                rejections[reason] = rejections.get(reason, 0) + 1
                continue
            num_samples, sample_rate, channels = info_reader(audio_path)
            if channels != 1:
                reason = "not_mono"
                rejections[reason] = rejections.get(reason, 0) + 1
                continue
            token_ids = tokenizer.encode(transcript) if len(transcript) <= limits.max_transcript_characters else ()
            record = SampleRecord(
                utterance_id=utterance_id,
                split=split,
                audio_path=audio_path.relative_to(root).as_posix(),
                transcript=transcript,
                num_samples=num_samples,
                sample_rate=sample_rate,
                token_ids=token_ids,
            )
            reason = filter_reason(record, limits)
            if reason is None:
                records.append(record)
            else:
                rejections[reason] = rejections.get(reason, 0) + 1
    if observed == 0:
        raise ValueError(f"no transcript entries found in {split_root}")
    return ScanResult(tuple(records), dict(sorted(rejections.items())), observed)


def write_split_index(path: str | Path, records: Sequence[SampleRecord]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite index: {output}")
    with output.open("x", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(
                json.dumps(record.to_json(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                + "\n"
            )


def read_split_index(path: str | Path) -> list[SampleRecord]:
    records: list[SampleRecord] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"malformed index JSON at line {line_number}") from exc
            records.append(SampleRecord.from_json(value))
    return records


class IndexedLibriSpeechDataset(torch.utils.data.Dataset):
    def __init__(self, index_path: str | Path) -> None:
        self.records = read_split_index(index_path)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> SampleRecord:
        return self.records[index]


def history_collate(
    records: Sequence[SampleRecord],
    *,
    audio_loader: Callable[[SampleRecord], np.ndarray],
    max_audio_samples: int = 320_000,
    max_target_tokens: int = 256,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    batch_size = len(records)
    audio = torch.zeros((batch_size, max_audio_samples), dtype=torch.float32)
    audio_paddings = torch.ones((batch_size, max_audio_samples), dtype=torch.float32)
    targets = torch.zeros((batch_size, max_target_tokens), dtype=torch.float32)
    target_paddings = torch.ones((batch_size, max_target_tokens), dtype=torch.float32)
    for row, record in enumerate(records):
        wave = np.asarray(audio_loader(record))
        if wave.ndim != 1:
            raise ValueError(f"audio loader returned non-mono data for {record.utterance_id}")
        if len(wave) != record.num_samples:
            raise ValueError(f"audio loader length mismatch for {record.utterance_id}")
        if len(wave) > max_audio_samples or len(record.token_ids) > max_target_tokens:
            raise ValueError(f"unfiltered sample reached collate: {record.utterance_id}")
        audio[row, : len(wave)] = torch.as_tensor(wave, dtype=torch.float32)
        audio_paddings[row, : len(wave)] = 0
        targets[row, : len(record.token_ids)] = torch.as_tensor(record.token_ids, dtype=torch.float32)
        target_paddings[row, : len(record.token_ids)] = 0
    return {"inputs": (audio, audio_paddings), "targets": (targets, target_paddings)}

