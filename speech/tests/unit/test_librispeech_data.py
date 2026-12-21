from pathlib import Path

import numpy as np
import pytest

from conformer_benchmark.data.librispeech import (
    FilterLimits,
    SampleRecord,
    filter_reason,
    history_collate,
    parse_transcript_lines,
)
from conformer_benchmark.data.manifest import SplitAccumulator, sha256_file


def _record(**overrides) -> SampleRecord:
    values = {
        "utterance_id": "1-2-0003",
        "split": "dev-clean",
        "audio_path": "dev-clean/1/2/1-2-0003.flac",
        "transcript": "HELLO WORLD",
        "num_samples": 16_000,
        "sample_rate": 16_000,
        "token_ids": (5, 6, 2),
    }
    values.update(overrides)
    return SampleRecord(**values)


def test_transcript_parser_is_strict_and_order_preserving() -> None:
    parsed = parse_transcript_lines(["1-2-0003 HELLO WORLD\n", "1-2-0004 A TEST\n"])
    assert parsed == [("1-2-0003", "HELLO WORLD"), ("1-2-0004", "A TEST")]
    with pytest.raises(ValueError, match="duplicate"):
        parse_transcript_lines(["1-2-0003 A\n", "1-2-0003 B\n"])


@pytest.mark.parametrize(
    ("record", "reason"),
    [
        (_record(num_samples=320_001), "audio_too_long"),
        (_record(transcript="X" * 257), "transcript_too_long"),
        (_record(token_ids=tuple(range(257))), "target_too_long"),
        (_record(sample_rate=8_000), "sample_rate_mismatch"),
        (_record(), None),
    ],
)
def test_historical_filter_contract(record: SampleRecord, reason: str | None) -> None:
    limits = FilterLimits(320_000, 256, 256, 16_000)
    assert filter_reason(record, limits) == reason


def test_history_collate_matches_fixed_shapes() -> None:
    records = [
        _record(num_samples=3),
        _record(utterance_id="1-2-0004", num_samples=2, token_ids=(8, 2)),
    ]
    waves = {
        "1-2-0003": np.array([3, -4, 5], dtype=np.int16),
        "1-2-0004": np.array([7, 8], dtype=np.int16),
    }
    batch = history_collate(
        records,
        audio_loader=lambda record: waves[record.utterance_id],
        max_audio_samples=8,
        max_target_tokens=5,
    )
    assert tuple(batch["inputs"][0].shape) == (2, 8)
    assert tuple(batch["inputs"][1].shape) == (2, 8)
    assert tuple(batch["targets"][0].shape) == (2, 5)
    assert batch["inputs"][0].dtype.is_floating_point
    assert batch["inputs"][1][0].tolist() == [0, 0, 0, 1, 1, 1, 1, 1]
    assert batch["targets"][1][1].tolist() == [0, 0, 1, 1, 1]


def test_split_accumulator_records_raw_effective_and_rejections(tmp_path: Path) -> None:
    item = tmp_path / "index.jsonl"
    item.write_text("one\ntwo\n", encoding="utf-8")
    acc = SplitAccumulator("validation", raw_examples=5_567)
    acc.accept(_record(num_samples=16_000))
    acc.reject("audio_too_long")
    summary = acc.finish(index_path=item, root=tmp_path)
    assert summary.raw_examples == 5_567
    assert summary.effective_examples == 1
    assert summary.rejections == {"audio_too_long": 1}
    assert summary.duration_seconds == pytest.approx(1.0)
    assert summary.index_sha256 == sha256_file(item)

