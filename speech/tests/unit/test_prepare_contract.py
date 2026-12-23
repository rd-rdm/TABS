from pathlib import Path

import pytest

from conformer_benchmark.config import SplitSpec
from conformer_benchmark.data.librispeech import SampleRecord, ScanResult
from conformer_benchmark.data.prepare import (
    combine_scan_results,
    write_or_verify_index,
)


def _record(utterance_id: str, split: str) -> SampleRecord:
    return SampleRecord(
        utterance_id=utterance_id,
        split=split,
        audio_path=f"{split}/{utterance_id}.flac",
        transcript="A TEST",
        num_samples=16_000,
        sample_rate=16_000,
        token_ids=(4, 2),
    )


def test_combine_scan_results_preserves_declared_split_order() -> None:
    scans = {
        "a": ScanResult((_record("a-1", "a"),), {"audio_too_long": 1}, 2),
        "b": ScanResult((_record("b-1", "b"),), {}, 1),
    }
    result = combine_scan_results(
        "validation", SplitSpec(("b", "a"), 3, 2), scans
    )
    assert [record.utterance_id for record in result.records] == ["b-1", "a-1"]
    assert result.rejections == {"audio_too_long": 1}
    assert result.observed_examples == 3


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        (SplitSpec(("a",), 3, 1), "observed 2 raw examples"),
        (SplitSpec(("a",), 2, 2), "retained 1 examples"),
    ],
)
def test_combine_scan_results_fails_closed_on_count_drift(
    spec: SplitSpec, message: str
) -> None:
    scans = {
        "a": ScanResult((_record("a-1", "a"),), {"audio_too_long": 1}, 2)
    }
    with pytest.raises(ValueError, match=message):
        combine_scan_results("train", spec, scans)


def test_existing_index_must_match_exactly(tmp_path: Path) -> None:
    path = tmp_path / "train.jsonl"
    records = [_record("a-1", "a")]
    write_or_verify_index(path, records)
    write_or_verify_index(path, records)
    with pytest.raises(ValueError, match="does not match"):
        write_or_verify_index(path, [_record("a-2", "a")])
