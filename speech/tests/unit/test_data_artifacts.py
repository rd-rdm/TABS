from __future__ import annotations

import io
from pathlib import Path
import tarfile

import numpy as np
import pytest

from conformer_benchmark.data.download import extract_archive, md5_file
from conformer_benchmark.data.librispeech import SampleRecord
from conformer_benchmark.data.materialize import (
    load_materialized_audio,
    materialize_record,
)


def _tar_gz(path: Path, members: list[tuple[tarfile.TarInfo, bytes]]) -> None:
    with tarfile.open(path, "w:gz") as archive:
        for info, payload in members:
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))


def _record() -> SampleRecord:
    return SampleRecord(
        utterance_id="1-2-0003",
        split="dev-clean",
        audio_path="dev-clean/1/2/1-2-0003.flac",
        transcript="HELLO WORLD",
        num_samples=3,
        sample_rate=16_000,
        token_ids=(5, 6, 2),
    )


def test_extract_archive_is_safe_and_idempotent(tmp_path: Path) -> None:
    source = tmp_path / "sample.tar.gz"
    member = tarfile.TarInfo("LibriSpeech/dev-clean/sample.txt")
    _tar_gz(source, [(member, b"verified\n")])
    target = tmp_path / "data"

    extract_archive(source, target)
    extracted = target / "LibriSpeech" / "dev-clean" / "sample.txt"
    assert extracted.read_bytes() == b"verified\n"

    extracted.write_bytes(b"left untouched\n")
    extract_archive(source, target)
    assert extracted.read_bytes() == b"left untouched\n"
    assert md5_file(source)


@pytest.mark.parametrize("member_name", ["../escape.txt", "LibriSpeech/../../escape.txt"])
def test_extract_archive_rejects_path_traversal(
    tmp_path: Path, member_name: str
) -> None:
    source = tmp_path / "malicious.tar.gz"
    _tar_gz(source, [(tarfile.TarInfo(member_name), b"bad")])
    with pytest.raises(ValueError, match="escapes destination"):
        extract_archive(source, tmp_path / "data")
    assert not (tmp_path / "escape.txt").exists()


def test_extract_archive_rejects_links(tmp_path: Path) -> None:
    source = tmp_path / "link.tar.gz"
    member = tarfile.TarInfo("LibriSpeech/link")
    member.type = tarfile.SYMTYPE
    member.linkname = "../../outside"
    _tar_gz(source, [(member, b"")])
    with pytest.raises(ValueError, match="contains a link"):
        extract_archive(source, tmp_path / "data")


def test_materialize_record_preserves_historical_dtypes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = _record()
    monkeypatch.setattr(
        "conformer_benchmark.data.materialize.load_pcm16",
        lambda unused_record, unused_root: np.array([3, -4, 5], dtype=np.int16),
    )

    converted = materialize_record(record, raw_root=tmp_path, output_root=tmp_path)
    audio = load_materialized_audio(converted, tmp_path)
    targets = np.load(
        tmp_path / "processed" / "dev-clean" / "1-2-0003_targets.npy",
        allow_pickle=False,
    )
    assert audio.dtype == np.int64
    assert audio.tolist() == [3, -4, 5]
    assert targets.dtype == np.int32
    assert targets.tolist() == [5, 6, 2]

    assert (
        materialize_record(record, raw_root=tmp_path, output_root=tmp_path)
        == converted
    )

    targets_path = tmp_path / "processed" / "dev-clean" / "1-2-0003_targets.npy"
    targets_path.unlink()
    with pytest.raises(FileExistsError, match="incomplete materialized sample"):
        materialize_record(record, raw_root=tmp_path, output_root=tmp_path)
