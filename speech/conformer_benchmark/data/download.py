"""Verified, non-destructive downloader for the required OpenSLR 12 archives."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import sys
import tarfile
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class Archive:
    filename: str
    md5: str

    @property
    def url(self) -> str:
        return f"https://www.openslr.org/resources/12/{self.filename}"


REQUIRED_ARCHIVES = (
    Archive("dev-clean.tar.gz", "42e2234ba48799c1f50f24a7926300a1"),
    Archive("dev-other.tar.gz", "c8d0bcc9cca99d4f8b62fcc847357931"),
    Archive("test-clean.tar.gz", "32fa31d27d2e1cad72775fee3f4849a9"),
    Archive("train-clean-100.tar.gz", "2a93770f6d5c6c964bc36631d331a522"),
    Archive("train-clean-360.tar.gz", "c0e676e450a7ff2f54aeade5171606fa"),
    Archive("train-other-500.tar.gz", "d1a0fd59409feb2c614ce4d30c387708"),
)


def md5_file(path: str | Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def download_archive(archive: Archive, download_dir: str | Path) -> Path:
    destination_dir = Path(download_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / archive.filename
    if destination.exists():
        actual = md5_file(destination)
        if actual != archive.md5:
            raise ValueError(
                f"existing archive checksum mismatch for {destination}: {actual}"
            )
        return destination

    partial = destination.with_suffix(destination.suffix + ".partial")
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    request = Request(archive.url, headers=headers)
    with urlopen(request, timeout=600) as response:
        resumed = offset > 0 and getattr(response, "status", None) == 206
        mode = "ab" if resumed else "wb"
        with partial.open(mode) as handle:
            while chunk := response.read(4 * 1024 * 1024):
                handle.write(chunk)
            handle.flush()
            os.fsync(handle.fileno())
    actual = md5_file(partial)
    if actual != archive.md5:
        raise ValueError(
            f"download checksum mismatch for {archive.filename}: {actual}; "
            f"partial file retained at {partial}"
        )
    partial.replace(destination)
    return destination


def _safe_members(tar: tarfile.TarFile, destination: Path):
    destination_resolved = destination.resolve()
    for member in tar.getmembers():
        if member.issym() or member.islnk():
            raise ValueError(f"archive contains a link: {member.name}")
        if not (member.isfile() or member.isdir()):
            raise ValueError(f"archive contains a special file: {member.name}")
        member_path = (destination / member.name).resolve()
        if os.path.commonpath([destination_resolved, member_path]) != str(
            destination_resolved
        ):
            raise ValueError(f"archive path escapes destination: {member.name}")
        yield member


def extract_archive(archive_path: str | Path, destination: str | Path) -> None:
    source = Path(archive_path)
    target = Path(destination)
    target.mkdir(parents=True, exist_ok=True)
    marker = target / f".{source.name}.extracted-{md5_file(source)}"
    if marker.exists():
        return
    with tarfile.open(source, "r:gz") as tar:
        members = list(_safe_members(tar, target))
        if sys.version_info >= (3, 12):
            tar.extractall(target, members=members, filter="fully_trusted")
        else:
            tar.extractall(target, members=members)
    with marker.open("x", encoding="utf-8") as handle:
        handle.write("verified extraction\n")


def download_and_extract_required(
    download_dir: str | Path, extraction_dir: str | Path
) -> Path:
    for archive in REQUIRED_ARCHIVES:
        path = download_archive(archive, download_dir)
        extract_archive(path, extraction_dir)
    root = Path(extraction_dir) / "LibriSpeech"
    if not root.is_dir():
        raise FileNotFoundError(f"archives did not produce {root}")
    return root

