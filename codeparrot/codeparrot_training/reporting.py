"""Small, dependency-free helpers for durable training records."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


SHARED_DIRECTORY_MODE = 0o755
SHARED_FILE_MODE = 0o644


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def canonical_json_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def ensure_shared_directory(path: Path) -> None:
    """Create a directory for durable runtime records."""
    existed = path.is_dir()
    path.mkdir(parents=True, exist_ok=True, mode=SHARED_DIRECTORY_MODE)
    # Never chmod an existing parent such as /tmp or a mounted filesystem root.
    # Standard training roots are prepared separately; only a directory created
    # by this call needs its mkdirmode made deterministic against the umask.
    if not existed:
        os.chmod(path, SHARED_DIRECTORY_MODE)


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    ensure_shared_directory(path.parent)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".part",
        dir=path.parent,
    )
    temporary = Path(temporary_name)
    try:
        # mkstemp deliberately starts at 0600. Training runs execute as root so
        # leaving that default would make atomically published reports invisible
        # to the host-side dashboard. Set the final mode before publication so
        # there is never a visible root-only version of the file.
        os.fchmod(descriptor, SHARED_FILE_MODE)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_bytes(path, canonical_json_bytes(value))


def append_jsonl(path: Path, value: Any) -> None:
    """Append one complete JSON record and make it visible to live monitors."""
    payload = canonical_json_bytes(value)
    ensure_shared_directory(path.parent)
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_APPEND,
        SHARED_FILE_MODE,
    )
    try:
        # The mode argument is ignored when the file already exists. fchmod also
        # repairs a legacy 0600 metrics file when its owning training process
        # resumes and appends the next event.
        os.fchmod(descriptor, SHARED_FILE_MODE)
        written = os.write(descriptor, payload)
        if written != len(payload):
            raise OSError(f"short JSONL write: {written}/{len(payload)}")
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read complete lines and tolerate only one truncated final line."""
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    lines = path.read_bytes().splitlines(keepends=True)
    for index, raw in enumerate(lines):
        complete = raw.endswith(b"\n")
        try:
            records.append(json.loads(raw))
        except json.JSONDecodeError:
            if index == len(lines) - 1 and not complete:
                break
            raise
    return records


def percentile(values: Iterable[float], fraction: float) -> float | None:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight
