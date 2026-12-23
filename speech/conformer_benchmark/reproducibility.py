"""Canonical hashes and immutable JSON evidence helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        + "\n"
    ).encode("utf-8")


def sha256_file(path: str | Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_exclusive(path: str | Path, value: Any) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as handle:
        handle.write(canonical_json_bytes(value))
    return output


def _evidence_integrity(value: dict[str, Any]) -> str:
    unsigned = dict(value)
    unsigned.pop("integrity_sha256", None)
    return hashlib.sha256(canonical_json_bytes(unsigned)).hexdigest()


def write_verified_evidence(
    path: str | Path, *, kind: str, payload: dict[str, Any]
) -> dict[str, Any]:
    """Write immutable, self-hashed evidence accepted by formal gates."""

    if not kind or not isinstance(payload, dict):
        raise ValueError("evidence kind and mapping payload are required")
    value: dict[str, Any] = {
        "schema_version": 1,
        "kind": kind,
        "status": "verified",
        "payload": payload,
    }
    value["integrity_sha256"] = _evidence_integrity(value)
    write_json_exclusive(path, value)
    return value


def read_verified_evidence(path: str | Path, *, kind: str) -> dict[str, Any]:
    source = Path(path)
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read evidence {source}: {exc}") from exc
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise ValueError(f"invalid evidence schema: {source}")
    if value.get("kind") != kind:
        raise ValueError(f"expected {kind} evidence, got {value.get('kind')!r}")
    if value.get("status") != "verified":
        raise ValueError(f"evidence is not verified: {source}")
    claimed = value.get("integrity_sha256")
    if not isinstance(claimed, str) or claimed != _evidence_integrity(value):
        raise ValueError(f"evidence integrity hash mismatch: {source}")
    if not isinstance(value.get("payload"), dict):
        raise ValueError(f"evidence payload is not a mapping: {source}")
    return value
