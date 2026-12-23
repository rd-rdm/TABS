"""Content-addressed data manifests used by preflight and formal runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class SplitSummary:
    name: str
    raw_examples: int
    effective_examples: int
    observed_examples: int
    duration_seconds: float
    rejections: dict[str, int]
    index_path: str
    index_sha256: str


class SplitAccumulator:
    """Accumulate split statistics without retaining waveforms."""

    def __init__(self, name: str, raw_examples: int) -> None:
        if raw_examples <= 0:
            raise ValueError("raw_examples must be positive")
        self.name = name
        self.raw_examples = raw_examples
        self._accepted = 0
        self._rejected: dict[str, int] = {}
        self._samples = 0
        self._sample_rates: set[int] = set()

    def accept(self, record: Any) -> None:
        self._accepted += 1
        self._samples += int(record.num_samples)
        self._sample_rates.add(int(record.sample_rate))

    def reject(self, reason: str) -> None:
        if not reason:
            raise ValueError("rejection reason cannot be empty")
        self._rejected[reason] = self._rejected.get(reason, 0) + 1

    def finish(self, *, index_path: str | Path, root: str | Path) -> SplitSummary:
        if len(self._sample_rates) > 1:
            raise ValueError(f"split {self.name} contains multiple sample rates")
        sample_rate = next(iter(self._sample_rates), 16_000)
        path = Path(index_path)
        try:
            relative_path = path.resolve().relative_to(Path(root).resolve()).as_posix()
        except ValueError as exc:
            raise ValueError("index_path must be below manifest root") from exc
        return SplitSummary(
            name=self.name,
            raw_examples=self.raw_examples,
            effective_examples=self._accepted,
            observed_examples=self._accepted + sum(self._rejected.values()),
            duration_seconds=self._samples / sample_rate,
            rejections=dict(sorted(self._rejected.items())),
            index_path=relative_path,
            index_sha256=sha256_file(path),
        )


def canonical_json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode(
        "utf-8"
    )


def write_data_manifest(
    path: str | Path,
    *,
    source: dict[str, Any],
    tokenizer_path: str | Path,
    root: str | Path,
    splits: list[SplitSummary],
) -> dict[str, Any]:
    output = Path(path)
    root_path = Path(root).resolve()
    tokenizer = Path(tokenizer_path).resolve()
    try:
        tokenizer_relative = tokenizer.relative_to(root_path).as_posix()
    except ValueError as exc:
        raise ValueError("tokenizer must be below manifest root") from exc
    manifest = {
        "schema_version": 1,
        "source": source,
        "root_semantics": "all paths are relative to the directory containing this manifest",
        "tokenizer": {
            "path": tokenizer_relative,
            "sha256": sha256_file(tokenizer),
        },
        "splits": {summary.name: asdict(summary) for summary in splits},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite manifest: {output}")
    output.write_bytes(canonical_json_bytes(manifest))
    return manifest


def verify_data_manifest(path: str | Path) -> dict[str, Any]:
    manifest_path = Path(path).resolve()
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if raw.get("schema_version") != 1:
        raise ValueError("unsupported data manifest schema")
    root = manifest_path.parent
    tokenizer = root / raw["tokenizer"]["path"]
    if sha256_file(tokenizer) != raw["tokenizer"]["sha256"]:
        raise ValueError("tokenizer hash mismatch")
    for name, split in raw["splits"].items():
        index_path = root / split["index_path"]
        if sha256_file(index_path) != split["index_sha256"]:
            raise ValueError(f"index hash mismatch for split {name}")
        if split["effective_examples"] > split["raw_examples"]:
            raise ValueError(f"invalid counts for split {name}")
    return raw

