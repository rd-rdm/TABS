#!/usr/bin/env python3
"""Build deterministic CodeParrot uint16 token streams and uint64 indexes.

The parent process is the only SQLite writer.  Independent workers tokenize
one clean shard at a time, write temporary files, and return immutable shard
statistics for atomic publication by the parent.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import datetime as dt
import fcntl
import gzip
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
import re
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


SCRIPT_VERSION = "tokenized_v1"
SCHEMA_VERSION = 1
EXPECTED_CLEANING_VERSION = "clean_v2"
EXPECTED_CLEANING_SHARDS = 54
EXPECTED_TASKS = EXPECTED_CLEANING_SHARDS * 2
EXPECTED_TOKENIZER_REVISION = "e7e4f5d39319551a760f07c0e1035e379617c721"
EXPECTED_RUNTIME = {
    "numpy": "1.26.4",
    "tokenizers": "0.19.1",
    "transformers": "4.41.2",
}
VOCAB_SIZE = 32768
EOS_TOKEN_ID = 0
CONTEXT_LENGTH = 1024
TOKEN_DTYPE = "<u2"
INDEX_DTYPE = "<u8"
TOKEN_BYTES = 2
INDEX_BYTES = 8
SQLITE_BUSY_TIMEOUT_MS = 60_000
SPLITS = ("train", "validation")
LENGTH_BUCKETS = (
    (0, 127, "1-127"),
    (128, 255, "128-255"),
    (256, 511, "256-511"),
    (512, 1023, "512-1023"),
    (1024, 2047, "1024-2047"),
    (2048, 4095, "2048-4095"),
    (4096, 8191, "4096-8191"),
    (8192, 16383, "8192-16383"),
    (16384, 32767, "16384-32767"),
    (32768, 65535, "32768-65535"),
    (65536, None, "65536+"),
)
RULES = {
    "encoding": "tokenizer_json_add_special_tokens_false",
    "document_boundary": "append_one_eos_token",
    "eos_token_id": EOS_TOKEN_ID,
    "token_dtype": TOKEN_DTYPE,
    "index_dtype": INDEX_DTYPE,
    "context_length": CONTEXT_LENGTH,
    "packing": "continuous_per_clean_shard",
    "truncation": False,
    "padding": False,
    "prepacked_contexts": False,
    "tail_tokens_discarded_during_pretokenization": False,
}
OUTPUT_RE = re.compile(r"^(?:train|validation)-\d{6}\.(?:bin|idx)(?:\.\d+\.part)?$")


class TokenizationError(RuntimeError):
    """Safe user-facing error."""


class ConfigurationError(TokenizationError):
    """Invalid CLI, source, or persistent configuration."""


class StateError(TokenizationError):
    """Persistent state or output is inconsistent."""


class VerificationError(TokenizationError):
    """Full verification found an invariant violation."""


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def display_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n"


def strict_json_loads(value: str) -> Any:
    def reject_constant(constant: str) -> None:
        raise ValueError(f"non-finite JSON constant: {constant}")

    return json.loads(value, parse_constant=reject_constant)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fsync_directory(path: Path) -> None:
    descriptor = os.open(str(path), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(str(temporary), str(path))
        fsync_directory(path.parent)
    finally:
        with contextlib.suppress(FileNotFoundError):
            temporary.unlink()


def resolved(path: str) -> Path:
    return Path(path).expanduser().resolve()


def is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def runtime_versions() -> Dict[str, str]:
    versions: Dict[str, str] = {"python": sys.version.split()[0]}
    for distribution in EXPECTED_RUNTIME:
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError as error:
            raise ConfigurationError(
                f"required runtime distribution is missing: {distribution}"
            ) from error
    return versions


def validate_runtime() -> Dict[str, str]:
    versions = runtime_versions()
    for name, expected in EXPECTED_RUNTIME.items():
        if versions[name] != expected:
            raise ConfigurationError(
                f"runtime version mismatch for {name}: expected {expected}, "
                f"found {versions[name]}"
            )
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    return versions


def load_json_object(path: Path, label: str) -> Dict[str, Any]:
    try:
        value = strict_json_loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ConfigurationError(f"{label} is missing: {path}") from error
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise ConfigurationError(f"{label} is invalid JSON: {path}") from error
    if not isinstance(value, dict):
        raise ConfigurationError(f"{label} must be a JSON object: {path}")
    return value


def validate_tokenizer_artifact(tokenizer_dir: Path) -> Dict[str, Any]:
    manifest_path = tokenizer_dir / "artifact_manifest.json"
    manifest = load_json_object(manifest_path, "tokenizer artifact manifest")
    if manifest.get("revision") != EXPECTED_TOKENIZER_REVISION:
        raise ConfigurationError(
            "tokenizer revision does not match the frozen revision"
        )
    tokenizer = manifest.get("tokenizer")
    if not isinstance(tokenizer, dict):
        raise ConfigurationError("tokenizer manifest lacks tokenizer metadata")
    expected = {
        "vocab_size": VOCAB_SIZE,
        "length_with_added_tokens": VOCAB_SIZE,
        "eos_token_id": EOS_TOKEN_ID,
        "is_fast": True,
    }
    for key, value in expected.items():
        if tokenizer.get(key) != value:
            raise ConfigurationError(f"unexpected tokenizer metadata: {key}")
    files = manifest.get("files")
    if not isinstance(files, dict) or "tokenizer.json" not in files:
        raise ConfigurationError("tokenizer manifest has no tokenizer.json entry")
    for name, metadata in files.items():
        if not isinstance(name, str) or not isinstance(metadata, dict):
            raise ConfigurationError("invalid tokenizer file manifest entry")
        path = tokenizer_dir / name
        if not path.is_file():
            raise ConfigurationError(f"tokenizer artifact is missing: {path}")
        if path.stat().st_size != metadata.get("bytes"):
            raise ConfigurationError(f"tokenizer artifact size mismatch: {path}")
        if sha256_file(path) != metadata.get("sha256"):
            raise ConfigurationError(f"tokenizer artifact hash mismatch: {path}")
    forbidden = ("*.bin", "*.safetensors", "*.pt", "*.pth")
    for pattern in forbidden:
        if next(tokenizer_dir.glob(pattern), None) is not None:
            raise ConfigurationError(
                "model weights are forbidden in tokenizer artifacts"
            )
    return {
        "manifest": manifest,
        "manifest_sha256": sha256_file(manifest_path),
        "tokenizer_json_sha256": sha256_file(tokenizer_dir / "tokenizer.json"),
    }


def expected_name(split: str, index: int, suffix: str) -> str:
    return f"{split}-{index:06d}.{suffix}"


def load_clean_inputs(
    input_dir: Path, report_path: Path
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    report = load_json_object(report_path, "clean_v2 report")
    if (
        report.get("status") != "completed"
        or report.get("script_version") != EXPECTED_CLEANING_VERSION
        or report.get("failure") is not None
    ):
        raise ConfigurationError("cleaning report is not a successful clean_v2 report")
    progress = report.get("progress")
    if not isinstance(progress, dict) or progress.get("completed_shards") != 54:
        raise ConfigurationError("cleaning report does not contain 54 completed shards")
    entries = report.get("output_shards")
    if not isinstance(entries, list) or len(entries) != EXPECTED_TASKS:
        raise ConfigurationError("cleaning report must contain 108 output shards")
    tasks: List[Dict[str, Any]] = []
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ConfigurationError("invalid cleaning output shard entry")
        split = entry.get("split")
        relative = entry.get("file")
        if split not in SPLITS or not isinstance(relative, str):
            raise ConfigurationError("invalid cleaning output split or path")
        match = re.fullmatch(rf"{split}/{split}-(\d{{6}})\.jsonl\.gz", relative)
        if match is None:
            raise ConfigurationError(f"unexpected cleaning output path: {relative}")
        index = int(match.group(1))
        key = (split, index)
        if key in seen or not 1 <= index <= EXPECTED_CLEANING_SHARDS:
            raise ConfigurationError(
                f"duplicate or invalid cleaning output: {relative}"
            )
        seen.add(key)
        if entry.get("source_is_partial") is not False:
            raise ConfigurationError(f"partial clean shard is forbidden: {relative}")
        source = input_dir / relative
        records = entry.get("records")
        size = entry.get("bytes")
        digest = entry.get("sha256")
        if (
            not source.is_file()
            or not isinstance(records, int)
            or records < 0
            or not isinstance(size, int)
            or size < 0
            or not isinstance(digest, str)
            or len(digest) != 64
        ):
            raise ConfigurationError(f"invalid cleaning output metadata: {relative}")
        if source.stat().st_size != size or sha256_file(source) != digest:
            raise ConfigurationError(f"cleaning output changed after report: {source}")
        tasks.append(
            {
                "split": split,
                "shard_index": index,
                "input_file": relative,
                "input_sha256": digest,
                "input_bytes": size,
                "expected_records": records,
                "source_shard": entry.get("source_shard"),
            }
        )
    expected = {(split, index) for split in SPLITS for index in range(1, 55)}
    if seen != expected:
        raise ConfigurationError("cleaning output shards are not a complete 2 x 54 set")
    tasks.sort(key=lambda item: (item["shard_index"], SPLITS.index(item["split"])))
    return report, tasks


def output_paths(output_dir: Path, split: str, index: int) -> Tuple[Path, Path]:
    directory = output_dir / split
    return directory / expected_name(split, index, "bin"), directory / expected_name(
        split, index, "idx"
    )


def make_config(
    input_dir: Path,
    cleaning_report: Path,
    tokenizer_dir: Path,
    output_dir: Path,
    state_db: Path,
    report: Path,
    manifest: Path,
    max_records_per_shard: Optional[int],
    tasks: Sequence[Mapping[str, Any]],
    tokenizer_info: Mapping[str, Any],
    runtime: Mapping[str, str],
) -> Dict[str, Any]:
    return {
        "script_version": SCRIPT_VERSION,
        "input_dir": str(input_dir),
        "cleaning_report": str(cleaning_report),
        "cleaning_report_sha256": sha256_file(cleaning_report),
        "tokenizer_dir": str(tokenizer_dir),
        "tokenizer_manifest_sha256": tokenizer_info["manifest_sha256"],
        "tokenizer_json_sha256": tokenizer_info["tokenizer_json_sha256"],
        "tokenizer_revision": EXPECTED_TOKENIZER_REVISION,
        "output_dir": str(output_dir),
        "state_db": str(state_db),
        "report": str(report),
        "manifest": str(manifest),
        "max_records_per_shard": max_records_per_shard,
        "runtime": dict(runtime),
        "rules": RULES,
        "inputs": [dict(task) for task in tasks],
    }


def fingerprint(config: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()


class RunLock:
    def __init__(self, state_db: Path, output_dir: Path, pid_file: Path) -> None:
        self.paths = sorted(
            {
                state_db.with_suffix(state_db.suffix + ".lock"),
                output_dir.parent / f".{output_dir.name}.tokenization.lock",
            },
            key=str,
        )
        self.pid_file = pid_file
        self.streams: List[Any] = []

    def __enter__(self) -> "RunLock":
        try:
            for path in self.paths:
                path.parent.mkdir(parents=True, exist_ok=True)
                stream = path.open("a+", encoding="ascii")
                try:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BaseException:
                    stream.close()
                    raise
                self.streams.append(stream)
        except BlockingIOError as error:
            self.close()
            raise StateError(
                f"another process holds tokenization lock: {path}"
            ) from error
        except BaseException:
            self.close()
            raise
        return self

    def write_pid(self) -> None:
        try:
            old = int(self.pid_file.read_text(encoding="ascii").strip())
        except (FileNotFoundError, ValueError, UnicodeDecodeError):
            old = None
        if old and old != os.getpid():
            try:
                os.kill(old, 0)
            except ProcessLookupError:
                pass
            except PermissionError as error:
                raise StateError(
                    f"PID file identifies a process owned by another user ({old})"
                ) from error
            else:
                raise StateError(f"PID file identifies a live process ({old})")
        atomic_write_text(self.pid_file, f"{os.getpid()}\n")

    def close(self) -> None:
        while self.streams:
            stream = self.streams.pop()
            with contextlib.suppress(OSError):
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
            stream.close()

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


def connect_state(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path), timeout=SQLITE_BUSY_TIMEOUT_MS / 1000)
    connection.row_factory = sqlite3.Row
    connection.execute(f"PRAGMA busy_timeout={SQLITE_BUSY_TIMEOUT_MS}")
    mode = connection.execute("PRAGMA journal_mode=DELETE").fetchone()[0]
    if str(mode).lower() != "delete":
        connection.close()
        raise StateError("SQLite refused rollback journal mode")
    connection.execute("PRAGMA synchronous=FULL")
    connection.execute("PRAGMA temp_store=MEMORY")
    connection.execute("PRAGMA locking_mode=NORMAL")
    connection.execute("PRAGMA foreign_keys=ON")
    return connection


def initialize_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS completed_shards (
            split TEXT NOT NULL CHECK(split IN ('train','validation')),
            shard_index INTEGER NOT NULL CHECK(shard_index BETWEEN 1 AND 54),
            input_file TEXT NOT NULL,
            input_sha256 TEXT NOT NULL CHECK(length(input_sha256)=64),
            input_bytes INTEGER NOT NULL CHECK(input_bytes>=0),
            records INTEGER NOT NULL CHECK(records>=0),
            content_bytes INTEGER NOT NULL CHECK(content_bytes>=0),
            code_tokens INTEGER NOT NULL CHECK(code_tokens>=0),
            total_tokens INTEGER NOT NULL CHECK(total_tokens>=0),
            eos_appended INTEGER NOT NULL CHECK(eos_appended>=0),
            max_token_id INTEGER NOT NULL CHECK(max_token_id>=0),
            bin_file TEXT NOT NULL,
            bin_bytes INTEGER NOT NULL CHECK(bin_bytes>=0),
            bin_sha256 TEXT NOT NULL CHECK(length(bin_sha256)=64),
            idx_file TEXT NOT NULL,
            idx_bytes INTEGER NOT NULL CHECK(idx_bytes>=0),
            idx_sha256 TEXT NOT NULL CHECK(length(idx_sha256)=64),
            length_histogram_json TEXT NOT NULL,
            completed_at_utc TEXT NOT NULL,
            PRIMARY KEY(split, shard_index)
        );
        """
    )


def metadata(connection: sqlite3.Connection) -> Dict[str, str]:
    return {
        row["key"]: row["value"]
        for row in connection.execute("SELECT key,value FROM metadata")
    }


def initialize_or_validate_config(
    connection: sqlite3.Connection, config: Mapping[str, Any]
) -> Tuple[str, str]:
    stored = metadata(connection)
    serialized = canonical_json(config)
    config_hash = fingerprint(config)
    if not stored:
        started = utc_now()
        connection.executemany(
            "INSERT INTO metadata(key,value) VALUES (?,?)",
            (
                ("schema_version", str(SCHEMA_VERSION)),
                ("script_version", SCRIPT_VERSION),
                ("config_json", serialized),
                ("config_fingerprint", config_hash),
                ("started_at_utc", started),
            ),
        )
        connection.commit()
        return config_hash, started
    required = {
        "schema_version",
        "script_version",
        "config_json",
        "config_fingerprint",
        "started_at_utc",
    }
    if not required <= set(stored):
        raise StateError("state metadata is incomplete")
    if (
        stored["schema_version"] != str(SCHEMA_VERSION)
        or stored["script_version"] != SCRIPT_VERSION
        or stored["config_json"] != serialized
        or stored["config_fingerprint"] != config_hash
    ):
        raise ConfigurationError("run configuration differs from existing state")
    return config_hash, stored["started_at_utc"]


def load_stored_config(
    connection: sqlite3.Connection,
) -> Tuple[Dict[str, Any], str, str]:
    stored = metadata(connection)
    try:
        config = strict_json_loads(stored["config_json"])
        config_hash = stored["config_fingerprint"]
        started = stored["started_at_utc"]
    except (KeyError, ValueError, json.JSONDecodeError) as error:
        raise StateError("stored configuration is invalid") from error
    if not isinstance(config, dict) or fingerprint(config) != config_hash:
        raise StateError("stored configuration fingerprint is invalid")
    return config, config_hash, started


def rows(connection: sqlite3.Connection) -> List[sqlite3.Row]:
    return list(
        connection.execute("SELECT * FROM completed_shards ORDER BY split,shard_index")
    )


def histogram_for(length: int) -> str:
    for lower, upper, label in LENGTH_BUCKETS:
        if length >= lower and (upper is None or length <= upper):
            return label
    raise AssertionError(length)


_WORKER_TOKENIZER: Any = None
_WORKER_TOKENIZER_PATH: Optional[str] = None


def worker_tokenizer(path: str) -> Any:
    global _WORKER_TOKENIZER, _WORKER_TOKENIZER_PATH
    validate_runtime()
    if _WORKER_TOKENIZER is None or _WORKER_TOKENIZER_PATH != path:
        from tokenizers import Tokenizer

        _WORKER_TOKENIZER = Tokenizer.from_file(path)
        _WORKER_TOKENIZER_PATH = path
    return _WORKER_TOKENIZER


def atomic_progress(path: Path, value: Mapping[str, Any]) -> None:
    atomic_write_text(path, canonical_json(value) + "\n")


def encode_batches(
    source: Path,
    task: Mapping[str, Any],
    tokenizer: Any,
    batch_records: int,
    batch_bytes: int,
    max_records: Optional[int],
    log_every: int,
    on_batch: Any,
) -> Dict[str, Any]:
    contents: List[str] = []
    source_lines: List[int] = []
    pending_bytes = 0
    records = 0
    content_bytes = 0
    code_tokens = 0
    total_tokens = 0
    max_token_id = 0
    histogram: Counter = Counter({label: 0 for _, _, label in LENGTH_BUCKETS})

    def flush() -> None:
        nonlocal pending_bytes, code_tokens, total_tokens, max_token_id
        if not contents:
            return
        encodings = tokenizer.encode_batch(contents, add_special_tokens=False)
        if len(encodings) != len(contents):
            raise TokenizationError("tokenizer returned an unexpected batch length")
        encoded: List[List[int]] = []
        offsets: List[int] = []
        for encoding in encodings:
            ids = list(encoding.ids)
            if ids:
                local_max = max(ids)
                local_min = min(ids)
                if local_min < 0 or local_max >= VOCAB_SIZE:
                    raise TokenizationError(
                        f"token id outside frozen vocabulary: min={local_min} max={local_max}"
                    )
                max_token_id = max(max_token_id, local_max)
            document_tokens = len(ids) + 1
            code_tokens += len(ids)
            total_tokens += document_tokens
            histogram[histogram_for(document_tokens)] += 1
            offsets.append(total_tokens)
            encoded.append(ids)
        on_batch(encoded, offsets)
        contents.clear()
        source_lines.clear()
        pending_bytes = 0

    with gzip.open(str(source), "rb") as stream:
        for physical_line, raw_line in enumerate(stream, start=1):
            if max_records is not None and records >= max_records:
                break
            try:
                record = strict_json_loads(raw_line.decode("utf-8", errors="strict"))
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
                raise TokenizationError(
                    f"invalid clean JSON: {task['input_file']}:{physical_line}"
                ) from error
            if not isinstance(record, dict) or not isinstance(
                record.get("content"), str
            ):
                raise TokenizationError(
                    f"invalid clean record: {task['input_file']}:{physical_line}"
                )
            if (
                record.get("split") != task["split"]
                or record.get("source_shard") != task["source_shard"]
            ):
                raise TokenizationError(
                    f"clean record identity mismatch: {task['input_file']}:{physical_line}"
                )
            content = record["content"]
            size = len(content.encode("utf-8"))
            if contents and (
                len(contents) >= batch_records or pending_bytes + size > batch_bytes
            ):
                flush()
            contents.append(content)
            source_lines.append(physical_line)
            pending_bytes += size
            records += 1
            content_bytes += size
            if records % log_every == 0:
                flush()
        flush()
    expected = int(task["expected_records"])
    wanted = expected if max_records is None else min(expected, max_records)
    if records != wanted:
        raise TokenizationError(
            f"clean record count mismatch for {task['input_file']}: expected {wanted}, found {records}"
        )
    return {
        "records": records,
        "content_bytes": content_bytes,
        "code_tokens": code_tokens,
        "total_tokens": total_tokens,
        "eos_appended": records,
        "max_token_id": max_token_id,
        "length_histogram": dict(sorted(histogram.items())),
    }


def process_task(payload: Mapping[str, Any]) -> Dict[str, Any]:
    import numpy as np

    task = dict(payload["task"])
    input_dir = Path(payload["input_dir"])
    output_dir = Path(payload["output_dir"])
    progress_dir = Path(payload["progress_dir"])
    source = input_dir / task["input_file"]
    if sha256_file(source) != task["input_sha256"]:
        raise TokenizationError(
            f"input changed before tokenization: {task['input_file']}"
        )
    final_bin, final_idx = output_paths(output_dir, task["split"], task["shard_index"])
    final_bin.parent.mkdir(parents=True, exist_ok=True)
    bin_part = final_bin.with_name(f"{final_bin.name}.{os.getpid()}.part")
    idx_part = final_idx.with_name(f"{final_idx.name}.{os.getpid()}.part")
    progress_dir.mkdir(parents=True, exist_ok=True)
    progress_path = progress_dir / f"{task['split']}-{task['shard_index']:06d}.json"
    for path in (bin_part, idx_part):
        with contextlib.suppress(FileNotFoundError):
            path.unlink()
    tokenizer = worker_tokenizer(str(Path(payload["tokenizer_json"])))
    started = time.monotonic()
    last_records = 0
    last_tokens = 0
    bin_digest = hashlib.sha256()
    idx_digest = hashlib.sha256()
    try:
        with bin_part.open("wb") as bin_stream, idx_part.open("wb") as idx_stream:
            initial = np.asarray([0], dtype=INDEX_DTYPE).tobytes()
            idx_stream.write(initial)
            idx_digest.update(initial)

            def write_batch(
                encoded: Sequence[Sequence[int]], offsets: Sequence[int]
            ) -> None:
                nonlocal last_records, last_tokens
                count = sum(len(ids) + 1 for ids in encoded)
                token_array = np.empty(count, dtype=TOKEN_DTYPE)
                cursor = 0
                for ids in encoded:
                    length = len(ids)
                    if length:
                        token_array[cursor : cursor + length] = ids
                    cursor += length
                    token_array[cursor] = EOS_TOKEN_ID
                    cursor += 1
                token_bytes = token_array.tobytes(order="C")
                index_bytes = np.asarray(offsets, dtype=INDEX_DTYPE).tobytes(order="C")
                bin_stream.write(token_bytes)
                idx_stream.write(index_bytes)
                bin_digest.update(token_bytes)
                idx_digest.update(index_bytes)
                last_records += len(encoded)
                last_tokens = offsets[-1]
                elapsed = max(time.monotonic() - started, 1e-9)
                progress = {
                    "schema_version": 1,
                    "script_version": SCRIPT_VERSION,
                    "pid": os.getpid(),
                    "split": task["split"],
                    "shard_index": task["shard_index"],
                    "input_file": task["input_file"],
                    "records": last_records,
                    "tokens": last_tokens,
                    "records_per_second": last_records / elapsed,
                    "tokens_per_second": last_tokens / elapsed,
                    "updated_at_utc": utc_now(),
                    "status": "running",
                }
                atomic_progress(progress_path, progress)
                print(
                    f"worker={os.getpid()} split={task['split']} shard={task['shard_index']:06d} "
                    f"records={last_records} tokens={last_tokens}",
                    flush=True,
                )

            stats = encode_batches(
                source,
                task,
                tokenizer,
                int(payload["batch_records"]),
                int(payload["batch_bytes"]),
                payload.get("max_records_per_shard"),
                int(payload["log_every"]),
                write_batch,
            )
            bin_stream.flush()
            idx_stream.flush()
            os.fsync(bin_stream.fileno())
            os.fsync(idx_stream.fileno())
        if bin_part.stat().st_size != stats["total_tokens"] * TOKEN_BYTES:
            raise TokenizationError("token byte count does not match token count")
        if idx_part.stat().st_size != (stats["records"] + 1) * INDEX_BYTES:
            raise TokenizationError("index byte count does not match record count")
        result = {
            **task,
            **stats,
            "bin_part": str(bin_part),
            "idx_part": str(idx_part),
            "bin_file": str(final_bin.relative_to(output_dir)),
            "idx_file": str(final_idx.relative_to(output_dir)),
            "bin_bytes": bin_part.stat().st_size,
            "idx_bytes": idx_part.stat().st_size,
            "bin_sha256": bin_digest.hexdigest(),
            "idx_sha256": idx_digest.hexdigest(),
            "completed_at_utc": utc_now(),
        }
        atomic_progress(
            progress_path,
            {
                "schema_version": 1,
                "script_version": SCRIPT_VERSION,
                "pid": os.getpid(),
                "split": task["split"],
                "shard_index": task["shard_index"],
                "input_file": task["input_file"],
                "records": stats["records"],
                "tokens": stats["total_tokens"],
                "updated_at_utc": utc_now(),
                "status": "worker_completed",
            },
        )
        return result
    except BaseException:
        for path in (bin_part, idx_part):
            with contextlib.suppress(FileNotFoundError):
                path.unlink()
        raise


def publish_result(
    connection: sqlite3.Connection, output_dir: Path, result: Mapping[str, Any]
) -> None:
    final_bin, final_idx = output_paths(
        output_dir, result["split"], int(result["shard_index"])
    )
    bin_part = Path(result["bin_part"])
    idx_part = Path(result["idx_part"])
    try:
        os.replace(str(bin_part), str(final_bin))
        os.replace(str(idx_part), str(final_idx))
        fsync_directory(final_bin.parent)
        connection.execute(
            """
            INSERT INTO completed_shards(
                split,shard_index,input_file,input_sha256,input_bytes,
                records,content_bytes,code_tokens,total_tokens,eos_appended,max_token_id,
                bin_file,bin_bytes,bin_sha256,idx_file,idx_bytes,idx_sha256,
                length_histogram_json,completed_at_utc
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                result["split"],
                result["shard_index"],
                result["input_file"],
                result["input_sha256"],
                result["input_bytes"],
                result["records"],
                result["content_bytes"],
                result["code_tokens"],
                result["total_tokens"],
                result["eos_appended"],
                result["max_token_id"],
                result["bin_file"],
                result["bin_bytes"],
                result["bin_sha256"],
                result["idx_file"],
                result["idx_bytes"],
                result["idx_sha256"],
                canonical_json(result["length_histogram"]),
                result["completed_at_utc"],
            ),
        )
        connection.commit()
    except BaseException:
        with contextlib.suppress(Exception):
            connection.rollback()
        raise


def validate_rows(
    connection: sqlite3.Connection,
    config: Mapping[str, Any],
    verify_hashes: bool = True,
) -> List[sqlite3.Row]:
    output_dir = Path(config["output_dir"])
    task_map = {
        (item["split"], int(item["shard_index"])): item for item in config["inputs"]
    }
    completed = rows(connection)
    seen = set()
    for row in completed:
        key = (row["split"], int(row["shard_index"]))
        task = task_map.get(key)
        if task is None or key in seen:
            raise StateError("completed task identity is invalid")
        seen.add(key)
        if (
            row["input_file"] != task["input_file"]
            or row["input_sha256"] != task["input_sha256"]
        ):
            raise StateError(f"completed input identity mismatch: {key}")
        expected_records = int(task["expected_records"])
        limit = config["max_records_per_shard"]
        if limit is not None:
            expected_records = min(expected_records, int(limit))
        if row["records"] != expected_records or row["eos_appended"] != row["records"]:
            raise StateError(f"completed record accounting mismatch: {key}")
        if row["total_tokens"] != row["code_tokens"] + row["records"]:
            raise StateError(f"completed token accounting mismatch: {key}")
        expected_bin, expected_idx = output_paths(output_dir, *key)
        if row["bin_file"] != str(expected_bin.relative_to(output_dir)) or row[
            "idx_file"
        ] != str(expected_idx.relative_to(output_dir)):
            raise StateError(f"completed output path mismatch: {key}")
        for path, size, digest in (
            (expected_bin, row["bin_bytes"], row["bin_sha256"]),
            (expected_idx, row["idx_bytes"], row["idx_sha256"]),
        ):
            if not path.is_file() or path.stat().st_size != size:
                raise StateError(f"completed output missing or wrong size: {path}")
            if verify_hashes and sha256_file(path) != digest:
                raise StateError(f"completed output hash mismatch: {path}")
    return completed


def aggregate(completed: Sequence[sqlite3.Row]) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "completed_tasks": len(completed),
        "records": 0,
        "content_bytes": 0,
        "code_tokens": 0,
        "total_tokens": 0,
        "eos_appended": 0,
        "bin_bytes": 0,
        "idx_bytes": 0,
        "max_token_id": 0,
        "length_histogram": Counter({label: 0 for _, _, label in LENGTH_BUCKETS}),
        "splits": {},
    }
    for split in SPLITS:
        subset = [row for row in completed if row["split"] == split]
        result["splits"][split] = {
            "completed_shards": len(subset),
            "records": sum(row["records"] for row in subset),
            "content_bytes": sum(row["content_bytes"] for row in subset),
            "code_tokens": sum(row["code_tokens"] for row in subset),
            "total_tokens": sum(row["total_tokens"] for row in subset),
            "eos_appended": sum(row["eos_appended"] for row in subset),
            "bin_bytes": sum(row["bin_bytes"] for row in subset),
            "idx_bytes": sum(row["idx_bytes"] for row in subset),
            "usable_nonoverlap_contexts": sum(
                max(0, (row["total_tokens"] - 1) // CONTEXT_LENGTH) for row in subset
            ),
        }
    for row in completed:
        for key in (
            "records",
            "content_bytes",
            "code_tokens",
            "total_tokens",
            "eos_appended",
            "bin_bytes",
            "idx_bytes",
        ):
            result[key] += int(row[key])
        result["max_token_id"] = max(result["max_token_id"], int(row["max_token_id"]))
        histogram = strict_json_loads(row["length_histogram_json"])
        for key, value in histogram.items():
            result["length_histogram"][key] += int(value)
    result["length_histogram"] = dict(sorted(result["length_histogram"].items()))
    result["bytes_per_token"] = (
        result["content_bytes"] / result["total_tokens"]
        if result["total_tokens"]
        else None
    )
    return result


def build_report(
    connection: sqlite3.Connection,
    config: Mapping[str, Any],
    config_hash: str,
    started_at: str,
    status: str,
    failure: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    completed = rows(connection)
    totals = aggregate(completed)
    now = utc_now()
    try:
        elapsed = max(
            0.0,
            (
                dt.datetime.fromisoformat(now) - dt.datetime.fromisoformat(started_at)
            ).total_seconds(),
        )
    except ValueError:
        elapsed = 0.0
    completed_map = {(row["split"], row["shard_index"]): row for row in completed}
    task_status = []
    for task in config["inputs"]:
        key = (task["split"], task["shard_index"])
        row = completed_map.get(key)
        task_status.append(
            {
                "split": task["split"],
                "shard_index": task["shard_index"],
                "input_file": task["input_file"],
                "status": "completed" if row is not None else "pending",
                "records": int(row["records"]) if row is not None else 0,
                "tokens": int(row["total_tokens"]) if row is not None else 0,
            }
        )
    output_shards = []
    for row in completed:
        output_shards.append(
            {
                "split": row["split"],
                "shard_index": row["shard_index"],
                "input_file": row["input_file"],
                "records": row["records"],
                "content_bytes": row["content_bytes"],
                "code_tokens": row["code_tokens"],
                "total_tokens": row["total_tokens"],
                "eos_appended": row["eos_appended"],
                "max_token_id": row["max_token_id"],
                "bin": {
                    "file": row["bin_file"],
                    "bytes": row["bin_bytes"],
                    "sha256": row["bin_sha256"],
                },
                "idx": {
                    "file": row["idx_file"],
                    "bytes": row["idx_bytes"],
                    "sha256": row["idx_sha256"],
                },
                "length_histogram": strict_json_loads(row["length_histogram_json"]),
                "completed_at_utc": row["completed_at_utc"],
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "script_version": SCRIPT_VERSION,
        "status": status,
        "started_at_utc": started_at,
        "updated_at_utc": now,
        "completed_at_utc": now if status == "completed" else None,
        "elapsed_seconds": elapsed,
        "failure": dict(failure) if failure else None,
        "config_fingerprint": config_hash,
        "run_config": dict(config),
        "rules": RULES,
        "progress": {
            "completed_tasks": len(completed),
            "expected_tasks": len(config["inputs"]),
            "completed_train_shards": totals["splits"]["train"]["completed_shards"],
            "completed_validation_shards": totals["splits"]["validation"][
                "completed_shards"
            ],
            "max_records_per_shard": config["max_records_per_shard"],
        },
        "counts": {
            "records": totals["records"],
            "content_bytes": totals["content_bytes"],
            "code_tokens": totals["code_tokens"],
            "total_tokens": totals["total_tokens"],
            "eos_appended": totals["eos_appended"],
        },
        "storage": {"bin_bytes": totals["bin_bytes"], "idx_bytes": totals["idx_bytes"]},
        "quality": {
            "max_token_id": totals["max_token_id"],
            "vocab_size": VOCAB_SIZE,
            "bytes_per_token": totals["bytes_per_token"],
            "record_eos_closed": totals["records"] == totals["eos_appended"],
        },
        "length_histogram": totals["length_histogram"],
        "splits": totals["splits"],
        "tasks": task_status,
        "output_shards": output_shards,
        "state_db": config["state_db"],
        "manifest": config["manifest"],
    }


def build_manifest(report: Mapping[str, Any]) -> Dict[str, Any]:
    config = report["run_config"]
    return {
        "schema_version": 1,
        "dataset_version": SCRIPT_VERSION,
        "created_at_utc": report["completed_at_utc"],
        "source": {
            "cleaning_version": EXPECTED_CLEANING_VERSION,
            "cleaning_report": config["cleaning_report"],
            "cleaning_report_sha256": config["cleaning_report_sha256"],
            "input_shards": config["inputs"],
        },
        "tokenizer": {
            "repository": "codeparrot/codeparrot-small",
            "revision": config["tokenizer_revision"],
            "artifact_manifest_sha256": config["tokenizer_manifest_sha256"],
            "tokenizer_json_sha256": config["tokenizer_json_sha256"],
            "vocab_size": VOCAB_SIZE,
            "eos_token_id": EOS_TOKEN_ID,
        },
        "runtime": config["runtime"],
        "format": RULES,
        "counts": report["counts"],
        "storage": report["storage"],
        "quality": report["quality"],
        "length_histogram": report["length_histogram"],
        "splits": report["splits"],
        "output_shards": report["output_shards"],
        "script": {
            "file": "scripts/prepare_tokenized_data.py",
            "sha256": sha256_file(Path(__file__).resolve()),
        },
    }


def sanitized_failure(error: BaseException) -> Dict[str, str]:
    return {
        "type": error.__class__.__name__,
        "message": str(error).replace("\n", " ")[:1000],
    }


def ensure_layout(
    output_dir: Path,
    connection: sqlite3.Connection,
    config: Mapping[str, Any],
    new: bool,
) -> None:
    existing = (
        [path for path in output_dir.rglob("*") if path.is_file()]
        if output_dir.exists()
        else []
    )
    if new and existing:
        raise ConfigurationError("output files exist but state database is new")
    output_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        (output_dir / split).mkdir(exist_ok=True)
    allowed = set()
    for task in config["inputs"]:
        allowed.update(
            path.resolve()
            for path in output_paths(output_dir, task["split"], task["shard_index"])
        )
    allowed.add(Path(config["manifest"]).resolve())
    for path in existing:
        if path.name.endswith(".part"):
            with contextlib.suppress(FileNotFoundError):
                path.unlink()
        elif path.resolve() not in allowed:
            raise StateError(f"unrecognized output file: {path}")


def run_clean(args: argparse.Namespace, paths: Mapping[str, Path]) -> Dict[str, Any]:
    runtime = validate_runtime()
    tokenizer_info = validate_tokenizer_artifact(paths["tokenizer_dir"])
    _, tasks = load_clean_inputs(paths["input_dir"], paths["cleaning_report"])
    config = make_config(
        paths["input_dir"],
        paths["cleaning_report"],
        paths["tokenizer_dir"],
        paths["output_dir"],
        paths["state_db"],
        paths["report"],
        paths["manifest"],
        args.max_records_per_shard,
        tasks,
        tokenizer_info,
        runtime,
    )
    connection = connect_state(paths["state_db"])
    config_hash = ""
    started = utc_now()
    executor: Optional[concurrent.futures.ProcessPoolExecutor] = None
    try:
        initialize_schema(connection)
        new = not bool(metadata(connection))
        config_hash, started = initialize_or_validate_config(connection, config)
        ensure_layout(paths["output_dir"], connection, config, new)
        completed = validate_rows(connection, config)
        done = {(row["split"], row["shard_index"]) for row in completed}
        if len(completed) == len(tasks):
            try:
                existing_report = load_json_object(
                    paths["report"], "completed tokenization report"
                )
                existing_manifest = load_json_object(
                    paths["manifest"], "completed tokenization manifest"
                )
            except ConfigurationError:
                existing_report = {}
                existing_manifest = {}
            if (
                existing_report.get("status") == "completed"
                and existing_report.get("config_fingerprint") == config_hash
                and len(existing_report.get("output_shards", [])) == len(tasks)
                and existing_manifest == build_manifest(existing_report)
            ):
                return existing_report
        atomic_write_text(
            paths["report"],
            display_json(
                build_report(connection, config, config_hash, started, "running")
            ),
        )
        pending = [
            task for task in tasks if (task["split"], task["shard_index"]) not in done
        ]
        if pending:
            context = multiprocessing.get_context("spawn")
            executor = concurrent.futures.ProcessPoolExecutor(
                max_workers=args.workers, mp_context=context
            )
            futures = {}
            for task in pending:
                final_bin, final_idx = output_paths(
                    paths["output_dir"], task["split"], task["shard_index"]
                )
                for final in (final_bin, final_idx):
                    for part in final.parent.glob(f"{final.name}.*.part"):
                        part.unlink()
                payload = {
                    "task": task,
                    "input_dir": str(paths["input_dir"]),
                    "output_dir": str(paths["output_dir"]),
                    "progress_dir": str(paths["state_db"].parent / "progress"),
                    "tokenizer_json": str(paths["tokenizer_dir"] / "tokenizer.json"),
                    "batch_records": args.batch_records,
                    "batch_bytes": args.batch_bytes,
                    "max_records_per_shard": args.max_records_per_shard,
                    "log_every": args.log_every,
                }
                futures[executor.submit(process_task, payload)] = task
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                publish_result(connection, paths["output_dir"], result)
                current = build_report(
                    connection, config, config_hash, started, "running"
                )
                atomic_write_text(paths["report"], display_json(current))
                print(
                    f"committed={current['progress']['completed_tasks']}/{EXPECTED_TASKS} "
                    f"split={result['split']} shard={result['shard_index']:06d} "
                    f"records={result['records']} tokens={result['total_tokens']}",
                    flush=True,
                )
            executor.shutdown(wait=True)
            executor = None
        completed = validate_rows(connection, config, verify_hashes=False)
        if len(completed) != len(tasks):
            raise StateError("run ended before all 108 tasks were committed")
        final_report = build_report(
            connection, config, config_hash, started, "completed"
        )
        if final_report["counts"]["records"] != final_report["counts"]["eos_appended"]:
            raise StateError("record/EOS accounting does not close")
        atomic_write_text(paths["report"], display_json(final_report))
        atomic_write_text(paths["manifest"], display_json(build_manifest(final_report)))
        return final_report
    except BaseException as error:
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
        with contextlib.suppress(Exception):
            connection.rollback()
        if config_hash:
            with contextlib.suppress(Exception):
                atomic_write_text(
                    paths["report"],
                    display_json(
                        build_report(
                            connection,
                            config,
                            config_hash,
                            started,
                            "failed",
                            sanitized_failure(error),
                        )
                    ),
                )
        raise
    finally:
        connection.close()


def verify_task(payload: Mapping[str, Any]) -> Dict[str, Any]:
    import numpy as np

    task = payload["task"]
    stored = payload["stored"]
    source = Path(payload["input_dir"]) / task["input_file"]
    output_dir = Path(payload["output_dir"])
    bin_path = output_dir / stored["bin_file"]
    idx_path = output_dir / stored["idx_file"]
    tokens = (
        np.memmap(bin_path, mode="r", dtype=TOKEN_DTYPE)
        if bin_path.stat().st_size
        else np.empty(0, dtype=TOKEN_DTYPE)
    )
    offsets = np.memmap(idx_path, mode="r", dtype=INDEX_DTYPE)
    if len(tokens) != stored["total_tokens"] or len(offsets) != stored["records"] + 1:
        raise VerificationError(f"memmap length mismatch: {task['input_file']}")
    if len(offsets) == 0 or int(offsets[0]) != 0 or int(offsets[-1]) != len(tokens):
        raise VerificationError(f"index endpoints mismatch: {task['input_file']}")
    if len(offsets) > 1:
        if bool(np.any(offsets[1:] <= offsets[:-1])):
            raise VerificationError(
                f"index is not strictly increasing: {task['input_file']}"
            )
        if bool(np.any(tokens[offsets[1:].astype(np.int64) - 1] != EOS_TOKEN_ID)):
            raise VerificationError(
                f"document boundary EOS mismatch: {task['input_file']}"
            )
    if len(tokens) and int(tokens.max()) >= VOCAB_SIZE:
        raise VerificationError(
            f"token outside frozen vocabulary: {task['input_file']}"
        )
    tokenizer = worker_tokenizer(str(Path(payload["tokenizer_json"])))
    record_cursor = 0

    def compare_batch(
        encoded: Sequence[Sequence[int]], cumulative: Sequence[int]
    ) -> None:
        nonlocal record_cursor
        for ids in encoded:
            start = int(offsets[record_cursor])
            end = int(offsets[record_cursor + 1])
            expected = list(ids) + [EOS_TOKEN_ID]
            if end - start != len(expected) or not np.array_equal(
                tokens[start:end], np.asarray(expected, dtype=TOKEN_DTYPE)
            ):
                raise VerificationError(
                    f"retokenized bytes differ: {task['input_file']} record {record_cursor + 1}"
                )
            record_cursor += 1

    stats = encode_batches(
        source,
        task,
        tokenizer,
        int(payload["batch_records"]),
        int(payload["batch_bytes"]),
        payload.get("max_records_per_shard"),
        int(payload["log_every"]),
        compare_batch,
    )
    if record_cursor != stored["records"]:
        raise VerificationError(
            f"retokenized record count differs: {task['input_file']}"
        )
    for key in (
        "records",
        "content_bytes",
        "code_tokens",
        "total_tokens",
        "eos_appended",
        "max_token_id",
    ):
        if stats[key] != stored[key]:
            raise VerificationError(
                f"retokenized statistic differs for {task['input_file']}: {key}"
            )
    return {
        "split": task["split"],
        "shard_index": task["shard_index"],
        "records": stats["records"],
        "tokens": stats["total_tokens"],
    }


def compare_report(report: Mapping[str, Any], expected: Mapping[str, Any]) -> None:
    ignored = {"updated_at_utc", "completed_at_utc", "elapsed_seconds"}
    for key in set(report) | set(expected):
        if key not in ignored and report.get(key) != expected.get(key):
            raise VerificationError(f"tokenization report differs from state: {key}")


def run_verify(args: argparse.Namespace, paths: Mapping[str, Path]) -> Dict[str, Any]:
    started_verify = utc_now()
    runtime = validate_runtime()
    connection = connect_state(paths["state_db"])
    try:
        initialize_schema(connection)
        integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
        if integrity != "ok":
            raise VerificationError(f"SQLite integrity check failed: {integrity}")
        config, config_hash, started = load_stored_config(connection)
        for key in (
            "input_dir",
            "cleaning_report",
            "tokenizer_dir",
            "output_dir",
            "state_db",
            "report",
            "manifest",
        ):
            if config.get(key) != str(paths[key]):
                raise ConfigurationError(
                    f"--verify-only path differs from stored config: {key}"
                )
        if (
            config.get("runtime") != runtime
            or config.get("script_version") != SCRIPT_VERSION
        ):
            raise VerificationError("stored runtime identity differs")
        tokenizer_info = validate_tokenizer_artifact(paths["tokenizer_dir"])
        if tokenizer_info["manifest_sha256"] != config["tokenizer_manifest_sha256"]:
            raise VerificationError("tokenizer manifest changed")
        _, tasks = load_clean_inputs(paths["input_dir"], paths["cleaning_report"])
        if [dict(task) for task in tasks] != config["inputs"]:
            raise VerificationError("clean input inventory changed")
        completed = validate_rows(connection, config)
        if len(completed) != EXPECTED_TASKS:
            raise VerificationError("state does not contain 108 completed tasks")
        part_files = [
            path
            for path in paths["output_dir"].rglob("*")
            if path.is_file() and path.name.endswith(".part")
        ]
        if part_files:
            raise VerificationError(f"temporary part file remains: {part_files[0]}")
        expected_files = set()
        stored_map: Dict[Tuple[str, int], Dict[str, Any]] = {}
        for row in completed:
            stored = dict(row)
            stored_map[(row["split"], row["shard_index"])] = stored
            expected_files.update(
                (
                    paths["output_dir"] / row["bin_file"],
                    paths["output_dir"] / row["idx_file"],
                )
            )
        actual_files = {
            path
            for path in paths["output_dir"].rglob("*")
            if path.is_file() and path.suffix in (".bin", ".idx")
        }
        if {path.resolve() for path in actual_files} != {
            path.resolve() for path in expected_files
        }:
            raise VerificationError("output file set differs from state")
        stored_manifest = load_json_object(paths["manifest"], "tokenization manifest")
        expected_report = build_report(
            connection, config, config_hash, started, "completed"
        )
        stored_report = load_json_object(paths["report"], "tokenization report")
        compare_report(stored_report, expected_report)
        if stored_manifest != build_manifest(stored_report):
            raise VerificationError("tokenization manifest differs from report/state")
    finally:
        connection.close()
    payloads = []
    for task in tasks:
        payloads.append(
            {
                "task": task,
                "stored": stored_map[(task["split"], task["shard_index"])],
                "input_dir": str(paths["input_dir"]),
                "output_dir": str(paths["output_dir"]),
                "tokenizer_json": str(paths["tokenizer_dir"] / "tokenizer.json"),
                "batch_records": args.batch_records,
                "batch_bytes": args.batch_bytes,
                "max_records_per_shard": config["max_records_per_shard"],
                "log_every": args.log_every,
            }
        )
    context = multiprocessing.get_context("spawn")
    verified_records = 0
    verified_tokens = 0
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers, mp_context=context
    ) as executor:
        for result in executor.map(verify_task, payloads):
            verified_records += result["records"]
            verified_tokens += result["tokens"]
            print(
                f"verified split={result['split']} shard={result['shard_index']:06d} "
                f"records={result['records']} tokens={result['tokens']}",
                flush=True,
            )
    verification = {
        "schema_version": 1,
        "verification_version": SCRIPT_VERSION,
        "status": "completed",
        "started_at_utc": started_verify,
        "completed_at_utc": utc_now(),
        "checks": {
            "sqlite_integrity": "ok",
            "source_hashes": "ok",
            "tokenizer_artifacts": "ok",
            "output_hashes": "ok",
            "memmap_layout": "ok",
            "document_boundary_eos": "ok",
            "token_range": "ok",
            "full_retokenization_byte_compare": "ok",
            "report_manifest_consistency": "ok",
        },
        "verified_tasks": len(payloads),
        "verified_records": verified_records,
        "verified_tokens": verified_tokens,
        "tokenization_report_sha256": sha256_file(paths["report"]),
        "dataset_manifest_sha256": sha256_file(paths["manifest"]),
        "state_db_sha256": sha256_file(paths["state_db"]),
    }
    if paths.get("verification_report") is not None:
        atomic_write_text(paths["verification_report"], display_json(verification))
    return verification


def validate_paths(args: argparse.Namespace) -> Dict[str, Path]:
    keys = (
        "input_dir",
        "cleaning_report",
        "tokenizer_dir",
        "output_dir",
        "state_db",
        "report",
        "manifest",
        "pid_file",
    )
    paths = {key: resolved(getattr(args, key)) for key in keys}
    if args.verification_report:
        paths["verification_report"] = resolved(args.verification_report)
    if not paths["input_dir"].is_dir() or not paths["tokenizer_dir"].is_dir():
        raise ConfigurationError("input and tokenizer directories must exist")
    if paths["output_dir"] == paths["input_dir"] or is_within(
        paths["output_dir"], paths["input_dir"]
    ):
        raise ConfigurationError("output directory must not be inside input directory")
    distinct = {paths[key] for key in ("state_db", "report", "manifest", "pid_file")}
    if len(distinct) != 4:
        raise ConfigurationError(
            "state, report, manifest, and PID paths must be distinct"
        )
    if paths["manifest"].parent != paths["output_dir"]:
        raise ConfigurationError("manifest must be directly inside output directory")
    if args.workers < 1 or args.workers > 32:
        raise ConfigurationError("--workers must be between 1 and 32")
    if args.batch_records < 1 or args.batch_bytes < 1 or args.log_every < 1:
        raise ConfigurationError("batch and logging values must be positive")
    if args.max_records_per_shard is not None and args.max_records_per_shard <= 0:
        raise ConfigurationError("--max-records-per-shard must be positive")
    if args.verify_only and paths.get("verification_report") is None:
        raise ConfigurationError("--verify-only requires --verification-report")
    return paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build deterministic CodeParrot uint16 token streams and uint64 document indexes."
    )
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--cleaning-report", required=True)
    parser.add_argument("--tokenizer-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--state-db", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--pid-file", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-records", type=int, default=256)
    parser.add_argument("--batch-bytes", type=int, default=16 * 1024 * 1024)
    parser.add_argument("--log-every", type=int, default=1000)
    parser.add_argument("--max-records-per-shard", type=int)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--verification-report")
    return parser


def execute(args: argparse.Namespace) -> Dict[str, Any]:
    paths = validate_paths(args)
    with RunLock(paths["state_db"], paths["output_dir"], paths["pid_file"]) as lock:
        lock.write_pid()
        if args.verify_only:
            return run_verify(args, paths)
        return run_clean(args, paths)


def main(argv: Optional[Sequence[str]] = None) -> int:
    os.chdir(Path(__file__).resolve().parents[1])
    args = build_parser().parse_args(argv)
    try:
        result = execute(args)
    except KeyboardInterrupt:
        print(
            "ERROR: interrupted; committed shards remain recoverable", file=sys.stderr
        )
        return 130
    except TokenizationError as error:
        if args.verify_only and args.verification_report:
            with contextlib.suppress(Exception):
                atomic_write_text(
                    resolved(args.verification_report),
                    display_json(
                        {
                            "schema_version": 1,
                            "status": "failed",
                            "updated_at_utc": utc_now(),
                            "failure": sanitized_failure(error),
                        }
                    ),
                )
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    except Exception as error:
        print(f"ERROR: {error.__class__.__name__}: {error}", file=sys.stderr)
        return 1
    if args.verify_only:
        summary = {
            "status": result["status"],
            "verified_tasks": result["verified_tasks"],
            "verified_records": result["verified_records"],
            "verified_tokens": result["verified_tokens"],
            "verification_report": args.verification_report,
        }
    else:
        summary = {
            "status": result["status"],
            "completed_tasks": result["progress"]["completed_tasks"],
            "records": result["counts"]["records"],
            "tokens": result["counts"]["total_tokens"],
            "report": args.report,
            "manifest": args.manifest,
        }
    print(canonical_json(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
