#!/usr/bin/env python3
"""Conservatively clean and deterministically split CodeParrot JSONL shards.

This program intentionally uses only the Python 3.9 standard library.  The
input dataset is treated as immutable.  Durable progress, global content
deduplication, and repository ownership are recorded in a rollback-journal
SQLite database one shard at a time.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as _datetime
import fcntl
import gzip
import hashlib
import json
import os
import re
import sqlite3
import sys
import zlib
from collections import Counter
from pathlib import Path
from typing import (
    Any,
    BinaryIO,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)


SCRIPT_VERSION = "clean_v2"
SCHEMA_VERSION = 1
SQLITE_BUSY_TIMEOUT_MS = 60_000
DATASET_REPOSITORY = "codeparrot/codeparrot-clean"
DATASET_REVISION = "35a59fb025bc0a102f7d96eac09d145b896d487b"
DATASET_ID = f"{DATASET_REPOSITORY}@{DATASET_REVISION}"
LICENSE_POLICY = "keep_all_and_report"
EXPECTED_SHARDS = tuple(f"file-{index:012d}.json.gz" for index in range(1, 55))
FILTER_REASONS = (
    "utf8_decode_error",
    "json_decode_error",
    "record_not_object",
    "missing_repo_name",
    "missing_path",
    "missing_content",
    "empty_content",
    "non_python_path",
    "secret_private_key",
    "secret_github_token",
    "secret_aws_credentials",
    "duplicate_content",
)
RULES = {
    "normalization": ["crlf_to_lf_fixpoint", "remove_nul"],
    "content_deduplication": "sha256_normalized_utf8_first_in_source_order",
    "repository_split": "sha256_utf8_mod_10000_lt_50_validation",
    "validation_fraction": "0.005",
    "license_policy": LICENSE_POLICY,
    "secret_rules_version": 1,
}

PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN (?:(?:RSA|EC|DSA|OPENSSH) )?PRIVATE KEY-----"
    r"|-----BEGIN PGP PRIVATE KEY BLOCK-----",
    re.IGNORECASE,
)
GITHUB_TOKEN_RE = re.compile(
    r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,255}\b"
    r"|\bgithub_pat_[A-Za-z0-9_]{20,255}\b"
)
AWS_ACCESS_KEY_RE = re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")
AWS_SECRET_ASSIGNMENT_RE = re.compile(
    r"(?:[\"']?aws_secret_access_key[\"']?)\s*[:=]\s*"
    r"[\"']?[A-Za-z0-9/+=]{40}[\"']?",
    re.IGNORECASE,
)
CRLF_RUN_RE = re.compile(r"\r+\n")

OUTPUT_NAME_RE = re.compile(r"^(?:train|validation)-\d{6}\.jsonl\.gz(?:\.\d+\.part)?$")


class CleaningError(RuntimeError):
    """A safe, user-facing cleaning failure."""


class ConfigurationError(CleaningError):
    """Invalid arguments, paths, or stored run configuration."""


class StateError(CleaningError):
    """Inconsistent or damaged persistent state."""


class VerificationError(CleaningError):
    """Verification found an invariant violation."""


def utc_now() -> str:
    return _datetime.datetime.now(_datetime.timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def strict_json_loads(value: str) -> Any:
    def reject_non_finite(constant: str) -> Any:
        raise ValueError(f"non-finite JSON number is not allowed: {constant}")

    return json.loads(value, parse_constant=reject_non_finite)


def display_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def fsync_directory(path: Path) -> None:
    descriptor = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(str(temporary), str(path))
        fsync_directory(path.parent)
    finally:
        with contextlib.suppress(FileNotFoundError):
            temporary.unlink()


def is_within(path: Path, directory: Path) -> bool:
    try:
        path.relative_to(directory)
        return True
    except ValueError:
        return False


def validate_positive(name: str, value: Optional[int], *, minimum: int = 1) -> None:
    if value is not None and value < minimum:
        raise ConfigurationError(f"{name} must be at least {minimum}, found {value}")


def expected_output_paths(output_dir: Path, shard_index: int) -> Tuple[Path, Path]:
    return (
        output_dir / "train" / f"train-{shard_index:06d}.jsonl.gz",
        output_dir / "validation" / f"validation-{shard_index:06d}.jsonl.gz",
    )


def validate_paths(args: argparse.Namespace) -> Tuple[Path, Path, Path, Path, Path]:
    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    state_db = Path(args.state_db).expanduser().resolve()
    report = Path(args.report).expanduser().resolve()
    if args.pid_file:
        pid_file = Path(args.pid_file).expanduser().resolve()
    else:
        pid_file = state_db.with_suffix(state_db.suffix + ".pid")

    if not input_dir.is_dir():
        raise ConfigurationError(f"input directory does not exist: {input_dir}")
    actual_shards = tuple(
        sorted(path.name for path in input_dir.glob("file-*.json.gz") if path.is_file())
    )
    if actual_shards != EXPECTED_SHARDS:
        missing = sorted(set(EXPECTED_SHARDS) - set(actual_shards))
        extra = sorted(set(actual_shards) - set(EXPECTED_SHARDS))
        raise ConfigurationError(
            "input directory must contain exactly the 54 expected shards; "
            f"found={len(actual_shards)}, missing={missing[:3]}, extra={extra[:3]}"
        )

    for label, path in (
        ("output directory", output_dir),
        ("state database", state_db),
        ("report", report),
        ("PID file", pid_file),
    ):
        if is_within(path, input_dir):
            raise ConfigurationError(f"{label} must not be inside raw input: {path}")

    if output_dir == input_dir:
        raise ConfigurationError("output directory must differ from input directory")
    if state_db == report or state_db == pid_file or report == pid_file:
        raise ConfigurationError(
            "state database, report, and PID file must be distinct"
        )
    if (
        is_within(state_db, output_dir)
        or is_within(report, output_dir)
        or is_within(pid_file, output_dir)
    ):
        raise ConfigurationError(
            "state database, report, and PID file must be outside output directory"
        )

    validate_positive("--max-records", args.max_records)
    validate_positive("--log-every", args.log_every)
    if not 0 <= args.compression_level <= 9:
        raise ConfigurationError("--compression-level must be between 0 and 9")

    return input_dir, output_dir, state_db, report, pid_file


def process_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class RunLock:
    """Advisory state/output locks plus an auditable PID file."""

    def __init__(self, state_db: Path, output_dir: Path, pid_file: Path) -> None:
        self.lock_paths = sorted(
            {
                state_db.with_suffix(state_db.suffix + ".lock"),
                output_dir.parent / f".{output_dir.name}.cleaning.lock",
            },
            key=str,
        )
        self.pid_file = pid_file
        self._streams: List[Any] = []

    def acquire_lock(self) -> None:
        try:
            for lock_path in self.lock_paths:
                lock_path.parent.mkdir(parents=True, exist_ok=True)
                stream = lock_path.open("a+", encoding="ascii")
                try:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BaseException:
                    stream.close()
                    raise
                self._streams.append(stream)
        except BaseException as error:
            self.close()
            if isinstance(error, BlockingIOError):
                raise StateError(
                    f"another process holds cleaning lock: {lock_path}"
                ) from error
            raise

    def check_pid(self) -> None:
        try:
            raw_pid = self.pid_file.read_text(encoding="ascii").strip()
        except FileNotFoundError:
            return
        try:
            existing_pid = int(raw_pid)
        except ValueError as error:
            raise StateError(f"invalid PID file: {self.pid_file}") from error
        if existing_pid != os.getpid() and process_is_alive(existing_pid):
            raise StateError(
                f"PID file identifies a live process ({existing_pid}): {self.pid_file}"
            )

    def write_pid(self) -> None:
        atomic_write_text(self.pid_file, f"{os.getpid()}\n")

    def close(self) -> None:
        while self._streams:
            stream = self._streams.pop()
            with contextlib.suppress(OSError):
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
            stream.close()

    def __enter__(self) -> "RunLock":
        self.acquire_lock()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


def connect_state(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path), timeout=SQLITE_BUSY_TIMEOUT_MS / 1000.0)
    connection.row_factory = sqlite3.Row
    connection.execute(f"PRAGMA busy_timeout={SQLITE_BUSY_TIMEOUT_MS}")
    journal_mode = connection.execute("PRAGMA journal_mode=DELETE").fetchone()[0]
    if str(journal_mode).lower() != "delete":
        connection.close()
        raise StateError(
            f"SQLite refused rollback journal mode for state database: {path}"
        )
    connection.execute("PRAGMA synchronous=FULL")
    connection.execute("PRAGMA temp_store=MEMORY")
    connection.execute("PRAGMA locking_mode=NORMAL")
    connection.execute("PRAGMA cache_size=-262144")
    connection.execute("PRAGMA foreign_keys=ON")
    return connection


def normalize_content(content: str) -> Tuple[str, int, int]:
    """Return stable CRLF/NUL normalization and the number removed.

    A single ``str.replace("\r\n", "\n")`` is not sufficient for an input
    such as ``"\r\r\n"``: replacing the final pair creates a new CRLF pair.
    Collapsing each run of one or more CR characters immediately followed by
    LF is equivalent to applying the documented CRLF replacement until it
    reaches a fixed point, but remains linear for arbitrarily long runs.
    """

    crlf_count = 0

    def replace_crlf_run(match: re.Match) -> str:
        nonlocal crlf_count
        crlf_count += len(match.group(0)) - 1
        return "\n"

    normalized = CRLF_RUN_RE.sub(replace_crlf_run, content)
    nul_count = normalized.count("\x00")
    if nul_count:
        normalized = normalized.replace("\x00", "")
    return normalized, crlf_count, nul_count


def initialize_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS seen_content (
            content_sha256 BLOB PRIMARY KEY CHECK(length(content_sha256) = 32),
            source_shard TEXT NOT NULL,
            source_line INTEGER NOT NULL CHECK(source_line > 0),
            repo_name TEXT NOT NULL,
            split TEXT NOT NULL CHECK(split IN ('train', 'validation'))
        );

        CREATE TABLE IF NOT EXISTS repositories (
            repo_name TEXT PRIMARY KEY,
            split TEXT NOT NULL CHECK(split IN ('train', 'validation'))
        );

        CREATE TABLE IF NOT EXISTS completed_shards (
            shard_name TEXT PRIMARY KEY,
            shard_index INTEGER NOT NULL UNIQUE CHECK(shard_index BETWEEN 1 AND 54),
            input_sha256 TEXT NOT NULL CHECK(length(input_sha256) = 64),
            train_file TEXT NOT NULL,
            validation_file TEXT NOT NULL,
            train_sha256 TEXT NOT NULL CHECK(length(train_sha256) = 64),
            validation_sha256 TEXT NOT NULL CHECK(length(validation_sha256) = 64),
            train_bytes INTEGER NOT NULL CHECK(train_bytes >= 0),
            validation_bytes INTEGER NOT NULL CHECK(validation_bytes >= 0),
            is_partial INTEGER NOT NULL CHECK(is_partial IN (0, 1)),
            processed_input_lines INTEGER NOT NULL CHECK(processed_input_lines >= 0),
            last_source_line INTEGER NOT NULL CHECK(last_source_line >= 0),
            stats_json TEXT NOT NULL,
            completed_at_utc TEXT NOT NULL
        );
        """
    )


def get_metadata(connection: sqlite3.Connection) -> Dict[str, str]:
    return {
        str(row["key"]): str(row["value"])
        for row in connection.execute("SELECT key, value FROM metadata")
    }


def make_run_config(
    input_dir: Path,
    output_dir: Path,
    state_db: Path,
    report: Path,
    compression_level: int,
    max_records: Optional[int],
) -> Dict[str, Any]:
    return {
        "script_version": SCRIPT_VERSION,
        "dataset_id": DATASET_ID,
        "dataset_repository": DATASET_REPOSITORY,
        "dataset_revision": DATASET_REVISION,
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "state_db": str(state_db),
        "report": str(report),
        "input_shards": list(EXPECTED_SHARDS),
        "compression_level": compression_level,
        "max_records": max_records,
        "rules": RULES,
    }


def config_fingerprint(config: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()


def initialize_or_validate_config(
    connection: sqlite3.Connection, config: Mapping[str, Any]
) -> Tuple[str, str]:
    metadata = get_metadata(connection)
    serialized = canonical_json(config)
    fingerprint = config_fingerprint(config)
    if not metadata:
        started_at = utc_now()
        connection.executemany(
            "INSERT INTO metadata(key, value) VALUES (?, ?)",
            (
                ("schema_version", str(SCHEMA_VERSION)),
                ("script_version", SCRIPT_VERSION),
                ("run_config_json", serialized),
                ("config_fingerprint", fingerprint),
                ("started_at_utc", started_at),
            ),
        )
        connection.commit()
        return fingerprint, started_at

    required = {
        "schema_version",
        "script_version",
        "run_config_json",
        "config_fingerprint",
        "started_at_utc",
    }
    missing = sorted(required - set(metadata))
    if missing:
        raise StateError(f"state metadata is incomplete; missing keys: {missing}")
    if metadata["schema_version"] != str(SCHEMA_VERSION):
        raise StateError("state database schema version is incompatible")
    if metadata["script_version"] != SCRIPT_VERSION:
        raise StateError("state database script version is incompatible")
    if (
        metadata["run_config_json"] != serialized
        or metadata["config_fingerprint"] != fingerprint
    ):
        raise ConfigurationError(
            "run configuration fingerprint differs from the existing state database; "
            "use the original arguments or a separate state/output directory"
        )
    return fingerprint, metadata["started_at_utc"]


def load_stored_config(
    connection: sqlite3.Connection,
) -> Tuple[Dict[str, Any], str, str]:
    metadata = get_metadata(connection)
    try:
        config = strict_json_loads(metadata["run_config_json"])
        fingerprint = metadata["config_fingerprint"]
        started_at = metadata["started_at_utc"]
    except (KeyError, json.JSONDecodeError, ValueError) as error:
        raise StateError("state database has invalid run metadata") from error
    if not isinstance(config, dict):
        raise StateError("stored run configuration is not a JSON object")
    if config_fingerprint(config) != fingerprint:
        raise StateError("stored run configuration fingerprint is invalid")
    return config, fingerprint, started_at


def license_key(record: Mapping[str, Any]) -> str:
    value = record.get("license")
    if isinstance(value, str) and value.strip():
        return value
    return "<missing>"


def secret_reason(content: str) -> Optional[str]:
    if PRIVATE_KEY_RE.search(content):
        return "secret_private_key"
    if GITHUB_TOKEN_RE.search(content):
        return "secret_github_token"
    for match in AWS_ACCESS_KEY_RE.finditer(content):
        window_start = max(0, match.start() - 500)
        window_end = min(len(content), match.end() + 500)
        if AWS_SECRET_ASSIGNMENT_RE.search(content[window_start:window_end]):
            return "secret_aws_credentials"
    return None


def repository_split(repo_name: str) -> str:
    bucket = (
        int.from_bytes(
            hashlib.sha256(repo_name.encode("utf-8")).digest(), byteorder="big"
        )
        % 10000
    )
    return "validation" if bucket < 50 else "train"


def empty_shard_stats(
    shard_name: str, shard_index: int, input_sha256: str
) -> Dict[str, Any]:
    return {
        "shard_name": shard_name,
        "shard_index": shard_index,
        "input_sha256": input_sha256,
        "input_records": 0,
        "input_uncompressed_bytes": 0,
        "filter_reasons": {reason: 0 for reason in FILTER_REASONS},
        "normalization": {
            "crlf_sequences_replaced": 0,
            "nul_characters_removed": 0,
        },
        "license_distribution_input": {},
        "license_distribution_kept": {},
        "train_records": 0,
        "validation_records": 0,
        "train_content_bytes": 0,
        "validation_content_bytes": 0,
    }


class DeterministicGzipWriter:
    def __init__(self, final_path: Path, compression_level: int) -> None:
        self.final_path = final_path
        self.part_path = final_path.with_name(f"{final_path.name}.{os.getpid()}.part")
        self.compression_level = compression_level
        self.raw: Optional[BinaryIO] = None
        self.gzip_stream: Optional[gzip.GzipFile] = None

    def open(self) -> None:
        self.final_path.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(FileNotFoundError):
            self.part_path.unlink()
        self.raw = self.part_path.open("wb")
        self.gzip_stream = gzip.GzipFile(
            filename="",
            mode="wb",
            compresslevel=self.compression_level,
            fileobj=self.raw,
            mtime=0,
        )

    def write_record(self, record: Mapping[str, Any]) -> None:
        if self.gzip_stream is None:
            raise RuntimeError("gzip writer is not open")
        encoded = (canonical_json(record) + "\n").encode("utf-8")
        self.gzip_stream.write(encoded)

    def finish(self) -> None:
        if self.gzip_stream is None or self.raw is None:
            raise RuntimeError("gzip writer is not open")
        self.gzip_stream.close()
        self.gzip_stream = None
        self.raw.flush()
        os.fsync(self.raw.fileno())
        self.raw.close()
        self.raw = None

    def publish(self) -> None:
        os.replace(str(self.part_path), str(self.final_path))

    def abort(self) -> None:
        if self.gzip_stream is not None:
            with contextlib.suppress(Exception):
                self.gzip_stream.close()
            self.gzip_stream = None
        if self.raw is not None:
            with contextlib.suppress(Exception):
                self.raw.close()
            self.raw = None
        with contextlib.suppress(FileNotFoundError):
            self.part_path.unlink()


def remove_stale_parts_for_paths(paths: Iterable[Path]) -> None:
    for final_path in paths:
        if not final_path.parent.exists():
            continue
        for part in final_path.parent.glob(f"{final_path.name}.*.part"):
            part.unlink()


def count_existing_records(connection: sqlite3.Connection) -> int:
    row = connection.execute(
        "SELECT COALESCE(SUM(processed_input_lines), 0) AS count FROM completed_shards"
    ).fetchone()
    return int(row["count"])


def completed_rows(connection: sqlite3.Connection) -> List[sqlite3.Row]:
    return list(
        connection.execute("SELECT * FROM completed_shards ORDER BY shard_index")
    )


def require_nonnegative_integer(value: Any, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise StateError(f"invalid nonnegative integer in shard statistics: {label}")
    return value


def validate_shard_stats(
    stats: Mapping[str, Any], shard_name: str, shard_index: int, input_sha256: str
) -> None:
    if (
        stats.get("shard_name") != shard_name
        or stats.get("shard_index") != shard_index
        or stats.get("input_sha256") != input_sha256
    ):
        raise StateError(f"shard statistics identity mismatch for {shard_name}")
    try:
        filters = stats["filter_reasons"]
        normalization = stats["normalization"]
        input_licenses = stats["license_distribution_input"]
        kept_licenses = stats["license_distribution_kept"]
    except KeyError as error:
        raise StateError(f"incomplete shard statistics for {shard_name}") from error
    for label, mapping in (
        ("filter_reasons", filters),
        ("normalization", normalization),
        ("license_distribution_input", input_licenses),
        ("license_distribution_kept", kept_licenses),
    ):
        if not isinstance(mapping, dict):
            raise StateError(f"invalid {label} in shard statistics for {shard_name}")
    if set(filters) != set(FILTER_REASONS):
        raise StateError(f"filter reason set mismatch for {shard_name}")

    input_records = require_nonnegative_integer(
        stats.get("input_records"), "input_records"
    )
    require_nonnegative_integer(
        stats.get("input_uncompressed_bytes"), "input_uncompressed_bytes"
    )
    train_records = require_nonnegative_integer(
        stats.get("train_records"), "train_records"
    )
    validation_records = require_nonnegative_integer(
        stats.get("validation_records"), "validation_records"
    )
    require_nonnegative_integer(stats.get("train_content_bytes"), "train_content_bytes")
    require_nonnegative_integer(
        stats.get("validation_content_bytes"), "validation_content_bytes"
    )
    filter_count = sum(
        require_nonnegative_integer(value, f"filter_reasons.{key}")
        for key, value in filters.items()
    )
    kept_records = train_records + validation_records
    if input_records != kept_records + filter_count:
        raise StateError(f"record accounting does not close for {shard_name}")
    for key in ("crlf_sequences_replaced", "nul_characters_removed"):
        require_nonnegative_integer(normalization.get(key), f"normalization.{key}")
    if set(normalization) != {"crlf_sequences_replaced", "nul_characters_removed"}:
        raise StateError(f"normalization statistics mismatch for {shard_name}")
    for label, mapping in (
        ("input license", input_licenses),
        ("kept license", kept_licenses),
    ):
        for key, value in mapping.items():
            if not isinstance(key, str):
                raise StateError(f"invalid {label} key for {shard_name}")
            require_nonnegative_integer(value, f"{label}.{key}")
    early_failures = (
        int(filters["utf8_decode_error"])
        + int(filters["json_decode_error"])
        + int(filters["record_not_object"])
    )
    if (
        sum(int(value) for value in input_licenses.values())
        != input_records - early_failures
    ):
        raise StateError(f"input license accounting does not close for {shard_name}")
    if sum(int(value) for value in kept_licenses.values()) != kept_records:
        raise StateError(f"kept license accounting does not close for {shard_name}")


def validate_completed_state(
    connection: sqlite3.Connection,
    input_dir: Path,
    output_dir: Path,
    max_records: Optional[int],
    *,
    verify_artifacts: bool = True,
) -> List[sqlite3.Row]:
    rows = completed_rows(connection)
    for expected_index, row in enumerate(rows, start=1):
        if int(row["shard_index"]) != expected_index:
            raise StateError("completed shards are not a contiguous prefix")
        expected_name = EXPECTED_SHARDS[expected_index - 1]
        if row["shard_name"] != expected_name:
            raise StateError(f"unexpected completed shard at index {expected_index}")
        if int(row["is_partial"]) and expected_index != len(rows):
            raise StateError("a partial shard must be the last completed shard")

        source = input_dir / expected_name
        if verify_artifacts and sha256_file(source) != row["input_sha256"]:
            raise StateError(
                f"input shard changed after it was committed: {expected_name}"
            )
        train_path, validation_path = expected_output_paths(output_dir, expected_index)
        expected_relatives = (
            str(train_path.relative_to(output_dir)),
            str(validation_path.relative_to(output_dir)),
        )
        if (row["train_file"], row["validation_file"]) != expected_relatives:
            raise StateError(f"stored output paths are invalid for {expected_name}")
        for label, path, expected_hash, expected_bytes in (
            ("train", train_path, row["train_sha256"], row["train_bytes"]),
            (
                "validation",
                validation_path,
                row["validation_sha256"],
                row["validation_bytes"],
            ),
        ):
            if verify_artifacts:
                if not path.is_file():
                    raise StateError(f"committed {label} output is missing: {path}")
                if (
                    path.stat().st_size != int(expected_bytes)
                    or sha256_file(path) != expected_hash
                ):
                    raise StateError(f"committed {label} output is damaged: {path}")
        try:
            stats = strict_json_loads(row["stats_json"])
        except (json.JSONDecodeError, ValueError) as error:
            raise StateError(f"invalid shard statistics for {expected_name}") from error
        if not isinstance(stats, dict):
            raise StateError(f"shard statistics are not an object for {expected_name}")
        validate_shard_stats(stats, expected_name, expected_index, row["input_sha256"])
        if int(stats.get("input_records", -1)) != int(row["processed_input_lines"]):
            raise StateError(f"input count mismatch in state for {expected_name}")
        if int(row["last_source_line"]) != int(row["processed_input_lines"]):
            raise StateError(f"last source line mismatch in state for {expected_name}")

    partial_rows = [row for row in rows if int(row["is_partial"])]
    if partial_rows:
        if max_records is None:
            raise StateError("full run state must not contain a partial shard")
        if count_existing_records(connection) != max_records:
            raise StateError("partial input state does not end at --max-records")
    return rows


def ensure_output_layout(
    output_dir: Path, connection: sqlite3.Connection, *, newly_initialized: bool
) -> None:
    existing = list(output_dir.rglob("*.jsonl.gz")) if output_dir.exists() else []
    if newly_initialized and existing:
        raise ConfigurationError(
            "output files already exist but the state database is new; use matching state or a new output directory"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "train").mkdir(exist_ok=True)
    (output_dir / "validation").mkdir(exist_ok=True)

    valid_names = set()
    for row in completed_rows(connection):
        train_path, validation_path = expected_output_paths(
            output_dir, int(row["shard_index"])
        )
        valid_names.update((train_path.resolve(), validation_path.resolve()))
    # Outputs without committed state are allowed only for the next shard: a
    # crash may have published them immediately before SQLite commit failed.
    next_index = len(completed_rows(connection)) + 1
    if next_index <= len(EXPECTED_SHARDS):
        valid_names.update(
            path.resolve() for path in expected_output_paths(output_dir, next_index)
        )
    for path in existing:
        if path.resolve() not in valid_names:
            raise StateError(f"output has no matching committed shard state: {path}")


def process_record(
    raw_line: bytes,
    shard_name: str,
    source_line: int,
    stats: Dict[str, Any],
    connection: sqlite3.Connection,
) -> Optional[Tuple[Dict[str, Any], str]]:
    stats["input_records"] += 1
    stats["input_uncompressed_bytes"] += len(raw_line)
    filters = stats["filter_reasons"]
    try:
        decoded = raw_line.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        filters["utf8_decode_error"] += 1
        return None
    try:
        record = strict_json_loads(decoded)
    except (json.JSONDecodeError, ValueError, RecursionError):
        filters["json_decode_error"] += 1
        return None
    if not isinstance(record, dict):
        filters["record_not_object"] += 1
        return None

    # Escaped lone surrogates can pass UTF-8 decoding and json.loads(), but
    # cannot be represented in the required stable UTF-8 output.  Reject such
    # objects before any persistent deduplication state is inserted.
    try:
        canonical_json(record).encode("utf-8", errors="strict")
    except (UnicodeEncodeError, RecursionError):
        filters["utf8_decode_error"] += 1
        return None

    input_license = license_key(record)
    input_licenses = stats["license_distribution_input"]
    input_licenses[input_license] = input_licenses.get(input_license, 0) + 1

    repo_name = record.get("repo_name")
    if not isinstance(repo_name, str) or not repo_name:
        filters["missing_repo_name"] += 1
        return None
    path = record.get("path")
    if not isinstance(path, str) or not path:
        filters["missing_path"] += 1
        return None
    content = record.get("content")
    if not isinstance(content, str):
        filters["missing_content"] += 1
        return None
    if not path.lower().endswith(".py"):
        filters["non_python_path"] += 1
        return None

    content, crlf_count, nul_count = normalize_content(content)
    if crlf_count:
        stats["normalization"]["crlf_sequences_replaced"] += crlf_count
    if nul_count:
        stats["normalization"]["nul_characters_removed"] += nul_count
    if not content.strip():
        filters["empty_content"] += 1
        return None

    reason = secret_reason(content)
    if reason is not None:
        filters[reason] += 1
        return None

    content_digest = hashlib.sha256(content.encode("utf-8")).digest()
    split = repository_split(repo_name)
    cursor = connection.execute(
        """
        INSERT OR IGNORE INTO seen_content(
            content_sha256, source_shard, source_line, repo_name, split
        ) VALUES (?, ?, ?, ?, ?)
        """,
        (content_digest, shard_name, source_line, repo_name, split),
    )
    if cursor.rowcount != 1:
        filters["duplicate_content"] += 1
        return None

    existing = connection.execute(
        "SELECT split FROM repositories WHERE repo_name = ?", (repo_name,)
    ).fetchone()
    if existing is None:
        connection.execute(
            "INSERT INTO repositories(repo_name, split) VALUES (?, ?)",
            (repo_name, split),
        )
    elif existing["split"] != split:
        raise StateError(
            f"repository split conflict for repository at {shard_name}:{source_line}"
        )

    record["content"] = content
    record["content_sha256"] = content_digest.hex()
    record["split"] = split
    record["source_shard"] = shard_name
    record["source_line"] = source_line
    stats[f"{split}_records"] += 1
    stats[f"{split}_content_bytes"] += len(content.encode("utf-8"))
    kept_licenses = stats["license_distribution_kept"]
    kept_licenses[input_license] = kept_licenses.get(input_license, 0) + 1
    return record, split


def process_shard(
    connection: sqlite3.Connection,
    source: Path,
    output_dir: Path,
    shard_index: int,
    input_sha256: str,
    compression_level: int,
    remaining_records: Optional[int],
    log_every: int,
    global_before: int,
) -> sqlite3.Row:
    shard_name = source.name
    train_path, validation_path = expected_output_paths(output_dir, shard_index)
    remove_stale_parts_for_paths((train_path, validation_path))
    train_writer = DeterministicGzipWriter(train_path, compression_level)
    validation_writer = DeterministicGzipWriter(validation_path, compression_level)
    stats = empty_shard_stats(shard_name, shard_index, input_sha256)
    partial = False

    connection.execute("BEGIN IMMEDIATE")
    try:
        train_writer.open()
        validation_writer.open()
        with gzip.open(str(source), "rb") as source_stream:
            for source_line, raw_line in enumerate(source_stream, start=1):
                if (
                    remaining_records is not None
                    and stats["input_records"] >= remaining_records
                ):
                    partial = True
                    break
                result = process_record(
                    raw_line, shard_name, source_line, stats, connection
                )
                if result is not None:
                    record, split = result
                    if split == "train":
                        train_writer.write_record(record)
                    else:
                        validation_writer.write_record(record)
                total = global_before + stats["input_records"]
                if total % log_every == 0:
                    print(
                        f"processed={total} shard={shard_name} line={source_line} "
                        f"kept={stats['train_records'] + stats['validation_records']}",
                        flush=True,
                    )
                if (
                    remaining_records is not None
                    and stats["input_records"] >= remaining_records
                ):
                    partial = True
                    break

        train_writer.finish()
        validation_writer.finish()
        train_writer.publish()
        validation_writer.publish()
        fsync_directory(train_path.parent)
        fsync_directory(validation_path.parent)

        train_hash = sha256_file(train_path)
        validation_hash = sha256_file(validation_path)
        completed_at = utc_now()
        connection.execute(
            """
            INSERT INTO completed_shards(
                shard_name, shard_index, input_sha256,
                train_file, validation_file, train_sha256, validation_sha256,
                train_bytes, validation_bytes, is_partial,
                processed_input_lines, last_source_line, stats_json, completed_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                shard_name,
                shard_index,
                input_sha256,
                str(train_path.relative_to(output_dir)),
                str(validation_path.relative_to(output_dir)),
                train_hash,
                validation_hash,
                train_path.stat().st_size,
                validation_path.stat().st_size,
                int(partial),
                stats["input_records"],
                stats["input_records"],
                canonical_json(stats),
                completed_at,
            ),
        )
        connection.commit()
    except BaseException:
        with contextlib.suppress(Exception):
            connection.rollback()
        train_writer.abort()
        validation_writer.abort()
        raise

    row = connection.execute(
        "SELECT * FROM completed_shards WHERE shard_name = ?", (shard_name,)
    ).fetchone()
    if row is None:
        raise StateError(f"failed to persist completed state for {shard_name}")
    return row


def merge_counter(target: Counter, values: Mapping[str, Any]) -> None:
    for key, value in values.items():
        target[str(key)] += int(value)


def aggregate_state(connection: sqlite3.Connection) -> Dict[str, Any]:
    filters: Counter = Counter({reason: 0 for reason in FILTER_REASONS})
    normalization: Counter = Counter(
        {"crlf_sequences_replaced": 0, "nul_characters_removed": 0}
    )
    input_licenses: Counter = Counter()
    kept_licenses: Counter = Counter()
    input_records = 0
    input_bytes = 0
    train_records = 0
    validation_records = 0
    train_content_bytes = 0
    validation_content_bytes = 0
    outputs: List[Dict[str, Any]] = []
    rows = completed_rows(connection)
    for row in rows:
        try:
            stats = strict_json_loads(row["stats_json"])
        except (json.JSONDecodeError, ValueError) as error:
            raise StateError(f"invalid stats JSON for {row['shard_name']}") from error
        input_records += int(stats["input_records"])
        input_bytes += int(stats["input_uncompressed_bytes"])
        train_records += int(stats["train_records"])
        validation_records += int(stats["validation_records"])
        train_content_bytes += int(stats["train_content_bytes"])
        validation_content_bytes += int(stats["validation_content_bytes"])
        merge_counter(filters, stats["filter_reasons"])
        merge_counter(normalization, stats["normalization"])
        merge_counter(input_licenses, stats["license_distribution_input"])
        merge_counter(kept_licenses, stats["license_distribution_kept"])
        outputs.append(
            {
                "shard_name": row["shard_name"],
                "shard_index": int(row["shard_index"]),
                "input_sha256": row["input_sha256"],
                "is_partial": bool(row["is_partial"]),
                "processed_input_lines": int(row["processed_input_lines"]),
                "train": {
                    "file": row["train_file"],
                    "records": int(stats["train_records"]),
                    "bytes": int(row["train_bytes"]),
                    "sha256": row["train_sha256"],
                },
                "validation": {
                    "file": row["validation_file"],
                    "records": int(stats["validation_records"]),
                    "bytes": int(row["validation_bytes"]),
                    "sha256": row["validation_sha256"],
                },
            }
        )

    repository_counts = {
        "train": int(
            connection.execute(
                "SELECT COUNT(*) AS count FROM repositories WHERE split='train'"
            ).fetchone()["count"]
        ),
        "validation": int(
            connection.execute(
                "SELECT COUNT(*) AS count FROM repositories WHERE split='validation'"
            ).fetchone()["count"]
        ),
    }
    return {
        "input_records": input_records,
        "input_uncompressed_bytes": input_bytes,
        "filter_reasons": dict(sorted(filters.items())),
        "normalization": dict(sorted(normalization.items())),
        "license_distribution_input": dict(sorted(input_licenses.items())),
        "license_distribution_kept": dict(sorted(kept_licenses.items())),
        "train_records": train_records,
        "validation_records": validation_records,
        "train_content_bytes": train_content_bytes,
        "validation_content_bytes": validation_content_bytes,
        "repository_counts": repository_counts,
        "outputs": outputs,
        "completed_shards": len(rows),
        "has_partial_shard": any(bool(row["is_partial"]) for row in rows),
    }


def sanitized_failure(error: BaseException) -> Dict[str, str]:
    message = str(error).replace("\n", " ")[:1000]
    message = GITHUB_TOKEN_RE.sub("<redacted-github-token>", message)
    message = AWS_ACCESS_KEY_RE.sub("<redacted-aws-access-key>", message)
    message = PRIVATE_KEY_RE.sub("<redacted-private-key-header>", message)
    return {"type": error.__class__.__name__, "message": message}


def build_report(
    connection: sqlite3.Connection,
    config: Mapping[str, Any],
    fingerprint: str,
    started_at: str,
    status: str,
    failure: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    aggregate = aggregate_state(connection)
    kept_records = aggregate["train_records"] + aggregate["validation_records"]
    filtered_records = sum(aggregate["filter_reasons"].values())
    generated_at = utc_now()
    try:
        elapsed_seconds = max(
            0.0,
            (
                _datetime.datetime.fromisoformat(generated_at)
                - _datetime.datetime.fromisoformat(started_at)
            ).total_seconds(),
        )
    except ValueError:
        elapsed_seconds = None
    completed_by_name = {item["shard_name"]: item for item in aggregate["outputs"]}
    input_shards = []
    for shard_name in EXPECTED_SHARDS:
        item = completed_by_name.get(shard_name)
        input_shards.append(
            {
                "file": shard_name,
                "status": (
                    "pending"
                    if item is None
                    else ("partial" if item["is_partial"] else "completed")
                ),
                "sha256": None if item is None else item["input_sha256"],
                "processed_input_lines": (
                    0 if item is None else item["processed_input_lines"]
                ),
            }
        )
    output_shards = []
    for item in aggregate["outputs"]:
        for split in ("train", "validation"):
            output = item[split]
            output_shards.append(
                {
                    "file": output["file"],
                    "split": split,
                    "source_shard": item["shard_name"],
                    "source_is_partial": item["is_partial"],
                    "records": output["records"],
                    "bytes": output["bytes"],
                    "sha256": output["sha256"],
                }
            )
    counts = {
        "input_records": aggregate["input_records"],
        "kept_records": kept_records,
        "filtered_records": filtered_records,
        "duplicate_content": aggregate["filter_reasons"]["duplicate_content"],
    }
    train_summary = {
        "records": aggregate["train_records"],
        "repositories": aggregate["repository_counts"]["train"],
        "files": aggregate["completed_shards"],
        "content_bytes": aggregate["train_content_bytes"],
        "output_compressed_bytes": sum(
            item["train"]["bytes"] for item in aggregate["outputs"]
        ),
    }
    validation_summary = {
        "records": aggregate["validation_records"],
        "repositories": aggregate["repository_counts"]["validation"],
        "files": aggregate["completed_shards"],
        "content_bytes": aggregate["validation_content_bytes"],
        "output_compressed_bytes": sum(
            item["validation"]["bytes"] for item in aggregate["outputs"]
        ),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "script_version": SCRIPT_VERSION,
        "status": status,
        "generated_at_utc": generated_at,
        "updated_at_utc": generated_at,
        "started_at_utc": started_at,
        "completed_at_utc": generated_at if status == "completed" else None,
        "elapsed_seconds": elapsed_seconds,
        "input_dataset": DATASET_REPOSITORY,
        "input_revision": DATASET_REVISION,
        "input_shards": input_shards,
        "dataset": {
            "id": DATASET_ID,
            "repository": DATASET_REPOSITORY,
            "revision": DATASET_REVISION,
        },
        "license_policy": LICENSE_POLICY,
        "cleaning_rules": RULES,
        "split_rule": {
            "formula": (
                "int.from_bytes(SHA256(repo_name UTF-8), 'big') % 10000; "
                "validation if bucket < 50 else train"
            ),
            "validation_bucket_upper_exclusive": 50,
            "bucket_count": 10000,
            "repo_name_normalization": "none",
        },
        "config_fingerprint": fingerprint,
        "run_config": dict(config),
        "rules": RULES,
        "state_db": config["state_db"],
        "progress": {
            "expected_shards": len(EXPECTED_SHARDS),
            "completed_shards": aggregate["completed_shards"],
            "has_partial_shard": aggregate["has_partial_shard"],
            "max_records": config["max_records"],
        },
        "input": {
            "records": aggregate["input_records"],
            "uncompressed_bytes_read": aggregate["input_uncompressed_bytes"],
            "license_distribution": aggregate["license_distribution_input"],
        },
        "counts": counts,
        "normalization": aggregate["normalization"],
        "normalization_counts": aggregate["normalization"],
        "filter_reasons": aggregate["filter_reasons"],
        "license_distribution_input": aggregate["license_distribution_input"],
        "license_distribution_kept": aggregate["license_distribution_kept"],
        "kept": {
            "records": kept_records,
            "license_distribution": aggregate["license_distribution_kept"],
        },
        "closure": {
            "input_records": aggregate["input_records"],
            "kept_plus_filtered_records": kept_records + filtered_records,
            "closed": aggregate["input_records"] == kept_records + filtered_records,
        },
        "splits": {
            "train": train_summary,
            "validation": validation_summary,
        },
        "train_summary": train_summary,
        "validation_summary": validation_summary,
        "outputs": aggregate["outputs"],
        "output_shards": output_shards,
        "failure": dict(failure) if failure is not None else None,
    }


def write_report(path: Path, report: Mapping[str, Any]) -> None:
    atomic_write_text(path, display_json(report))


def run_clean(
    args: argparse.Namespace,
    input_dir: Path,
    output_dir: Path,
    state_db: Path,
    report_path: Path,
) -> Dict[str, Any]:
    config = make_run_config(
        input_dir,
        output_dir,
        state_db,
        report_path,
        args.compression_level,
        args.max_records,
    )
    connection = connect_state(state_db)
    fingerprint = ""
    started_at = utc_now()
    try:
        initialize_schema(connection)
        existing_metadata = get_metadata(connection)
        newly_initialized = not bool(existing_metadata)
        fingerprint, started_at = initialize_or_validate_config(connection, config)
        ensure_output_layout(
            output_dir, connection, newly_initialized=newly_initialized
        )
        rows = validate_completed_state(
            connection, input_dir, output_dir, args.max_records
        )
        running_report = build_report(
            connection, config, fingerprint, started_at, "running"
        )
        write_report(report_path, running_report)

        if rows and int(rows[-1]["is_partial"]):
            final_report = build_report(
                connection, config, fingerprint, started_at, "completed"
            )
            write_report(report_path, final_report)
            return final_report

        processed = count_existing_records(connection)
        start_index = len(rows) + 1
        for shard_index in range(start_index, len(EXPECTED_SHARDS) + 1):
            if args.max_records is not None and processed >= args.max_records:
                break
            shard_name = EXPECTED_SHARDS[shard_index - 1]
            source = input_dir / shard_name
            input_hash = sha256_file(source)
            remaining = (
                None if args.max_records is None else args.max_records - processed
            )
            row = process_shard(
                connection,
                source,
                output_dir,
                shard_index,
                input_hash,
                args.compression_level,
                remaining,
                args.log_every,
                processed,
            )
            processed += int(row["processed_input_lines"])
            running_report = build_report(
                connection, config, fingerprint, started_at, "running"
            )
            write_report(report_path, running_report)
            if int(row["is_partial"]):
                break

        rows = validate_completed_state(
            connection,
            input_dir,
            output_dir,
            args.max_records,
            verify_artifacts=False,
        )
        if args.max_records is None and len(rows) != len(EXPECTED_SHARDS):
            raise StateError("full run ended before all 54 shards were committed")
        if (
            args.max_records is not None
            and processed < args.max_records
            and len(rows) < len(EXPECTED_SHARDS)
        ):
            raise StateError("limited run ended before its global record limit")
        final_report = build_report(
            connection, config, fingerprint, started_at, "completed"
        )
        if not final_report["closure"]["closed"]:
            raise StateError("record accounting did not close")
        write_report(report_path, final_report)
        return final_report
    except BaseException as error:
        with contextlib.suppress(Exception):
            connection.rollback()
        if fingerprint:
            with contextlib.suppress(Exception):
                failure_report = build_report(
                    connection,
                    config,
                    fingerprint,
                    started_at,
                    "failed",
                    sanitized_failure(error),
                )
                write_report(report_path, failure_report)
        raise
    finally:
        connection.close()


def verify_gzip_header(path: Path) -> None:
    with path.open("rb") as stream:
        header = stream.read(10)
    if len(header) != 10 or header[:3] != b"\x1f\x8b\x08":
        raise VerificationError(f"invalid gzip header: {path}")
    flags = header[3]
    if header[4:8] != b"\x00\x00\x00\x00":
        raise VerificationError(f"gzip mtime is not zero: {path}")
    if flags & 0x08:
        raise VerificationError(f"gzip header contains a filename: {path}")


def verify_output_file(
    connection: sqlite3.Connection,
    path: Path,
    expected_split: str,
    expected_shard: str,
    processed_lines: int,
) -> Tuple[int, int]:
    verify_gzip_header(path)
    count = 0
    content_bytes = 0
    previous_source_line = 0
    try:
        with gzip.open(str(path), "rb") as stream:
            for output_line, raw_line in enumerate(stream, start=1):
                try:
                    decoded = raw_line.decode("utf-8", errors="strict")
                except UnicodeDecodeError as error:
                    raise VerificationError(
                        f"output is not strict UTF-8: {path}:{output_line}"
                    ) from error
                try:
                    record = strict_json_loads(decoded)
                except (json.JSONDecodeError, ValueError) as error:
                    raise VerificationError(
                        f"output JSON is invalid: {path}:{output_line}"
                    ) from error
                if not isinstance(record, dict):
                    raise VerificationError(
                        f"output record is not an object: {path}:{output_line}"
                    )
                deterministic = (canonical_json(record) + "\n").encode("utf-8")
                if raw_line != deterministic:
                    raise VerificationError(
                        f"output JSON serialization is not deterministic: {path}:{output_line}"
                    )
                content = record.get("content")
                repo_name = record.get("repo_name")
                record_path = record.get("path")
                if not isinstance(content, str) or not content.strip():
                    raise VerificationError(
                        f"invalid output content: {path}:{output_line}"
                    )
                if "\r\n" in content or "\x00" in content:
                    raise VerificationError(
                        f"unnormalized output content: {path}:{output_line}"
                    )
                if not isinstance(repo_name, str) or not repo_name:
                    raise VerificationError(
                        f"invalid output repository: {path}:{output_line}"
                    )
                if not isinstance(record_path, str) or not record_path.lower().endswith(
                    ".py"
                ):
                    raise VerificationError(
                        f"invalid output path: {path}:{output_line}"
                    )
                reason = secret_reason(content)
                if reason is not None:
                    raise VerificationError(
                        f"sensitive rule {reason} survived in output: {path}:{output_line}"
                    )
                digest = hashlib.sha256(content.encode("utf-8")).digest()
                if record.get("content_sha256") != digest.hex():
                    raise VerificationError(
                        f"content hash mismatch: {path}:{output_line}"
                    )
                if (
                    record.get("split") != expected_split
                    or repository_split(repo_name) != expected_split
                ):
                    raise VerificationError(
                        f"repository split mismatch: {path}:{output_line}"
                    )
                if record.get("source_shard") != expected_shard:
                    raise VerificationError(
                        f"source shard mismatch: {path}:{output_line}"
                    )
                source_line = record.get("source_line")
                if (
                    not isinstance(source_line, int)
                    or isinstance(source_line, bool)
                    or source_line <= previous_source_line
                    or source_line > processed_lines
                ):
                    raise VerificationError(
                        f"source line is invalid: {path}:{output_line}"
                    )
                previous_source_line = source_line
                try:
                    connection.execute(
                        """
                        INSERT INTO temp.verify_content(
                            content_sha256, source_shard, source_line, repo_name, split
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            digest,
                            expected_shard,
                            source_line,
                            repo_name,
                            expected_split,
                        ),
                    )
                    connection.execute(
                        "INSERT OR IGNORE INTO temp.verify_repositories(repo_name, split) VALUES (?, ?)",
                        (repo_name, expected_split),
                    )
                    existing = connection.execute(
                        "SELECT split FROM temp.verify_repositories WHERE repo_name=?",
                        (repo_name,),
                    ).fetchone()
                    if existing["split"] != expected_split:
                        raise VerificationError(
                            f"repository occurs in both splits: {path}:{output_line}"
                        )
                except sqlite3.IntegrityError as error:
                    raise VerificationError(
                        f"duplicate content hash in outputs: {path}:{output_line}"
                    ) from error
                count += 1
                content_bytes += len(content.encode("utf-8"))
    except (gzip.BadGzipFile, EOFError, zlib.error) as error:
        raise VerificationError(f"damaged gzip output: {path}") from error
    return count, content_bytes


def compare_report_core(report: Mapping[str, Any], expected: Mapping[str, Any]) -> None:
    keys = (
        "schema_version",
        "script_version",
        "status",
        "input_dataset",
        "input_revision",
        "input_shards",
        "dataset",
        "license_policy",
        "cleaning_rules",
        "split_rule",
        "config_fingerprint",
        "run_config",
        "rules",
        "state_db",
        "progress",
        "input",
        "counts",
        "normalization",
        "normalization_counts",
        "filter_reasons",
        "license_distribution_input",
        "license_distribution_kept",
        "kept",
        "closure",
        "splits",
        "train_summary",
        "validation_summary",
        "outputs",
        "output_shards",
        "failure",
    )
    for key in keys:
        if report.get(key) != expected.get(key):
            raise VerificationError(f"report field does not match state: {key}")


def run_verify(
    input_dir: Path,
    output_dir: Path,
    state_db: Path,
    report_path: Path,
) -> Dict[str, Any]:
    if not state_db.is_file():
        raise VerificationError(f"state database does not exist: {state_db}")
    connection = connect_state(state_db)
    try:
        initialize_schema(connection)
        integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
        if integrity != "ok":
            raise VerificationError(f"SQLite integrity check failed: {integrity}")
        config, fingerprint, started_at = load_stored_config(connection)
        for key, actual in (
            ("input_dir", input_dir),
            ("output_dir", output_dir),
            ("state_db", state_db),
            ("report", report_path),
        ):
            if config.get(key) != str(actual):
                raise ConfigurationError(
                    f"--verify-only {key} differs from the stored run configuration"
                )
        if (
            config.get("script_version") != SCRIPT_VERSION
            or config.get("dataset_id") != DATASET_ID
        ):
            raise VerificationError("stored run identity is incompatible")
        max_records = config.get("max_records")
        if max_records is not None and (
            not isinstance(max_records, int) or max_records <= 0
        ):
            raise VerificationError("stored max_records is invalid")
        rows = validate_completed_state(connection, input_dir, output_dir, max_records)

        part_files = [
            path
            for path in output_dir.rglob("*")
            if path.is_file() and path.name.endswith(".part")
        ]
        if part_files:
            raise VerificationError(
                f"temporary .part files remain under output: {part_files[0]}"
            )

        expected_files = set()
        connection.execute("DROP TABLE IF EXISTS temp.verify_content")
        connection.execute("DROP TABLE IF EXISTS temp.verify_repositories")
        connection.execute(
            """
            CREATE TEMP TABLE verify_content (
                content_sha256 BLOB PRIMARY KEY,
                source_shard TEXT NOT NULL,
                source_line INTEGER NOT NULL,
                repo_name TEXT NOT NULL,
                split TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TEMP TABLE verify_repositories (
                repo_name TEXT PRIMARY KEY,
                split TEXT NOT NULL
            )
            """
        )
        for row in rows:
            shard_index = int(row["shard_index"])
            train_path, validation_path = expected_output_paths(output_dir, shard_index)
            expected_files.update((train_path.resolve(), validation_path.resolve()))
            stats = strict_json_loads(row["stats_json"])
            train_count, train_content_bytes = verify_output_file(
                connection,
                train_path,
                "train",
                row["shard_name"],
                int(row["processed_input_lines"]),
            )
            validation_count, validation_content_bytes = verify_output_file(
                connection,
                validation_path,
                "validation",
                row["shard_name"],
                int(row["processed_input_lines"]),
            )
            if train_count != int(stats["train_records"]) or validation_count != int(
                stats["validation_records"]
            ):
                raise VerificationError(
                    f"output record count mismatch for {row['shard_name']}"
                )
            if train_content_bytes != int(
                stats["train_content_bytes"]
            ) or validation_content_bytes != int(stats["validation_content_bytes"]):
                raise VerificationError(
                    f"output content byte count mismatch for {row['shard_name']}"
                )

        actual_files = {
            path.resolve() for path in output_dir.rglob("*.jsonl.gz") if path.is_file()
        }
        if actual_files != expected_files:
            raise VerificationError(
                "output file set does not match completed shard state"
            )

        missing_content = connection.execute(
            """
            SELECT COUNT(*) AS count
            FROM seen_content AS stored
            LEFT JOIN temp.verify_content AS verified
              ON stored.content_sha256 = verified.content_sha256
             AND stored.source_shard = verified.source_shard
             AND stored.source_line = verified.source_line
             AND stored.repo_name = verified.repo_name
             AND stored.split = verified.split
            WHERE verified.content_sha256 IS NULL
            """
        ).fetchone()["count"]
        extra_content = connection.execute(
            """
            SELECT COUNT(*) AS count
            FROM temp.verify_content AS verified
            LEFT JOIN seen_content AS stored
              ON stored.content_sha256 = verified.content_sha256
             AND stored.source_shard = verified.source_shard
             AND stored.source_line = verified.source_line
             AND stored.repo_name = verified.repo_name
             AND stored.split = verified.split
            WHERE stored.content_sha256 IS NULL
            """
        ).fetchone()["count"]
        if int(missing_content) or int(extra_content):
            raise VerificationError(
                "seen_content does not exactly match output records"
            )

        missing_repositories = connection.execute(
            """
            SELECT COUNT(*) AS count
            FROM repositories AS stored
            LEFT JOIN temp.verify_repositories AS verified
              ON stored.repo_name = verified.repo_name AND stored.split = verified.split
            WHERE verified.repo_name IS NULL
            """
        ).fetchone()["count"]
        extra_repositories = connection.execute(
            """
            SELECT COUNT(*) AS count
            FROM temp.verify_repositories AS verified
            LEFT JOIN repositories AS stored
              ON stored.repo_name = verified.repo_name AND stored.split = verified.split
            WHERE stored.repo_name IS NULL
            """
        ).fetchone()["count"]
        if int(missing_repositories) or int(extra_repositories):
            raise VerificationError("repositories state does not exactly match outputs")

        if max_records is None:
            if len(rows) != len(EXPECTED_SHARDS) or any(
                int(row["is_partial"]) for row in rows
            ):
                raise VerificationError("full run does not contain 54 complete shards")
        else:
            total = sum(int(row["processed_input_lines"]) for row in rows)
            if total > max_records:
                raise VerificationError("limited run exceeds stored max_records")
            if total < max_records and len(rows) != len(EXPECTED_SHARDS):
                raise VerificationError("limited run stopped before max_records")
            if total == max_records and not rows:
                raise VerificationError("limited run has no completed state")

        expected_report = build_report(
            connection, config, fingerprint, started_at, "completed"
        )
        if not expected_report["closure"]["closed"]:
            raise VerificationError("record accounting does not close")
        try:
            report = strict_json_loads(report_path.read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            raise VerificationError(f"report is missing: {report_path}") from error
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
            raise VerificationError(f"report is invalid: {report_path}") from error
        if not isinstance(report, dict):
            raise VerificationError("report is not a JSON object")
        compare_report_core(report, expected_report)
        return expected_report
    finally:
        connection.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Clean CodeParrot JSONL shards, globally deduplicate content, and "
            "split repositories deterministically."
        )
    )
    parser.add_argument(
        "--input-dir", required=True, help="read-only raw shard directory"
    )
    parser.add_argument(
        "--output-dir", required=True, help="versioned output directory"
    )
    parser.add_argument("--state-db", required=True, help="SQLite state database")
    parser.add_argument(
        "--report", required=True, help="atomic JSON progress/final report"
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=None,
        help="optional input record limit; full tokenization requires all records",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=10000,
        help="progress log interval (default: 10000)",
    )
    parser.add_argument(
        "--compression-level", type=int, default=6, help="gzip level 0-9 (default: 6)"
    )
    parser.add_argument("--pid-file", help="PID audit file (default: STATE_DB.pid)")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="verify committed state and outputs only",
    )
    return parser


def execute(args: argparse.Namespace) -> Dict[str, Any]:
    input_dir, output_dir, state_db, report_path, pid_file = validate_paths(args)
    lock = RunLock(state_db, output_dir, pid_file)
    with lock:
        lock.check_pid()
        lock.write_pid()
        if args.verify_only:
            return run_verify(input_dir, output_dir, state_db, report_path)
        return run_clean(args, input_dir, output_dir, state_db, report_path)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    os.chdir(Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)
    try:
        result = execute(args)
    except KeyboardInterrupt:
        print(
            "ERROR: interrupted; the active shard transaction was rolled back",
            file=sys.stderr,
        )
        return 130
    except CleaningError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    except Exception as error:
        print(f"ERROR: {error.__class__.__name__}: {error}", file=sys.stderr)
        return 1
    print(
        canonical_json(
            {
                "status": result["status"],
                "input_records": result["input"]["records"],
                "kept_records": result["kept"]["records"],
                "completed_shards": result["progress"]["completed_shards"],
                "report": result["run_config"]["report"],
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
