"""Conservative certification of complete, agreeing rank failure evidence."""

import json
import math
from pathlib import Path
from typing import Any

from ..reproducibility import (
    read_verified_evidence,
    sha256_file,
    write_verified_evidence,
)
from ..runtime.events import verify_event_log


def _mapping(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"failure evidence is not a mapping: {path}")
    return value


def _known_failure(record: dict[str, Any]) -> bool:
    kind, message = record.get("exception_type"), record.get("message")
    if record.get("status") != "algorithm_failure" or not isinstance(message, str):
        return False
    if kind == "OutOfMemoryError":
        return bool(message)
    if kind == "RuntimeError":
        return message.lstrip().lower().startswith("npu out of memory")
    if kind == "FloatingPointError" and message.startswith("non-finite "):
        return message.rsplit(": ", 1)[-1] in {"nan", "inf", "-inf"}
    return False


def certify_algorithm_failure(
    root: Path, *, optimizer: str, seed: int, world_size: int,
    protocol_sha256: str, return_code: int,
) -> dict[str, Any]:
    """Create a terminal result only when every rank independently agrees.

    Incomplete evidence and a local OOM followed by peer communication failures
    remain infrastructure-adjudication cases; no cause is inferred from timing.
    """
    if return_code == 0 or (root / "result.json").exists():
        raise ValueError("algorithm failure certification requires a failed unfinished run")
    manifest = _mapping(root / "run_manifest.json")
    if (
        manifest.get("mode") != "formal"
        or manifest.get("optimizer") != optimizer
        or manifest.get("seed") != seed
        or manifest.get("rank_topology", {}).get("world_size") != world_size
        or manifest.get("hashes", {}).get("protocol") != protocol_sha256
    ):
        raise ValueError("failure run identity, protocol, or topology mismatch")
    events = verify_event_log(root / "events.jsonl")
    if (
        not events or events[0]["event_type"] != "run_started"
        or events[0]["payload"] != manifest
        or events[-1]["event_type"] != "run_failed"
        or any(event["event_type"] in {"run_failed", "run_finished"} for event in events[:-1])
    ):
        raise ValueError("failure event history is incomplete or contradictory")
    expected_names = {f"rank-{rank:02d}.json" for rank in range(world_size)}
    files = list((root / "failures").glob("rank-*.json"))
    if {path.name for path in files} != expected_names:
        raise ValueError("failure evidence must include every rank exactly once")
    failures = []
    source_hashes = {"run_manifest.json": sha256_file(root / "run_manifest.json")}
    for rank in range(world_size):
        path = root / "failures" / f"rank-{rank:02d}.json"
        record = _mapping(path)
        if record.get("rank") != rank or not _known_failure(record):
            raise ValueError(f"rank {rank} has unknown, infrastructure, or mismatched failure")
        if not isinstance(record.get("traceback"), str) or not record["traceback"]:
            raise ValueError(f"rank {rank} lacks the originating exception traceback")
        durations = [record.get("evaluation_seconds"), record.get("wall_seconds")]
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0 for value in durations
        ) or durations[0] > durations[1]:
            raise ValueError(f"rank {rank} has invalid failure timing")
        failures.append(record)
        source_hashes[path.relative_to(root).as_posix()] = sha256_file(path)
    if len({(value["exception_type"], value["message"]) for value in failures}) != 1:
        raise ValueError("ranks report contradictory algorithm failure causes")
    if events[-1]["payload"] != failures[0]:
        raise ValueError("rank-zero failure event and file disagree")

    history, final_metrics, first = [], [], {}
    last_observed_step = None
    last_observed_training_seconds = None
    last_training_step = None
    for event in events:
        payload = event["payload"]
        if event["event_type"] == "training_step":
            last_training_step = payload
            last_observed_step = payload.get("global_step")
        elif event["event_type"] == "evaluation":
            final_metrics = payload["metrics"]
            if not isinstance(final_metrics, list) or not final_metrics:
                raise ValueError("failure history contains invalid evaluation metrics")
            for metric in final_metrics:
                if metric.get("split") not in {"validation", "test"} or any(
                    isinstance(metric.get(name), bool)
                    or not isinstance(metric.get(name), (int, float))
                    or not math.isfinite(metric[name]) or metric[name] < 0
                    for name in ("wer", "ctc_loss")
                ):
                    raise ValueError("failure history contains non-finite or invalid metrics")
            first = payload["targets"]["first"]
            last_observed_step = payload["global_step"]
            last_observed_training_seconds = payload["training_seconds"]
            history.extend({
                "global_step": payload["global_step"],
                "training_seconds": payload["training_seconds"],
                **metric,
            } for metric in final_metrics)
    if "test" in first:
        raise ValueError("failed run already contains a test target hit")
    result = {
        "schema_version": 1, "status": "algorithm_failure",
        "stop_reason": "verified_algorithm_exception",
        "optimizer": optimizer, "seed": seed,
        "global_step": None, "training_seconds": None,
        "last_observed_global_step": last_observed_step,
        "last_observed_training_seconds": last_observed_training_seconds,
        "evaluation_seconds": failures[0]["evaluation_seconds"],
        "wall_seconds": failures[0]["wall_seconds"],
        "last_training_step": last_training_step,
        "evaluations": final_metrics, "evaluation_history": history,
        "targets": {"first": first},
        "exception_type": failures[0]["exception_type"],
        "message": failures[0]["message"],
    }
    path = root / "algorithm_failure_adjudication.json"
    write_verified_evidence(path, kind="algorithm_failure_adjudication", payload={
        "policy": "all_ranks_complete_and_same_known_exception_v1",
        "return_code": return_code, "world_size": world_size,
        "source_hashes": source_hashes,
        "events_prefix_count": len(events),
        "events_prefix_last_sha256": events[-1]["event_sha256"],
        "result": result,
    })
    return {**result, "algorithm_failure_adjudication_sha256": sha256_file(path)}


def verify_algorithm_failure_result(root: Path, result: dict[str, Any], events: list) -> None:
    path = root / "algorithm_failure_adjudication.json"
    if result.get("algorithm_failure_adjudication_sha256") != sha256_file(path):
        raise ValueError("algorithm failure adjudication hash mismatch")
    evidence = read_verified_evidence(path, kind="algorithm_failure_adjudication")["payload"]
    if evidence.get("policy") != "all_ranks_complete_and_same_known_exception_v1":
        raise ValueError("unknown algorithm failure adjudication policy")
    core = dict(result)
    core.pop("algorithm_failure_adjudication_sha256", None)
    if core != evidence.get("result"):
        raise ValueError("algorithm failure result differs from its adjudication")
    count = evidence["events_prefix_count"]
    if (
        len(events) != count + 1
        or events[count - 1]["event_sha256"] != evidence["events_prefix_last_sha256"]
    ):
        raise ValueError("algorithm failure event prefix changed")
    for relative, expected in evidence["source_hashes"].items():
        source = (root / relative).resolve()
        if root.resolve() not in source.parents or sha256_file(source) != expected:
            raise ValueError("algorithm failure source evidence changed")
