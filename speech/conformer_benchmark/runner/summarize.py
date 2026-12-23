"""Strict reconstruction and reporting of the formal 4 x 5 matrix."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Iterable

from ..config import ProtocolConfig, load_protocol, load_workload
from ..reproducibility import sha256_file, write_json_exclusive
from ..runtime.events import verify_event_log
from .matrix import MatrixSlot, build_slots
from .algorithm_failure import verify_algorithm_failure_result


class IncompleteMatrixError(RuntimeError):
    pass


@dataclass(frozen=True)
class RunRecord:
    optimizer: str
    seed: int
    status: str
    score_seconds: float | None
    best_test_wer: float | None
    final_test_wer: float | None
    global_step: int | None
    result_path: Path
    result_sha256: str


def _read_mapping(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise IncompleteMatrixError(f"cannot read {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise IncompleteMatrixError(f"expected JSON mapping in {path}")
    return value


def load_run_record(slot_dir: str | Path, *, expected: MatrixSlot) -> RunRecord:
    root = Path(slot_dir)
    result_path = root / "result.json"
    if not result_path.is_file():
        raise IncompleteMatrixError(f"missing result for {expected.slot_id}")
    result = _read_mapping(result_path)
    if result.get("optimizer") != expected.optimizer or result.get("seed") != expected.seed:
        raise IncompleteMatrixError(f"slot identity mismatch for {expected.slot_id}")
    status = result.get("status")
    if status not in {"success", "algorithm_failure"}:
        raise IncompleteMatrixError(
            f"slot {expected.slot_id} has non-scoreable status {status!r}"
        )

    events = verify_event_log(root / "events.jsonl")
    if not events or events[-1].get("event_type") != "run_finished":
        raise IncompleteMatrixError(f"slot {expected.slot_id} has no final event")
    if events[-1].get("payload") != result:
        raise IncompleteMatrixError(f"slot {expected.slot_id} result/event mismatch")
    certified_exception = result.get("stop_reason") == "verified_algorithm_exception"
    if certified_exception:
        try:
            verify_algorithm_failure_result(root, result, events)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise IncompleteMatrixError(f"invalid algorithm failure adjudication: {exc}") from exc

    targets = result.get("targets")
    if not isinstance(targets, dict) or not isinstance(targets.get("first"), dict):
        raise IncompleteMatrixError(f"slot {expected.slot_id} has invalid target state")
    first_test = targets["first"].get("test")
    if status == "success":
        if not isinstance(first_test, dict):
            raise IncompleteMatrixError(f"successful slot {expected.slot_id} lacks target time")
        score_seconds: float | None = float(first_test["training_seconds"])
        first_wer = float(first_test["wer"])
    else:
        if first_test is not None:
            raise IncompleteMatrixError(
                f"failed algorithm slot {expected.slot_id} contains a target hit"
            )
        score_seconds = None
        first_wer = float("inf")

    evaluations = result.get("evaluations")
    if not isinstance(evaluations, list):
        raise IncompleteMatrixError(f"slot {expected.slot_id} has invalid evaluations")
    final_test_wers = [
        float(item["wer"])
        for item in evaluations
        if isinstance(item, dict) and item.get("split") == "test"
    ]
    if not final_test_wers and not (status == "algorithm_failure" and certified_exception):
        raise IncompleteMatrixError(f"slot {expected.slot_id} has no test WER")
    history = result.get("evaluation_history")
    if not isinstance(history, list):
        raise IncompleteMatrixError(
            f"slot {expected.slot_id} has no complete evaluation history"
        )
    historical_test_wers = [
        float(item["wer"])
        for item in history
        if isinstance(item, dict) and item.get("split") == "test"
    ]
    if not historical_test_wers and not (status == "algorithm_failure" and certified_exception):
        raise IncompleteMatrixError(f"slot {expected.slot_id} has no historical test WER")
    best = min(historical_test_wers, default=None)
    return RunRecord(
        optimizer=expected.optimizer,
        seed=expected.seed,
        status=str(status),
        score_seconds=score_seconds,
        best_test_wer=best,
        final_test_wer=final_test_wers[-1] if final_test_wers else None,
        global_step=None if result["global_step"] is None else int(result["global_step"]),
        result_path=result_path,
        result_sha256=sha256_file(result_path),
    )


def aggregate_records(
    records: Iterable[RunRecord],
    *,
    protocol: ProtocolConfig,
    max_reference_seconds: float,
) -> dict[str, Any]:
    values = list(records)
    keys = [(record.optimizer, record.seed) for record in values]
    duplicate_keys = sorted({key for key in keys if keys.count(key) > 1})
    if duplicate_keys:
        raise IncompleteMatrixError(f"duplicate slots: {duplicate_keys}")
    expected = {
        (optimizer, seed)
        for optimizer in protocol.optimizer_order
        for seed in protocol.seeds
    }
    missing = sorted(expected - set(keys))
    extra = sorted(set(keys) - expected)
    if missing or extra:
        raise IncompleteMatrixError(f"missing slots: {missing}; extra slots: {extra}")

    algorithms: dict[str, Any] = {}
    for optimizer in protocol.optimizer_order:
        group = [record for record in values if record.optimizer == optimizer]
        ordered = sorted(
            group,
            key=lambda item: (
                item.score_seconds is None,
                float("inf") if item.score_seconds is None else item.score_seconds,
            ),
        )
        median = ordered[protocol.median_rank - 1].score_seconds
        algorithms[optimizer] = {
            "runs": len(group),
            "success_count": sum(item.status == "success" for item in group),
            "algorithm_failure_count": sum(
                item.status == "algorithm_failure" for item in group
            ),
            "median_rank": protocol.median_rank,
            "median_score_seconds": "INF" if median is None else median,
            "relative_performance": (
                0.0 if median is None else float(max_reference_seconds) / median
            ),
            "best_test_wer": min(
                (item.best_test_wer for item in group if item.best_test_wer is not None),
                default=None,
            ),
            "worst_final_test_wer": max(
                (item.final_test_wer for item in group if item.final_test_wer is not None),
                default=None,
            ),
            "sorted_scores_seconds": [
                "INF" if item.score_seconds is None else item.score_seconds
                for item in ordered
            ],
        }
    return {
        "schema_version": 1,
        "complete": True,
        "slot_count": len(values),
        "failure_time_value": protocol.failure_time_value,
        "max_reference_seconds": float(max_reference_seconds),
        "algorithms": algorithms,
    }


def _record_json(record: RunRecord) -> dict[str, Any]:
    value = asdict(record)
    value["result_path"] = str(record.result_path.resolve())
    value["score_seconds"] = "INF" if record.score_seconds is None else record.score_seconds
    return value


def write_reports(
    report_dir: str | Path,
    *,
    records: list[RunRecord],
    summary: dict[str, Any],
) -> Path:
    root = Path(report_dir)
    root.mkdir(parents=True, exist_ok=False)
    write_json_exclusive(
        root / "summary.json",
        {**summary, "records": [_record_json(record) for record in records]},
    )
    with (root / "runs.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "optimizer",
                "seed",
                "status",
                "score_seconds",
                "best_test_wer",
                "final_test_wer",
                "global_step",
                "result_sha256",
                "result_path",
            ],
        )
        writer.writeheader()
        writer.writerows(_record_json(record) for record in records)
    lines = [
        "# Conformer-CTC formal benchmark summary",
        "",
        "| Optimizer | Success | Median seconds | Relative performance | Best test WER |",
        "|---|---:|---:|---:|---:|",
    ]
    for optimizer, value in summary["algorithms"].items():
        best_wer = value["best_test_wer"]
        best_text = "N/A" if best_wer is None else f"{best_wer:.6f}"
        lines.append(
            f"| {optimizer} | {value['success_count']}/5 | "
            f"{value['median_score_seconds']} | {value['relative_performance']:.6f} | "
            f"{best_text} |"
        )
    (root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


def summarize_matrix(
    matrix_root: str | Path,
    *,
    protocol_path: str | Path,
    workload_path: str | Path,
    report_dir: str | Path,
) -> dict[str, Any]:
    protocol = load_protocol(protocol_path)
    workload = load_workload(workload_path)
    root = Path(matrix_root)
    records = [
        load_run_record(root / "runs" / slot.slot_id, expected=slot)
        for slot in build_slots(protocol)
    ]
    summary = aggregate_records(
        records,
        protocol=protocol,
        max_reference_seconds=workload.max_runtime_sec,
    )
    write_reports(report_dir, records=records, summary=summary)
    return summary
