"""Immutable, single-seed progress report for the formal four-optimizer matrix."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from ..config import load_protocol
from ..reproducibility import sha256_file, write_json_exclusive
from ..runtime.events import verify_event_log
from .matrix import build_slots
from .summarize import IncompleteMatrixError, load_run_record


def _mapping(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise IncompleteMatrixError(f"cannot read first-round evidence {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise IncompleteMatrixError(f"expected first-round JSON mapping in {path}")
    return value


def _number(value: Any, *, field: str) -> float | None:
    """Keep unavailable measurements null, never substitute an estimated value."""

    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise IncompleteMatrixError(f"invalid first-round measurement {field}")
    return float(value)


def write_first_round_report(matrix_root: Path, *, protocol_path: Path) -> Path:
    """Verify the first four terminal formal slots and write a non-median report.

    The report neither promotes smoke runs nor changes execution or scoring.
    Re-entry is idempotent only when all verified report content is unchanged.
    """

    root = Path(matrix_root)
    protocol_file = Path(protocol_path)
    protocol = load_protocol(protocol_file)
    protocol_sha256 = sha256_file(protocol_file)
    slots = build_slots(protocol)[:4]
    expected = [(optimizer, protocol.seeds[0]) for optimizer in protocol.optimizer_order]
    if (
        len(expected) != 4
        or len({optimizer for optimizer, _ in expected}) != 4
        or [(slot.optimizer, slot.seed) for slot in slots] != expected
    ):
        raise IncompleteMatrixError(
            "first four matrix slots must contain all four optimizers with the first seed"
        )

    algorithms: dict[str, Any] = {}
    for slot in slots:
        slot_dir = root / "runs" / slot.slot_id
        record = load_run_record(slot_dir, expected=slot)
        manifest_path = slot_dir / "run_manifest.json"
        manifest = _mapping(manifest_path)
        hashes = manifest.get("hashes")
        if (
            manifest.get("mode") != "formal"
            or manifest.get("optimizer") != slot.optimizer
            or manifest.get("seed") != slot.seed
            or not isinstance(hashes, dict)
            or hashes.get("protocol") != protocol_sha256
        ):
            raise IncompleteMatrixError(
                f"slot {slot.slot_id} lacks a matching formal run manifest"
            )
        events = verify_event_log(slot_dir / "events.jsonl")
        if (
            not events
            or events[0].get("event_type") != "run_started"
            or events[0].get("payload") != manifest
        ):
            raise IncompleteMatrixError(
                f"slot {slot.slot_id} run_started does not match the manifest"
            )
        result = _mapping(record.result_path)
        if (
            sha256_file(record.result_path) != record.result_sha256
            or events[-1].get("payload") != result
        ):
            raise IncompleteMatrixError(f"slot {slot.slot_id} result changed during reporting")
        final_metrics = {
            item["split"]: item
            for item in result["evaluations"]
            if isinstance(item, dict) and item.get("split") in {"validation", "test"}
        }
        value: dict[str, Any] = {
            "slot_id": slot.slot_id,
            "optimizer": slot.optimizer,
            "seed": slot.seed,
            "status": record.status,
            "stop_reason": result.get("stop_reason"),
            "global_step": record.global_step,
            "score_seconds": (
                "INF" if record.score_seconds is None
                else _number(record.score_seconds, field="score_seconds")
            ),
            "best_test_wer": _number(record.best_test_wer, field="best_test_wer"),
            "result_sha256": record.result_sha256,
            "manifest_sha256": sha256_file(manifest_path),
        }
        for split in ("validation", "test"):
            for metric in ("wer", "ctc_loss"):
                field = f"final_{split}_{metric}"
                value[field] = _number(final_metrics.get(split, {}).get(metric), field=field)
        for field in ("training_seconds", "evaluation_seconds", "wall_seconds"):
            value[field] = _number(result.get(field), field=field)
        algorithms[slot.optimizer] = value

    report = {
        "schema_version": 1,
        "kind": "formal_first_round_single_seed",
        "complete_first_round": True,
        "complete_matrix": False,
        "slot_count": len(slots),
        "seed": protocol.seeds[0],
        "runs_per_optimizer_in_report": 1,
        "required_runs_per_optimizer": protocol.runs_per_optimizer,
        "median_score_seconds": None,
        "scoring_note": "Single-seed stage results; not the final five-seed median score.",
        "failure_time_value": "INF",
        "protocol_sha256": protocol_sha256,
        "algorithms": algorithms,
    }
    output = root / "reports" / "first_round.json"
    try:
        write_json_exclusive(output, report)
    except FileExistsError:
        if _mapping(output) != report:
            raise FileExistsError(f"existing first-round report differs: {output}") from None
    return output
