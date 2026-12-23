"""Deterministic, serial 4 x 5 formal-run matrix orchestration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from ..config import ProtocolConfig, load_protocol
from ..reproducibility import sha256_file, write_json_exclusive
from ..runtime.events import EventLogError, EventWriter, verify_event_log
from .algorithm_failure import certify_algorithm_failure


class MatrixExecutionError(RuntimeError):
    """Raised instead of silently retrying or skipping an invalid slot."""


@dataclass(frozen=True)
class MatrixSlot:
    index: int
    optimizer: str
    seed: int

    @property
    def slot_id(self) -> str:
        return f"{self.index:03d}-{self.optimizer}-seed-{self.seed}"


def build_slots(protocol: ProtocolConfig) -> tuple[MatrixSlot, ...]:
    if protocol.execution != "serial":
        raise ValueError("formal matrix execution must be serial")
    if protocol.run_order != "first_seed_then_remaining_by_optimizer":
        raise ValueError("unsupported formal matrix run_order")
    if protocol.runs_per_optimizer != len(protocol.seeds):
        raise ValueError("runs_per_optimizer must equal the frozen seed count")
    if not 1 <= protocol.median_rank <= protocol.runs_per_optimizer:
        raise ValueError("median_rank is outside the optimizer run count")
    pairs = [(optimizer, protocol.seeds[0]) for optimizer in protocol.optimizer_order]
    pairs.extend(
        (optimizer, seed)
        for optimizer in protocol.optimizer_order
        for seed in protocol.seeds[1:]
    )
    return tuple(
        MatrixSlot(index, optimizer, seed)
        for index, (optimizer, seed) in enumerate(pairs, start=1)
    )


def initialize_matrix(
    output_root: str | Path, *, protocol_path: str | Path
) -> dict[str, object]:
    """Create a new matrix root; an existing path is always rejected."""

    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=False)
    protocol_file = Path(protocol_path).resolve()
    protocol = load_protocol(protocol_file)
    slots = build_slots(protocol)
    manifest: dict[str, object] = {
        "schema_version": 1,
        "kind": "formal_matrix",
        "protocol_path": str(protocol_file),
        "protocol_sha256": sha256_file(protocol_file),
        "run_order": protocol.run_order,
        "slot_count": len(slots),
        "slots": [
            {**asdict(slot), "slot_id": slot.slot_id}
            for slot in slots
        ],
    }
    write_json_exclusive(root / "matrix_manifest.json", manifest)
    EventWriter(root / "matrix_events.jsonl", create=True).append(
        "matrix_initialized",
        {
            "protocol_sha256": manifest["protocol_sha256"],
            "slot_count": len(slots),
        },
    )
    (root / "control").mkdir(exist_ok=False)
    return manifest


def execute_serial(
    output_root: str | Path,
    *,
    protocol_path: str | Path,
    launch_slot: Callable[[MatrixSlot, Path], int],
    prepare_first_round_report: Callable[[], Path] | None = None,
    on_first_round_complete: Callable[[], None] | None = None,
) -> tuple[Path, ...]:
    """Run 4 first seeds then 16 remaining slots, without an approval pause.

    Report preparation revalidates evidence on re-entry; notification runs once.
    Integrity/infrastructure failures still stop; completed runs are never retried.
    """

    root = Path(output_root)
    protocol_file = Path(protocol_path).resolve()
    protocol = load_protocol(protocol_file)
    manifest_path = root / "matrix_manifest.json"
    if not manifest_path.is_file():
        raise MatrixExecutionError("matrix root has not been initialized")
    import json

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("protocol_sha256") != sha256_file(protocol_file):
        raise MatrixExecutionError("protocol changed after matrix initialization")
    slots = build_slots(protocol)
    expected_slots = [{**asdict(slot), "slot_id": slot.slot_id} for slot in slots]
    if (
        manifest.get("run_order") != protocol.run_order
        or manifest.get("slot_count") != len(slots)
        or manifest.get("slots") != expected_slots
    ):
        raise MatrixExecutionError("matrix slot order differs from the bound protocol")
    events = verify_event_log(root / "matrix_events.jsonl")
    first_round_events = [e for e in events if e["event_type"] == "first_round_completed"]
    if len(first_round_events) > 1:
        raise MatrixExecutionError("duplicate first-round completion events")
    first_round_reported = bool(first_round_events)
    writer = EventWriter(root / "matrix_events.jsonl", create=False)
    completed: list[Path] = []
    for slot in slots:
        if len(completed) == len(protocol.optimizer_order):
            first_round = slots[:len(protocol.optimizer_order)]
            report_path = (
                prepare_first_round_report()
                if prepare_first_round_report is not None else None
            )
            proof = {
                "slot_ids": [item.slot_id for item in first_round],
                "result_sha256": {
                    item.slot_id: sha256_file(path / "result.json")
                    for item, path in zip(first_round, completed)
                },
                "auto_continue": True,
            }
            if report_path is not None:
                proof["report_sha256"] = sha256_file(report_path)
            if first_round_reported:
                if first_round_events[0]["payload"] != proof:
                    raise MatrixExecutionError("first-round result evidence changed")
            else:
                if on_first_round_complete is not None:
                    on_first_round_complete()
                writer.append("first_round_completed", proof)
                first_round_reported = True
        slot_dir = root / "runs" / slot.slot_id
        failure_path = root / "control" / f"{slot.slot_id}.infrastructure_failure.json"
        if failure_path.exists():
            raise MatrixExecutionError(
                f"slot {slot.slot_id} has a recorded infrastructure failure; "
                "an explicit adjudication is required before any retry"
            )
        result_path = slot_dir / "result.json"
        if result_path.is_file():
            completed.append(slot_dir)
            continue
        if slot_dir.exists():
            raise MatrixExecutionError(
                f"slot {slot.slot_id} has an incomplete output directory"
            )
        writer.append("slot_started", {**asdict(slot), "slot_id": slot.slot_id})
        return_code = int(launch_slot(slot, slot_dir))
        certification_error = None
        if return_code != 0 and not result_path.is_file():
            try:
                result = certify_algorithm_failure(
                    slot_dir, optimizer=slot.optimizer, seed=slot.seed,
                    world_size=protocol.world_size,
                    protocol_sha256=manifest["protocol_sha256"], return_code=return_code,
                )
            except (OSError, ValueError, KeyError, TypeError, AttributeError, EventLogError) as exc:
                certification_error = str(exc)
            else:
                EventWriter(slot_dir / "events.jsonl", create=False).append("run_finished", result)
                write_json_exclusive(result_path, result)
                writer.append("slot_algorithm_failure", {
                    **asdict(slot), "slot_id": slot.slot_id,
                    "return_code": return_code, "result_sha256": sha256_file(result_path),
                    "retry_policy": "no_automatic_retry",
                })
                completed.append(slot_dir)
                continue
        if return_code != 0 or not result_path.is_file():
            failure = {
                "schema_version": 1,
                "slot": {**asdict(slot), "slot_id": slot.slot_id},
                "return_code": return_code,
                "result_present": result_path.is_file(),
                "retry_policy": "no_automatic_retry",
                "algorithm_failure_certification_error": certification_error,
            }
            write_json_exclusive(failure_path, failure)
            writer.append("slot_infrastructure_failure", failure)
            raise MatrixExecutionError(
                f"slot {slot.slot_id} failed infrastructure validation"
            )
        writer.append(
            "slot_finished",
            {
                **asdict(slot),
                "slot_id": slot.slot_id,
                "result_sha256": sha256_file(result_path),
            },
        )
        completed.append(slot_dir)
    writer.append("matrix_finished", {"completed_slots": len(completed)})
    return tuple(completed)
