"""Append-only, hash-chained JSONL event records."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable


class EventLogError(RuntimeError):
    pass


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


class EventWriter:
    def __init__(
        self,
        path: str | Path,
        *,
        create: bool,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._now = now
        self._sequence = 0
        self._previous_hash: str | None = None
        if create:
            with self.path.open("x", encoding="utf-8", newline="\n"):
                pass
        else:
            verified = verify_event_log(self.path)
            if verified:
                self._sequence = int(verified[-1]["sequence"]) + 1
                self._previous_hash = str(verified[-1]["event_sha256"])

    def append(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        if not event_type:
            raise ValueError("event type cannot be empty")
        event = {
            "sequence": self._sequence,
            "timestamp_utc": self._now().astimezone(timezone.utc).isoformat(),
            "event_type": event_type,
            "previous_sha256": self._previous_hash,
            "payload": payload,
        }
        event_hash = hashlib.sha256(_canonical(event)).hexdigest()
        event["event_sha256"] = event_hash
        line = _canonical(event) + b"\n"
        with self.path.open("ab", buffering=0) as handle:
            handle.write(line)
            os.fsync(handle.fileno())
        self._sequence += 1
        self._previous_hash = event_hash
        return event


def verify_event_log(path: str | Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    previous: str | None = None
    with Path(path).open("r", encoding="utf-8") as handle:
        for sequence, line in enumerate(handle):
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise EventLogError(f"malformed event at line {sequence + 1}") from exc
            if event.get("sequence") != sequence:
                raise EventLogError(f"invalid sequence at line {sequence + 1}")
            if event.get("previous_sha256") != previous:
                raise EventLogError(f"broken hash chain at line {sequence + 1}")
            claimed = event.pop("event_sha256", None)
            actual = hashlib.sha256(_canonical(event)).hexdigest()
            event["event_sha256"] = claimed
            if claimed != actual:
                raise EventLogError(f"event hash mismatch at line {sequence + 1}")
            previous = claimed
            events.append(event)
    return events
