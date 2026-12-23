"""Training budget and validation/event accounting."""

from __future__ import annotations
import math
from typing import Any

STAGE = "codeparrot_v1"
MAX_STEPS = 27436


def budget(
    train_contexts=14047326,
    world_size=8,
    micro_batch=8,
    accumulation=16,
    steps=MAX_STEPS,
):
    batch = world_size * micro_batch * accumulation
    epoch = train_contexts - train_contexts % world_size
    return dict(
        contexts_per_step=batch,
        target_tokens_per_step=batch * 1024,
        max_steps=steps,
        target_tokens=steps * batch * 1024,
        contexts_per_epoch=epoch,
        dropped_contexts_per_epoch=train_contexts - epoch,
        epoch_fraction=steps * batch / epoch,
        first_epoch_boundary_step=math.ceil(epoch / batch),
        contexts_short_of_two_epochs=2 * epoch - steps * batch,
    )


def validation_ids(size: int, subset_size: int | None = 16384) -> list[int]:
    if size <= 0:
        raise ValueError("validation dataset must be non-empty")
    count = size if subset_size is None else min(size, subset_size)
    if count <= 0:
        raise ValueError("validation subset must be positive")
    return [i * size // count for i in range(count)]


def canonical_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Follow resume branches, including rollback BEFORE any new step arrives."""
    active = {}
    for event in events:
        if (
            event.get("event") == "segment_start"
            and event.get("resume", "none") != "none"
        ):
            point = int(event["global_step"])
            active = {
                key: row
                for key, row in active.items()
                if int(row.get("global_step", -1)) <= point
            }
        if event.get("event") in {"optimizer_step", "validation", "checkpoint"}:
            key = (event["event"], event.get("global_step"), event.get("kind"))
            active[key] = event
    return sorted(active.values(), key=lambda e: (e.get("global_step", -1), e["event"]))


def classify_failure(message: str) -> str:
    value = message.lower()
    for name, terms in (
        ("numerical", ("non-finite", "nonfinite", "amp skipped", "nan", "overflow")),
        ("disk", ("no space", "disk quota", "read-only file", "input/output error")),
        ("oom", ("out of memory", "memory allocation")),
        ("hccl", ("hccl", "collective", "connection reset")),
        ("npu", ("acl", "aicore", "device error", "npu error")),
        ("lineage", ("lineage", "fingerprint", "sha mismatch", "configuration")),
    ):
        if any(term in value for term in terms):
            return name
    return "process"
