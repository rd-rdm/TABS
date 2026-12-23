"""Validated recovery, retention and branch management for training."""

from __future__ import annotations
import math
import os
from pathlib import Path
import torch
from .checkpoint import verify_checkpoint
from .reporting import atomic_write_json, load_json, sha256_file


def finite_state(value) -> bool:
    # One synchronization per device, including when checking every update.
    flags = {}

    def visit(item):
        if torch.is_tensor(item):
            if item.is_floating_point() or item.is_complex():
                flags.setdefault(item.device, []).append(torch.isfinite(item).all())
            return True
        if isinstance(item, dict):
            return all(visit(child) for child in item.values())
        if isinstance(item, (list, tuple)):
            return all(visit(child) for child in item)
        return not isinstance(item, float) or math.isfinite(item)

    return visit(value) and all(
        bool(torch.stack(group).all().item()) for group in flags.values()
    )


def verify_files(path: Path):
    marker, manifest = path / "COMPLETED", path / "checkpoint_manifest.json"
    if not marker.is_file() or not manifest.is_file():
        raise ValueError(f"incomplete checkpoint: {path}")
    if marker.read_text().strip() != sha256_file(manifest):
        raise ValueError("checkpoint marker SHA mismatch")
    value = load_json(manifest)
    required = {
        "model.safetensors",
        "optimizer.pt",
        "scheduler.pt",
        "scaler.pt",
        "trainer_state.json",
        "normalized_config.json",
        "lineage.json",
    }
    required.update(f"rng_rank_{rank:03d}.pt" for rank in range(value["world_size"]))
    names = [entry["file"] for entry in value["files"]]
    if set(names) != required or len(names) != len(required):
        raise ValueError("checkpoint file inventory mismatch")
    for entry in value["files"]:
        file = path / entry["file"]
        if (
            file.stat().st_size != entry["bytes"]
            or sha256_file(file) != entry["sha256"]
        ):
            raise ValueError(f"checkpoint file SHA mismatch: {file}")
    return value


def resolve_valid(root, resume, *, normalized_config, lineage, world_size):
    paths = (
        sorted(root.glob("step_[0-9]" + "[0-9]" * 7), reverse=True)
        if resume == "auto"
        else [Path(resume)]
    )
    rejected = []
    for path in paths:
        try:
            verify_files(path)
        except (ValueError, OSError, KeyError) as exc:
            if resume != "auto":
                raise
            rejected.append({"checkpoint": str(path), "reason": str(exc)})
            continue
        # An intact checkpoint from a different experiment is NEVER silently skipped.
        verify_checkpoint(
            path,
            normalized_config=normalized_config,
            lineage=lineage,
            world_size=world_size,
        )
        return path, rejected
    raise ValueError(f"no complete valid checkpoint: {root}; rejected={rejected}")


def publish_pointer(root, name, step):
    path = root / f"step_{step:08d}"
    atomic_write_json(
        root / f"{name}.json",
        {
            "schema_version": 1,
            "step": step,
            "checkpoint": path.name,
            "checkpoint_manifest_sha256": sha256_file(
                path / "checkpoint_manifest.json"
            ),
        },
    )


def retain_checkpoints(root, *, keep_recent, best_step, milestones):
    if keep_recent < 1:
        raise ValueError("keep_recent must be positive")
    # Only this run's completed step directories are eligible for removal.
    paths = sorted(root.glob("step_[0-9]" + "[0-9]" * 7))
    complete = [p for p in paths if (p / "COMPLETED").is_file()]
    keep = {int(p.name[5:]) for p in complete[-keep_recent:]}
    keep.update(milestones)
    if best_step:
        keep.add(best_step)
    # A rollback checkpoint must still be able to resolve its historical best model.
    for path in complete:
        if int(path.name[5:]) in keep:
            historical_best = load_json(path / "trainer_state.json").get("best_step")
            if historical_best:
                keep.add(historical_best)
    removed = []
    import shutil

    for path in complete:
        if int(path.name[5:]) not in keep:
            if path.is_symlink():
                raise ValueError("refusing symlink checkpoint")
            shutil.rmtree(path)
            removed.append(path.name)
    return removed


def abandon_future(root, step, segment_id, best_step):
    for path in sorted(root.glob("step_[0-9]" + "[0-9]" * 7)):
        if int(path.name[5:]) > step:
            target = root / "abandoned" / segment_id / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(path, target)
    publish_pointer(root, "latest", step)
    if best_step:
        publish_pointer(root, "best", best_step)
    else:
        (root / "best.json").unlink(missing_ok=True)
