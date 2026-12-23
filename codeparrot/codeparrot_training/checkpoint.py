"""Atomic, lineage-bound distributed checkpoints."""

from __future__ import annotations

import os
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

from .reporting import (
    SHARED_DIRECTORY_MODE,
    SHARED_FILE_MODE,
    atomic_write_bytes,
    atomic_write_json,
    canonical_json_sha256,
    ensure_shared_directory,
    load_json,
    sha256_file,
    utc_now,
)


def _barrier() -> None:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, "module") else model


def capture_rng_state(device_type: str) -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "device_type": device_type,
    }
    if device_type == "npu" and hasattr(torch, "npu"):
        state["torch_npu"] = torch.npu.get_rng_state()
    return state


def restore_rng_state(state: dict[str, Any], device_type: str) -> None:
    if state.get("device_type") != device_type:
        raise ValueError("checkpoint RNG device type mismatch")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if device_type == "npu" and hasattr(torch, "npu"):
        torch.npu.set_rng_state(state["torch_npu"])


def checkpoint_fingerprint(
    normalized_config: dict[str, Any],
    lineage: dict[str, Any],
) -> str:
    return canonical_json_sha256(
        {"normalized_config": normalized_config, "lineage": lineage}
    )


def _optimizer_to_device(
    optimizer: torch.optim.Optimizer, device: torch.device
) -> None:
    def move(value: Any) -> Any:
        if torch.is_tensor(value):
            return value.to(device)
        if isinstance(value, dict):
            return {key: move(item) for key, item in value.items()}
        if isinstance(value, list):
            return [move(item) for item in value]
        if isinstance(value, tuple):
            return tuple(move(item) for item in value)
        return value

    for parameter_state in optimizer.state.values():
        for key, value in list(parameter_state.items()):
            # Native AdamW creates the step scalar on CPU unless capturable/fused.
            # Keep that placement on resume instead of changing optimizer execution paths.
            if (
                key == "step"
                and torch.is_tensor(value)
                and isinstance(optimizer, torch.optim.AdamW)
                and not any(
                    g.get("capturable", False) or g.get("fused", False)
                    for g in optimizer.param_groups
                )
            ):
                parameter_state[key] = value.cpu()
            else:
                parameter_state[key] = move(value)


def _write_torch(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.part-{os.getpid()}")
    try:
        torch.save(value, temporary)
        os.chmod(temporary, SHARED_FILE_MODE)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_checkpoint(
    root: Path,
    *,
    step: int,
    rank: int,
    world_size: int,
    device_type: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    trainer_state: dict[str, Any],
    normalized_config: dict[str, Any],
    lineage: dict[str, Any],
) -> Path:
    if step <= 0:
        raise ValueError("checkpoint step must be positive")
    ensure_shared_directory(root)
    target = root / f"step_{step:08d}"
    partial = root / f".step_{step:08d}.part"
    if rank == 0:
        if target.exists():
            raise FileExistsError(f"checkpoint already exists: {target}")
        if partial.exists():
            shutil.rmtree(partial)
        partial.mkdir(parents=True, mode=SHARED_DIRECTORY_MODE)
        os.chmod(partial, SHARED_DIRECTORY_MODE)
    _barrier()

    rng_path = partial / f"rng_rank_{rank:03d}.pt"
    _write_torch(rng_path, capture_rng_state(device_type))
    _barrier()

    if rank == 0:
        raw_model = unwrap_model(model)
        model_state = {
            name: tensor.detach().cpu().contiguous().clone()
            for name, tensor in raw_model.state_dict().items()
        }
        model_path = partial / "model.safetensors"
        save_safetensors(model_state, str(model_path))
        os.chmod(model_path, SHARED_FILE_MODE)
        _write_torch(partial / "optimizer.pt", optimizer.state_dict())
        _write_torch(partial / "scheduler.pt", scheduler.state_dict())
        _write_torch(
            partial / "scaler.pt",
            scaler.state_dict() if scaler is not None else {},
        )
        atomic_write_json(partial / "trainer_state.json", trainer_state)
        atomic_write_json(partial / "normalized_config.json", normalized_config)
        atomic_write_json(partial / "lineage.json", lineage)

        tracked_names = [
            "model.safetensors",
            "optimizer.pt",
            "scheduler.pt",
            "scaler.pt",
            "trainer_state.json",
            "normalized_config.json",
            "lineage.json",
            *[f"rng_rank_{item:03d}.pt" for item in range(world_size)],
        ]
        files = []
        for name in tracked_names:
            path = partial / name
            if not path.is_file():
                raise FileNotFoundError(f"checkpoint component missing: {path}")
            files.append(
                {
                    "file": name,
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
        manifest = {
            "schema_version": 1,
            "checkpoint_version": normalized_config.get("stage", "codeparrot_v1"),
            "created_at_utc": utc_now(),
            "step": step,
            "world_size": world_size,
            "fingerprint": checkpoint_fingerprint(normalized_config, lineage),
            "files": files,
        }
        atomic_write_json(partial / "checkpoint_manifest.json", manifest)
        manifest_sha = sha256_file(partial / "checkpoint_manifest.json")
        atomic_write_bytes(partial / "COMPLETED", (manifest_sha + "\n").encode("ascii"))
        os.replace(partial, target)
        os.chmod(target, SHARED_DIRECTORY_MODE)
        atomic_write_json(
            root / "latest.json",
            {
                "schema_version": 1,
                "step": step,
                "checkpoint": target.name,
                "checkpoint_manifest_sha256": manifest_sha,
                "updated_at_utc": utc_now(),
            },
        )
    _barrier()
    return target


def verify_checkpoint(
    path: Path,
    *,
    normalized_config: dict[str, Any],
    lineage: dict[str, Any],
    world_size: int,
) -> dict[str, Any]:
    marker = path / "COMPLETED"
    manifest_path = path / "checkpoint_manifest.json"
    if not path.is_dir() or not marker.is_file() or not manifest_path.is_file():
        raise ValueError(f"incomplete checkpoint: {path}")
    manifest_sha = sha256_file(manifest_path)
    if marker.read_text(encoding="ascii").strip() != manifest_sha:
        raise ValueError("checkpoint COMPLETED marker mismatch")
    manifest = load_json(manifest_path)
    if int(manifest["world_size"]) != world_size:
        raise ValueError("checkpoint world size mismatch")
    expected = checkpoint_fingerprint(normalized_config, lineage)
    if manifest.get("fingerprint") != expected:
        raise ValueError("checkpoint configuration or lineage mismatch")
    for entry in manifest.get("files", []):
        component = path / entry["file"]
        if not component.is_file():
            raise FileNotFoundError(component)
        if component.stat().st_size != int(entry["bytes"]):
            raise ValueError(f"checkpoint size mismatch: {component}")
        if sha256_file(component) != entry["sha256"]:
            raise ValueError(f"checkpoint SHA mismatch: {component}")
    return manifest


def load_checkpoint(
    path: Path,
    *,
    rank: int,
    world_size: int,
    device_type: str,
    device: torch.device,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    normalized_config: dict[str, Any],
    lineage: dict[str, Any],
) -> dict[str, Any]:
    verify_checkpoint(
        path,
        normalized_config=normalized_config,
        lineage=lineage,
        world_size=world_size,
    )
    raw_model = unwrap_model(model)
    model_state = load_safetensors(str(path / "model.safetensors"), device="cpu")
    raw_model.load_state_dict(model_state, strict=True)
    optimizer.load_state_dict(torch.load(path / "optimizer.pt", map_location="cpu"))
    _optimizer_to_device(optimizer, device)
    scheduler.load_state_dict(torch.load(path / "scheduler.pt", map_location="cpu"))
    scaler_state = torch.load(path / "scaler.pt", map_location="cpu")
    if scaler is not None:
        scaler.load_state_dict(scaler_state)
    elif scaler_state:
        raise ValueError("checkpoint contains scaler state but scaler is disabled")
    trainer_state = load_json(path / "trainer_state.json")
    rng_state = torch.load(path / f"rng_rank_{rank:03d}.pt", map_location="cpu")
    restore_rng_state(rng_state, device_type)
    return trainer_state
