"""Content-addressed trusted checkpoints for explicit interruption recovery."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch


def sha256_file(path: str | Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if hasattr(torch, "npu"):
        state["npu"] = torch.npu.get_rng_state_all()  # type: ignore[attr-defined]
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "npu" in state:
        if not hasattr(torch, "npu"):
            raise RuntimeError("checkpoint contains NPU RNG state but NPU is unavailable")
        torch.npu.set_rng_state_all(state["npu"])  # type: ignore[attr-defined]


def save_checkpoint(
    directory: str | Path,
    *,
    global_step: int,
    payload: dict[str, Any],
) -> tuple[Path, str]:
    if global_step < 0:
        raise ValueError("global step cannot be negative")
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    partial = root / f".checkpoint-step-{global_step:07d}.{os.getpid()}.partial"
    if partial.exists():
        raise FileExistsError(f"checkpoint staging file exists: {partial}")
    with partial.open("xb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    digest = sha256_file(partial)
    final = root / f"checkpoint-step-{global_step:07d}-{digest[:16]}.pt"
    if final.exists():
        if sha256_file(final) != digest:
            raise RuntimeError(f"checkpoint hash collision: {final}")
        partial.unlink()
    else:
        partial.replace(final)
    return final, digest


def load_checkpoint(path: str | Path, *, expected_sha256: str) -> dict[str, Any]:
    source = Path(path)
    actual = sha256_file(source)
    if actual != expected_sha256:
        raise ValueError(f"checkpoint hash mismatch: {actual}")
    value = torch.load(source, map_location="cpu", weights_only=False)
    if not isinstance(value, dict):
        raise ValueError("checkpoint payload is not a mapping")
    return value
