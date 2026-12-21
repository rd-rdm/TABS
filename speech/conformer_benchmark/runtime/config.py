"""Strict runtime configuration kept separate from the workload and algorithm."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from ..config import ConfigError


@dataclass(frozen=True)
class RuntimeConfig:
    schema_version: int
    status: str
    device_kind: str
    distributed_backend: str
    precision: str
    frontend_device: str
    decoder_device: str
    dataloader_workers: int
    pin_memory: bool
    prefetch_factor: int
    persistent_workers: bool
    compile_mode: str
    gradient_clip_norm: float | None
    checkpoint_at_evaluation: bool
    distributed_timeout_sec: int
    notes: str

    @property
    def is_frozen(self) -> bool:
        return self.status == "frozen"


def load_runtime_config(path: str | Path) -> RuntimeConfig:
    source = Path(path)
    try:
        raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read runtime config: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("runtime config must be a mapping")
    fields = set(RuntimeConfig.__dataclass_fields__)
    missing = fields - set(raw)
    unknown = set(raw) - fields
    if missing or unknown:
        raise ConfigError(
            f"runtime config fields mismatch: missing={sorted(missing)}, "
            f"unknown={sorted(unknown)}"
        )
    if raw["device_kind"] not in {"cpu", "npu"}:
        raise ConfigError("runtime device_kind must be cpu or npu")
    if raw["distributed_backend"] not in {"gloo", "hccl"}:
        raise ConfigError("runtime backend must be gloo or hccl")
    if raw["precision"] not in {"fp32", "fp16", "bf16"}:
        raise ConfigError("runtime precision must be fp32, fp16 or bf16")
    if raw["frontend_device"] not in {"cpu", "npu"}:
        raise ConfigError("runtime frontend_device must be cpu or npu")
    if raw["decoder_device"] != "cpu":
        raise ConfigError("decoder must remain on CPU for invariant WER semantics")
    if raw["compile_mode"] != "eager":
        raise ConfigError("only audited eager mode is currently supported")
    for name in ("dataloader_workers", "prefetch_factor", "distributed_timeout_sec"):
        if isinstance(raw[name], bool) or not isinstance(raw[name], int) or raw[name] <= 0:
            raise ConfigError(f"runtime {name} must be a positive integer")
    for name in ("pin_memory", "persistent_workers", "checkpoint_at_evaluation"):
        if not isinstance(raw[name], bool):
            raise ConfigError(f"runtime {name} must be boolean")
    clip = raw["gradient_clip_norm"]
    if clip is not None and (not isinstance(clip, (int, float)) or clip <= 0):
        raise ConfigError("gradient_clip_norm must be null or positive")
    return RuntimeConfig(
        schema_version=int(raw["schema_version"]),
        status=str(raw["status"]),
        device_kind=str(raw["device_kind"]),
        distributed_backend=str(raw["distributed_backend"]),
        precision=str(raw["precision"]),
        frontend_device=str(raw["frontend_device"]),
        decoder_device=str(raw["decoder_device"]),
        dataloader_workers=raw["dataloader_workers"],
        pin_memory=raw["pin_memory"],
        prefetch_factor=raw["prefetch_factor"],
        persistent_workers=raw["persistent_workers"],
        compile_mode=str(raw["compile_mode"]),
        gradient_clip_norm=None if clip is None else float(clip),
        checkpoint_at_evaluation=raw["checkpoint_at_evaluation"],
        distributed_timeout_sec=raw["distributed_timeout_sec"],
        notes=str(raw["notes"]),
    )
