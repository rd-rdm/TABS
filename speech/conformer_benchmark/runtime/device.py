"""Explicit device adaptation without CUDA aliases or automatic migration."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import importlib
import random
from typing import Any, ContextManager

import numpy as np
import torch


class DeviceError(RuntimeError):
    pass


@dataclass(frozen=True)
class DeviceRuntime:
    kind: str
    index: int
    device: torch.device
    precision: str

    def synchronize(self) -> None:
        if self.kind == "npu":
            torch.npu.synchronize(self.device)  # type: ignore[attr-defined]

    def autocast(self) -> ContextManager[Any]:
        if self.precision == "fp32":
            return nullcontext()
        if self.kind != "npu":
            raise DeviceError("mixed precision is only enabled after NPU preflight")
        amp = importlib.import_module("torch_npu.npu.amp")
        dtype = torch.float16 if self.precision == "fp16" else torch.bfloat16
        return amp.autocast(enabled=True, dtype=dtype)

    def make_grad_scaler(self):
        if self.precision != "fp16":
            return None
        if self.kind != "npu":
            raise DeviceError("FP16 GradScaler requires an NPU runtime")
        amp = importlib.import_module("torch_npu.npu.amp")
        return amp.GradScaler()


def resolve_device(
    kind: str,
    *,
    local_rank: int = 0,
    precision: str = "fp32",
) -> DeviceRuntime:
    if kind not in {"cpu", "npu"}:
        raise DeviceError("device kind must be 'cpu' or 'npu'")
    if precision not in {"fp32", "fp16", "bf16"}:
        raise DeviceError("precision must be fp32, fp16 or bf16")
    if local_rank < 0:
        raise DeviceError("local rank cannot be negative")
    if kind == "cpu":
        if precision != "fp32":
            raise DeviceError("CPU mode is a FP32 functional reference only")
        return DeviceRuntime("cpu", 0, torch.device("cpu"), precision)

    try:
        importlib.import_module("torch_npu")
    except ImportError as exc:
        raise DeviceError("torch_npu is required for NPU execution") from exc
    if not hasattr(torch, "npu") or not torch.npu.is_available():  # type: ignore[attr-defined]
        raise DeviceError("torch_npu imported but no NPU is available")
    count = int(torch.npu.device_count())  # type: ignore[attr-defined]
    if local_rank >= count:
        raise DeviceError(f"local rank {local_rank} exceeds NPU count {count}")
    device = torch.device(f"npu:{local_rank}")
    torch.npu.set_device(device)  # type: ignore[attr-defined]
    return DeviceRuntime("npu", local_rank, device, precision)


def seed_everything(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if hasattr(torch, "npu"):
        torch.npu.manual_seed_all(seed)  # type: ignore[attr-defined]


def device_evidence(runtime: DeviceRuntime) -> dict[str, Any]:
    evidence: dict[str, Any] = {
        "kind": runtime.kind,
        "index": runtime.index,
        "device": str(runtime.device),
        "precision": runtime.precision,
        "torch_version": torch.__version__,
    }
    if runtime.kind == "npu":
        torch_npu = importlib.import_module("torch_npu")
        evidence.update(
            {
                "torch_npu_version": getattr(torch_npu, "__version__", "unknown"),
                "device_count": int(torch.npu.device_count()),  # type: ignore[attr-defined]
                "device_name": str(torch.npu.get_device_name(runtime.index)),  # type: ignore[attr-defined]
            }
        )
    return evidence
