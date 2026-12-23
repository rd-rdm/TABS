from __future__ import annotations

import contextlib
import importlib.metadata
import os
import platform
import random
from pathlib import Path

import numpy as np
import torch

try:
    import torch_npu
except ImportError:  # CPU development and static checks remain possible.
    torch_npu = None


def npu_bf16_supported() -> bool:
    return bool(
        torch_npu is not None
        and hasattr(torch.npu, "is_bf16_supported")
        and torch.npu.is_bf16_supported()
    )


def resolve_device(specification: str) -> torch.device:
    specification = specification.lower()
    if specification == "auto":
        if torch_npu is not None and torch.npu.is_available():
            specification = "npu:0"
        elif torch.cuda.is_available():
            specification = "cuda:0"
        else:
            specification = "cpu"
    if specification.startswith("npu"):
        if torch_npu is None or not torch.npu.is_available():
            raise RuntimeError("NPU requested, but torch_npu/NPU is unavailable")
        torch.npu.set_device(specification)
    return torch.device(specification)


def resolve_precision(requested: str, device: torch.device) -> str:
    if requested != "auto":
        if device.type == "cpu" and requested != "fp32":
            raise ValueError("CPU runs support fp32 only in this benchmark")
        if device.type == "npu" and requested == "bf16" and not npu_bf16_supported():
            raise ValueError("BF16 was requested, but this NPU/TorchNPU pair does not support it")
        return requested
    if device.type == "npu":
        return "bf16" if npu_bf16_supported() else "fp16"
    if device.type == "cuda":
        return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    return "fp32"


def autocast_context(device: torch.device, precision: str):
    if precision == "fp32":
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    if device.type == "npu":
        return torch_npu.npu.amp.autocast(dtype=dtype)
    return torch.autocast(device_type=device.type, dtype=dtype)


def make_grad_scaler(device: torch.device, precision: str):
    if precision != "fp16":
        return None
    if device.type == "npu":
        return torch_npu.npu.amp.GradScaler()
    if device.type == "cuda":
        return torch.cuda.amp.GradScaler()
    return None


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch_npu is not None and torch.npu.is_available():
        torch.npu.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def synchronize(device: torch.device) -> None:
    if device.type == "npu":
        torch.npu.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_peak_memory(device: torch.device) -> None:
    if device.type == "npu":
        torch.npu.reset_peak_memory_stats()
    elif device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def peak_memory_gib(device: torch.device) -> float | None:
    if device.type == "npu":
        return float(torch.npu.max_memory_allocated()) / 2**30
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device)) / 2**30
    return None


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _cann_version() -> str | None:
    if torch_npu is None:
        return None
    try:
        from torch_npu.utils import get_cann_version

        return str(get_cann_version())
    except (ImportError, AttributeError, RuntimeError):
        return None


def environment_snapshot(device: torch.device, precision: str) -> dict:
    device_name = platform.processor() or "CPU"
    if device.type == "npu":
        try:
            device_name = torch.npu.get_device_name(device.index or 0)
        except Exception:
            device_name = "Ascend NPU"
    elif device.type == "cuda":
        device_name = torch.cuda.get_device_name(device)
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_npu": _package_version("torch-npu"),
        "cann": _cann_version(),
        "torch_geometric": _package_version("torch-geometric"),
        "matbench": _package_version("matbench"),
        "pymatgen": _package_version("pymatgen"),
        "device": str(device),
        "device_name": device_name,
        "physical_device_id": os.getenv("BENCH_PHYSICAL_DEVICE_ID"),
        "precision": precision,
    }


def cpu_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}


def ensure_parent(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
