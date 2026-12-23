#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform


def version(name: str):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def parse_args():
    parser = argparse.ArgumentParser(description="Validate the TorchNPU environment and required ops")
    parser.add_argument("--all-devices", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    return parser.parse_args()


def check_one_device(torch, torch_npu, index: int) -> dict:
    from types import SimpleNamespace

    from ascend_bench.model import CrystalGraphRegressor
    from ascend_bench.optim import build_optimizer

    device = torch.device(f"npu:{index}")
    torch.npu.set_device(device)
    bf16_supported = bool(
        hasattr(torch.npu, "is_bf16_supported") and torch.npu.is_bf16_supported()
    )
    precision = "bf16" if bf16_supported else "fp16"
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    try:
        x = torch.randn(32, 16, device=device, requires_grad=True)
        index_tensor = torch.arange(32, device=device) % 8
        with torch_npu.npu.amp.autocast(dtype=dtype):
            output = torch.zeros(8, 16, device=device).index_add(0, index_tensor, x)
            loss = output.square().mean()
        loss.backward()

        # One real model step for every optimizer catches unsupported optimizer
        # state updates in addition to the graph aggregation kernel.
        center = torch.arange(8, device=device, dtype=torch.long).repeat_interleave(2)
        neighbor = (center + 1) % 8
        graph = SimpleNamespace(
            z=torch.tensor([6, 8, 14, 8, 13, 8, 12, 8], device=device),
            edge_index=torch.stack((center, neighbor)),
            edge_attr=torch.randn(16, 5, device=device),
            batch=torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], device=device),
            num_graphs=2,
        )
        optimizer_checks = {}
        for name, lr in [("adamw", 1.0e-3), ("nadamw", 1.0e-3), ("nag", 1.0e-2), ("sgdm", 1.0e-2)]:
            model = CrystalGraphRegressor(edge_dim=5, hidden_dim=16, num_layers=1).to(device)
            optimizer = build_optimizer(name, model, lr=lr, weight_decay=1.0e-5)
            optimizer.zero_grad(set_to_none=True)
            with torch_npu.npu.amp.autocast(dtype=dtype):
                prediction = model(graph)
                model_loss = prediction.float().square().mean()
            model_loss.backward()
            optimizer.step()
            optimizer_checks[name] = "ok"
        torch.npu.synchronize()
        return {
            "device": index,
            "name": torch.npu.get_device_name(index),
            "precision": precision,
            "native_index_add_forward_backward": "ok",
            "optimizer_model_steps": optimizer_checks,
        }
    except Exception as error:
        return {
            "device": index,
            "name": torch.npu.get_device_name(index),
            "precision": precision,
            "native_index_add_forward_backward": "failed",
            "error": repr(error),
        }


def main() -> None:
    args = parse_args()
    report = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            name: version(name)
            for name in ["torch", "torch-npu", "torch-geometric", "matbench", "pymatgen"]
        },
    }
    missing = [name for name, value in report["packages"].items() if value is None]
    if missing:
        report["missing_packages"] = missing

    try:
        import torch
        import torch_npu
    except ImportError as error:
        report["npu"] = {"available": False, "error": repr(error)}
        print(json.dumps(report, indent=2, ensure_ascii=False))
        raise SystemExit(0 if args.allow_cpu else 1)

    try:
        from torch_npu.utils import get_cann_version

        report["cann"] = str(get_cann_version())
    except (ImportError, AttributeError, RuntimeError):
        report["cann"] = None

    available = bool(torch.npu.is_available())
    count = int(torch.npu.device_count()) if available else 0
    report["npu"] = {
        "available": available,
        "device_count": count,
        "bf16_supported": bool(
            hasattr(torch.npu, "is_bf16_supported") and torch.npu.is_bf16_supported()
        )
        if available
        else None,
    }
    if available:
        indices = range(count) if args.all_devices else range(min(1, count))
        report["operator_checks"] = [check_one_device(torch, torch_npu, i) for i in indices]
    print(json.dumps(report, indent=2, ensure_ascii=False))

    failed = missing or not available or any(
        row["native_index_add_forward_backward"] != "ok"
        for row in report.get("operator_checks", [])
    )
    if failed and not args.allow_cpu:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
