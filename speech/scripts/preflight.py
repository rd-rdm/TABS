#!/usr/bin/env python3
"""Single-card NPU operator/model preflight and environment observation."""

from __future__ import annotations

import argparse
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import platform

import torch

from conformer_benchmark.config import load_workload
from conformer_benchmark.model.conformer import build_historical_model, parameter_signature
from conformer_benchmark.reproducibility import (
    sha256_file,
    write_json_exclusive,
    write_verified_evidence,
)
from conformer_benchmark.runtime.device import device_evidence, resolve_device
from conformer_benchmark.runtime.config import load_runtime_config
from conformer_benchmark.runtime.environment import environment_checks
from conformer_benchmark.runtime.versions import detect_cann_version


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workload", type=Path, default=ROOT / "configs" / "workload.yaml")
    parser.add_argument("--runtime", type=Path, default=ROOT / "configs" / "runtime.yaml")
    parser.add_argument(
        "--environment-plan",
        type=Path,
        default=ROOT / "provenance" / "formal_environment_plan.json",
    )
    parser.add_argument(
        "--observed-image-id", default=os.environ.get("BENCHMARK_IMAGE_ID", ""),
        help="Image ID inspected by the host launcher, which must also launch by that ID.",
    )
    parser.add_argument("--write-verified-environment", action="store_true")
    parser.add_argument("--write-model-signature", action="store_true")
    args = parser.parse_args()
    plan = json.loads(args.environment_plan.read_text(encoding="utf-8"))
    runtime_config = load_runtime_config(args.runtime)
    if runtime_config.device_kind != "npu" or runtime_config.precision != "fp32":
        raise ValueError("this candidate preflight verifies NPU FP32 runtime configurations only")

    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    import torch_npu

    runtime = resolve_device("npu", local_rank=0, precision="fp32")
    wave = torch.randn(2, 16_000, device=runtime.device)
    spectrum = torch.fft.rfft(wave)
    if not bool(torch.isfinite(spectrum.real).all().item()):
        raise RuntimeError("NPU torch.fft.rfft produced non-finite output")

    workload = load_workload(args.workload)
    model = build_historical_model(
        workload.model,
        vocab_size=workload.tokenizer.vocab_size,
        seed=0,
        initialization_input_samples=16_000,
    )
    signature = parameter_signature(model)
    model.to(runtime.device).eval()
    paddings = torch.zeros_like(wave)
    with torch.no_grad():
        logits, logit_paddings = model(wave, paddings)
    runtime.synchronize()
    if not bool(torch.isfinite(logits).all().item()):
        raise RuntimeError("Conformer forward produced non-finite logits")

    cann_version = detect_cann_version()
    driver_versions = dict(
        line.split("=", 1)
        for line in Path("/usr/local/Ascend/driver/version.info").read_text().splitlines()
        if "=" in line
    )
    payload = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "torch_npu": getattr(torch_npu, "__version__", "unknown"),
        "cann_version": cann_version,
        "driver_version": driver_versions.get("Version", "unknown"),
        "device": device_evidence(runtime),
        "device_names": [
            str(torch.npu.get_device_name(index))
            for index in range(int(torch.npu.device_count()))
        ],
        "container_image_id": args.observed_image_id,
        "python_packages": sorted(
            {f"{item.metadata['Name']}=={item.version}" for item in distributions()}
        ),
        "checks": {
            "rfft_finite": True,
            "conformer_forward_finite": True,
            "logits_shape": list(logits.shape),
            "logit_paddings_shape": list(logit_paddings.shape),
        },
        "bindings": {
            "workload_sha256": sha256_file(args.workload.resolve()),
            "runtime_sha256": sha256_file(args.runtime.resolve()),
            "environment_plan_sha256": sha256_file(args.environment_plan.resolve()),
        },
    }
    identity_checks = environment_checks(payload, plan)
    versions_match = all(identity_checks.values())
    payload["checks"].update(identity_checks)
    payload["checks"]["versions_match"] = versions_match
    write_json_exclusive(
        root / "preflight_observation.json",
        {
            "schema_version": 1,
            "kind": "single_npu_preflight",
            "status": "passed" if versions_match else "version_mismatch",
            "payload": payload,
        },
    )
    if not versions_match:
        failed = [name for name, passed in identity_checks.items() if not passed]
        raise RuntimeError(f"environment identity mismatch: {failed}")
    if args.write_verified_environment:
        write_verified_evidence(
            root / "environment_manifest.json",
            kind="environment_manifest",
            payload=payload,
        )
    if args.write_model_signature:
        write_verified_evidence(
            root / "model_signature_manifest.json",
            kind="model_signature",
            payload={
                "signature_sha256": signature["sha256"],
                "signature": signature,
                "workload_sha256": sha256_file(args.workload.resolve()),
            },
        )


if __name__ == "__main__":
    main()

