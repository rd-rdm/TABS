#!/usr/bin/env python3
"""Run one synthetic Conformer-CTC update on one NPU for one optimizer."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import math
from pathlib import Path
import platform
import traceback

import torch

from conformer_benchmark.config import load_optimizer, load_workload
from conformer_benchmark.evaluation.decoder import greedy_decode
from conformer_benchmark.model.conformer import build_historical_model
from conformer_benchmark.optim.factory import build_optimizer, model_dropout_overrides
from conformer_benchmark.reproducibility import sha256_file, write_json_exclusive
from conformer_benchmark.runner.train import train_step
from conformer_benchmark.runtime.checkpoint import load_checkpoint, save_checkpoint
from conformer_benchmark.runtime.device import (
    device_evidence,
    resolve_device,
    seed_everything,
)
from conformer_benchmark.runtime.versions import detect_cann_version


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--optimizer-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workload", type=Path, default=ROOT / "configs" / "workload.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local-rank", type=int, default=0)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp32")
    parser.add_argument("--input-samples", type=int, default=16_000)
    parser.add_argument("--expected-python", default="3.12")
    parser.add_argument("--expected-torch", default="2.10.0")
    parser.add_argument("--expected-torch-npu", default="2.10.0.post2")
    parser.add_argument("--expected-cann", default="9.0.1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.steps < 2:
        raise ValueError("--steps must be at least 2 so zero-LR warmup step 0 is covered")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    observation_path = output_dir / "optimizer_npu_smoke.json"

    try:
        import torch_npu

        workload = load_workload(args.workload.resolve())
        optimizer_config = load_optimizer(args.optimizer_config.resolve())
        seed_everything(args.seed)
        runtime = resolve_device(
            "npu", local_rank=args.local_rank, precision=args.precision
        )
        dropout_rate, aux_dropout_rate = model_dropout_overrides(optimizer_config)
        model = build_historical_model(
            workload.model,
            vocab_size=workload.tokenizer.vocab_size,
            seed=args.seed,
            dropout_rate=dropout_rate,
            aux_dropout_rate=aux_dropout_rate,
            initialization_input_samples=args.input_samples,
        ).to(runtime.device)
        optimizer_bundle = build_optimizer(
            optimizer_config,
            model.parameters(),
            target_steps=workload.target_setting_step_hint,
            allow_unfrozen=True,
        )
        scaler = runtime.make_grad_scaler()

        wave = torch.randn(2, args.input_samples)
        input_paddings = torch.zeros_like(wave)
        targets = torch.tensor([[1, 2, 3], [4, 5, 0]], dtype=torch.float32)
        target_paddings = torch.tensor(
            [[0, 0, 0], [0, 0, 1]], dtype=torch.float32
        )
        probe_before = model.lin.weight.detach().cpu().clone()
        step_results = []
        for _ in range(args.steps):
            step_results.append(
                train_step(
                    model=model,
                    batch={
                        "inputs": (wave, input_paddings),
                        "targets": (targets, target_paddings),
                    },
                    optimizer_bundle=optimizer_bundle,
                    runtime=runtime,
                    scaler=scaler,
                    blank_id=workload.tokenizer.blank_id,
                )
            )
        runtime.synchronize()
        probe_after = model.lin.weight.detach().cpu()
        parameter_changed = not torch.equal(probe_before, probe_after)
        parameter_finite = bool(torch.isfinite(probe_after).all().item())

        model.eval()
        with torch.no_grad():
            logits, logit_paddings = model(
                wave.to(runtime.device), input_paddings.to(runtime.device)
            )
        runtime.synchronize()
        logits_finite = bool(torch.isfinite(logits).all().item())
        decoded = greedy_decode(logits, logit_paddings, blank_id=workload.tokenizer.blank_id)

        checkpoint_path, checkpoint_sha256 = save_checkpoint(
            output_dir / "checkpoints",
            global_step=args.steps,
            payload={
                "schema_version": 1,
                "global_step": args.steps,
                "optimizer_name": optimizer_config.name,
                "model": model.state_dict(),
                "optimizer": optimizer_bundle.optimizer.state_dict(),
                "scheduler": optimizer_bundle.scheduler.state_dict(),
                "scaler": None if scaler is None else scaler.state_dict(),
            },
        )
        restored = load_checkpoint(
            checkpoint_path, expected_sha256=checkpoint_sha256
        )
        checkpoint_verified = (
            restored.get("global_step") == args.steps
            and restored.get("optimizer_name") == optimizer_config.name
        )
        step_losses_finite = all(math.isfinite(item.loss) for item in step_results)

        cann_version = detect_cann_version()
        versions_match_formal = (
            platform.python_version().startswith(args.expected_python + ".")
            and torch.__version__.split("+")[0] == args.expected_torch
            and getattr(torch_npu, "__version__", "") == args.expected_torch_npu
            and cann_version.lower() == args.expected_cann.lower()
        )
        checks = {
            "parameter_changed": parameter_changed,
            "parameter_finite": parameter_finite,
            "logits_finite": logits_finite,
            "checkpoint_verified": checkpoint_verified,
            "step_losses_finite": step_losses_finite,
            "decoded_batch_size": len(decoded),
            "versions_match_formal": versions_match_formal,
        }
        passed = (
            parameter_changed
            and parameter_finite
            and logits_finite
            and checkpoint_verified
            and step_losses_finite
            and len(decoded) == 2
        )
        payload = {
            "schema_version": 1,
            "kind": "single_npu_optimizer_smoke",
            "status": "passed" if passed else "failed",
            "formal_eligible": False,
            "optimizer": optimizer_config.name,
            "optimizer_freeze_status": optimizer_config.freeze_status,
            "seed": args.seed,
            "precision": args.precision,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_npu": getattr(torch_npu, "__version__", "unknown"),
            "cann_version": cann_version,
            "device": device_evidence(runtime),
            "step": asdict(step_results[-1]),
            "steps": [asdict(item) for item in step_results],
            "logits_shape": list(logits.shape),
            "decoded_lengths": [len(tokens) for tokens in decoded],
            "checkpoint": {
                "path": checkpoint_path.relative_to(output_dir).as_posix(),
                "sha256": checkpoint_sha256,
            },
            "checks": checks,
            "bindings": {
                "workload_sha256": sha256_file(args.workload.resolve()),
                "optimizer_sha256": sha256_file(args.optimizer_config.resolve()),
            },
            "notes": (
                "Synthetic engineering smoke only. It never opens a formal gate, "
                "including when all version checks happen to match."
            ),
        }
        write_json_exclusive(observation_path, payload)
        if not passed:
            raise RuntimeError("one or more optimizer NPU smoke checks failed")
        print(observation_path)
    except Exception as exc:
        if not observation_path.exists():
            write_json_exclusive(
                observation_path,
                {
                    "schema_version": 1,
                    "kind": "single_npu_optimizer_smoke",
                    "status": "failed",
                    "formal_eligible": False,
                    "optimizer_config": str(args.optimizer_config.resolve()),
                    "seed": args.seed,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                },
            )
        raise


if __name__ == "__main__":
    main()
