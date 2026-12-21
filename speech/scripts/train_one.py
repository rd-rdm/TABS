#!/usr/bin/env python3
"""Run exactly one optimizer/seed slot under torchrun or plain Python."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from conformer_benchmark.runner.run_one import RunRequest, run_one


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", type=Path, default=ROOT / "configs" / "workload.yaml")
    parser.add_argument(
        "--protocol", type=Path, default=ROOT / "configs" / "formal_protocol.yaml"
    )
    parser.add_argument("--runtime", type=Path, default=ROOT / "configs" / "runtime.yaml")
    parser.add_argument("--optimizer-config", type=Path, required=True)
    parser.add_argument("--data-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--mode", choices=("smoke", "formal"), default="smoke")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument('--disable-step-limit', action='store_true')
    parser.add_argument('--resume-manifest', type=Path)
    parser.add_argument('--stop-policy', choices=('plateau', 'legacy'), default='plateau')
    parser.add_argument('--plateau-min-delta', type=float, default=0.0005)
    parser.add_argument('--plateau-patience', type=int, default=6)
    parser.add_argument("--max-training-seconds", type=float)
    parser.add_argument("--eval-period-seconds", type=float)
    parser.add_argument("--eval-max-batches", type=int)
    parser.add_argument("--environment-manifest", type=Path)
    parser.add_argument("--model-signature-manifest", type=Path)
    parser.add_argument("--hardware-manifest", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_one(
        RunRequest(
            workload_path=args.workload.resolve(),
            protocol_path=args.protocol.resolve(),
            runtime_path=args.runtime.resolve(),
            optimizer_path=args.optimizer_config.resolve(),
            data_manifest_path=args.data_manifest.resolve(),
            output_dir=args.output_dir.resolve(),
            seed=args.seed,
            mode=args.mode,
            max_steps=args.max_steps,
            disable_step_limit=args.disable_step_limit,
            resume_manifest=args.resume_manifest,
            stop_policy=args.stop_policy,
            plateau_min_delta=args.plateau_min_delta,
            plateau_patience=args.plateau_patience,
            max_training_seconds=args.max_training_seconds,
            eval_period_seconds=args.eval_period_seconds,
            eval_max_batches=args.eval_max_batches,
            environment_manifest=args.environment_manifest,
            model_signature_manifest=args.model_signature_manifest,
            hardware_manifest=args.hardware_manifest,
        )
    )
    if result is not None:
        print(json.dumps(result, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()
