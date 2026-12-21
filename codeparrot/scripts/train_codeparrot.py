#!/usr/bin/env python3
"""Train a randomly initialized CodeParrot model on CPU or Ascend NPU."""

from __future__ import annotations

import argparse
import fcntl
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="new run directory, or the same directory when resuming",
    )
    parser.add_argument("--mode", choices=("cpu", "npu", "ddp"), default="npu")
    parser.add_argument(
        "--resume", default="none", help="none, auto, or a checkpoint directory"
    )
    parser.add_argument(
        "--stop-after-step", type=int, help="save and stop after this absolute step"
    )
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--micro-batch-size", type=int)
    parser.add_argument("--gradient-accumulation-steps", type=int)
    parser.add_argument("--precision", choices=("fp32", "fp16"))
    parser.add_argument(
        "--data-dir", type=Path, help="tokenized directory containing manifest.json"
    )
    parser.add_argument("--verification-report", type=Path)
    parser.add_argument("--tokenizer-dir", type=Path)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--validation-contexts", type=int)
    return parser.parse_args()


def main():
    args = parse_args()
    from codeparrot_training.runtime import load_normalized_config, project_path
    from codeparrot_training.engine import run_training

    if args.mode != "ddp" and int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("torchrun with multiple processes requires --mode ddp")
    if args.mode == "cpu" and args.precision not in (None, "fp32"):
        raise ValueError("CPU training requires FP32")
    config_path = project_path(args.config)
    overrides = {
        "training": {
            "max_steps": args.max_steps,
            "seed": args.seed,
            "micro_batch_size": args.micro_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "precision": "fp32" if args.mode == "cpu" else args.precision,
        },
        "data": {"num_workers": args.workers},
        "validation": {"subset_contexts": args.validation_contexts},
    }
    if args.data_dir is not None:
        overrides["data"].update(
            input_dir=str(args.data_dir), manifest=str(args.data_dir / "manifest.json")
        )
    if args.verification_report is not None:
        overrides["data"]["verification_report"] = str(args.verification_report)
    if args.tokenizer_dir is not None:
        overrides["data"]["tokenizer_dir"] = str(args.tokenizer_dir)
        overrides["model"] = {"config_path": str(args.tokenizer_dir)}
    config = load_normalized_config(config_path, overrides)
    if (
        args.stop_after_step is not None
        and not 0 < args.stop_after_step <= config["training"]["max_steps"]
    ):
        raise ValueError("stop step must be positive and no later than max steps")
    run_dir = project_path(args.run_dir)
    inputs = [
        project_path(config["data"]["input_dir"]),
        project_path(config["data"]["tokenizer_dir"]),
    ]
    if any(
        run_dir == p or p in run_dir.parents or run_dir in p.parents for p in inputs
    ):
        raise ValueError(
            "run directory must be separate from data and tokenizer inputs"
        )
    resume = (
        args.resume
        if args.resume in ("none", "auto")
        else str(project_path(args.resume))
    )
    if (
        resume not in ("none", "auto")
        and Path(resume).parent != run_dir / "checkpoints"
    ):
        raise ValueError("explicit resume must be a checkpoint in this run directory")
    run_dir.mkdir(parents=True, exist_ok=True)
    lock = None
    try:
        if int(os.environ.get("RANK", "0")) == 0:
            lock = (run_dir / ".lock").open("a")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(
                    "another training process owns this run directory"
                ) from None
            if resume == "none" and (
                (run_dir / "report.json").exists()
                or any((run_dir / "checkpoints").glob("*"))
                or (run_dir / "state/metrics.jsonl").exists()
            ):
                raise FileExistsError(
                    "run already exists; use a new --run-dir or --resume auto"
                )
        run_training(
            mode=args.mode,
            config_path=config_path,
            config=config,
            run_id=run_dir.name,
            output_dir=run_dir / "output",
            checkpoint_dir=run_dir / "checkpoints",
            state_dir=run_dir / "state",
            report_path=run_dir / "report.json",
            script_path=Path(__file__).resolve(),
            resume=resume,
            stop_after_step=args.stop_after_step,
        )
    finally:
        if lock is not None:
            lock.close()


if __name__ == "__main__":
    main()
