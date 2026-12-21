#!/usr/bin/env python3
"""Prepare one reproducible mini Qwen2-VL stage without fused-op dependencies."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--formal-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--global-batch-size", type=int, default=8)
    parser.add_argument("--sequence-length", type=int, default=256)
    parser.add_argument("--image-resolution", type=int, default=224)
    parser.add_argument("--overfit-samples", type=int, default=64)
    parser.add_argument("--train-manifests", type=int, default=32)
    parser.add_argument("--validation-manifests", type=int, default=8)
    parser.add_argument(
        "--model-scale", choices=("mini", "qwen2vl2b"), default="mini"
    )
    parser.add_argument(
        "--use-custom-fsdp", choices=(0, 1), type=int, default=1
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prepare = args.formal_root / "assets" / "prepare_vlm_initial_run.py"
    snapshot_prepare = Path(__file__).with_name("prepare_vlm_initial_run.py")
    if snapshot_prepare.is_file():
        prepare = snapshot_prepare
    command = [
        "/mnt/liuyx_data/miniconda/envs/cosmos3/bin/python",
        str(prepare),
        "--base-run",
        str(args.formal_root / "runs" / "formal_full_adamw_5b_v1"),
        "--output-run",
        str(args.run_root),
        "--train-manifest-dir",
        str(args.dataset_root / "manifests" / "train"),
        "--validation-manifest-dir",
        str(args.dataset_root / "manifests" / "validation_runtime32"),
        "--mode",
        "mini" if args.model_scale == "mini" else "full",
        "--global-batch-size",
        str(args.global_batch_size),
        "--sequence-length",
        str(args.sequence_length),
        "--overfit-samples",
        str(args.overfit_samples),
        "--train-manifests",
        str(args.train_manifests),
        "--validation-manifests",
        str(args.validation_manifests),
        "--world-size",
        "8",
    ]
    subprocess.run(command, check=True)

    data_path = args.run_root / "config" / "data_qwen2vl2b_formal.json"
    with data_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    dataloader_workers = (
        0
        if args.model_scale == "mini" and args.overfit_samples <= 64
        else 2
    )
    data["dataloader_param"]["num_workers"] = dataloader_workers
    data["dataset_param"]["preprocess_parameters"]["image_resolution"] = (
        args.image_resolution
    )
    if "validation_dataloader_param" in data:
        data["validation_dataloader_param"]["num_workers"] = dataloader_workers
    if "validation_dataset_param" in data:
        data["validation_dataset_param"]["preprocess_parameters"][
            "image_resolution"
        ] = args.image_resolution

    formal_suite = os.environ.get("VLM_FORMAL_SUITE")
    if formal_suite:
        suite = Path(formal_suite)
        if not (suite / "READY.json").is_file():
            raise RuntimeError("formal suite has not passed preparation")
        seed = int(os.environ["TRAIN_SEED"])
        data["dataset_param"]["basic_parameters"]["dataset"] = str(
            suite / "data" / f"seed_{seed}" / "train" / "*.jsonl"
        )
        data["validation_dataset_param"]["basic_parameters"]["dataset"] = str(
            suite / "data" / "validation" / "*.jsonl"
        )
        data["dataloader_param"]["seed"] = seed
        data["validation_dataloader_param"]["seed"] = 4242
        data["validation_dataloader_param"]["num_workers"] = 0

    with data_path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=True)
        handle.write("\n")

    model_path = args.run_root / "config" / "model_qwen2vl2b_full.json"
    with model_path.open("r", encoding="utf-8") as handle:
        model = json.load(handle)

    decoder = model["text_decoder"]
    decoder["use_fused_rmsnorm"] = False
    decoder["use_fused_rotary_pos_emb"] = False
    decoder["use_fused_swiglu"] = False
    # Custom FSDP cannot observe Qwen2-VL's shared-weight backward edge, while
    # replicated DDP should retain the standard tied-embedding architecture.
    decoder["untie_embeddings_and_output_weights"] = bool(args.use_custom_fsdp)
    model["image_encoder"]["vision_encoder"]["use_fused_rotary_pos_emb"] = False

    with model_path.open("w", encoding="utf-8") as handle:
        json.dump(model, handle, indent=2, ensure_ascii=True)
        handle.write("\n")

    manifest_path = args.run_root / "experiment_manifest.json"
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    manifest.update(
        {
            "pipeline": (
                "qwen2vl_initial_pretraining_fsdp3"
                if args.use_custom_fsdp
                else "qwen2vl_initial_pretraining_replicated"
            ),
            "model_scale": args.model_scale,
            "fsdp_strategy": (
                "optim_grads_params" if args.use_custom_fsdp else "replicated"
            ),
            "imagenet_root": "/mnt/liuyx_data/ImageNet_imagefolder",
            "overfit_samples": args.overfit_samples,
            "image_resolution": args.image_resolution,
            "train_manifest_count": args.train_manifests,
            "validation_manifest_count": args.validation_manifests,
            "dataloader_workers": dataloader_workers,
            "checkpoint_handoff": "model_only_finetune",
        }
    )
    if formal_suite:
        manifest.update(
            initialization="pinned_c4_iteration_20000_model_only",
            formal_protocol=str(Path(formal_suite) / "protocol.json"),
            training_seed=int(os.environ["TRAIN_SEED"]),
            fixed_validation=True,
        )
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
