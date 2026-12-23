#!/usr/bin/env python3
"""Prepare an isolated single-node VLM pretraining experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-run", type=Path, required=True)
    parser.add_argument("--output-run", type=Path, required=True)
    parser.add_argument("--train-manifest-dir", type=Path, required=True)
    parser.add_argument("--validation-manifest-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("mini", "full"), required=True)
    parser.add_argument("--global-batch-size", type=int, required=True)
    parser.add_argument("--sequence-length", type=int, required=True)
    parser.add_argument("--train-manifests", type=int, default=32)
    parser.add_argument("--validation-manifests", type=int, default=4)
    parser.add_argument("--overfit-samples", type=int, default=64)
    parser.add_argument("--world-size", type=int, default=8)
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: dict) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=True)
        handle.write("\n")


def select_manifests(source: Path, destination: Path, count: int) -> list[str]:
    files = sorted(source.glob("*.jsonl"))
    if len(files) < count:
        raise RuntimeError(f"need {count} manifests in {source}, found {len(files)}")
    destination.mkdir(parents=True)
    selected = files[:count]
    for path in selected:
        target = destination / path.name
        target.symlink_to(path)
    return [str(path) for path in selected]


def build_overfit_subset(
    source: Path,
    train_destination: Path,
    validation_destination: Path,
    sample_count: int,
    world_size: int,
) -> tuple[list[str], list[str]]:
    if sample_count <= 0 or sample_count % world_size:
        raise ValueError("overfit sample count must be positive and divisible by world size")

    rows: list[str] = []
    sources: list[str] = []
    for path in sorted(source.glob("*.jsonl")):
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                json.loads(line)
                rows.append(line if line.endswith("\n") else line + "\n")
                sources.append(str(path))
                if len(rows) == sample_count:
                    break
        if len(rows) == sample_count:
            break
    if len(rows) != sample_count:
        raise RuntimeError(f"need {sample_count} samples in {source}, found {len(rows)}")

    train_destination.mkdir(parents=True)
    validation_destination.mkdir(parents=True)
    train_files: list[str] = []
    validation_files: list[str] = []
    for rank in range(world_size):
        rank_rows = rows[rank::world_size]
        train_path = train_destination / f"{rank:06d}_fixed_overfit.jsonl"
        validation_path = validation_destination / f"{rank:06d}_fixed_overfit.jsonl"
        train_path.write_text("".join(rank_rows), encoding="utf-8")
        validation_path.write_text("".join(rank_rows), encoding="utf-8")
        train_files.append(str(train_path))
        validation_files.append(str(validation_path))

    source_manifest = train_destination.parent / "overfit_sources.json"
    write_json(
        source_manifest,
        {
            "sample_count": sample_count,
            "world_size": world_size,
            "source_manifests": sorted(set(sources)),
        },
    )
    return train_files, validation_files


def configure_mini_model(model: dict) -> None:
    vision = model["image_encoder"]["vision_encoder"]
    vision.update(
        {
            "num_layers": 4,
            "hidden_size": 512,
            "ffn_hidden_size": 2048,
            "llm_hidden_size": 512,
            "num_attention_heads": 8,
            "num_query_groups": 8,
            "kv_channels": 64,
        }
    )

    projector = model["image_encoder"]["vision_projector"]
    projector.update(
        {
            "input_size": 512,
            "hidden_size": 512,
            "ffn_hidden_size": 2048,
        }
    )

    decoder = model["text_decoder"]
    decoder.update(
        {
            "num_layers": 8,
            "num_layer_list": [8],
            "hidden_size": 512,
            "ffn_hidden_size": 2048,
            "num_attention_heads": 8,
            "num_query_groups": 2,
            "max_position_embeddings": 4096,
            "rope_scaling_original_max_position_embeddings": 4096,
        }
    )


def configure_data(
    data: dict,
    output_run: Path,
    train_glob: str,
    validation_glob: str,
    sequence_length: int,
    mode: str,
) -> None:
    train = data["dataset_param"]
    validation = data["validation_dataset_param"]
    train["basic_parameters"].update(
        {
            "dataset": train_glob,
            "cache_dir": str(output_run / "cache" / "train"),
            "cutoff_len": sequence_length,
            "overwrite_cache": False,
        }
    )
    validation["basic_parameters"].update(
        {
            "dataset": validation_glob,
            "cache_dir": str(output_run / "cache" / "validation"),
            "cutoff_len": sequence_length,
            "overwrite_cache": False,
        }
    )
    if mode == "mini":
        train["preprocess_parameters"]["image_resolution"] = 224
        validation["preprocess_parameters"]["image_resolution"] = 224


def main() -> None:
    args = parse_args()
    if args.output_run.exists():
        raise RuntimeError(f"output run already exists: {args.output_run}")
    if args.global_batch_size <= 0 or args.sequence_length <= 0:
        raise ValueError("batch size and sequence length must be positive")
    if args.world_size <= 0:
        raise ValueError("world size must be positive")

    base_config = args.base_run / "config"
    model = load_json(base_config / "model_qwen2vl2b_full.json")
    data = load_json(base_config / "data_qwen2vl2b_formal.json")

    args.output_run.mkdir(parents=True)
    config_dir = args.output_run / "config"
    logs_dir = args.output_run / "logs"
    checkpoints_dir = args.output_run / "checkpoints"
    train_subset = args.output_run / "manifests" / "train"
    validation_subset = args.output_run / "manifests" / "validation"
    for path in (config_dir, logs_dir, checkpoints_dir):
        path.mkdir()

    if args.mode == "mini":
        selected_train, selected_validation = build_overfit_subset(
            args.train_manifest_dir,
            train_subset,
            validation_subset,
            args.overfit_samples,
            args.world_size,
        )
        dataset_profile = f"fixed_{args.overfit_samples}_sample_overfit"
    else:
        selected_train = select_manifests(
            args.train_manifest_dir, train_subset, args.train_manifests
        )
        selected_validation = select_manifests(
            args.validation_manifest_dir,
            validation_subset,
            args.validation_manifests,
        )
        dataset_profile = "manifest_subset"

    model["full_pretrain"] = True
    model["image_encoder"]["vision_encoder"]["freeze"] = False
    model["image_encoder"]["vision_projector"]["freeze"] = False
    if args.mode == "mini":
        configure_mini_model(model)
    model["text_decoder"]["seq_length"] = args.sequence_length
    model["text_decoder"]["global_batch_size"] = args.global_batch_size
    model["text_decoder"]["micro_batch_size"] = 1

    configure_data(
        data,
        args.output_run,
        str(train_subset / "*.jsonl"),
        str(validation_subset / "*.jsonl"),
        args.sequence_length,
        args.mode,
    )

    write_json(config_dir / "model_qwen2vl2b_full.json", model)
    write_json(config_dir / "data_qwen2vl2b_formal.json", data)
    write_json(
        args.output_run / "experiment_manifest.json",
        {
            "mode": args.mode,
            "global_batch_size": args.global_batch_size,
            "sequence_length": args.sequence_length,
            "train_manifests": selected_train,
            "validation_manifests": selected_validation,
            "initialization": "random" if args.mode == "mini" else "qwen2vl_release",
            "dataset_profile": dataset_profile,
        },
    )
    print(f"prepared {args.output_run}")


if __name__ == "__main__":
    main()
