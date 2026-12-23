"""Model, runtime, scheduling and input identity for CodeParrot training."""

from __future__ import annotations
import contextlib
import copy
import importlib.metadata
import math
import os
import platform
import random
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Iterator
import numpy as np
import torch
from torch.utils.data import Sampler
from transformers import AutoConfig, GPT2LMHeadModel
import transformers
from .reporting import load_json, sha256_file
from .sampler import DeterministicDistributedSampler, sample_id_digest

EXPECTED_PARAMETERS = 111_008_256
PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Runtime:
    mode: str
    device_type: str
    device: torch.device
    rank: int
    local_rank: int
    world_size: int
    distributed: bool


class ListSampler(Sampler[int]):
    def __init__(self, values: list[int]) -> None:
        self.values = values

    def __iter__(self) -> Iterator[int]:
        return iter(self.values)

    def __len__(self) -> int:
        return len(self.values)


class TrainingSequenceSampler(Sampler[int]):
    """Lazily emit a fixed amount of training work from a persisted cursor."""

    def __init__(
        self,
        *,
        dataset_size: int,
        count: int,
        rank: int,
        world_size: int,
        seed: int,
        epoch: int,
        cursor: int,
        fingerprint: str,
    ) -> None:
        self.dataset_size = dataset_size
        self.count = count
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.epoch = epoch
        self.cursor = cursor
        self.fingerprint = fingerprint

    def __iter__(self) -> Iterator[int]:
        remaining = self.count
        epoch = self.epoch
        cursor = self.cursor
        while remaining:
            sampler = DeterministicDistributedSampler(
                self.dataset_size,
                rank=self.rank,
                world_size=self.world_size,
                seed=self.seed,
                epoch=epoch,
                cursor=cursor,
                fingerprint=self.fingerprint,
            )
            available = sampler.local_size - cursor
            take = min(available, remaining)
            for position in range(cursor, cursor + take):
                yield sampler.sample_at(position)
            remaining -= take
            cursor += take
            if cursor == sampler.local_size:
                epoch += 1
                cursor = 0

    def __len__(self) -> int:
        return self.count


def initialize_runtime(mode: str) -> Runtime:
    if mode == "cpu":
        return Runtime(mode, "cpu", torch.device("cpu"), 0, 0, 1, False)
    import torch_npu  # noqa: F401 - activates torch.npu

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if mode == "ddp":
        torch.npu.set_device(f"npu:{local_rank}")
        torch.distributed.init_process_group(
            backend="hccl", timeout=timedelta(seconds=600)
        )
        return Runtime(
            mode,
            "npu",
            torch.device(f"npu:{local_rank}"),
            torch.distributed.get_rank(),
            local_rank,
            torch.distributed.get_world_size(),
            True,
        )
    if mode != "npu":
        raise ValueError(f"unsupported mode: {mode}")
    torch.npu.set_device("npu:0")
    return Runtime(mode, "npu", torch.device("npu:0"), 0, 0, 1, False)


def synchronize(runtime: Runtime) -> None:
    if runtime.device_type == "npu":
        torch.npu.synchronize(runtime.device)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if hasattr(torch, "npu"):
        torch.npu.manual_seed_all(seed)


def project_path(value):
    path = Path(value).expanduser()
    return (PROJECT_ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def load_normalized_config(path: Path, overrides=None) -> dict[str, Any]:
    config = copy.deepcopy(load_json(path))
    if config.get("schema_version") != 1:
        raise ValueError("unsupported training config schema")
    for section in (
        "data",
        "model",
        "optimizer",
        "training",
        "validation",
        "checkpoint",
    ):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"training config section missing: {section}")
    for section, entries in (overrides or {}).items():
        config[section].update({k: v for k, v in entries.items() if v is not None})
    data = config["data"]
    for name in ("input_dir", "manifest", "tokenizer_dir", "verification_report"):
        data[name] = str(project_path(data[name]))
    config["model"]["config_path"] = str(project_path(config["model"]["config_path"]))
    training = config["training"]
    for key in (
        "seed",
        "micro_batch_size",
        "gradient_accumulation_steps",
        "max_steps",
        "checkpoint_every",
        "amp_growth_interval",
    ):
        if not isinstance(training[key], int) or training[key] <= 0:
            raise ValueError(f"training.{key} must be a positive integer")
    if data["context_length"] != 1024:
        raise ValueError("context_length must be 1024")
    if training["precision"] not in {"fp32", "fp16"}:
        raise ValueError("precision must be fp32 or fp16")
    if not isinstance(data["num_workers"], int) or data["num_workers"] < 0:
        raise ValueError("data.num_workers must be a nonnegative integer")
    for section, key in (
        ("validation", "every"),
        ("validation", "subset_contexts"),
        ("checkpoint", "keep_recent"),
    ):
        if not isinstance(config[section][key], int) or config[section][key] <= 0:
            raise ValueError(f"{section}.{key} must be a positive integer")
    if not config["model"].get("npu_attention_fp32"):
        raise ValueError("the NPU FP32 attention policy must remain enabled")
    opt = config["optimizer"]
    if opt["name"] not in {"adamw", "lamb", "muon", "signsgd"}:
        raise ValueError("unknown optimizer")
    for key in ("learning_rate", "eps", "gradient_clip"):
        if not math.isfinite(float(opt[key])) or float(opt[key]) <= 0:
            raise ValueError(f"optimizer.{key} must be finite and positive")
    if not 0 <= opt["min_learning_rate"] <= opt["learning_rate"]:
        raise ValueError(
            "minimum learning rate must lie between zero and learning rate"
        )
    if not isinstance(opt["warmup_steps"], int) or opt["warmup_steps"] < 0:
        raise ValueError("warmup steps must be a nonnegative integer")
    if (
        not math.isfinite(float(training["amp_init_scale"]))
        or training["amp_init_scale"] <= 0
    ):
        raise ValueError("AMP scale must be finite and positive")
    return config


def build_lineage(
    config_path: Path,
    config: dict[str, Any],
    script_path: Path,
) -> dict[str, Any]:
    data = config["data"]
    model = config["model"]
    model_source = Path(model["config_path"])
    model_config_path = (
        model_source / "config.json" if model_source.is_dir() else model_source
    )
    paths = {
        "data_manifest": Path(data["manifest"]),
        "verification_report": Path(data["verification_report"]),
        "tokenizer_manifest": Path(data["tokenizer_dir"]) / "artifact_manifest.json",
        "model_config": model_config_path,
        "training_config_source": config_path,
        "training_script": script_path,
        "engine": Path(__file__),
        "data_code": Path(__file__).with_name("data.py"),
        "sampler_code": Path(__file__).with_name("sampler.py"),
        "checkpoint_code": Path(__file__).with_name("checkpoint.py"),
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"lineage files missing: {missing}")
    lineage = {
        name: {"file": str(path), "sha256": sha256_file(path)}
        for name, path in paths.items()
    }
    verification = load_json(paths["verification_report"])
    if verification.get("status") != "completed":
        raise ValueError("pretokenization verification is not completed")
    if lineage["data_manifest"]["sha256"] != verification.get(
        "dataset_manifest_sha256"
    ):
        raise ValueError("data manifest differs from verification report")
    data_manifest = load_json(paths["data_manifest"])
    if lineage["tokenizer_manifest"]["sha256"] != data_manifest.get(
        "tokenizer", {}
    ).get("artifact_manifest_sha256"):
        raise ValueError("tokenizer manifest differs from tokenized data lineage")
    artifact = load_json(paths["tokenizer_manifest"])
    for name, info in artifact["files"].items():
        path = Path(data["tokenizer_dir"]) / name
        if path.stat().st_size != info["bytes"] or sha256_file(path) != info["sha256"]:
            raise ValueError(f"tokenizer input changed: {name}")
    # Hash the shared data once, on rank zero, against the verified manifest.
    if int(os.environ.get("RANK", "0")) == 0:
        for shard in data_manifest["output_shards"]:
            for kind in ("bin", "idx"):
                info = shard[kind]
                path = Path(data["input_dir"]) / info["file"]
                if (
                    path.stat().st_size != info["bytes"]
                    or sha256_file(path) != info["sha256"]
                ):
                    raise ValueError(f"tokenized input changed: {path}")
    from .reporting import canonical_json_sha256

    lineage["training_code"] = {
        p.name: sha256_file(p) for p in sorted(Path(__file__).parent.glob("*.py"))
    }
    lineage["runtime"] = runtime_versions()
    lineage["effective_config_sha256"] = canonical_json_sha256(config)
    return lineage


def build_model(
    config: dict[str, Any], seed: int
) -> tuple[GPT2LMHeadModel, dict[str, Any]]:
    source = config["model"]["config_path"]
    model_config = AutoConfig.from_pretrained(source, local_files_only=True)
    model_config.vocab_size = 32768
    model_config.n_layer = 12
    model_config.n_head = 12
    model_config.n_embd = 768
    model_config.n_positions = 1024
    model_config.n_ctx = 1024
    model_config.bos_token_id = 0
    model_config.eos_token_id = 0
    model_config.pad_token_id = None
    model_config.use_cache = False
    model_config.tie_word_embeddings = True
    seed_everything(seed)
    model = GPT2LMHeadModel(model_config)
    attention_fp32 = config["model"].get("npu_attention_fp32", False)
    if not isinstance(attention_fp32, bool):
        raise ValueError("model.npu_attention_fp32 must be boolean")
    if attention_fp32:
        from .npu_attention import install_npu_attention_fp32

        install_npu_attention_fp32(model)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    if parameters != EXPECTED_PARAMETERS:
        raise ValueError(f"model parameters {parameters} != {EXPECTED_PARAMETERS}")
    normalized = model_config.to_dict()
    if attention_fp32:
        normalized["npu_attention_fp32"] = True
    return model, normalized


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    config: dict[str, Any],
) -> torch.optim.lr_scheduler.LambdaLR:
    training = config["training"]
    optimizer_config = config["optimizer"]
    total_steps = int(training["max_steps"])
    warmup_steps = int(optimizer_config["warmup_steps"])
    minimum_ratio = float(optimizer_config["min_learning_rate"]) / float(
        optimizer_config["learning_rate"]
    )

    def multiplier(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return max((step + 1) / warmup_steps, 1.0 / warmup_steps)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return minimum_ratio + (1.0 - minimum_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def _amp_components(runtime: Runtime, precision: str) -> tuple[Any, Any]:
    enabled = runtime.device_type == "npu" and precision == "fp16"
    if enabled:
        import torch_npu

        return (
            lambda: torch_npu.npu.amp.autocast(enabled=True, dtype=torch.float16),
            torch_npu.npu.amp.GradScaler(enabled=True),
        )
    return (lambda: contextlib.nullcontext(), None)


def _all_reduce_value(
    runtime: Runtime,
    value: float,
    operation: Any = None,
) -> float:
    tensor = torch.tensor(float(value), dtype=torch.float32, device=runtime.device)
    if runtime.distributed:
        torch.distributed.all_reduce(
            tensor,
            op=operation or torch.distributed.ReduceOp.SUM,
        )
    return float(tensor.item())


def _global_sample_summary(runtime: Runtime, local_ids: list[int]) -> dict[str, Any]:
    tensor = torch.tensor(local_ids, dtype=torch.int64, device=runtime.device)
    if runtime.distributed:
        gathered = [torch.empty_like(tensor) for _ in range(runtime.world_size)]
        torch.distributed.all_gather(gathered, tensor)
        rank_values = [
            [int(item) for item in rank_tensor.cpu().tolist()]
            for rank_tensor in gathered
        ]
    else:
        rank_values = [local_ids]
    values = [item for rank_items in rank_values for item in rank_items]
    return {
        "global_digest": sample_id_digest(values),
        "rank_digests": [sample_id_digest(rank_items) for rank_items in rank_values],
        "rank_counts": [len(rank_items) for rank_items in rank_values],
        "global_count": len(values),
        "unique_count": len(set(values)),
        "duplicate_count": len(values) - len(set(values)),
    }


def runtime_versions() -> dict[str, str]:
    def distribution(name: str) -> str:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return "not_installed"

    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torch_npu": distribution("torch-npu"),
        "transformers": str(transformers.__version__),
        "numpy": str(np.__version__),
    }


def _memory_by_rank(runtime: Runtime) -> list[dict[str, int]]:
    if runtime.device_type == "npu":
        local = torch.tensor(
            [
                torch.npu.memory_allocated(runtime.device),
                torch.npu.memory_reserved(runtime.device),
                torch.npu.max_memory_allocated(runtime.device),
            ],
            dtype=torch.int64,
            device=runtime.device,
        )
    else:
        local = torch.zeros(3, dtype=torch.int64, device=runtime.device)
    if runtime.distributed:
        gathered = [torch.empty_like(local) for _ in range(runtime.world_size)]
        torch.distributed.all_gather(gathered, local)
    else:
        gathered = [local]
    return [
        {
            "rank": rank,
            "allocated_bytes": int(value[0].item()),
            "reserved_bytes": int(value[1].item()),
            "peak_allocated_bytes": int(value[2].item()),
        }
        for rank, value in enumerate(gathered)
    ]


def _advance_position(
    dataset_size: int,
    *,
    config: dict[str, Any],
    fingerprint: str,
    runtime: Runtime,
    epoch: int,
    cursor: int,
    count: int,
) -> tuple[int, int]:
    remaining = count
    while remaining:
        sampler = DeterministicDistributedSampler(
            dataset_size,
            rank=runtime.rank,
            world_size=runtime.world_size,
            seed=int(config["training"]["seed"]),
            epoch=epoch,
            cursor=cursor,
            fingerprint=fingerprint,
        )
        available = sampler.local_size - cursor
        take = min(available, remaining)
        cursor += take
        remaining -= take
        if cursor == sampler.local_size:
            epoch += 1
            cursor = 0
    return epoch, cursor
