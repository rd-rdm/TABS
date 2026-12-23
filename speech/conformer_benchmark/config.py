"""Strict, immutable configuration loading for formal benchmark runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import yaml


class ConfigError(ValueError):
    """Raised when a benchmark configuration violates its contract."""


def _mapping(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{where} must be a mapping")
    return value


def _strict_keys(
    value: Mapping[str, Any], *, required: set[str], optional: set[str], where: str
) -> None:
    keys = set(value)
    missing = required - keys
    unknown = keys - required - optional
    if missing:
        raise ConfigError(f"{where} missing fields: {sorted(missing)}")
    if unknown:
        raise ConfigError(f"{where} has unknown fields: {sorted(unknown)}")


def _positive_int(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"{where} must be a positive integer")
    return value


def _probability(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{where} must be a number")
    result = float(value)
    if not 0.0 <= result <= 1.0:
        raise ConfigError(f"{where} must be between 0 and 1")
    return result


def _read_yaml(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read {config_path}: {exc}") from exc
    return _mapping(raw, str(config_path))


@dataclass(frozen=True)
class Targets:
    validation_wer: float
    test_wer: float


@dataclass(frozen=True)
class SplitSpec:
    names: tuple[str, ...]
    raw_examples: int
    effective_examples: int


@dataclass(frozen=True)
class FilteringConfig:
    max_audio_samples: int
    max_transcript_characters: int
    max_target_tokens: int
    truncate: bool


@dataclass(frozen=True)
class TokenizerConfig:
    kind: str
    vocab_size: int
    training_split: str
    max_corpus_characters: int
    add_bos: bool
    add_eos: bool
    reverse: bool
    blank_id: int


@dataclass(frozen=True)
class ModelConfig:
    encoder_dim: int
    num_attention_heads: int
    num_encoder_layers: int
    convolution_kernel_size: int
    feed_forward_expansion_factor: int
    attention_dropout_rate: float
    attention_residual_dropout_rate: float
    conv_residual_dropout_rate: float
    feed_forward_dropout_rate: float
    feed_forward_residual_dropout_rate: float
    input_dropout_rate: float
    batch_norm_momentum: float
    batch_norm_epsilon: float
    use_specaug: bool
    initialization: str
    loss: str
    decoder: str


@dataclass(frozen=True)
class WorkloadConfig:
    schema_version: int
    name: str
    source_snapshot: str
    sample_rate_hz: int
    global_batch_size: int
    step_hint: int
    target_setting_step_hint: int
    max_runtime_sec: int
    eval_period_sec: int
    targets: Targets
    splits: Mapping[str, SplitSpec]
    filtering: FilteringConfig
    tokenizer: TokenizerConfig
    model: ModelConfig


@dataclass(frozen=True)
class ProtocolConfig:
    schema_version: int
    mode: str
    status: str
    optimizer_order: tuple[str, ...]
    seeds: tuple[int, ...]
    nodes: tuple[str, ...]
    processes_per_node: int
    world_size: int
    runs_per_optimizer: int
    execution: str
    run_order: str
    median_rank: int
    failure_time_value: str
    require_unique_frozen_optimizer_config: bool
    require_clean_formal_output_directory: bool
    require_data_manifest_match: bool
    require_environment_manifest_match: bool
    require_model_signature_match: bool
    require_hardware_gate: bool
    hardware_claim_to_verify: str
    scored_time_excludes_evaluation: bool


@dataclass(frozen=True)
class OptimizerConfig:
    name: str
    freeze_status: str
    values: Mapping[str, Any]

    @property
    def is_frozen(self) -> bool:
        return self.freeze_status == "frozen"


def _parse_split(raw: Any, where: str) -> SplitSpec:
    data = _mapping(raw, where)
    _strict_keys(
        data,
        required={"names", "raw_examples", "effective_examples"},
        optional=set(),
        where=where,
    )
    names = data["names"]
    if not isinstance(names, list) or not names or not all(isinstance(x, str) for x in names):
        raise ConfigError(f"{where}.names must be a non-empty list of strings")
    raw_examples = _positive_int(data["raw_examples"], f"{where}.raw_examples")
    effective = _positive_int(data["effective_examples"], f"{where}.effective_examples")
    if effective > raw_examples:
        raise ConfigError(f"{where}.effective_examples cannot exceed raw_examples")
    return SplitSpec(tuple(names), raw_examples, effective)


def load_workload(path: str | Path) -> WorkloadConfig:
    raw = _read_yaml(path)
    required = {
        "schema_version",
        "name",
        "source_snapshot",
        "sample_rate_hz",
        "global_batch_size",
        "step_hint",
        "target_setting_step_hint",
        "max_runtime_sec",
        "eval_period_sec",
        "targets",
        "splits",
        "filtering",
        "tokenizer",
        "model",
    }
    _strict_keys(raw, required=required, optional=set(), where="workload")

    targets_raw = _mapping(raw["targets"], "workload.targets")
    _strict_keys(
        targets_raw,
        required={"validation_wer", "test_wer"},
        optional=set(),
        where="workload.targets",
    )
    targets = Targets(
        _probability(targets_raw["validation_wer"], "validation_wer"),
        _probability(targets_raw["test_wer"], "test_wer"),
    )

    splits_raw = _mapping(raw["splits"], "workload.splits")
    if set(splits_raw) != {"train", "validation", "test"}:
        raise ConfigError("workload.splits must contain only train, validation and test")
    splits = MappingProxyType(
        {name: _parse_split(value, f"workload.splits.{name}") for name, value in splits_raw.items()}
    )

    filtering_raw = _mapping(raw["filtering"], "workload.filtering")
    filtering_fields = {
        "max_audio_samples",
        "max_transcript_characters",
        "max_target_tokens",
        "truncate",
    }
    _strict_keys(filtering_raw, required=filtering_fields, optional=set(), where="workload.filtering")
    if not isinstance(filtering_raw["truncate"], bool):
        raise ConfigError("workload.filtering.truncate must be boolean")
    filtering = FilteringConfig(
        _positive_int(filtering_raw["max_audio_samples"], "max_audio_samples"),
        _positive_int(filtering_raw["max_transcript_characters"], "max_transcript_characters"),
        _positive_int(filtering_raw["max_target_tokens"], "max_target_tokens"),
        filtering_raw["truncate"],
    )

    tokenizer_raw = _mapping(raw["tokenizer"], "workload.tokenizer")
    tokenizer_fields = {
        "kind",
        "vocab_size",
        "training_split",
        "max_corpus_characters",
        "add_bos",
        "add_eos",
        "reverse",
        "blank_id",
    }
    _strict_keys(tokenizer_raw, required=tokenizer_fields, optional=set(), where="workload.tokenizer")
    for flag in ("add_bos", "add_eos", "reverse"):
        if not isinstance(tokenizer_raw[flag], bool):
            raise ConfigError(f"workload.tokenizer.{flag} must be boolean")
    tokenizer = TokenizerConfig(
        str(tokenizer_raw["kind"]),
        _positive_int(tokenizer_raw["vocab_size"], "vocab_size"),
        str(tokenizer_raw["training_split"]),
        _positive_int(tokenizer_raw["max_corpus_characters"], "max_corpus_characters"),
        tokenizer_raw["add_bos"],
        tokenizer_raw["add_eos"],
        tokenizer_raw["reverse"],
        int(tokenizer_raw["blank_id"]),
    )

    model_raw = _mapping(raw["model"], "workload.model")
    model_fields = set(ModelConfig.__dataclass_fields__)
    _strict_keys(model_raw, required=model_fields, optional=set(), where="workload.model")
    for flag in ("use_specaug",):
        if not isinstance(model_raw[flag], bool):
            raise ConfigError(f"workload.model.{flag} must be boolean")
    model = ModelConfig(
        encoder_dim=_positive_int(model_raw["encoder_dim"], "encoder_dim"),
        num_attention_heads=_positive_int(model_raw["num_attention_heads"], "num_attention_heads"),
        num_encoder_layers=_positive_int(model_raw["num_encoder_layers"], "num_encoder_layers"),
        convolution_kernel_size=_positive_int(model_raw["convolution_kernel_size"], "convolution_kernel_size"),
        feed_forward_expansion_factor=_positive_int(model_raw["feed_forward_expansion_factor"], "feed_forward_expansion_factor"),
        attention_dropout_rate=_probability(model_raw["attention_dropout_rate"], "attention_dropout_rate"),
        attention_residual_dropout_rate=_probability(model_raw["attention_residual_dropout_rate"], "attention_residual_dropout_rate"),
        conv_residual_dropout_rate=_probability(model_raw["conv_residual_dropout_rate"], "conv_residual_dropout_rate"),
        feed_forward_dropout_rate=_probability(model_raw["feed_forward_dropout_rate"], "feed_forward_dropout_rate"),
        feed_forward_residual_dropout_rate=_probability(model_raw["feed_forward_residual_dropout_rate"], "feed_forward_residual_dropout_rate"),
        input_dropout_rate=_probability(model_raw["input_dropout_rate"], "input_dropout_rate"),
        batch_norm_momentum=_probability(model_raw["batch_norm_momentum"], "batch_norm_momentum"),
        batch_norm_epsilon=float(model_raw["batch_norm_epsilon"]),
        use_specaug=model_raw["use_specaug"],
        initialization=str(model_raw["initialization"]),
        loss=str(model_raw["loss"]),
        decoder=str(model_raw["decoder"]),
    )
    if model.encoder_dim % model.num_attention_heads:
        raise ConfigError("encoder_dim must be divisible by num_attention_heads")

    return WorkloadConfig(
        schema_version=_positive_int(raw["schema_version"], "schema_version"),
        name=str(raw["name"]),
        source_snapshot=str(raw["source_snapshot"]),
        sample_rate_hz=_positive_int(raw["sample_rate_hz"], "sample_rate_hz"),
        global_batch_size=_positive_int(raw["global_batch_size"], "global_batch_size"),
        step_hint=_positive_int(raw["step_hint"], "step_hint"),
        target_setting_step_hint=_positive_int(raw["target_setting_step_hint"], "target_setting_step_hint"),
        max_runtime_sec=_positive_int(raw["max_runtime_sec"], "max_runtime_sec"),
        eval_period_sec=_positive_int(raw["eval_period_sec"], "eval_period_sec"),
        targets=targets,
        splits=splits,
        filtering=filtering,
        tokenizer=tokenizer,
        model=model,
    )


def load_protocol(path: str | Path) -> ProtocolConfig:
    raw = _read_yaml(path)
    fields = set(ProtocolConfig.__dataclass_fields__)
    _strict_keys(raw, required=fields, optional=set(), where="protocol")
    seeds_raw = raw["seeds"]
    if not isinstance(seeds_raw, list) or len(seeds_raw) != 5:
        raise ConfigError("protocol.seeds must contain exactly five values")
    if not all(isinstance(seed, int) and not isinstance(seed, bool) for seed in seeds_raw):
        raise ConfigError("protocol.seeds must contain integers")
    if len(set(seeds_raw)) != len(seeds_raw):
        raise ConfigError("protocol.seeds must be unique")
    nodes_raw = raw["nodes"]
    if not isinstance(nodes_raw, list) or not nodes_raw or not all(isinstance(x, str) for x in nodes_raw):
        raise ConfigError("protocol.nodes must be a non-empty list of strings")
    optimizer_order = raw["optimizer_order"]
    expected = ["adamw", "nadamw", "nesterov", "heavy_ball"]
    if optimizer_order != expected:
        raise ConfigError(f"protocol.optimizer_order must be {expected}")
    if raw["run_order"] != "first_seed_then_remaining_by_optimizer":
        raise ConfigError(
            "protocol.run_order must be first_seed_then_remaining_by_optimizer"
        )
    processes_per_node = _positive_int(raw["processes_per_node"], "processes_per_node")
    world_size = _positive_int(raw["world_size"], "world_size")
    if world_size != len(nodes_raw) * processes_per_node:
        raise ConfigError("world_size must equal nodes times processes_per_node")
    bool_fields = [name for name in fields if name.startswith("require_")] + [
        "scored_time_excludes_evaluation"
    ]
    for name in bool_fields:
        if not isinstance(raw[name], bool):
            raise ConfigError(f"protocol.{name} must be boolean")
    return ProtocolConfig(
        schema_version=_positive_int(raw["schema_version"], "schema_version"),
        mode=str(raw["mode"]),
        status=str(raw["status"]),
        optimizer_order=tuple(optimizer_order),
        seeds=tuple(seeds_raw),
        nodes=tuple(nodes_raw),
        processes_per_node=processes_per_node,
        world_size=world_size,
        runs_per_optimizer=_positive_int(raw["runs_per_optimizer"], "runs_per_optimizer"),
        execution=str(raw["execution"]),
        run_order=str(raw["run_order"]),
        median_rank=_positive_int(raw["median_rank"], "median_rank"),
        failure_time_value=str(raw["failure_time_value"]),
        require_unique_frozen_optimizer_config=raw["require_unique_frozen_optimizer_config"],
        require_clean_formal_output_directory=raw["require_clean_formal_output_directory"],
        require_data_manifest_match=raw["require_data_manifest_match"],
        require_environment_manifest_match=raw["require_environment_manifest_match"],
        require_model_signature_match=raw["require_model_signature_match"],
        require_hardware_gate=raw["require_hardware_gate"],
        hardware_claim_to_verify=str(raw["hardware_claim_to_verify"]),
        scored_time_excludes_evaluation=raw["scored_time_excludes_evaluation"],
    )


def load_optimizer(path: str | Path) -> OptimizerConfig:
    raw = _read_yaml(path)
    required = {"schema_version", "name", "freeze_status", "implementation", "source_commit", "source_file", "configuration_source", "notes"}
    _strict_keys(
        raw,
        required=required,
        optional={
            "learning_rate",
            "beta1",
            "beta2",
            "epsilon",
            "weight_decay",
            "warmup_steps",
            "warmup_factor",
            "decay_steps_factor",
            "end_factor",
            "scheduler",
            "dropout_rate",
            "aux_dropout_rate",
            "label_smoothing",
            "candidate",
            "scheduler_target_steps",
            "clamp_cosine_after_end",
            "cosine_min_lr_ratio",
            "gradient_clip_norm",
        },
        where="optimizer",
    )
    return OptimizerConfig(
        name=str(raw["name"]),
        freeze_status=str(raw["freeze_status"]),
        values=MappingProxyType(dict(raw)),
    )


def _jsonable(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return {
            name: _jsonable(getattr(value, name))
            for name in value.__dataclass_fields__
        }
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value


def canonical_hash(config: Any) -> str:
    """Return a stable SHA-256 over a config object or raw JSON-compatible value."""

    value = _jsonable(config)
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

