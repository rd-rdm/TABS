"""Strict construction of the four benchmark optimizer families."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

import torch

from ..config import OptimizerConfig
from .nadamw import NAdamW
from .schedules import build_cosine_warmup, build_linear_warmup_polynomial
from .inverse_sqrt import build_inverse_sqrt, uses_inverse_sqrt


@dataclass(frozen=True)
class OptimizerBundle:
    name: str
    optimizer: torch.optim.Optimizer
    scheduler: torch.optim.lr_scheduler.LRScheduler
    effective_values: Mapping[str, Any]


def effective_values(config: OptimizerConfig) -> Mapping[str, Any]:
    candidate = config.values.get("candidate")
    return candidate if isinstance(candidate, Mapping) else config.values


def model_dropout_overrides(config: OptimizerConfig) -> tuple[float, float]:
    values = effective_values(config)
    return float(values["dropout_rate"]), float(values["aux_dropout_rate"])


def scheduler_target_steps(config: OptimizerConfig, workload_hint: int) -> int:
    """Optimizer-only override; never modifies the workload or SGD horizons."""
    if "cosine_min_lr_ratio" in config.values and isinstance(config.values.get("candidate"), Mapping):
        raise ValueError("cosine floor must not be hidden outside the effective candidate")
    values = effective_values(config)
    target = values.get("scheduler_target_steps", workload_hint)
    if "cosine_min_lr_ratio" in values and (config.name not in {"nadamw", "adamw"} or uses_inverse_sqrt(values)):
        raise ValueError("cosine floor is opt-in for NadamW/AdamW cosine only")
    clamp = values.get("clamp_cosine_after_end", False)
    if type(target) is not int or target <= 0 or type(clamp) is not bool:
        raise ValueError("invalid optimizer scheduler policy")
    if ("scheduler_target_steps" in values or clamp) and config.name not in {"nadamw", "adamw"}:
        raise ValueError("cosine horizon overrides are limited to NadamW/AdamW")
    if "scheduler_target_steps" in values and not clamp:
        raise ValueError("an extended cosine horizon must clamp after its endpoint")
    return target


def gradient_clip_override(config: OptimizerConfig, runtime_default: float | None) -> float | None:
    values = effective_values(config)
    if "gradient_clip_norm" not in values:
        return runtime_default
    value = values["gradient_clip_norm"]
    if config.name != "nesterov" or isinstance(value, bool) or value != 1.0:
        raise ValueError("only the user-approved Nesterov clip 1.0 override is supported")
    if runtime_default not in (None, 1.0):
        raise ValueError("conflicting runtime and optimizer clipping policies")
    return 1.0


def build_optimizer(
    config: OptimizerConfig,
    parameters: Iterable[torch.nn.Parameter],
    *,
    target_steps: int,
    allow_unfrozen: bool = False,
) -> OptimizerBundle:
    if not config.is_frozen and not allow_unfrozen:
        raise ValueError(
            f"optimizer {config.name} is {config.freeze_status!r}, not frozen"
        )
    values = effective_values(config)
    target_steps = scheduler_target_steps(config, target_steps)
    learning_rate = float(values["learning_rate"])
    beta1 = float(values["beta1"])
    weight_decay = float(values["weight_decay"])

    if config.name == "adamw":
        optimizer: torch.optim.Optimizer = torch.optim.AdamW(
            parameters,
            lr=learning_rate,
            betas=(beta1, float(values["beta2"])),
            eps=float(values.get("epsilon", 1e-8)),
            weight_decay=weight_decay,
        )
        warmup_steps = int(values["warmup_steps"])
        scheduler = build_inverse_sqrt(optimizer, values) if uses_inverse_sqrt(values) else build_cosine_warmup(
            optimizer, total_steps=target_steps, warmup_steps=warmup_steps,
            clamp_after_end=values.get("clamp_cosine_after_end", False),
            min_lr_ratio=values.get("cosine_min_lr_ratio", 0.0),
        )
    elif config.name == "nadamw":
        optimizer = NAdamW(
            parameters,
            lr=learning_rate,
            betas=(beta1, float(values["beta2"])),
            eps=float(values.get("epsilon", 1e-8)),
            weight_decay=weight_decay,
        )
        warmup_steps = int(values["warmup_steps"])
        scheduler = build_inverse_sqrt(optimizer, values) if uses_inverse_sqrt(values) else build_cosine_warmup(
            optimizer, total_steps=target_steps, warmup_steps=warmup_steps,
            clamp_after_end=values.get("clamp_cosine_after_end", False),
            min_lr_ratio=values.get("cosine_min_lr_ratio", 0.0),
        )
    elif config.name in {"nesterov", "heavy_ball"}:
        optimizer = torch.optim.SGD(
            parameters,
            lr=learning_rate,
            momentum=beta1,
            weight_decay=weight_decay,
            nesterov=config.name == "nesterov",
        )
        if uses_inverse_sqrt(values):
            scheduler = build_inverse_sqrt(optimizer, values)
        else:
            warmup_steps = int(float(values["warmup_factor"]) * target_steps)
            scheduler = build_linear_warmup_polynomial(
                optimizer,
                total_steps=target_steps,
                warmup_steps=warmup_steps,
                decay_steps_factor=float(values["decay_steps_factor"]),
                end_factor=float(values["end_factor"]),
            )
    else:
        raise ValueError(f"unsupported optimizer: {config.name}")
    return OptimizerBundle(config.name, optimizer, scheduler, values)
