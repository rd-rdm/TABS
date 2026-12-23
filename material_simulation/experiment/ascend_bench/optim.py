from __future__ import annotations

import inspect
from typing import Iterable

import torch


def _supports(optimizer_class, name: str) -> bool:
    return name in inspect.signature(optimizer_class.__init__).parameters


def _parameter_groups(model: torch.nn.Module, weight_decay: float, key: str) -> list[dict]:
    decay, no_decay = [], []
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        (decay if parameter.ndim >= 2 else no_decay).append(parameter)
    return [
        {"params": decay, key: weight_decay},
        {"params": no_decay, key: 0.0},
    ]


@torch.no_grad()
def _apply_decoupled_decay(parameter_groups: Iterable[dict]) -> None:
    for group in parameter_groups:
        decay = float(group.get("decoupled_weight_decay", 0.0))
        if decay == 0.0:
            continue
        factor = 1.0 - float(group["lr"]) * decay
        for parameter in group["params"]:
            if parameter.grad is not None:
                parameter.mul_(factor)


class NAdamW(torch.optim.NAdam):
    """NAdam with AdamW-style decoupled weight decay for older PyTorch releases."""

    def __init__(self, params, **kwargs):
        kwargs["weight_decay"] = 0.0
        if _supports(torch.optim.NAdam, "foreach"):
            kwargs.setdefault("foreach", False)
        super().__init__(params, **kwargs)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        _apply_decoupled_decay(self.param_groups)
        super().step()
        return loss


class SGDW(torch.optim.SGD):
    """Heavy-ball/NAG with the same decoupled decay convention as AdamW."""

    def __init__(self, params, **kwargs):
        kwargs["weight_decay"] = 0.0
        if _supports(torch.optim.SGD, "foreach"):
            kwargs.setdefault("foreach", False)
        super().__init__(params, **kwargs)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        _apply_decoupled_decay(self.param_groups)
        super().step()
        return loss


def build_optimizer(
    name: str,
    model: torch.nn.Module,
    lr: float,
    weight_decay: float,
    momentum: float = 0.9,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1.0e-8,
) -> torch.optim.Optimizer:
    name = name.lower()
    if name == "adamw":
        kwargs = dict(lr=lr, betas=(beta1, beta2), eps=eps)
        if _supports(torch.optim.AdamW, "foreach"):
            kwargs["foreach"] = False
        groups = _parameter_groups(model, weight_decay, key="weight_decay")
        return torch.optim.AdamW(groups, **kwargs)

    groups = _parameter_groups(model, weight_decay, key="decoupled_weight_decay")
    if name == "nadamw":
        return NAdamW(groups, lr=lr, betas=(beta1, beta2), eps=eps)
    if name in {"sgdm", "heavy_ball"}:
        return SGDW(groups, lr=lr, momentum=momentum, dampening=0.0, nesterov=False)
    if name in {"nag", "nesterov"}:
        return SGDW(groups, lr=lr, momentum=momentum, dampening=0.0, nesterov=momentum > 0)
    raise ValueError(f"Unknown optimizer: {name}")
