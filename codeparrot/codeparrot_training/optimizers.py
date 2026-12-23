"""Unfused FP32 optimizers compatible with torch 2.1 and torch_npu.

Muon operates on logical (output, input) matrices, including GPT-2 Conv1D.
SignSGD applies sign after ordinary DDP averaging, without momentum/compression.
"""

from __future__ import annotations
import math
from typing import Any
import torch
from transformers.pytorch_utils import Conv1D


def gradient(p):
    if p.grad is not None and p.grad.is_sparse:
        raise RuntimeError("sparse gradients are not supported")
    return p.grad


def adam_direction(state, p, g, group):
    if not state:
        state.update(
            step=0, exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p)
        )
    state["step"] += 1
    step = state["step"]
    b1, b2 = group["betas"]
    m, v = state["exp_avg"], state["exp_avg_sq"]
    m.mul_(b1).add_(g, alpha=1 - b1)
    v.mul_(b2).addcmul_(g, g, value=1 - b2)
    return (m / (1 - b1**step)) / ((v / (1 - b2**step)).sqrt() + group["eps"])


class LAMB(torch.optim.Optimizer):
    """Bias-corrected LAMB: weight decay is inside the trust-ratio direction."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.95), eps=1e-6):
        super().__init__(
            params,
            dict(lr=lr, betas=betas, eps=eps, weight_decay=0.0, layer_adaptation=True),
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                g = gradient(p)
                if g is None:
                    continue
                direction = adam_direction(self.state[p], p, g, group)
                direction.add_(p, alpha=group["weight_decay"])
                if group["layer_adaptation"]:
                    wn, un = p.norm(), direction.norm()
                    denominator = torch.where(un > 0, un, torch.ones_like(un))
                    ratio = torch.where(
                        (wn > 0) & (un > 0), wn / denominator, torch.ones_like(wn)
                    )
                    direction.mul_(ratio)
                p.add_(direction, alpha=-group["lr"])
        return loss


class SignSGD(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-4):
        super().__init__(params, dict(lr=lr, weight_decay=0.0))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                g = gradient(p)
                if g is not None:
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                    p.add_(g.sign(), alpha=-group["lr"])
        return loss


def zeropower_newton_schulz(matrix, steps=5):
    """FP32 quintic approximation of the polar factor; not an exact SVD."""
    if matrix.ndim != 2:
        raise ValueError("Muon requires a matrix")
    x = matrix.float()
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        a = x @ x.T
        b = -4.7750 * a + 2.0315 * (a @ a)
        x = 3.4445 * x + b @ x
    return x.T if transposed else x


class MuonAdamW(torch.optim.Optimizer):
    """Single state_dict/AMP step for Muon and auxiliary AdamW groups."""

    def __init__(self, params, lr=0.02, momentum=0.95, betas=(0.9, 0.95), eps=1e-8):
        super().__init__(
            params,
            dict(
                lr=lr,
                momentum=momentum,
                betas=betas,
                eps=eps,
                weight_decay=0.0,
                algorithm="adamw",
                transpose=False,
            ),
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                g = gradient(p)
                if g is None:
                    continue
                state = self.state[p]
                if group["algorithm"] == "muon":
                    if not state:
                        state["momentum_buffer"] = torch.zeros_like(p)
                    beta = group["momentum"]
                    state["momentum_buffer"].lerp_(g, 1 - beta)
                    direction = g.lerp(state["momentum_buffer"], beta)
                    if group["transpose"]:
                        direction = direction.T
                    rows, cols = direction.shape
                    direction = zeropower_newton_schulz(direction)
                    direction = direction * math.sqrt(max(1.0, rows / cols))
                    if group["transpose"]:
                        direction = direction.T
                else:
                    direction = adam_direction(state, p, g, group)
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(direction, alpha=-group["lr"])
        return loss


def build_optimizer(model, config):
    cfg = config["optimizer"]
    name = cfg.get("name", "adamw").lower()
    if name not in {"adamw", "lamb", "muon", "signsgd"}:
        raise ValueError(f"unknown optimizer: {name}")
    lr = float(cfg["learning_rate"])
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("learning rate must be finite and positive")
    modules = dict(model.named_modules())
    groups, seen = {}, set()
    for param_name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        module = modules.get(param_name.rsplit(".", 1)[0])
        decay = p.ndim >= 2 and not param_name.endswith(".bias")
        use_muon = (
            name == "muon"
            and p.ndim == 2
            and isinstance(module, (Conv1D, torch.nn.Linear))
            and param_name.startswith("transformer.h.")
        )
        transpose = use_muon and isinstance(module, Conv1D)
        algorithm = "muon" if use_muon else ("adamw" if name == "muon" else name)
        key = algorithm, decay, transpose
        if key not in groups:
            groups[key] = dict(
                params=[],
                param_names=[],
                algorithm=algorithm,
                weight_decay=float(cfg["weight_decay"]) if decay else 0.0,
                layer_adaptation=decay,
                transpose=transpose,
                lr=float(cfg.get("auxiliary_learning_rate", 5e-4))
                if name == "muon" and not use_muon
                else lr,
            )
        groups[key]["params"].append(p)
        groups[key]["param_names"].append(param_name)
    kwargs = dict(
        lr=lr,
        betas=tuple(cfg.get("betas", (0.9, 0.95))),
        eps=float(cfg.get("eps", 1e-6 if name == "lamb" else 1e-8)),
    )
    values = list(groups.values())
    if name == "adamw":
        return torch.optim.AdamW(values, **kwargs)
    if name == "lamb":
        return LAMB(values, **kwargs)
    if name == "muon":
        return MuonAdamW(values, momentum=float(cfg.get("momentum", 0.95)), **kwargs)
    return SignSGD(values, lr=lr)


def parameter_group_manifest(optimizer) -> list[dict[str, Any]]:
    return [
        {
            "names": list(g["param_names"]),
            "algorithm": g["algorithm"],
            "parameters": sum(p.numel() for p in g["params"]),
            "weight_decay": g["weight_decay"],
            "initial_lr": g.get("initial_lr", g["lr"]),
            "transpose": g.get("transpose", False),
            "layer_adaptation": g.get("layer_adaptation", False),
        }
        for g in optimizer.param_groups
    ]
