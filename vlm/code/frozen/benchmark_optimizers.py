#!/usr/bin/env python3
"""SignSGD and LAMB optimizers for the formal Qwen2-VL benchmark."""

import math
import os

import torch
from torch.optim import Optimizer


def _rank_zero():
    return not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0


def _source_groups(params):
    groups = list(params)
    if groups and not isinstance(groups[0], dict):
        groups = [{"params": groups}]
    return groups


class _AuditedOptimizer(Optimizer):
    audit_name = "optimizer"

    def _initialize_audit(self):
        self._step_count = 0
        self._zero_lr_audit_printed = False
        self._nonzero_lr_audit_printed = False

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self._step_count = max(
            (int(state.get("step", 0)) for state in self.state.values()),
            default=0,
        )
        self._zero_lr_audit_printed = False
        self._nonzero_lr_audit_printed = False

    def _print_decay_audit(self):
        has_nonzero_lr = any(float(group["lr"]) != 0.0 for group in self.param_groups)
        if has_nonzero_lr and self._nonzero_lr_audit_printed:
            return
        if not has_nonzero_lr and self._zero_lr_audit_printed:
            return
        if not _rank_zero():
            self._zero_lr_audit_printed = True
            self._nonzero_lr_audit_printed = True
            return

        values = {
            (
                float(group["lr"]),
                float(group["weight_decay"]),
                float(group["lr"]) * float(group["weight_decay"]),
                float(group.get("lr_mult", 1.0)),
                float(group.get("wd_mult", 1.0)),
            )
            for group in self.param_groups
        }
        summary = "[" + ", ".join(
            f"(lr={lr:.9g}, wd={wd:.9g}, lr_x_wd={product:.9g}, "
            f"lr_mult={lr_mult:.9g}, wd_mult={wd_mult:.9g})"
            for lr, wd, product, lr_mult, wd_mult in sorted(values)
        ) + "]"
        phase = "nonzero_lr" if has_nonzero_lr else "initial_zero_lr"
        print(f"{self.audit_name} decay audit ({phase}): groups={summary}", flush=True)
        if has_nonzero_lr:
            self._nonzero_lr_audit_printed = True
        else:
            self._zero_lr_audit_printed = True


class SignSGD(_AuditedOptimizer):
    """SignSGD with optional momentum and decoupled weight decay."""

    audit_name = "SignSGD"

    def __init__(self, params, lr=1.0e-5, weight_decay=0.01, momentum=0.0, **_ignored):
        momentum = float(os.environ.get("SIGN_MOMENTUM", str(momentum)))
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"SIGN_MOMENTUM must be in [0, 1), got {momentum}")
        groups = _source_groups(params)
        defaults = {"lr": lr, "weight_decay": weight_decay, "momentum": momentum}
        super().__init__(groups, defaults)
        self._initialize_audit()
        if _rank_zero():
            tensors = sum(len(group["params"]) for group in self.param_groups)
            numel = sum(p.numel() for group in self.param_groups for p in group["params"])
            print(
                "SignSGD optimizer audit: "
                f"params={numel:,}/{tensors} tensors, momentum={momentum:g}, "
                f"base_weight_decay={weight_decay:g}",
                flush=True,
            )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._print_decay_audit()
        self._step_count += 1
        for group in self.param_groups:
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            momentum = group["momentum"]
            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is None:
                    continue
                if gradient.is_sparse:
                    raise RuntimeError("SignSGD does not support sparse gradients")
                if weight_decay:
                    parameter.mul_(1.0 - lr * weight_decay)

                state = self.state[parameter]
                state["step"] = self._step_count
                update = gradient
                if momentum:
                    buffer = state.get("momentum_buffer")
                    if buffer is None:
                        buffer = state["momentum_buffer"] = torch.zeros_like(parameter)
                    buffer.lerp_(gradient, 1.0 - momentum)
                    update = buffer
                parameter.add_(update.sign(), alpha=-lr)
        return loss


class Lamb(_AuditedOptimizer):
    """Layer-wise Adaptive Moments optimizer with trust-ratio clipping."""

    audit_name = "LAMB"

    def __init__(self, params, lr=1.0e-5, weight_decay=0.01, **_ignored):
        beta1 = float(os.environ.get("LAMB_BETA1", "0.9"))
        beta2 = float(os.environ.get("LAMB_BETA2", "0.999"))
        eps = float(os.environ.get("LAMB_EPS", "1e-6"))
        trust_clip = float(os.environ.get("LAMB_TRUST_CLIP", "10"))
        bias_correction = os.environ.get("LAMB_BIAS_CORRECTION", "1") == "1"
        if not 0.0 <= beta1 < 1.0 or not 0.0 <= beta2 < 1.0:
            raise ValueError(f"LAMB betas must be in [0, 1), got {(beta1, beta2)}")
        if not math.isfinite(eps) or eps <= 0.0:
            raise ValueError(f"LAMB_EPS must be finite and positive, got {eps}")
        if not math.isfinite(trust_clip) or trust_clip < 1.0:
            raise ValueError(f"LAMB_TRUST_CLIP must be finite and at least 1, got {trust_clip}")

        groups = _source_groups(params)
        defaults = {
            "lr": lr,
            "weight_decay": weight_decay,
            "betas": (beta1, beta2),
            "eps": eps,
            "trust_clip": trust_clip,
            "bias_correction": bias_correction,
        }
        super().__init__(groups, defaults)
        self._initialize_audit()
        if _rank_zero():
            tensors = sum(len(group["params"]) for group in self.param_groups)
            numel = sum(p.numel() for group in self.param_groups for p in group["params"])
            print(
                "LAMB optimizer audit: "
                f"params={numel:,}/{tensors} tensors, betas=({beta1:g},{beta2:g}), "
                f"eps={eps:g}, trust_clip={trust_clip:g}, "
                f"bias_correction={bias_correction}, base_weight_decay={weight_decay:g}",
                flush=True,
            )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._print_decay_audit()
        self._step_count += 1
        for group in self.param_groups:
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            beta1, beta2 = group["betas"]
            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is None:
                    continue
                if gradient.is_sparse:
                    raise RuntimeError("LAMB does not support sparse gradients")

                state = self.state[parameter]
                state["step"] = self._step_count
                exp_avg = state.get("exp_avg")
                exp_avg_sq = state.get("exp_avg_sq")
                if exp_avg is None:
                    exp_avg = state["exp_avg"] = torch.zeros_like(parameter)
                    exp_avg_sq = state["exp_avg_sq"] = torch.zeros_like(parameter)
                exp_avg.lerp_(gradient, 1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(gradient, gradient, value=1.0 - beta2)

                if group["bias_correction"]:
                    correction1 = 1.0 - beta1**self._step_count
                    correction2 = 1.0 - beta2**self._step_count
                    update = exp_avg / correction1
                    denominator = (exp_avg_sq / correction2).sqrt().add_(group["eps"])
                else:
                    update = exp_avg
                    denominator = exp_avg_sq.sqrt().add_(group["eps"])
                update = update / denominator
                if weight_decay:
                    update.add_(parameter, alpha=weight_decay)

                parameter_norm = parameter.norm()
                update_norm = update.norm()
                trust_ratio = torch.where(
                    (parameter_norm > 0) & (update_norm > 0),
                    parameter_norm / update_norm,
                    torch.ones_like(parameter_norm),
                ).clamp_(max=group["trust_clip"])
                update.mul_(trust_ratio)
                parameter.add_(update, alpha=-lr)
        return loss
