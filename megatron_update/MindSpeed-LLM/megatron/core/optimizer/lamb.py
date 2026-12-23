import math
from typing import Callable, Iterable, Optional

import torch
from torch.optim.optimizer import Optimizer


class Lamb(Optimizer):
    r"""Implements the LAMB optimizer."""

    state_keys = ["exp_avg", "exp_avg_sq"]

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        betas=(0.9, 0.999),
        eps: float = 1e-6,
        weight_decay: float = 0.0,
        clamp_value: float = 10.0,
        adam: bool = False,
        debias: bool = False,
    ) -> None:
        if lr <= 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if clamp_value < 0.0:
            raise ValueError(f"Invalid clamp value: {clamp_value}")

        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        self.clamp_value = clamp_value
        self.adam = adam
        self.debias = debias
        super().__init__(params, defaults)

    @staticmethod
    def _get_or_create_step(state) -> torch.Tensor:
        step = state.get("step")
        if step is None:
            step = torch.zeros((), dtype=torch.float32)
            state["step"] = step
        elif not torch.is_tensor(step):
            step = torch.tensor(float(step), dtype=torch.float32)
            state["step"] = step
        return step

    @staticmethod
    def _step_as_float(step) -> float:
        if torch.is_tensor(step):
            return float(step.item())
        return float(step)

    @torch.no_grad()
    def step(self, closure: Optional[Callable] = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for p in group["params"]:
                grad = p.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError(
                        "Lamb does not support sparse gradients, please consider SparseAdam instead"
                    )

                state = self.state[p]
                if "exp_avg" not in state:
                    state["exp_avg"] = torch.zeros_like(
                        p, memory_format=torch.preserve_format
                    )
                if "exp_avg_sq" not in state:
                    state["exp_avg_sq"] = torch.zeros_like(
                        p, memory_format=torch.preserve_format
                    )
                step = self._get_or_create_step(state)
                step.add_(1)

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]

                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                if self.debias:
                    step_value = self._step_as_float(step)
                    bias_correction = math.sqrt(1.0 - beta2**step_value)
                    bias_correction /= 1.0 - beta1**step_value
                else:
                    bias_correction = 1.0

                step_size = group["lr"] * bias_correction
                weight_norm = torch.norm(p).clamp(0.0, self.clamp_value)

                adam_step = exp_avg / exp_avg_sq.sqrt().add(group["eps"])
                if group["weight_decay"] != 0.0:
                    adam_step.add_(p, alpha=group["weight_decay"])

                adam_norm = torch.norm(adam_step)
                if weight_norm.item() == 0.0 or adam_norm.item() == 0.0:
                    trust_ratio = 1.0
                else:
                    trust_ratio = float((weight_norm / adam_norm).item())
                if self.adam:
                    trust_ratio = 1.0

                p.add_(adam_step, alpha=-step_size * trust_ratio)

        return loss