"""AlgoPerf 2023 NAdamW, distinct from torch.optim.NAdam."""

from __future__ import annotations

import math
from typing import Iterable

import torch
from torch import Tensor


class NAdamW(torch.optim.Optimizer):
    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"invalid epsilon: {eps}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"invalid beta values: {betas}")
        if weight_decay < 0.0:
            raise ValueError(f"invalid weight decay: {weight_decay}")
        super().__init__(
            params,
            {
                "lr": lr,
                "betas": betas,
                "eps": eps,
                "weight_decay": weight_decay,
            },
        )

    def __setstate__(self, state) -> None:
        super().__setstate__(state)
        for parameter_state in self.state.values():
            if not torch.is_tensor(parameter_state["step"]):
                parameter_state["step"] = torch.tensor(
                    float(parameter_state["step"])
                )

    @torch.no_grad()
    def step(self, closure=None):
        self._cuda_graph_capture_health_check()
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            parameters: list[Tensor] = []
            gradients: list[Tensor] = []
            exp_avgs: list[Tensor] = []
            exp_avg_sqs: list[Tensor] = []
            state_steps: list[Tensor] = []
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                if parameter.grad.is_sparse:
                    raise RuntimeError("NAdamW does not support sparse gradients")
                state = self.state[parameter]
                if not state:
                    state["step"] = torch.tensor(0.0)
                    state["exp_avg"] = torch.zeros_like(
                        parameter, memory_format=torch.preserve_format
                    )
                    state["exp_avg_sq"] = torch.zeros_like(
                        parameter, memory_format=torch.preserve_format
                    )
                parameters.append(parameter)
                gradients.append(parameter.grad)
                exp_avgs.append(state["exp_avg"])
                exp_avg_sqs.append(state["exp_avg_sq"])
                state_steps.append(state["step"])
            nadamw(
                parameters,
                gradients,
                exp_avgs,
                exp_avg_sqs,
                state_steps,
                beta1=group["betas"][0],
                beta2=group["betas"][1],
                lr=group["lr"],
                weight_decay=group["weight_decay"],
                eps=group["eps"],
            )
        return loss


def nadamw(
    params: list[Tensor],
    grads: list[Tensor],
    exp_avgs: list[Tensor],
    exp_avg_sqs: list[Tensor],
    state_steps: list[Tensor],
    *,
    beta1: float,
    beta2: float,
    lr: float,
    weight_decay: float,
    eps: float,
) -> None:
    if not all(isinstance(step, Tensor) for step in state_steps):
        raise RuntimeError("state_steps must contain tensors")
    lengths = {
        len(params),
        len(grads),
        len(exp_avgs),
        len(exp_avg_sqs),
        len(state_steps),
    }
    if len(lengths) != 1:
        raise ValueError("NAdamW parameter and state list lengths differ")

    for parameter, gradient, exp_avg, exp_avg_sq, step_tensor in zip(
        params, grads, exp_avgs, exp_avg_sqs, state_steps
    ):
        step_tensor += 1
        parameter.mul_(1 - lr * weight_decay)
        exp_avg.mul_(beta1).add_(gradient, alpha=1 - beta1)
        exp_avg_sq.mul_(beta2).addcmul_(
            gradient, gradient, value=1 - beta2
        )
        exp_avg.mul_(beta1).add_(gradient, alpha=1 - beta1)
        step = step_tensor.item()
        correction1 = 1 - beta1**step
        correction2_sqrt = math.sqrt(1 - beta2**step)
        denominator = (exp_avg_sq.sqrt() / correction2_sqrt).add_(eps)
        parameter.addcdiv_(exp_avg, denominator, value=-lr / correction1)
        exp_avg.sub_(gradient, alpha=1 - beta1).div_(beta1)
