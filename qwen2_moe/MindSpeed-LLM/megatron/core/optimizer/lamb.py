from typing import Callable, Iterable, Optional

import torch
from torch.optim.optimizer import Optimizer

from .. import parallel_state


def _get_lamb_tp_group(param: torch.Tensor):
    if not getattr(param, "tensor_model_parallel", False):
        return None
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return None

    if getattr(param, "allreduce", True) is False:
        group = parallel_state.get_expert_tensor_parallel_group(check_initialized=False)
    else:
        group = parallel_state.get_tensor_model_parallel_group(check_initialized=False)
    if group is None or torch.distributed.get_world_size(group=group) <= 1:
        return None
    return group


def _lamb_norm_sq(tensor: torch.Tensor, metadata_param: torch.Tensor) -> torch.Tensor:
    """Return full logical-parameter squared norms, one value per grouped expert."""
    num_local_experts = int(getattr(metadata_param, "num_local_experts", 0))
    expert_inner_shape = getattr(metadata_param, "expert_inner_shape", None)
    if num_local_experts > 1 and expert_inner_shape is not None:
        logical_tensor = tensor.reshape(num_local_experts, *expert_inner_shape)
        norm_sq = logical_tensor.float().square().sum(dim=(1, 2))
    else:
        norm_sq = tensor.float().square().sum().reshape(1)

    tp_group = _get_lamb_tp_group(metadata_param)
    if tp_group is not None:
        torch.distributed.all_reduce(norm_sq, group=tp_group)
    return norm_sq


def compute_lamb_trust_ratio(
    param: torch.Tensor,
    update: torch.Tensor,
    metadata_param: Optional[torch.Tensor] = None,
    clamp_value: float = 0.0,
    adam: bool = False,
    exclude_1d: bool = True,
    one_d_lr_multiplier: float = 1.0,
) -> torch.Tensor:
    """Compute trust ratios over complete TP tensors and logical grouped experts."""
    metadata_param = param if metadata_param is None else metadata_param
    if adam:
        return torch.ones((), dtype=update.dtype, device=update.device)
    if exclude_1d and metadata_param.ndim <= 1:
        return torch.full(
            (), one_d_lr_multiplier, dtype=update.dtype, device=update.device
        )

    weight_norm = _lamb_norm_sq(param, metadata_param).sqrt()
    update_norm = _lamb_norm_sq(update, metadata_param).sqrt()
    if clamp_value > 0.0:
        weight_norm.clamp_(max=clamp_value)
    trust_ratio = torch.where(
        (weight_norm > 0.0) & (update_norm > 0.0),
        weight_norm / update_norm,
        torch.ones_like(weight_norm),
    )

    if trust_ratio.numel() == 1:
        return trust_ratio.reshape(())
    expert_inner_shape = tuple(int(dim) for dim in metadata_param.expert_inner_shape)
    logical_shape = (trust_ratio.numel(), *expert_inner_shape)
    return trust_ratio.reshape(-1, 1, 1).expand(logical_shape).reshape(update.shape)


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
        exclude_1d: bool = True,
        one_d_lr_multiplier: float = 1.0,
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
        if one_d_lr_multiplier <= 0.0:
            raise ValueError(
                f"Invalid 1D learning-rate multiplier: {one_d_lr_multiplier}"
            )

        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        self.clamp_value = clamp_value
        self.adam = adam
        self.debias = debias
        self.exclude_1d = exclude_1d
        self.one_d_lr_multiplier = one_d_lr_multiplier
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
                    exp_avg_hat = exp_avg / (1.0 - beta1**step_value)
                    exp_avg_sq_hat = exp_avg_sq / (1.0 - beta2**step_value)
                    adam_step = exp_avg_hat / exp_avg_sq_hat.sqrt().add(group["eps"])
                else:
                    adam_step = exp_avg / exp_avg_sq.sqrt().add(group["eps"])
                if group["weight_decay"] != 0.0:
                    adam_step.add_(p, alpha=group["weight_decay"])

                trust_ratio = compute_lamb_trust_ratio(
                    p,
                    adam_step,
                    clamp_value=self.clamp_value,
                    adam=self.adam,
                    exclude_1d=self.exclude_1d,
                    one_d_lr_multiplier=self.one_d_lr_multiplier,
                )
                p.add_(adam_step * trust_ratio, alpha=-group["lr"])

        return loss
