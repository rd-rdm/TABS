"""Historical target-setting learning-rate schedules."""

from __future__ import annotations

import math
import torch


class ClampedCosineAnnealingLR(torch.optim.lr_scheduler.CosineAnnealingLR):
    """Historical cosine arithmetic before T_max; never restarts beyond it."""

    def get_lr(self):
        if self.last_epoch >= self.T_max:
            return [self.eta_min for _ in self.base_lrs]
        return super().get_lr()

    def _get_closed_form_lr(self):
        if self.last_epoch >= self.T_max:
            return [self.eta_min for _ in self.base_lrs]
        return super()._get_closed_form_lr()


def build_cosine_warmup(
    optimizer: torch.optim.Optimizer,
    *,
    total_steps: int,
    warmup_steps: int,
    clamp_after_end: bool = False,
    min_lr_ratio: float = 0.0,
) -> torch.optim.lr_scheduler.SequentialLR:
    if total_steps <= 0 or not 0 < warmup_steps < total_steps:
        raise ValueError("cosine schedule requires 0 < warmup_steps < total_steps")
    if isinstance(min_lr_ratio, bool) or not isinstance(min_lr_ratio, (int, float)) or not math.isfinite(min_lr_ratio) or not 0 <= min_lr_ratio <= 1:
        raise ValueError("cosine min_lr_ratio must be finite and in [0, 1]")
    peaks = [float(group['lr']) for group in optimizer.param_groups]
    if min_lr_ratio and (not clamp_after_end or len(set(peaks)) != 1):
        raise ValueError("positive cosine floor requires clamping and equal group peaks")
    eta_min = peaks[0] * min_lr_ratio
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=1e-10,
        end_factor=1.0,
        total_iters=warmup_steps,
    )
    cosine_type = ClampedCosineAnnealingLR if clamp_after_end else torch.optim.lr_scheduler.CosineAnnealingLR
    cosine = cosine_type(
        optimizer, T_max=max(total_steps - warmup_steps, 1), eta_min=eta_min
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps]
    )


def linear_warmup_polynomial_factor(
    step: int,
    *,
    total_steps: int,
    warmup_steps: int,
    decay_steps_factor: float,
    end_factor: float,
) -> float:
    if step < 0 or total_steps <= 0 or not 0 < warmup_steps < total_steps:
        raise ValueError("invalid schedule step counts")
    if not 0 < decay_steps_factor <= 1 or not 0 <= end_factor <= 1:
        raise ValueError("invalid polynomial schedule factors")
    if step < warmup_steps:
        return step / warmup_steps
    transition_steps = int(
        (total_steps - warmup_steps) * decay_steps_factor
    )
    if transition_steps <= 0:
        return end_factor
    decay_step = min(step - warmup_steps, transition_steps)
    return 1.0 + (end_factor - 1.0) * decay_step / transition_steps


def build_linear_warmup_polynomial(
    optimizer: torch.optim.Optimizer,
    *,
    total_steps: int,
    warmup_steps: int,
    decay_steps_factor: float,
    end_factor: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: linear_warmup_polynomial_factor(
            step,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            decay_steps_factor=decay_steps_factor,
            end_factor=end_factor,
        ),
    )
