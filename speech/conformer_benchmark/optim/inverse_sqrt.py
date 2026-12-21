"""Opt-in Conformer-style schedule; original schedules remain unchanged."""
from __future__ import annotations

import torch
from .inverse_sqrt_math import inverse_sqrt_factor

SCHEDULE_NAME = 'linear_warmup_inverse_sqrt'


class InverseSqrtWarmupLR(torch.optim.lr_scheduler.LRScheduler):
    """At initialization, lr belongs to update 1; call step after each update."""

    def __init__(self, optimizer, warmup_steps=10000, last_epoch=-1):
        inverse_sqrt_factor(1, warmup_steps)
        self.warmup_steps = warmup_steps
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self):
        factor = inverse_sqrt_factor(self.last_epoch + 1, self.warmup_steps)
        return [peak * factor for peak in self.base_lrs]


def uses_inverse_sqrt(values) -> bool:
    return values.get('scheduler') == SCHEDULE_NAME


def build_inverse_sqrt(optimizer, values):
    warmup = values.get('warmup_steps')
    if type(warmup) is not int or warmup != 10000:
        raise ValueError('this approved candidate requires exactly 10000 warmup updates')
    if 'scheduler_target_steps' in values or 'clamp_cosine_after_end' in values:
        raise ValueError('inverse-square-root schedule has no cosine endpoint or clamp')
    return InverseSqrtWarmupLR(optimizer, warmup_steps=warmup)
