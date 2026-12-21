"""Dependency-free, one-based learning-rate schedule contract."""
import math


def inverse_sqrt_factor(update: int, warmup_steps: int = 10000) -> float:
    if type(update) is not int or update < 1:
        raise ValueError('update must be a positive integer')
    if type(warmup_steps) is not int or warmup_steps < 1:
        raise ValueError('warmup_steps must be a positive integer')
    return update / warmup_steps if update <= warmup_steps else math.sqrt(warmup_steps / update)
