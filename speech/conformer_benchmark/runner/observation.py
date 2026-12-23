"""Run timing and conservative exception classification for audit records."""

from contextlib import contextmanager
import math
import time
from typing import Callable, Iterator

import torch


class RunObservation:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self.clock = clock
        self.started_at = clock()
        self.evaluation_seconds = 0.0

    @contextmanager
    def measure_evaluation(self) -> Iterator[None]:
        started_at = self.clock()
        try:
            yield
        finally:
            self.evaluation_seconds += self.clock() - started_at

    def timing_fields(self) -> dict[str, float]:
        return {
            "evaluation_seconds": self.evaluation_seconds,
            "wall_seconds": self.clock() - self.started_at,
        }


def require_finite_metric(value: float, name: str) -> None:
    if not math.isfinite(value):
        raise FloatingPointError(f"non-finite {name}: {value}")


def failure_status(exc: Exception) -> str:
    if isinstance(exc, (FloatingPointError, torch.OutOfMemoryError)):
        return "algorithm_failure"
    # Some torch_npu releases expose device OOM as a plain RuntimeError.
    # Match the explicit device message only; generic allocation/network
    # exceptions must not silently become an optimizer result.
    if isinstance(exc, RuntimeError) and str(exc).lstrip().lower().startswith(
        "npu out of memory"
    ):
        return "algorithm_failure"
    return "infrastructure_failure"
