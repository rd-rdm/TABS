"""Full-validation early stopping; WER values are ratios, not percentages."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping

POLICY_NAME = "validation_wer_plateau_v1"


def decay_endpoint(name: str, values: Mapping[str, Any], total_steps: int) -> int:
    """First completed-update count at the existing constant LR floor."""
    if type(total_steps) is not int or total_steps <= 0:
        raise ValueError("invalid schedule horizon")
    if values.get("scheduler") == "linear_warmup_inverse_sqrt":
        raise ValueError("inverse-sqrt has no finite floor; use explicit legacy stopping")
    if name in {"nadamw", "adamw"}:
        if values.get("clamp_cosine_after_end") is not True:
            raise ValueError("plateau stopping requires a clamped cosine endpoint")
        return total_steps
    if name in {"nesterov", "heavy_ball"}:
        warmup = int(float(values["warmup_factor"]) * total_steps)
        factor = float(values["decay_steps_factor"])
        if not 0 < warmup < total_steps or not math.isfinite(factor) or not 0 < factor <= 1:
            raise ValueError("invalid linear decay endpoint")
        return warmup + int((total_steps - warmup) * factor)
    raise ValueError(f"unsupported plateau optimizer: {name}")


@dataclass
class ValidationPlateau:
    start_step: int
    min_delta: float = 0.0005
    patience: int = 6
    reference_wer: float | None = None
    reference_step: int | None = None
    bad_evaluations: int = 0
    best_wer: float | None = None
    best_step: int | None = None
    last_step: int | None = None
    last_training_seconds: float | None = None

    def __post_init__(self) -> None:
        if type(self.start_step) is not int or self.start_step <= 0:
            raise ValueError("start_step must be a positive integer")
        if type(self.patience) is not int or self.patience <= 0:
            raise ValueError("patience must be a positive integer")
        if (isinstance(self.min_delta, bool) or not isinstance(self.min_delta, (float, int))
                or not math.isfinite(self.min_delta) or self.min_delta <= 0):
            raise ValueError("min_delta must be finite and positive")

    def observe(self, *, wer: float, global_step: int, training_seconds: float) -> bool:
        for label, value in (("WER", wer), ("training_seconds", training_seconds)):
            if (isinstance(value, bool) or not isinstance(value, (float, int))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"invalid plateau {label}")
        if type(global_step) is not int or global_step <= 0:
            raise ValueError("invalid evaluation step")
        if self.last_step is not None and global_step <= self.last_step:
            raise ValueError("duplicate or out-of-order plateau evaluation")
        if self.last_training_seconds is not None and training_seconds <= self.last_training_seconds:
            raise ValueError("plateau evaluation training time must increase")
        if self.converged:
            raise ValueError("cannot append an evaluation after plateau termination")
        self.last_step, self.last_training_seconds = global_step, float(training_seconds)
        if self.best_wer is None or wer < self.best_wer:
            self.best_wer, self.best_step = float(wer), global_step
        if global_step < self.start_step:
            return False
        improvement = None if self.reference_wer is None else self.reference_wer - wer
        if (improvement is None or improvement >= self.min_delta
                or math.isclose(improvement, self.min_delta, rel_tol=1e-12, abs_tol=1e-15)):
            self.reference_wer, self.reference_step = float(wer), global_step
            self.bad_evaluations = 0
        else:
            self.bad_evaluations += 1
        return self.converged

    @property
    def converged(self) -> bool:
        return self.reference_wer is not None and self.bad_evaluations >= self.patience

    def state_dict(self) -> dict[str, Any]:
        return {"policy": POLICY_NAME, **asdict(self), "converged": self.converged}
