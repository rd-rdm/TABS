"""Training-only timing and first-target tracking."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Callable


class TimerError(RuntimeError):
    pass


class TrainingTimer:
    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        accumulated_seconds: float = 0.0,
    ) -> None:
        if accumulated_seconds < 0:
            raise ValueError("accumulated time cannot be negative")
        self._clock = clock
        self._accumulated = float(accumulated_seconds)
        self._started_at: float | None = None

    @property
    def running(self) -> bool:
        return self._started_at is not None

    def start(self) -> None:
        if self.running:
            raise TimerError("training timer is already running")
        self._started_at = self._clock()

    def stop(self) -> float:
        if self._started_at is None:
            raise TimerError("training timer is not running")
        now = self._clock()
        delta = now - self._started_at
        if delta < 0:
            raise TimerError("monotonic clock moved backwards")
        self._accumulated += delta
        self._started_at = None
        return self._accumulated

    @property
    def elapsed_seconds(self) -> float:
        if self._started_at is None:
            return self._accumulated
        return self._accumulated + (self._clock() - self._started_at)

    def state_dict(self) -> dict[str, float]:
        if self.running:
            raise TimerError("stop the timer before checkpointing")
        return {"accumulated_seconds": self._accumulated}

    @classmethod
    def from_state_dict(
        cls, state: dict[str, float], *, clock: Callable[[], float] = time.monotonic
    ) -> "TrainingTimer":
        if set(state) != {"accumulated_seconds"}:
            raise TimerError("invalid timer checkpoint")
        return cls(clock=clock, accumulated_seconds=state["accumulated_seconds"])


@dataclass(frozen=True)
class TargetObservation:
    split: str
    wer: float
    target: float
    training_seconds: float
    global_step: int


class FirstTargetTracker:
    def __init__(self, *, validation_target: float, test_target: float) -> None:
        self.targets = {"validation": validation_target, "test": test_target}
        self.first: dict[str, TargetObservation] = {}

    def observe(
        self, *, split: str, wer: float, training_seconds: float, global_step: int
    ) -> TargetObservation | None:
        if split not in self.targets:
            raise ValueError(f"unsupported target split: {split}")
        if split in self.first or wer > self.targets[split]:
            return None
        observation = TargetObservation(
            split=split,
            wer=float(wer),
            target=self.targets[split],
            training_seconds=float(training_seconds),
            global_step=int(global_step),
        )
        self.first[split] = observation
        return observation

    @property
    def formal_success(self) -> bool:
        return "test" in self.first

    def state_dict(self) -> dict[str, object]:
        return {
            "targets": self.targets,
            "first": {name: asdict(value) for name, value in self.first.items()},
        }
