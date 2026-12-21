"""Evaluator-facing algorithm API with the historical AlgoPerf function names.

The external evaluator may call these functions, while all model, data, loss and
metric semantics remain owned by the frozen workload implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

from .config import OptimizerConfig, load_optimizer
from .optim.factory import OptimizerBundle, build_optimizer
from .runner.train import train_step
from .runtime.device import DeviceRuntime


SUPPORTED_WORKLOAD_NAMES = {
    "librispeech_conformer",
    "librispeech_conformer_ctc",
}


@dataclass(frozen=True)
class ApiHyperparameters:
    """Only the fields the benchmark permits the algorithm API to control."""

    optimizer_config: OptimizerConfig | Path
    target_steps: int
    mode: str
    runtime: DeviceRuntime
    scaler: Any = None
    gradient_clip_norm: float | None = None
    blank_id: int = 0


def get_batch_size(workload_name: str) -> int:
    if workload_name not in SUPPORTED_WORKLOAD_NAMES:
        raise ValueError(f"unsupported workload: {workload_name}")
    return 256


def get_hyperparameter_search_space(*, mode: str) -> dict[str, object]:
    """Formal mode has no tuning space; smoke mode selects a config file only."""

    if mode == "formal":
        return {}
    if mode == "smoke":
        return {"optimizer_config": "configs/optimizers/<name>.yaml"}
    raise ValueError("mode must be smoke or formal")


def _optimizer_config(value: OptimizerConfig | Path) -> OptimizerConfig:
    return value if isinstance(value, OptimizerConfig) else load_optimizer(value)


def init_optimizer_state(
    workload: Any,
    model_params: Any,
    model_state: Any,
    hyperparameters: ApiHyperparameters,
    rng: Any,
) -> dict[str, object]:
    del workload, model_state, rng
    if hyperparameters.mode not in {"smoke", "formal"}:
        raise ValueError("API mode must be smoke or formal")
    if hyperparameters.target_steps <= 0:
        raise ValueError("target_steps must be positive")
    bundle = build_optimizer(
        _optimizer_config(hyperparameters.optimizer_config),
        model_params.parameters(),
        target_steps=hyperparameters.target_steps,
        allow_unfrozen=hyperparameters.mode == "smoke",
    )
    return {
        "bundle": bundle,
        "runtime": hyperparameters.runtime,
        "scaler": hyperparameters.scaler,
        "gradient_clip_norm": hyperparameters.gradient_clip_norm,
        "blank_id": hyperparameters.blank_id,
    }


def update_params(
    workload: Any,
    current_param_container: Any,
    current_params_types: Any,
    model_state: Any,
    hyperparameters: ApiHyperparameters,
    batch: Dict[str, Any],
    loss_type: Any,
    optimizer_state: dict[str, object],
    eval_results: List[Tuple[int, float]],
    global_step: int,
    rng: Any,
) -> tuple[dict[str, object], Any, None]:
    del workload, current_params_types, model_state, hyperparameters
    del loss_type, eval_results, global_step, rng
    bundle = optimizer_state.get("bundle")
    runtime = optimizer_state.get("runtime")
    if not isinstance(bundle, OptimizerBundle) or not isinstance(runtime, DeviceRuntime):
        raise ValueError("optimizer state was not created by init_optimizer_state")
    train_step(
        model=current_param_container,
        batch=batch,
        optimizer_bundle=bundle,
        runtime=runtime,
        scaler=optimizer_state.get("scaler"),
        gradient_clip_norm=optimizer_state.get("gradient_clip_norm"),
        blank_id=int(optimizer_state.get("blank_id", 0)),
    )
    return optimizer_state, current_param_container, None


def data_selection(
    workload: Any,
    input_queue: Iterator[Dict[str, Any]],
    optimizer_state: Any,
    current_param_container: Any,
    model_state: Any,
    hyperparameters: Any,
    global_step: int,
    rng: Any,
) -> Dict[str, Any]:
    del workload, optimizer_state, current_param_container, model_state
    del hyperparameters, global_step, rng
    return next(input_queue)

