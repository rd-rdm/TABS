import copy
import math
from pathlib import Path

import pytest
import torch

from conformer_benchmark.config import load_optimizer
from conformer_benchmark.optim.factory import build_optimizer
from conformer_benchmark.optim.nadamw import NAdamW
from conformer_benchmark.optim.schedules import linear_warmup_polynomial_factor


ROOT = Path(__file__).resolve().parents[2]


def _grad(step: int) -> torch.Tensor:
    return torch.tensor([0.1 * (step + 1), -0.03 * (step + 2)], dtype=torch.float64)


def test_nadamw_matches_independent_ten_step_reference() -> None:
    learning_rate, beta1, beta2, weight_decay, epsilon = 0.03, 0.8, 0.95, 0.2, 1e-8
    parameter = torch.nn.Parameter(torch.tensor([1.0, -2.0], dtype=torch.float64))
    optimizer = NAdamW(
        [parameter],
        lr=learning_rate,
        betas=(beta1, beta2),
        weight_decay=weight_decay,
        eps=epsilon,
    )
    expected = parameter.detach().clone()
    first_moment = torch.zeros_like(expected)
    second_moment = torch.zeros_like(expected)
    for step in range(10):
        gradient = _grad(step)
        parameter.grad = gradient.clone()
        optimizer.step()

        expected *= 1 - learning_rate * weight_decay
        first_moment = beta1 * first_moment + (1 - beta1) * gradient
        second_moment = beta2 * second_moment + (1 - beta2) * gradient.square()
        nesterov_moment = beta1 * first_moment + (1 - beta1) * gradient
        expected -= (
            learning_rate
            / (1 - beta1 ** (step + 1))
            * nesterov_moment
            / (second_moment.sqrt() / math.sqrt(1 - beta2 ** (step + 1)) + epsilon)
        )
    assert torch.allclose(parameter, expected, atol=1e-12, rtol=1e-12)


def test_nadamw_state_dict_resume_is_exact() -> None:
    first = torch.nn.Parameter(torch.tensor([1.0, -2.0], dtype=torch.float64))
    optimizer = NAdamW([first], lr=0.01, betas=(0.85, 0.97), weight_decay=0.1)
    for step in range(5):
        first.grad = _grad(step)
        optimizer.step()

    resumed_parameter = torch.nn.Parameter(first.detach().clone())
    resumed = NAdamW(
        [resumed_parameter], lr=0.01, betas=(0.85, 0.97), weight_decay=0.1
    )
    resumed.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    for step in range(5, 10):
        gradient = _grad(step)
        first.grad = gradient.clone()
        resumed_parameter.grad = gradient.clone()
        optimizer.step()
        resumed.step()
    assert torch.equal(first, resumed_parameter)


@pytest.mark.parametrize(
    ("name", "nesterov"), [("nesterov", True), ("heavy_ball", False)]
)
def test_sgd_variants_match_torch_historical_semantics(
    name: str, nesterov: bool
) -> None:
    config = load_optimizer(ROOT / "configs" / "optimizers" / f"{name}.yaml")
    parameter = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.float64))
    bundle = build_optimizer(
        config, [parameter], target_steps=100, allow_unfrozen=True
    )
    assert isinstance(bundle.optimizer, torch.optim.SGD)
    assert bundle.optimizer.defaults["nesterov"] is nesterov
    expected_momentum = 0.984057 if name == "nesterov" else 0.973133
    assert bundle.optimizer.defaults["momentum"] == pytest.approx(expected_momentum)


def test_linear_schedule_matches_optax_boundary_semantics() -> None:
    kwargs = {
        "total_steps": 100,
        "warmup_steps": 10,
        "decay_steps_factor": 0.5,
        "end_factor": 0.1,
    }
    assert linear_warmup_polynomial_factor(0, **kwargs) == 0.0
    assert linear_warmup_polynomial_factor(5, **kwargs) == pytest.approx(0.5)
    assert linear_warmup_polynomial_factor(10, **kwargs) == pytest.approx(1.0)
    assert linear_warmup_polynomial_factor(55, **kwargs) == pytest.approx(0.1)
    assert linear_warmup_polynomial_factor(100, **kwargs) == pytest.approx(0.1)


def test_factory_blocks_nonfrozen_configs_by_default() -> None:
    config = load_optimizer(ROOT / "configs" / "optimizers" / "adamw.yaml")
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    with pytest.raises(ValueError, match="not frozen"):
        build_optimizer(config, [parameter], target_steps=99_999)


def test_frozen_nadamw_factory_uses_custom_algorithm() -> None:
    config = load_optimizer(ROOT / "configs/history/cosine_99999_zero/nadamw.yaml")
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    bundle = build_optimizer(config, [parameter], target_steps=99_999)
    assert isinstance(bundle.optimizer, NAdamW)
    assert bundle.optimizer.defaults["lr"] == pytest.approx(0.001308209823469072)
    assert bundle.optimizer.param_groups[0]["lr"] == pytest.approx(
        0.001308209823469072e-10
    )
