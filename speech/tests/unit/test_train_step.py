from pathlib import Path

import torch

from conformer_benchmark.config import load_optimizer
from conformer_benchmark.optim.factory import build_optimizer
from conformer_benchmark.runner.train import train_step
from conformer_benchmark.runtime.device import resolve_device


ROOT = Path(__file__).resolve().parents[2]


class _FrameClassifier(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(3, 5)

    def forward(self, inputs, paddings):
        return self.linear(inputs), paddings


def test_train_step_updates_model_and_reports_global_ctc_loss() -> None:
    torch.manual_seed(4)
    model = _FrameClassifier()
    config = load_optimizer(ROOT / "configs" / "optimizers" / "nadamw.yaml")
    bundle = build_optimizer(config, model.parameters(), target_steps=20_000,
                             allow_unfrozen=True)
    inputs = torch.randn(2, 5, 3)
    batch = {
        "inputs": (inputs, torch.zeros(2, 5)),
        "targets": (
            torch.tensor([[1, 2, 0], [3, 0, 0]]).float(),
            torch.tensor([[0, 0, 1], [0, 1, 1]]).float(),
        ),
    }
    before = model.linear.weight.detach().clone()
    train_step(
        model=model,
        batch=batch,
        optimizer_bundle=bundle,
        runtime=resolve_device("cpu"),
    )

    result = train_step(
        model=model,
        batch=batch,
        optimizer_bundle=bundle,
        runtime=resolve_device("cpu"),
    )
    assert result.loss > 0
    assert result.global_target_tokens == 3
    assert result.learning_rate > 0
    assert not torch.equal(before, model.linear.weight)
