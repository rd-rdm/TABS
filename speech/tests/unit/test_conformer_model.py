from dataclasses import replace
from pathlib import Path

import torch

from conformer_benchmark.config import load_workload
from conformer_benchmark.model.conformer import (
    build_historical_model,
    historical_config,
    parameter_signature,
)


ROOT = Path(__file__).resolve().parents[2]


def test_frozen_workload_maps_to_historical_architecture() -> None:
    workload = load_workload(ROOT / "configs" / "workload.yaml")
    config = historical_config(workload.model, vocab_size=1024)
    assert config.encoder_dim == 512
    assert config.num_attention_heads == 8
    assert config.num_encoder_layers == 4
    assert config.convolution_kernel_size == 5
    assert config.feed_forward_expansion_factor == 4
    assert config.vocab_size == 1024


def test_optimizer_dropout_overrides_all_historical_residual_sites() -> None:
    workload = load_workload(ROOT / "configs" / "workload.yaml")
    config = historical_config(
        workload.model, vocab_size=1024, dropout_rate=0.0, aux_dropout_rate=0.0
    )
    assert config.attention_residual_dropout_rate == 0.0
    assert config.conv_residual_dropout_rate == 0.0
    assert config.feed_forward_residual_dropout_rate == 0.0
    assert config.input_dropout_rate == 0.0


def test_small_model_forward_backward_and_signature() -> None:
    workload = load_workload(ROOT / "configs" / "workload.yaml")
    small = replace(
        workload.model,
        encoder_dim=16,
        num_attention_heads=4,
        num_encoder_layers=1,
        feed_forward_expansion_factor=2,
        use_specaug=False,
        attention_residual_dropout_rate=0.0,
        conv_residual_dropout_rate=0.0,
        feed_forward_residual_dropout_rate=0.0,
        input_dropout_rate=0.0,
    )
    model = build_historical_model(
        small, vocab_size=32, seed=7, initialization_input_samples=3_200
    ).train()
    wave = torch.randn((2, 3_200))
    paddings = torch.zeros_like(wave)
    paddings[1, 2_400:] = 1.0
    logits, output_paddings = model(wave, paddings)
    assert logits.shape[0] == 2
    assert logits.shape[2] == 32
    assert output_paddings.shape == logits.shape[:2]
    assert output_paddings[1].sum() > 0
    logits.square().mean().backward()
    assert model.lin.weight.grad is not None

    signature = parameter_signature(model)
    assert signature["parameter_count"] == sum(
        parameter.numel() for parameter in model.parameters()
    )
    assert len(signature["sha256"]) == 64
