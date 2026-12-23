"""Auditable construction and initialization of the 2023 AlgoPerf model."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from ..config import ModelConfig
from .historical.models import (
    ConformerConfig,
    ConformerEncoderDecoder,
    initialize,
)


HISTORICAL_INITIALIZATION_BATCH_SIZE = 2
HISTORICAL_INITIALIZATION_INPUT_SAMPLES = 320_000


def historical_config(
    config: ModelConfig,
    *,
    vocab_size: int,
    dropout_rate: float | None = None,
    aux_dropout_rate: float | None = None,
) -> ConformerConfig:
    """Map the frozen workload and AlgoPerf dropout overrides exactly."""

    residual_dropout = (
        config.attention_residual_dropout_rate
        if dropout_rate is None
        else dropout_rate
    )
    input_dropout = (
        config.input_dropout_rate
        if aux_dropout_rate is None
        else aux_dropout_rate
    )
    return ConformerConfig(
        vocab_size=vocab_size,
        encoder_dim=config.encoder_dim,
        num_attention_heads=config.num_attention_heads,
        num_encoder_layers=config.num_encoder_layers,
        attention_dropout_rate=config.attention_dropout_rate,
        attention_residual_dropout_rate=residual_dropout,
        conv_residual_dropout_rate=residual_dropout,
        feed_forward_dropout_rate=config.feed_forward_dropout_rate,
        feed_forward_residual_dropout_rate=residual_dropout,
        convolution_kernel_size=config.convolution_kernel_size,
        feed_forward_expansion_factor=config.feed_forward_expansion_factor,
        input_dropout_rate=input_dropout,
        batch_norm_momentum=config.batch_norm_momentum,
        batch_norm_epsilon=config.batch_norm_epsilon,
        use_specaug=config.use_specaug,
    )


def build_historical_model(
    config: ModelConfig,
    *,
    vocab_size: int,
    seed: int,
    dropout_rate: float | None = None,
    aux_dropout_rate: float | None = None,
    initialization_input_samples: int = HISTORICAL_INITIALIZATION_INPUT_SAMPLES,
) -> ConformerEncoderDecoder:
    """Construct, materialize lazy layers, then apply historical Xavier init."""

    if initialization_input_samples < 401:
        raise ValueError("initialization input must contain at least one frame")
    torch.random.manual_seed(seed)
    model = ConformerEncoderDecoder(
        historical_config(
            config,
            vocab_size=vocab_size,
            dropout_rate=dropout_rate,
            aux_dropout_rate=aux_dropout_rate,
        )
    ).eval()
    wave = torch.randn(
        (HISTORICAL_INITIALIZATION_BATCH_SIZE, initialization_input_samples)
    )
    paddings = torch.zeros_like(wave)
    with torch.no_grad():
        model(wave, paddings)
    initialize(model)
    return model


def parameter_signature(model: torch.nn.Module) -> dict[str, Any]:
    entries = [
        {
            "name": name,
            "shape": list(parameter.shape),
            "dtype": str(parameter.dtype),
            "requires_grad": parameter.requires_grad,
        }
        for name, parameter in model.named_parameters()
    ]
    payload = json.dumps(entries, sort_keys=True, separators=(",", ":"))
    return {
        "schema_version": 1,
        "parameters": entries,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
    }


def historical_source_hashes() -> dict[str, str]:
    root = Path(__file__).with_name("historical")
    result: dict[str, str] = {}
    for filename in ("models.py", "preprocessor.py", "spectrum_augmenter.py"):
        result[filename] = hashlib.sha256((root / filename).read_bytes()).hexdigest()
    return result
