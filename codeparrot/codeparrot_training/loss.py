"""Language-model target construction and loss."""

from __future__ import annotations

import torch
import torch.nn.functional as functional


def split_next_token_window(window: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if window.ndim < 1 or window.shape[-1] < 2:
        raise ValueError("window must contain at least two tokens")
    return window[..., :-1], window[..., 1:]


def next_token_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    if logits.ndim != targets.ndim + 1:
        raise ValueError(
            f"logits rank {logits.ndim} must equal targets rank+1 {targets.ndim + 1}"
        )
    if logits.shape[:-1] != targets.shape:
        raise ValueError(
            f"logits prefix {tuple(logits.shape[:-1])} != targets {tuple(targets.shape)}"
        )
    if targets.dtype != torch.int64:
        raise TypeError(f"targets must be torch.int64, found {targets.dtype}")
    return functional.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
    )
