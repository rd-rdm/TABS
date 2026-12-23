"""Device-independent greedy CTC decoding."""

from __future__ import annotations

from typing import Sequence

import torch


def collapse_ctc_tokens(tokens: Sequence[int], *, blank_id: int = 0) -> list[int]:
    collapsed: list[int] = []
    previous: int | None = None
    for raw in tokens:
        token = int(raw)
        if token != previous and token != blank_id:
            collapsed.append(token)
        previous = token
    return collapsed


def greedy_decode(
    logits: torch.Tensor,
    logit_paddings: torch.Tensor,
    *,
    blank_id: int = 0,
) -> list[list[int]]:
    if logits.ndim != 3 or logit_paddings.shape != logits.shape[:2]:
        raise ValueError("expected logits [batch,time,vocab] and matching paddings")
    framewise = logits.detach().argmax(dim=-1).cpu()
    lengths = (1 - logit_paddings.detach()).sum(dim=1).long().cpu()
    decoded: list[list[int]] = []
    for row, length in zip(framewise, lengths):
        decoded.append(
            collapse_ctc_tokens(row[: int(length)].tolist(), blank_id=blank_id)
        )
    return decoded
