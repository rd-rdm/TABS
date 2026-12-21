"""Historical CTC objective with explicit length and reduction semantics."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class CTCLossOutput:
    summed: torch.Tensor
    n_valid_examples: torch.Tensor
    per_example: torch.Tensor
    input_lengths: torch.Tensor
    target_lengths: torch.Tensor


def historical_ctc_loss(
    targets: torch.Tensor,
    target_paddings: torch.Tensor,
    logits: torch.Tensor,
    logit_paddings: torch.Tensor,
    *,
    mask_batch: torch.Tensor | None = None,
    blank_id: int = 0,
) -> CTCLossOutput:
    if logits.ndim != 3:
        raise ValueError("logits must have shape [batch, time, vocabulary]")
    if targets.ndim != 2:
        raise ValueError("targets must have shape [batch, target_time]")
    if logit_paddings.shape != logits.shape[:2]:
        raise ValueError("logit paddings do not match logits")
    if target_paddings.shape != targets.shape:
        raise ValueError("target paddings do not match targets")
    if targets.shape[0] != logits.shape[0]:
        raise ValueError("target and logit batch sizes differ")

    input_lengths = (1 - logit_paddings).sum(dim=1).long()
    target_lengths = (1 - target_paddings).sum(dim=1).long()
    loss_fn = torch.nn.CTCLoss(blank=blank_id, reduction="none")
    per_example = loss_fn(
        torch.log_softmax(logits, dim=-1).permute(1, 0, 2),
        targets.long(),
        input_lengths,
        target_lengths,
    )
    if mask_batch is None:
        denominator = target_lengths.sum().to(per_example)
    else:
        if mask_batch.shape != target_lengths.shape:
            raise ValueError("mask_batch must have one value per example")
        per_example = per_example * mask_batch.to(per_example)
        denominator = torch.logical_and(
            mask_batch.bool(), target_lengths.bool()
        ).sum().to(per_example)
    denominator = denominator.clamp_min(1)
    return CTCLossOutput(
        summed=per_example.sum(),
        n_valid_examples=denominator,
        per_example=per_example,
        input_lengths=input_lengths,
        target_lengths=target_lengths,
    )
