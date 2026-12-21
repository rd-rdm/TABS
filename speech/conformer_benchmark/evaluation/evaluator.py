"""Full-split CTC loss and WER evaluation with rank-safe totals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch

from ..model.ctc import historical_ctc_loss
from ..runtime.device import DeviceRuntime
from ..runtime.distributed import reduce_metric_totals
from .decoder import greedy_decode
from .wer import DecoderTokenizer, token_batch_wer_counts


@dataclass(frozen=True)
class EvaluationResult:
    split: str
    ctc_loss: float
    wer: float
    word_errors: int
    reference_words: int
    target_tokens: int


def _unpadded_targets(
    targets: torch.Tensor, target_paddings: torch.Tensor
) -> list[list[int]]:
    if targets.ndim != 2 or target_paddings.shape != targets.shape:
        raise ValueError(
            "expected targets and target paddings with matching [batch,time] shape"
        )
    lengths = (1 - target_paddings).sum(dim=1).long().cpu()
    values = targets.long().cpu()
    return [
        row[: int(length)].tolist()
        for row, length in zip(values, lengths)
    ]


@torch.no_grad()
def evaluate_split(
    *,
    split: str,
    model: torch.nn.Module,
    batches: Iterable[dict[str, tuple[torch.Tensor, torch.Tensor]]],
    tokenizer: DecoderTokenizer,
    runtime: DeviceRuntime,
    blank_id: int = 0,
) -> EvaluationResult:
    model.eval()
    local_loss = 0.0
    local_target_tokens = 0
    local_word_errors = 0
    local_reference_words = 0
    for batch in batches:
        inputs, input_paddings = batch["inputs"]
        targets, target_paddings = batch["targets"]
        device_inputs = inputs.to(runtime.device, non_blocking=True)
        device_input_paddings = input_paddings.to(runtime.device, non_blocking=True)
        device_targets = targets.to(runtime.device, non_blocking=True)
        device_target_paddings = target_paddings.to(
            runtime.device, non_blocking=True
        )
        with runtime.autocast():
            logits, logit_paddings = model(
                device_inputs, device_input_paddings
            )
        loss = historical_ctc_loss(
            device_targets,
            device_target_paddings,
            logits.float(),
            logit_paddings,
            blank_id=blank_id,
        )
        hypotheses = greedy_decode(logits, logit_paddings, blank_id=blank_id)
        references = _unpadded_targets(targets, target_paddings)
        counts = token_batch_wer_counts(hypotheses, references, tokenizer)
        local_loss += float(loss.summed.item())
        local_target_tokens += int(loss.n_valid_examples.item())
        local_word_errors += counts.word_errors
        local_reference_words += counts.reference_words

    totals = torch.tensor(
        [
            local_loss,
            float(local_target_tokens),
            float(local_word_errors),
            float(local_reference_words),
        ],
        dtype=torch.float32,
        device=runtime.device,
    )
    totals = reduce_metric_totals(totals).cpu()
    loss_sum, target_tokens, word_errors, reference_words = totals.tolist()
    if target_tokens <= 0 or reference_words <= 0:
        raise ValueError(f"split {split} produced no valid targets")
    return EvaluationResult(
        split=split,
        ctc_loss=loss_sum / target_tokens,
        wer=word_errors / reference_words,
        word_errors=int(word_errors),
        reference_words=int(reference_words),
        target_tokens=int(target_tokens),
    )
