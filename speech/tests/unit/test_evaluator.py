import pytest
import torch

from conformer_benchmark.evaluation.evaluator import _unpadded_targets, evaluate_split
from conformer_benchmark.runtime.device import resolve_device


class _Tokenizer:
    table = {1: "HELLO", 2: " WORLD", 3: " WRONG"}

    def decode(self, ids):
        return "".join(self.table[int(value)] for value in ids).strip()


class _FixedModel(torch.nn.Module):
    def __init__(self, frame_ids: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("frame_ids", frame_ids)

    def forward(self, inputs, input_paddings):
        del inputs
        logits = torch.nn.functional.one_hot(self.frame_ids, num_classes=4).float()
        logits = logits * 20 - 10
        return logits, input_paddings[:, : self.frame_ids.shape[1]]


def test_evaluator_keeps_ctc_loss_and_wer_as_separate_metrics() -> None:
    frame_ids = torch.tensor([[0, 1, 1, 0, 2], [1, 1, 0, 3, 0]])
    model = _FixedModel(frame_ids)
    batch = {
        "inputs": (torch.zeros(2, 5), torch.zeros(2, 5)),
        "targets": (
            torch.tensor([[1, 2, 0], [1, 2, 0]]).float(),
            torch.tensor([[0, 0, 1], [0, 0, 1]]).float(),
        ),
    }
    result = evaluate_split(
        split="test",
        model=model,
        batches=[batch],
        tokenizer=_Tokenizer(),
        runtime=resolve_device("cpu"),
    )
    assert result.word_errors == 1
    assert result.reference_words == 4
    assert result.wer == pytest.approx(0.25)
    assert result.target_tokens == 4
    assert result.ctc_loss >= 0


def test_unpadded_targets_rejects_shape_mismatch_before_zip() -> None:
    with pytest.raises(ValueError, match="matching"):
        _unpadded_targets(
            torch.zeros(2, 3),
            torch.zeros(2, 2),
        )
