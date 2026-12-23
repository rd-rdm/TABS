import pytest
import torch

from conformer_benchmark.evaluation.decoder import collapse_ctc_tokens, greedy_decode
from conformer_benchmark.evaluation.wer import (
    token_batch_wer_counts,
    word_edit_distance,
)
from conformer_benchmark.model.ctc import historical_ctc_loss


class _Tokenizer:
    table = {1: "HELLO", 2: " WORLD", 3: " THERE", 4: " TEST"}

    def decode(self, ids):
        return "".join(self.table[int(value)] for value in ids).strip()


def test_ctc_collapse_merges_before_removing_blanks() -> None:
    assert collapse_ctc_tokens([0, 1, 1, 0, 1, 2, 2, 0]) == [1, 1, 2]


def test_greedy_decode_honors_frame_padding() -> None:
    frame_ids = torch.tensor([[0, 1, 1, 0, 2], [3, 3, 0, 4, 4]])
    logits = torch.nn.functional.one_hot(frame_ids, num_classes=5).float()
    paddings = torch.tensor([[0, 0, 0, 0, 1], [0, 0, 0, 1, 1]]).float()
    assert greedy_decode(logits, paddings) == [[1], [3]]


@pytest.mark.parametrize(
    ("hypothesis", "reference", "expected"),
    [
        ("A B C", "A B C", 0),
        ("A X C", "A B C", 1),
        ("A B C D", "A B C", 1),
        ("A C", "A B C", 1),
        ("", "A B", 2),
    ],
)
def test_word_edit_distance(hypothesis: str, reference: str, expected: int) -> None:
    assert word_edit_distance(hypothesis, reference) == expected


def test_wer_accumulates_errors_and_reference_words() -> None:
    counts = token_batch_wer_counts(
        hypotheses=[[1, 2], [1, 3]],
        references=[[1, 2], [1, 4]],
        tokenizer=_Tokenizer(),
    )
    assert counts.word_errors == 1
    assert counts.reference_words == 4
    assert counts.wer == pytest.approx(0.25)


def test_historical_ctc_reduction_uses_target_token_count() -> None:
    torch.manual_seed(3)
    logits = torch.randn(2, 4, 5, requires_grad=True)
    logit_paddings = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 1]]).float()
    targets = torch.tensor([[1, 2, 0], [3, 0, 0]]).float()
    target_paddings = torch.tensor([[0, 0, 1], [0, 1, 1]]).float()

    result = historical_ctc_loss(
        targets, target_paddings, logits, logit_paddings
    )
    reference = torch.nn.CTCLoss(blank=0, reduction="none")(
        torch.log_softmax(logits, -1).permute(1, 0, 2),
        targets.long(),
        torch.tensor([4, 3]),
        torch.tensor([2, 1]),
    )
    assert torch.allclose(result.per_example, reference)
    assert result.n_valid_examples.item() == 3
    assert torch.allclose(result.summed, reference.sum())
    (result.summed / result.n_valid_examples).backward()
    assert logits.grad is not None
