"""Word-level Levenshtein counts matching the historical workload metric."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Protocol, Sequence


class DecoderTokenizer(Protocol):
    def decode(self, ids: Iterable[int]) -> str: ...


@dataclass(frozen=True)
class WerCounts:
    word_errors: int = 0
    reference_words: int = 0

    @property
    def wer(self) -> float:
        if self.reference_words <= 0:
            raise ValueError("WER is undefined without reference words")
        return self.word_errors / self.reference_words

    def __add__(self, other: "WerCounts") -> "WerCounts":
        return WerCounts(
            self.word_errors + other.word_errors,
            self.reference_words + other.reference_words,
        )


def normalize_words(text: str) -> list[str]:
    return text.split()


def word_edit_distance(hypothesis: str, reference: str) -> int:
    source = normalize_words(hypothesis)
    target = normalize_words(reference)
    previous = list(range(len(target) + 1))
    for source_index, source_word in enumerate(source, start=1):
        current = [source_index]
        for target_index, target_word in enumerate(target, start=1):
            substitution = previous[target_index - 1] + (
                source_word != target_word
            )
            insertion = current[target_index - 1] + 1
            deletion = previous[target_index] + 1
            current.append(min(substitution, insertion, deletion))
        previous = current
    return previous[-1]


def token_batch_wer_counts(
    hypotheses: Sequence[Sequence[int]],
    references: Sequence[Sequence[int]],
    tokenizer: DecoderTokenizer,
) -> WerCounts:
    if len(hypotheses) != len(references):
        raise ValueError("hypothesis and reference batch sizes differ")
    total = WerCounts()
    for hypothesis_ids, reference_ids in zip(hypotheses, references):
        hypothesis = tokenizer.decode(hypothesis_ids)
        reference = tokenizer.decode(reference_ids)
        reference_words = len(normalize_words(reference))
        if reference_words == 0:
            raise ValueError("empty reference transcript")
        total += WerCounts(
            word_errors=word_edit_distance(hypothesis, reference),
            reference_words=reference_words,
        )
    return total
