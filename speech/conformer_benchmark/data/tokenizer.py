"""Historical SentencePiece-1024 tokenizer preparation with explicit hashing."""

from __future__ import annotations

from pathlib import Path
import shutil
from typing import Iterable


class SentencePieceTokenizer:
    def __init__(self, model_path: str | Path, *, add_eos: bool = True) -> None:
        try:
            import sentencepiece as spm
        except ImportError as exc:
            raise RuntimeError("sentencepiece is required to load the tokenizer") from exc
        self.model_path = Path(model_path)
        self.processor = spm.SentencePieceProcessor(model_file=str(self.model_path))
        self.add_eos = add_eos
        if self.processor.get_piece_size() != 1024:
            raise ValueError(
                f"expected a 1024-piece tokenizer, got {self.processor.get_piece_size()}"
            )

    @property
    def eos_id(self) -> int:
        return int(self.processor.eos_id())

    def encode(self, text: str) -> tuple[int, ...]:
        ids = [int(value) for value in self.processor.encode(text, out_type=int)]
        if self.add_eos:
            ids.append(self.eos_id)
        return tuple(ids)

    def decode(self, ids: Iterable[int]) -> str:
        values = [int(value) for value in ids if int(value) != self.eos_id]
        return str(self.processor.decode(values))


def collect_training_transcripts(
    split_root: str | Path, *, max_characters: int = 10_000_000
) -> list[str]:
    if max_characters <= 0:
        raise ValueError("max_characters must be positive")
    lines: list[str] = []
    consumed = 0
    for transcript_path in sorted(Path(split_root).rglob("*.trans.txt")):
        for raw_line in transcript_path.read_text(encoding="utf-8").splitlines():
            try:
                _, text = raw_line.strip().split(" ", 1)
            except ValueError as exc:
                raise ValueError(f"malformed transcript line in {transcript_path}") from exc
            required = len(text) + 1
            if consumed + required > max_characters:
                return lines
            lines.append(text)
            consumed += required
    if not lines:
        raise ValueError(f"no transcripts found below {split_root}")
    return lines


def train_historical_tokenizer(
    train_clean_100_root: str | Path,
    output_dir: str | Path,
    *,
    vocab_size: int = 1024,
    max_characters: int = 10_000_000,
) -> Path:
    try:
        import sentencepiece as spm
    except ImportError as exc:
        raise RuntimeError("sentencepiece is required to train the tokenizer") from exc
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    final_model = output / "spm_model.vocab"
    if final_model.exists():
        raise FileExistsError(f"refusing to replace existing tokenizer: {final_model}")
    corpus = output / "tokenizer_corpus.txt"
    if corpus.exists():
        raise FileExistsError(f"refusing to replace existing tokenizer corpus: {corpus}")
    transcripts = collect_training_transcripts(
        train_clean_100_root, max_characters=max_characters
    )
    with corpus.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(transcripts) + "\n")
    prefix = output / "spm_model_training"
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        vocab_size=vocab_size,
        character_coverage=1.0,
        model_prefix=str(prefix),
        model_type="unigram",
    )
    shutil.move(str(prefix) + ".model", final_model)
    shutil.move(str(prefix) + ".vocab", output / "spm_model.pieces")
    return final_model

