"""
UnigramWrapper: thin wrapper around a trained SentencePiece Unigram model.

The two tunable hyperparameters are:
  vocab_size      — target vocabulary size (number of pieces)
  shrinking_factor — fraction of pieces retained after each EM pruning step
                     (0 < shrinking_factor < 1; lower = more aggressive pruning)
"""

from __future__ import annotations
import hashlib
import os
import re
import sentencepiece as spm


def _corpus_hash(corpus: str) -> str:
    return hashlib.md5(corpus.encode(), usedforsecurity=False).hexdigest()[:8]


_MAX_TRAIN_SENTENCES = 10_000_000  # effectively uncapped — uses all corpus sentences


def _safe_train(sentences: list[str], prefix: str, vocab_size: int, **kwargs) -> int:
    """Train SPM, reducing vocab_size if the corpus is too small. Returns actual size used."""
    while vocab_size >= 100:
        try:
            spm.SentencePieceTrainer.train(
                sentence_iterator=iter(sentences),
                model_prefix=prefix,
                vocab_size=vocab_size,
                input_sentence_size=_MAX_TRAIN_SENTENCES,
                shuffle_input_sentence=True,
                **kwargs,
            )
            return vocab_size
        except RuntimeError as e:
            m = re.search(r"set it to a value <= (\d+)", str(e))
            vocab_size = int(m.group(1)) if m else vocab_size // 2
    raise RuntimeError("corpus too small for any viable SPM vocabulary")


class UnigramWrapper:
    """Trained SentencePiece Unigram model with scoring utilities."""

    def __init__(self, sp: spm.SentencePieceProcessor, model_path: str,
                 vocab_size: int, shrinking_factor: float):
        self._sp = sp
        self.model_path = model_path
        self.vocab_size = vocab_size
        self.shrinking_factor = shrinking_factor

    @property
    def actual_vocab_size(self) -> int:
        return self._sp.get_piece_size()

    def encode(self, text: str) -> list[int]:
        return self._sp.encode(text, out_type=int)

    def decode(self, ids: list[int]) -> str:
        return self._sp.decode(ids)

    def piece(self, token_id: int) -> str:
        return self._sp.id_to_piece(token_id)

    def log_prob(self, token_id: int) -> float:
        """Log-probability (nats) of a piece as stored in the Unigram model."""
        return self._sp.GetScore(token_id)

    def token_log_probs(self, token_ids: list[int]) -> list[float]:
        return [self._sp.GetScore(i) for i in token_ids]

    def save(self, directory: str) -> None:
        import shutil
        os.makedirs(directory, exist_ok=True)
        shutil.copy(self.model_path, os.path.join(directory, "unigram.model"))

    def __repr__(self) -> str:
        return (f"UnigramWrapper(vocab={self.actual_vocab_size}, "
                f"shrinking_factor={self.shrinking_factor})")


def build_unigram(
    corpus: str,
    vocab_size: int = 16384,
    shrinking_factor: float = 0.75,
) -> UnigramWrapper:
    os.makedirs("tokenizers", exist_ok=True)
    sf_tag = f"{shrinking_factor:.2f}".replace(".", "")
    prefix = f"tokenizers/spm_{vocab_size}_sf{sf_tag}_{_corpus_hash(corpus)}"

    if not os.path.exists(f"{prefix}.model"):
        actual = _safe_train(
            corpus.split("\n"),
            prefix,
            vocab_size,
            model_type="unigram",
            character_coverage=0.9995,
            shrinking_factor=shrinking_factor,
        )
        if actual != vocab_size:
            # rename to reflect the actual vocab size used
            new_prefix = f"tokenizers/spm_{actual}_sf{sf_tag}_{_corpus_hash(corpus)}"
            os.rename(f"{prefix}.model", f"{new_prefix}.model")
            os.rename(f"{prefix}.vocab", f"{new_prefix}.vocab")
            prefix = new_prefix
            vocab_size = actual

    sp = spm.SentencePieceProcessor(model_file=f"{prefix}.model")
    return UnigramWrapper(sp, f"{prefix}.model", vocab_size, shrinking_factor)
