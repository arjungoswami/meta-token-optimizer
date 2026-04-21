"""
Tokenizer factory with a unified TokenizerWrapper interface.

All build_* functions accept a corpus string, train the tokenizer in-process,
and return a TokenizerWrapper with a consistent .encode() / .save() API so the
evolver can treat every variant identically.
"""

from __future__ import annotations
import hashlib
import os
from tokenizers import Tokenizer, models, trainers, pre_tokenizers
import sentencepiece as spm


def _corpus_hash(corpus: str) -> str:
    return hashlib.md5(corpus.encode(), usedforsecurity=False).hexdigest()[:8]


def _spm_train(sentences: list[str], prefix: str, vocab_size: int, **kwargs) -> int:
    """Train SPM, halving vocab_size until it fits the corpus. Returns actual vocab_size used."""
    import re
    while vocab_size >= 100:
        try:
            spm.SentencePieceTrainer.train(
                sentence_iterator=iter(sentences),
                model_prefix=prefix,
                vocab_size=vocab_size,
                **kwargs,
            )
            return vocab_size
        except RuntimeError as e:
            m = re.search(r"set it to a value <= (\d+)", str(e))
            vocab_size = int(m.group(1)) if m else vocab_size // 2
    raise RuntimeError("corpus too small for any viable SPM vocabulary")


class TokenizerWrapper:
    """Unified interface over HF Tokenizer and SentencePiece Processor."""

    def __init__(
        self,
        name: str,
        vocab_size: int,
        tok,
        spm_path: str | None = None,
        hyperparams: dict | None = None,
    ):
        self.name = name
        self.vocab_size = vocab_size
        self._tok = tok
        self._spm_path = spm_path
        self.hyperparams: dict = hyperparams or {}

    @property
    def actual_vocab_size(self) -> int:
        if self._spm_path is not None:
            return self._tok.get_piece_size()
        return self._tok.get_vocab_size()

    def encode(self, text: str) -> list[int]:
        if self._spm_path is not None:
            return self._tok.encode(text, out_type=int)
        return self._tok.encode(text).ids

    def save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        if self._spm_path is not None:
            import shutil
            shutil.copy(self._spm_path, os.path.join(directory, f"{self.name}.model"))
        else:
            self._tok.save(os.path.join(directory, f"{self.name}.json"))

    def __repr__(self) -> str:
        return f"TokenizerWrapper(name={self.name!r}, vocab_size={self.actual_vocab_size})"


def build_bpe(
    corpus: str,
    vocab_size: int = 16384,
    min_frequency: int = 1,
) -> TokenizerWrapper:
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=["<unk>", "<s>", "</s>"],
        show_progress=False,
    )
    tok.train_from_iterator([corpus], trainer=trainer)
    return TokenizerWrapper(
        "bpe", vocab_size, tok,
        hyperparams={"min_frequency": min_frequency},
    )


def build_unigram(
    corpus: str,
    vocab_size: int = 16384,
    character_coverage: float = 0.9995,
    shrinking_factor: float = 0.75,
    language: str = "en",
) -> TokenizerWrapper:
    os.makedirs("tokenizers", exist_ok=True)
    cov_tag = f"{character_coverage:.4f}".replace("0.", "")
    sf_tag  = f"{shrinking_factor:.2f}".replace("0.", "")
    prefix = f"tokenizers/spm_unigram_{language}_{vocab_size}_{cov_tag}_{sf_tag}_{_corpus_hash(corpus)}"
    if not os.path.exists(f"{prefix}.model"):
        vocab_size = _spm_train(
            corpus.split("\n"), prefix, vocab_size,
            model_type="unigram",
            character_coverage=character_coverage,
            shrinking_factor=shrinking_factor,
        )
    sp = spm.SentencePieceProcessor(model_file=f"{prefix}.model")
    return TokenizerWrapper(
        "unigram", vocab_size, sp, spm_path=f"{prefix}.model",
        hyperparams={"character_coverage": character_coverage, "shrinking_factor": shrinking_factor},
    )


def build_morph_hybrid(
    corpus: str,
    vocab_size: int = 16384,
    min_frequency: int = 1,
) -> TokenizerWrapper:
    r"""BPE with LaTeX/math-aware pre-segmentation (isolates \commands and brackets)."""
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(
            pattern=r"(\\[a-zA-Z]+|[\{\}\[\]\(\)]|\$[^$\n]{1,200}\$)",
            behavior="isolated",
        ),
        pre_tokenizers.ByteLevel(add_prefix_space=False),
    ])
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=["<unk>", "<s>", "</s>"],
        show_progress=False,
    )
    tok.train_from_iterator([corpus], trainer=trainer)
    return TokenizerWrapper(
        "morph-hybrid", vocab_size, tok,
        hyperparams={"min_frequency": min_frequency},
    )


def build_fsp_unigram(
    corpus: str,
    vocab_size: int = 16384,
    character_coverage: float = 0.9995,
    shrinking_factor: float = 0.85,
    language: str = "en",
) -> TokenizerWrapper:
    """Unigram LM with aggressive EM pruning (FSP approximation, arXiv:2512.12641)."""
    os.makedirs("tokenizers", exist_ok=True)
    cov_tag = f"{character_coverage:.4f}".replace("0.", "")
    sf_tag  = f"{shrinking_factor:.2f}".replace("0.", "")
    prefix = f"tokenizers/spm_fsp_{language}_{vocab_size}_{cov_tag}_{sf_tag}_{_corpus_hash(corpus)}"
    if not os.path.exists(f"{prefix}.model"):
        vocab_size = _spm_train(
            corpus.split("\n"), prefix, vocab_size,
            model_type="unigram",
            character_coverage=character_coverage,
            shrinking_factor=shrinking_factor,
        )
    sp = spm.SentencePieceProcessor(model_file=f"{prefix}.model")
    return TokenizerWrapper(
        "fsp-unigram", vocab_size, sp, spm_path=f"{prefix}.model",
        hyperparams={"character_coverage": character_coverage, "shrinking_factor": shrinking_factor},
    )


def build_bbpe(
    corpus: str,
    vocab_size: int = 16384,
    min_frequency: int = 1,
) -> TokenizerWrapper:
    """Byte-level BPE — same paradigm as GPT-2/RoBERTa, no unknown tokens."""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=["<s>", "</s>"],
        show_progress=False,
    )
    tok.train_from_iterator([corpus], trainer=trainer)
    return TokenizerWrapper(
        "bbpe", vocab_size, tok,
        hyperparams={"min_frequency": min_frequency},
    )


VARIANT_BUILDERS = {
    "bpe": build_bpe,
    "unigram": build_unigram,
    "morph-hybrid": build_morph_hybrid,
    "fsp-unigram": build_fsp_unigram,
    "bbpe": build_bbpe,
}
