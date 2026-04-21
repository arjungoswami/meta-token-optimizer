from datasets import load_dataset
import os

CORPUS_PATH = "data/corpus.txt"
VALID_PATH  = "data/corpus_valid.txt"


def load_corpus(max_chars: int = 5_000_000) -> str:
    os.makedirs("data", exist_ok=True)
    if not os.path.exists(CORPUS_PATH):
        print("Downloading arXiv scientific corpus (runs once)...")
        ds = load_dataset("ccdv/arxiv-summarization", split="train[:20%]")
        text = "\n\n".join(
            "\n".join(p for p in [ex.get("abstract"), ex.get("article")] if p)
            for ex in ds
        )
        with open(CORPUS_PATH, "w", encoding="utf-8") as f:
            f.write(text[:max_chars])
        print(f"Corpus saved: {min(len(text), max_chars):,} chars → {CORPUS_PATH}")
    with open(CORPUS_PATH, encoding="utf-8") as f:
        return f.read(max_chars)


def load_validation(max_chars: int = 100_000) -> str:
    """Held-out validation split — used for proxy model perplexity."""
    os.makedirs("data", exist_ok=True)
    if not os.path.exists(VALID_PATH):
        print("Downloading arXiv validation split (runs once)...")
        ds = load_dataset("ccdv/arxiv-summarization", split="validation[:10%]")
        text = "\n\n".join(
            "\n".join(p for p in [ex.get("abstract"), ex.get("article")] if p)
            for ex in ds
        )
        with open(VALID_PATH, "w", encoding="utf-8") as f:
            f.write(text[:max_chars])
        print(f"Validation saved: {min(len(text), max_chars):,} chars → {VALID_PATH}")
    with open(VALID_PATH, encoding="utf-8") as f:
        return f.read(max_chars)
