from datasets import load_dataset
import os

CORPUS_PATH = "data/scientific_corpus.txt"


def _extract_text(ex: dict) -> str:
    parts = []
    if ex.get("abstract"):
        parts.append(f"ABSTRACT: {ex['abstract']}")
    if ex.get("article"):
        parts.append(ex["article"][:500])
    return "\n".join(parts)


def load_corpus(max_chars: int = 1_000_000) -> str:
    os.makedirs("data", exist_ok=True)
    if not os.path.exists(CORPUS_PATH):
        print("Downloading arXiv corpus (this runs once)...")
        ds = load_dataset("ccdv/arxiv-summarization", split="train[:5%]", trust_remote_code=True)
        text = "\n\n".join(_extract_text(ex) for ex in ds)
        with open(CORPUS_PATH, "w", encoding="utf-8") as f:
            f.write(text[:max_chars])
        print(f"Corpus saved: {min(len(text), max_chars):,} chars → {CORPUS_PATH}")
    with open(CORPUS_PATH, encoding="utf-8") as f:
        return f.read(max_chars)
