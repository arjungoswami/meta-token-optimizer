from datasets import load_dataset
import os
import re

CORPUS_PATH = "data/scientific_corpus.txt"


def _extract_text(ex: dict) -> str:
    parts = []
    if ex.get("abstract"):
        parts.append(f"ABSTRACT: {ex['abstract']}")
    equations = re.findall(r"\$[^$\n]{1,200}\$", ex.get("abstract", ""))
    if equations:
        parts.append("EQUATIONS: " + "  ".join(equations))
    if ex.get("comments"):
        parts.append(f"NOTES: {ex['comments']}")
    return "\n".join(parts)


def load_corpus(max_chars: int = 1_000_000) -> str:
    os.makedirs("data", exist_ok=True)
    if not os.path.exists(CORPUS_PATH):
        print("Downloading arXiv corpus (this runs once)...")
        ds = load_dataset("arxiv", split="train[:5%]")
        text = "\n\n".join(_extract_text(ex) for ex in ds)
        with open(CORPUS_PATH, "w", encoding="utf-8") as f:
            f.write(text[:max_chars])
        print(f"Corpus saved: {min(len(text), max_chars):,} chars → {CORPUS_PATH}")
    with open(CORPUS_PATH, encoding="utf-8") as f:
        return f.read(max_chars)
