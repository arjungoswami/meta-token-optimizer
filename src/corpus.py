from datasets import load_dataset
import os

CORPUS_PATHS = {
    "en": "data/scientific_corpus.txt",
    "zh": "data/chinese_corpus.txt",
}


def load_corpus(max_chars: int = 1_000_000, language: str = "en") -> str:
    if language not in CORPUS_PATHS:
        raise ValueError(f"language must be 'en' or 'zh', got {language!r}")
    path = CORPUS_PATHS[language]
    os.makedirs("data", exist_ok=True)
    if not os.path.exists(path):
        if language == "en":
            print("Downloading English scientific corpus (this runs once)...")
            ds = load_dataset("ccdv/arxiv-summarization", split="train[:5%]")
            text = "\n\n".join(
                "\n".join(p for p in [ex.get("abstract"), ex.get("article")] if p)
                for ex in ds
            )
        else:
            print("Downloading Chinese Wikipedia corpus (this runs once)...")
            ds = load_dataset("wikimedia/wikipedia", "20231101.zh", split="train[:5%]")
            text = "\n\n".join(ex["text"] for ex in ds if ex.get("text"))
        with open(path, "w", encoding="utf-8") as f:
            f.write(text[:max_chars])
        print(f"Corpus saved: {min(len(text), max_chars):,} chars → {path}")
    with open(path, encoding="utf-8") as f:
        return f.read(max_chars)
