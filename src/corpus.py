from datasets import load_dataset
import os

def load_corpus(max_chars=1_000_000):
    os.makedirs("data", exist_ok=True)
    if not os.path.exists("data/scientific_corpus.txt"):
        ds = load_dataset("arxiv", split="train[:2%]")  # ~2026 snapshot
        text = "\n\n".join([f"ABSTRACT: {ex['abstract']}\nEQUATIONS: {ex.get('comments','')}" for ex in ds])
        with open("data/scientific_corpus.txt", "w") as f:
            f.write(text[:max_chars])
    with open("data/scientific_corpus.txt") as f:
        return f.read()