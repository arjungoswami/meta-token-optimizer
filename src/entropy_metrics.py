import numpy as np
from collections import Counter

def compute_entropy_metrics(token_ids: list[int], vocab_size: int):
    counts = Counter(token_ids)
    probs = np.array(list(counts.values()), dtype=float) / sum(counts.values())
    h1 = -np.sum(probs * np.log2(probs + 1e-12))  # bits
    bits_per_token = h1
    tokens_per_char = len(token_ids) / 500_000  # approximate
    return {
        "H1_unigram_bits": round(h1, 3),
        "bits_per_token": round(bits_per_token, 3),
        "compression_ratio": round(1 / tokens_per_char, 3),
        "tokens_per_char": round(tokens_per_char, 4)
    }