"""
Information-theoretic metrics for tokenizer evaluation.

Implements the framework from Erdogan et al. (arXiv:2601.09039):
  H₁  — unigram Shannon entropy (token diversity; higher = better vocab utilisation)
  H₂  — bigram conditional entropy H(t_i | t_{i-1}) (lower = more local regularity absorbed)
  bits/token — effective information per token
  chars/token — compression efficiency (higher = fewer tokens for same text)
  capacity utilisation η = H₁ / log₂(V) — how fully the vocab is exploited
"""

from __future__ import annotations
import numpy as np
from collections import Counter


def compute_entropy_metrics(
    token_ids: list[int],
    vocab_size: int,
    source_text: str,
) -> dict[str, float]:
    n = len(token_ids)
    if n == 0:
        return {
            "H1_unigram_bits": 0.0,
            "H2_conditional_bits": 0.0,
            "bits_per_token": 0.0,
            "chars_per_token": 0.0,
            "compression_ratio": 0.0,
            "capacity_utilization": 0.0,
            "token_count": 0,
        }

    # H1: unigram entropy
    counts = Counter(token_ids)
    probs = np.array(list(counts.values()), dtype=np.float64) / n
    h1 = float(-np.sum(probs * np.log2(probs)))

    # H2: conditional bigram entropy  H(t_i | t_{i-1})
    h2 = 0.0
    if n > 1:
        bigram_counts: Counter = Counter(zip(token_ids[:-1], token_ids[1:]))
        for (a, b), cnt_ab in bigram_counts.items():
            p_ab = cnt_ab / (n - 1)
            p_a = counts[a] / n
            h2 -= p_ab * np.log2(p_ab / p_a)
        h2 = float(h2)

    chars_per_token = len(source_text) / n
    capacity_util = h1 / np.log2(max(vocab_size, 2))

    return {
        "H1_unigram_bits":    round(h1, 4),
        "H2_conditional_bits": round(h2, 4),
        "bits_per_token":     round(h1, 4),
        "chars_per_token":    round(chars_per_token, 4),
        "compression_ratio":  round(chars_per_token, 4),
        "capacity_utilization": round(capacity_util, 4),
        "token_count":        n,
    }
