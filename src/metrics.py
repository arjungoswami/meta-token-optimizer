"""
Scoring metrics for the Unigram tokenizer optimizer.

Composite score components
──────────────────────────
1. H₁ — unigram Shannon entropy (token diversity; higher = better)
2. chars/token — compression efficiency (higher = fewer tokens for same text)
3. capacity utilization η = H₁ / log₂(V) — how fully the vocabulary is exploited
4. marginal log-likelihood — mean Viterbi log-prob per token under the Unigram model
   (higher / less negative = model fits the corpus better)
5. single-token retention rate — fraction of whitespace words encoded as exactly
   one token (higher = better coverage of whole-word units)

Overlap analysis
────────────────
H₁ and η are correlated (η = H₁ / log₂V) but not redundant: η adds the
vocab-size dimension, rewarding a small vocabulary that achieves the same
diversity as a large one.

H₁ (empirical) and MLL (model-assigned) are related but diverge when the
learned Unigram distribution differs from the empirical distribution, which
happens under aggressive pruning. Including both surfaces the gap between
empirical coverage and model confidence.

chars/token and MLL both relate to compression but from different angles:
chars/token is purely about sequence length, MLL is about probability mass.
They are kept as independent terms.

Proxy model components (scaffolded — enabled via USE_PROXY_MODEL flag)
───────────────────────────────────────────────────────────────────────
6. proxy_perplexity  — perplexity of a small transformer trained on the tokenized corpus
7. proxy_speed       — tokens/sec throughput during proxy model training
8. proxy_task_acc    — accuracy on a held-out generative task (more sensitive to
                       tokenization quality than perplexity alone)
"""

from __future__ import annotations
import random
import numpy as np
from collections import Counter
from src.tokenizer import UnigramWrapper

# ── Normalization ceilings (calibrated for English scientific text) ───────────
_H1_CEIL   = 14.0   # bits; theoretical max for ~16k vocab
_CPT_CEIL  = 7.0    # chars/token; typical upper bound for English
_MLL_FLOOR = -15.0  # nats; lower bound for rare-token log-probs


def compute_metrics(
    wrapper: UnigramWrapper,
    corpus: str,
    word_sample_size: int = 5000,
) -> dict:
    token_ids = wrapper.encode(corpus)
    n = len(token_ids)

    if n == 0:
        return _empty_metrics()

    # ── H₁: unigram Shannon entropy ──────────────────────────────────────────
    counts = Counter(token_ids)
    probs  = np.array(list(counts.values()), dtype=np.float64) / n
    h1     = float(-np.sum(probs * np.log2(probs)))

    # ── chars/token & capacity utilization ───────────────────────────────────
    chars_per_token  = len(corpus) / n
    capacity_util    = h1 / np.log2(max(wrapper.actual_vocab_size, 2))

    # ── Marginal log-likelihood (Viterbi approximation, nats/token) ──────────
    log_probs = wrapper.token_log_probs(token_ids)
    mll       = float(np.mean(log_probs))   # mean nats per token; negative

    # ── Single-token retention rate ───────────────────────────────────────────
    words  = [w for w in corpus.split() if w]
    sample = random.sample(words, min(word_sample_size, len(words)))
    retained = sum(1 for w in sample if len(wrapper.encode(w)) == 1)
    str_rate = retained / len(sample) if sample else 0.0

    return {
        "h1_bits":                  round(h1, 4),
        "chars_per_token":          round(chars_per_token, 4),
        "capacity_utilization":     round(capacity_util, 4),
        "marginal_log_likelihood":  round(mll, 4),
        "single_token_retention":   round(str_rate, 4),
        "token_count":              n,
    }


def composite_score(metrics: dict, use_proxy: bool = False, proxy_metrics: dict | None = None) -> float:
    """
    Weighted composite score in [0, 1].

    Without proxy model (default):
      0.25 × H₁_norm  +  0.25 × cpt_norm  +  0.15 × capacity_util
      + 0.20 × mll_norm  +  0.15 × single_token_retention

    With proxy model (use_proxy=True):
      Weights are redistributed to include perplexity (0.15),
      training speed (0.05), and downstream task accuracy (0.05).
    """
    h1_norm  = min(metrics["h1_bits"] / _H1_CEIL, 1.0)
    cpt_norm = min(metrics["chars_per_token"] / _CPT_CEIL, 1.0)
    cap_util = metrics["capacity_utilization"]
    # MLL is negative nats; map [_MLL_FLOOR, 0] → [0, 1]
    mll_norm = min(1.0, max(0.0, (metrics["marginal_log_likelihood"] - _MLL_FLOOR) / (-_MLL_FLOOR)))
    str_rate = metrics["single_token_retention"]

    if not use_proxy:
        return (
            0.25 * h1_norm
            + 0.25 * cpt_norm
            + 0.15 * cap_util
            + 0.20 * mll_norm
            + 0.15 * str_rate
        )

    # Proxy model terms — only reached when use_proxy=True and proxy_metrics provided
    pm = proxy_metrics or {}
    perp_norm  = pm.get("proxy_perplexity_norm", 0.0)
    speed_norm = pm.get("proxy_speed_norm", 0.0)
    task_norm  = pm.get("proxy_task_accuracy", 0.0)

    return (
        0.20 * h1_norm
        + 0.20 * cpt_norm
        + 0.10 * cap_util
        + 0.15 * mll_norm
        + 0.10 * str_rate
        + 0.15 * perp_norm
        + 0.05 * speed_norm
        + 0.05 * task_norm
    )


def _empty_metrics() -> dict:
    return {
        "h1_bits": 0.0,
        "chars_per_token": 0.0,
        "capacity_utilization": 0.0,
        "marginal_log_likelihood": 0.0,
        "single_token_retention": 0.0,
        "token_count": 0,
    }
