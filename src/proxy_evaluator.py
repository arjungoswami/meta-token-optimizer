"""
Proxy evaluator: measures how efficiently a tokenizer handles held-out
scientific text without requiring a trained language model.

Primary signal: token count on a canonical scientific snippet (lower = better
compression of domain-specific content). A secondary diversity score rewards
tokenizers that don't collapse the snippet into a handful of very common tokens.
"""

from __future__ import annotations
from collections import Counter
import numpy as np
from src.tokenizer_factory import TokenizerWrapper

PROXY_TEXT = (
    "The eigenvalue problem for the Schrödinger equation H\\psi = E\\psi, where "
    "H = -\\frac{\\hbar^2}{2m}\\nabla^2 + V(r), admits closed-form solutions "
    "\\psi_{nlm}(r,\\theta,\\phi) for the hydrogen atom. "
    "We propose a novel multi-head attention variant: "
    "\\mathrm{Attention}(Q,K,V) = \\mathrm{softmax}\\!\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right)V "
    "applied to molecular graph embeddings G=(\\mathcal{V},\\mathcal{E}). "
    "Algorithm 1 iterates: x_{t+1} = x_t - \\eta \\nabla_{x} \\mathcal{L}(x_t; \\theta) "
    "until \\|\\nabla \\mathcal{L}\\|_2 < \\epsilon. "
    "Table 1 reports BLEU, ROUGE-L, and BERTScore across five baselines."
)


def proxy_score(wrapper: TokenizerWrapper, text: str = PROXY_TEXT) -> dict[str, float]:
    ids = wrapper.encode(text)
    n = len(ids)
    if n == 0:
        return {"proxy_token_count": 0, "proxy_diversity": 0.0, "proxy_chars_per_token": 0.0}

    # Diversity: entropy of token distribution on the snippet
    counts = Counter(ids)
    probs = np.array(list(counts.values()), dtype=np.float64) / n
    diversity = float(-np.sum(probs * np.log2(probs + 1e-15)))

    return {
        "proxy_token_count":    n,
        "proxy_diversity":      round(diversity, 4),
        "proxy_chars_per_token": round(len(text) / n, 4),
    }
