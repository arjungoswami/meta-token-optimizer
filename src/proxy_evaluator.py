"""
Proxy evaluator: measures how efficiently a tokenizer handles held-out
text without requiring a trained language model.

Primary signal: token count on a canonical snippet (lower = better
compression). A secondary diversity score rewards tokenizers that don't
collapse the snippet into a handful of very common tokens.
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

PROXY_TEXT_ZH = (
    "量子力学是描述微观粒子运动规律的物理学理论。"
    "薛定谔方程是量子力学的基本方程，描述了量子态随时间的演化。"
    "在统计学习理论中，支持向量机通过寻找最优超平面来实现分类任务。"
    "深度神经网络由多层非线性变换组成，能够自动提取数据的层次化特征表示。"
    "自然语言处理领域的预训练语言模型在机器翻译、文本摘要等任务上取得了显著进展。"
    "图神经网络通过聚合邻居节点的信息来学习图结构数据的表示。"
    "强化学习算法通过与环境的交互来学习最优策略，在围棋和电子游戏中超越了人类水平。"
)

PROXY_TEXTS = {"en": PROXY_TEXT, "zh": PROXY_TEXT_ZH}


def proxy_score(wrapper: TokenizerWrapper, language: str = "en") -> dict[str, float]:
    text = PROXY_TEXTS.get(language, PROXY_TEXT)
    ids = wrapper.encode(text)
    n = len(ids)
    if n == 0:
        return {"proxy_token_count": 0, "proxy_diversity": 0.0, "proxy_chars_per_token": 0.0}

    counts = Counter(ids)
    probs = np.array(list(counts.values()), dtype=np.float64) / n
    diversity = float(-np.sum(probs * np.log2(probs + 1e-15)))

    return {
        "proxy_token_count":     n,
        "proxy_diversity":       round(diversity, 4),
        "proxy_chars_per_token": round(len(text) / n, 4),
    }
