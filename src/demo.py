"""
Gradio dashboard for the Unigram Tokenizer Optimizer.

Tabs:
  1. Grid Search  — run the 2D optimizer and inspect heatmaps.
  2. Inspect Point — tokenize custom text at a specific (vocab_size, sf) point.
"""

from __future__ import annotations
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gradio as gr

from src.corpus import load_corpus
from src.tokenizer import build_unigram
from src.metrics import compute_metrics, composite_score
from src.optimizer import (
    UnigramOptimizer,
    DEFAULT_VOCAB_SIZES,
    DEFAULT_SHRINKING_FACTORS,
)

_last_optimizer: UnigramOptimizer | None = None
_last_vocab_sizes: list[int] = DEFAULT_VOCAB_SIZES
_last_shrinking_factors: list[float] = DEFAULT_SHRINKING_FACTORS


# ── Tab 1: Grid Search ────────────────────────────────────────────────────────

def run_grid(vocab_sizes_str: str, shrinking_factors_str: str, max_chars: int):
    global _last_optimizer, _last_vocab_sizes, _last_shrinking_factors

    vocab_sizes       = sorted(set(int(v.strip())   for v in vocab_sizes_str.split(",")))
    shrinking_factors = sorted(set(float(v.strip()) for v in shrinking_factors_str.split(",")))

    corpus    = load_corpus(max_chars=int(max_chars))
    optimizer = UnigramOptimizer()
    optimizer.run(corpus, vocab_sizes=vocab_sizes, shrinking_factors=shrinking_factors)

    _last_optimizer         = optimizer
    _last_vocab_sizes       = vocab_sizes
    _last_shrinking_factors = shrinking_factors

    VS, SF, Z_ll, Z_score = optimizer.grid_arrays(vocab_sizes, shrinking_factors)
    fig = _make_heatmaps(VS, SF, Z_ll, Z_score)

    rows = [
        {
            "Vocab Size":       p.vocab_size,
            "Shrinking Factor": p.shrinking_factor,
            "Score":            round(p.score, 4),
            "H₁ (bits)":        p.metrics["h1_bits"],
            "Chars/Token":      p.metrics["chars_per_token"],
            "Capacity η":       p.metrics["capacity_utilization"],
            "MLL (nats/tok)":   p.metrics["marginal_log_likelihood"],
            "STR":              p.metrics["single_token_retention"],
        }
        for p in sorted(optimizer.results, key=lambda p: p.score, reverse=True)
    ]
    df = pd.DataFrame(rows)

    best = optimizer.best
    best_md = (
        f"**Global optimum:** vocab={best.vocab_size:,} | "
        f"shrinking_factor={best.shrinking_factor} | score={best.score:.4f} | "
        f"H₁={best.metrics['h1_bits']} bits | "
        f"MLL={best.metrics['marginal_log_likelihood']} nats/tok | "
        f"STR={best.metrics['single_token_retention']:.3f}"
    ) if best else "No results yet."

    return fig, df, best_md


def _make_heatmaps(VS, SF, Z_ll, Z_score) -> plt.Figure:
    plt.close("all")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    def _edges(arr):
        arr = np.array(arr, dtype=float)
        mid   = (arr[:-1] + arr[1:]) / 2
        left  = arr[0]  - (arr[1]  - arr[0])  / 2
        right = arr[-1] + (arr[-1] - arr[-2]) / 2
        return np.concatenate([[left], mid, [right]])

    VS_edges = _edges(VS)
    SF_edges = _edges(SF)
    VS_grid, SF_grid = np.meshgrid(VS_edges, SF_edges)

    def _heatmap(ax, Z, title, cmap, fmt):
        masked = np.ma.masked_invalid(Z)
        im = ax.pcolormesh(VS_grid, SF_grid, masked, cmap=cmap, shading="flat")
        plt.colorbar(im, ax=ax, label=title)
        ax.set_xlabel("Vocab Size")
        ax.set_ylabel("Shrinking Factor")
        ax.set_title(title)
        ax.set_xticks(VS)
        ax.set_xticklabels([str(v) for v in VS], rotation=45, ha="right", fontsize=7)
        ax.set_yticks(SF)
        for i, sf in enumerate(SF):
            for j, vs in enumerate(VS):
                if not np.isnan(Z[i, j]):
                    ax.text(vs, sf, fmt.format(Z[i, j]),
                            ha="center", va="center", fontsize=6, color="white")

    _heatmap(ax1, Z_ll,    "Marginal Log-Likelihood (nats/tok) ↑", "viridis", "{:.1f}")
    _heatmap(ax2, Z_score, "Composite Score ↑",                    "plasma",  "{:.3f}")

    if not np.all(np.isnan(Z_score)):
        best_idx = np.unravel_index(np.nanargmax(Z_score), Z_score.shape)
        ax2.plot(VS[best_idx[1]], SF[best_idx[0]], "r*", markersize=14, label="optimum")
        ax2.legend(fontsize=8)

    plt.tight_layout()
    return fig


# ── Tab 2: Inspect Point ──────────────────────────────────────────────────────

def inspect_point(vocab_size: int, shrinking_factor: float, user_text: str, max_chars: int):
    corpus  = load_corpus(max_chars=int(max_chars))
    wrapper = build_unigram(corpus, vocab_size=int(vocab_size),
                            shrinking_factor=float(shrinking_factor))
    metrics = compute_metrics(wrapper, corpus)
    score   = composite_score(metrics)

    ids    = wrapper.encode(user_text)
    pieces = [wrapper.piece(i) for i in ids]
    lps    = [round(wrapper.log_prob(i), 3) for i in ids]

    words     = [w for w in user_text.split() if w]
    fertility = len(ids) / max(len(words), 1)

    token_df = pd.DataFrame({
        "Position": list(range(len(ids))),
        "Token ID": ids,
        "Piece":    pieces,
        "Length":   [len(p.lstrip("▁")) for p in pieces],
        "Log-Prob": lps,
    })

    summary = (
        f"**vocab={wrapper.actual_vocab_size:,} | sf={shrinking_factor} | "
        f"score={score:.4f}**\n\n"
        f"H₁={metrics['h1_bits']} bits | "
        f"chars/tok={metrics['chars_per_token']} | "
        f"capacity η={metrics['capacity_utilization']} | "
        f"MLL={metrics['marginal_log_likelihood']} nats/tok | "
        f"STR={metrics['single_token_retention']:.3f} | "
        f"**fertility={fertility:.2f} tok/word**"
    )

    plt.close("all")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3))

    lengths = token_df["Length"].tolist()
    ax1.hist(lengths, bins=range(0, max(lengths) + 2), color="steelblue", edgecolor="white")
    ax1.set_title("Piece Length Distribution")
    ax1.set_xlabel("Piece length (chars)")
    ax1.set_ylabel("Count")
    ax1.axvline(np.mean(lengths), color="red", linestyle="--", linewidth=1,
                label=f"mean={np.mean(lengths):.1f}")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    ax2.hist(lps, bins=20, color="darkorange", edgecolor="white")
    ax2.set_title("Log-Prob Distribution")
    ax2.set_xlabel("Log-prob (nats)")
    ax2.set_ylabel("Count")
    ax2.axvline(np.mean(lps), color="red", linestyle="--", linewidth=1,
                label=f"mean={np.mean(lps):.2f}")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    return summary, token_df, fig


# ── Layout ────────────────────────────────────────────────────────────────────

_DEFAULT_VOCAB_STR = ", ".join(str(v) for v in DEFAULT_VOCAB_SIZES)
_DEFAULT_SF_STR    = ", ".join(str(f) for f in DEFAULT_SHRINKING_FACTORS)

with gr.Blocks(title="Unigram Tokenizer Optimizer") as demo:
    gr.Markdown(
        "# Unigram Tokenizer Optimizer\n"
        "2D grid search over vocab size × pruning rate for the SentencePiece "
        "Unigram tokenizer on arXiv scientific text."
    )

    with gr.Tab("Grid Search"):
        with gr.Row():
            vocab_input = gr.Textbox(
                value=_DEFAULT_VOCAB_STR,
                label="Vocab sizes (comma-separated)",
            )
            sf_input = gr.Textbox(
                value=_DEFAULT_SF_STR,
                label="Shrinking factors (comma-separated)",
            )
            max_chars_slider = gr.Slider(
                500_000, 10_000_000, value=5_000_000, step=500_000,
                label="Corpus size (chars)",
            )
        run_btn   = gr.Button("Run Grid Search", variant="primary")
        gr.Markdown("### Log-Likelihood and Composite Score Heatmaps")
        grid_plot  = gr.Plot(format="png")
        grid_table = gr.DataFrame(label="All grid points (sorted by score)")
        best_md    = gr.Markdown()
        run_btn.click(
            run_grid,
            [vocab_input, sf_input, max_chars_slider],
            [grid_plot, grid_table, best_md],
        )

    with gr.Tab("Inspect Point"):
        with gr.Row():
            vs_slider = gr.Slider(1000, 64000, value=16384, step=1000, label="Vocab Size")
            sf_slider = gr.Slider(0.50, 0.99,  value=0.75,  step=0.01, label="Shrinking Factor")
            mc_slider = gr.Slider(500_000, 10_000_000, value=5_000_000, step=500_000,
                                  label="Corpus size (chars)")
        text_input = gr.Textbox(
            value=(
                "The eigenvalue decomposition of the Hessian matrix reveals "
                "the curvature of the loss landscape near a critical point."
            ),
            label="Text to tokenize",
            lines=3,
        )
        inspect_btn   = gr.Button("Tokenize")
        inspect_md    = gr.Markdown()
        inspect_table = gr.DataFrame(label="Token breakdown")
        gr.Markdown(
            "### Diagnostic Histograms\n"
            "**Piece Length Distribution** — healthy range: peak at **3–6 chars**. "
            "A spike at 1–2 chars indicates over-segmentation (vocabulary too small or pruning too aggressive). "
            "Pieces of length 1 are almost always single characters used as fallback.\n\n"
            "**Log-Prob Distribution** — healthy range: most pieces between **-2 and -7 nats** "
            "with a smooth tail. Pieces below -10 nats are effectively out-of-vocabulary and signal "
            "rare or unseen substrings. A heavy left tail means the tokenizer struggles with the input domain.\n\n"
            "**Fertility** (shown in summary) — healthy range: **1.0–1.5 tok/word** for English scientific text. "
            "Above 1.8 is a warning sign of over-segmentation; above 2.5 is likely too aggressive."
        )
        inspect_plot = gr.Plot(format="png")
        inspect_btn.click(
            inspect_point,
            [vs_slider, sf_slider, text_input, mc_slider],
            [inspect_md, inspect_table, inspect_plot],
        )


if __name__ == "__main__":
    demo.launch()
