"""
Gradio dashboard for the Meta-Token Optimizer.

Tabs:
  1. Evolution — run the evolver and watch entropy metrics across generations.
  2. Comparison — side-by-side token counts on custom text for each variant.
  3. Injector — save the best tokenizer with provenance manifest.
"""

from __future__ import annotations
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gradio as gr

from src.corpus import load_corpus
from src.entropy_metrics import compute_entropy_metrics
from src.evolver import TokenizerEvolver
from src.injector import inject
from src.tokenizer_factory import VARIANT_BUILDERS
from src.proxy_evaluator import PROXY_TEXT, PROXY_TEXT_ZH, PROXY_TEXTS

_last_evolver: TokenizerEvolver | None = None


# ── Tab 1: Evolution ──────────────────────────────────────────────────────────

def run_evolution(gens: int, pop: int, vocab_size: int, language: str):
    global _last_evolver
    lang_code = "zh" if language.startswith("Chinese") else "en"
    corpus = load_corpus(language=lang_code)
    evolver = TokenizerEvolver(vocab_size=int(vocab_size), language=lang_code)
    evolver.evolve(corpus, generations=int(gens), population_size=int(pop))
    _last_evolver = evolver

    df = pd.read_sql(
        "SELECT * FROM generations WHERE run_id = ?",
        evolver.conn,
        params=(evolver.run_id,),
    )

    plt.close("all")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    palette = plt.cm.tab10.colors
    variants = df["variant"].unique().tolist()

    for i, variant in enumerate(variants):
        sub = (
            df[df["variant"] == variant][["gen", "h1", "chars_per_token", "capacity_util"]]
            .groupby("gen")
            .mean()
            .reset_index()
        )
        c = palette[i % len(palette)]
        axes[0].plot(sub["gen"], sub["h1"], label=variant, color=c, marker="o", markersize=4)
        axes[1].plot(sub["gen"], sub["chars_per_token"], label=variant, color=c, marker="o", markersize=4)
        axes[2].plot(sub["gen"], sub["capacity_util"], label=variant, color=c, marker="o", markersize=4)

    axes[0].set_title("H₁ Unigram Entropy (bits) ↑")
    axes[1].set_title("Chars per Token ↑")
    axes[2].set_title("Capacity Utilization η ↑")
    for ax in axes:
        ax.legend(fontsize=7, loc="lower left")
        ax.set_xlabel("Generation")
        ax.grid(True, alpha=0.3)
    plt.tight_layout()

    summary = (
        df.sort_values("score", ascending=False)
        .groupby("variant")
        .first()
        .reset_index()[["variant", "vocab_size", "score", "h1", "chars_per_token", "capacity_util"]]
        .round(4)
        .rename(columns={
            "variant": "Variant", "vocab_size": "Vocab Size",
            "score": "Score", "h1": "H₁ (bits)",
            "chars_per_token": "Chars/Token", "capacity_util": "Capacity η",
        })
    )

    best = evolver.best
    hp_str = " | ".join(f"{k}={v}" for k, v in best.wrapper.hyperparams.items()) if best else ""
    best_summary = (
        f"**Best:** `{best.wrapper.name}` | vocab={best.wrapper.vocab_size:,} | "
        f"score={best.score:.4f} | H₁={best.metrics['H1_unigram_bits']} bits | "
        f"chars/tok={best.metrics['chars_per_token']}"
        + (f" | {hp_str}" if hp_str else "")
    ) if best else "No result yet."

    # Lock the language selector now that a run has completed
    return fig, summary, best_summary, gr.Radio(interactive=False)


# ── Tab 2: Comparison ─────────────────────────────────────────────────────────

def compare_tokenizers(user_text: str, vocab_size: int, language: str):
    lang_code = "zh" if language.startswith("Chinese") else "en"
    corpus = load_corpus(language=lang_code)
    # morph-hybrid pre-segments on LaTeX patterns — skip for Chinese
    builders = {k: v for k, v in VARIANT_BUILDERS.items()
                if not (lang_code == "zh" and k == "morph-hybrid")}
    rows = []
    for name, builder in builders.items():
        try:
            w = builder(corpus, vocab_size=int(vocab_size),
                        **{"language": lang_code} if name in ("unigram", "fsp-unigram") else {})
            ids = w.encode(user_text)
            m = compute_entropy_metrics(ids, w.actual_vocab_size, user_text)
            rows.append({
                "Variant": name,
                "Token Count": len(ids),
                "Chars/Token": m["chars_per_token"],
                "H₁ (bits)": m["H1_unigram_bits"],
                "Capacity η": m["capacity_utilization"],
                "First 20 IDs": str(ids[:20]),
            })
        except Exception as e:
            rows.append({
                "Variant": name,
                "Token Count": None,
                "Chars/Token": None,
                "H₁ (bits)": None,
                "Capacity η": None,
                "First 20 IDs": f"ERROR: {e}",
            })
    return pd.DataFrame(rows).sort_values("Token Count", na_position="last")


# ── Tab 3: Injector ───────────────────────────────────────────────────────────

def run_inject():
    if _last_evolver is None or _last_evolver.best is None:
        return "Run evolution first."
    path = inject(_last_evolver.best.wrapper)
    return f"Saved to `{path}/`"


# ── Layout ────────────────────────────────────────────────────────────────────

with gr.Blocks(title="Meta-Token Optimizer") as demo:
    gr.Markdown(
        "# Meta-Token Optimizer\n"
        "Evolving tokenizers for maximal information density on scientific corpora."
    )

    lang_selector = gr.Radio(
        ["English (arXiv)", "Chinese (Wikipedia)"],
        value="English (arXiv)",
        label="Corpus Language — fixed for the session once evolution starts",
    )

    with gr.Tab("Evolution"):
        with gr.Row():
            gens  = gr.Slider(2, 20, value=12, step=1,   label="Generations")
            pop   = gr.Slider(4, 16, value=8,  step=1,   label="Population Size")
            vocab = gr.Slider(8192, 32768, value=16384, step=4096, label="Base Vocab Size")
        run_btn   = gr.Button("Run Evolution", variant="primary")
        gr.Markdown("### Entropy Metrics Across Generations")
        evo_plot  = gr.Plot(format="png")
        evo_table = gr.DataFrame(label="Best Score per Variant")
        best_md   = gr.Markdown()
        run_btn.click(
            run_evolution,
            [gens, pop, vocab, lang_selector],
            [evo_plot, evo_table, best_md, lang_selector],
        )

    with gr.Tab("Token Comparison"):
        cmp_text = gr.Textbox(
            value=PROXY_TEXT,
            label="Text to tokenize",
            lines=6,
        )
        cmp_vocab = gr.Slider(8192, 32768, value=16384, step=4096, label="Vocab Size")
        cmp_btn   = gr.Button("Compare All Variants")
        cmp_table = gr.DataFrame(label="Token counts per variant")
        cmp_btn.click(compare_tokenizers, [cmp_text, cmp_vocab, lang_selector], cmp_table)

        # Update default comparison text when language changes
        lang_selector.change(
            fn=lambda lang: PROXY_TEXTS["zh" if lang.startswith("Chinese") else "en"],
            inputs=lang_selector,
            outputs=cmp_text,
        )

    with gr.Tab("Inject Best"):
        gr.Markdown(
            "Saves the best tokenizer from the last evolution run to "
            "`tokenizers/best_tokenizer/` with a provenance manifest."
        )
        inj_btn = gr.Button("Inject Best Tokenizer")
        inj_out = gr.Markdown()
        inj_btn.click(run_inject, [], inj_out)


if __name__ == "__main__":
    demo.launch()
