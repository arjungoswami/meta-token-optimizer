# Unigram Tokenizer Optimizer

Systematic 2D grid search over the SentencePiece Unigram tokenizer's two
principal hyperparameters — **vocabulary size** and **EM pruning rate** — to
find the globally optimal tokenizer for English scientific text.

---

## The Unigram Algorithm

The Unigram Language Model tokenizer (Kudo 2018, arXiv:1804.10959) treats
tokenization as a probabilistic latent-variable problem.

**Training**

1. **Initialization** — build a large seed vocabulary of all substrings up to a
   fixed length (typically the top 1M substrings by frequency from the corpus).
   Assign each piece an initial log-probability proportional to its frequency.

2. **EM loop** — iterate until convergence:
   - **E-step**: for each sentence in the corpus, compute the marginal
     probability of every possible segmentation using the forward-backward
     algorithm over the current vocabulary.  The expected count of each piece
     across all segmentations is accumulated.
   - **M-step**: re-estimate each piece's log-probability as the log of its
     expected count normalized over all pieces.
   - **Pruning**: remove the bottom `(1 − shrinking_factor)` fraction of pieces
     by their contribution to the total log-likelihood (i.e. pieces whose
     removal causes the smallest drop in corpus log-likelihood are eliminated).
     This step is what `shrinking_factor` controls.

3. **Termination** — stop when the vocabulary reaches the target `vocab_size`.

**Inference**

Given a trained vocabulary, the Viterbi algorithm finds the single most
probable segmentation of an input string in O(n × L) time, where n is the
string length and L is the maximum piece length.

Because each EM step is guaranteed to not decrease the total log-likelihood,
the algorithm always converges — but to a local optimum, not necessarily the
global one.  The landscape over (vocab_size, shrinking_factor) may therefore
have multiple distinct local optima, which is the motivation for a systematic
grid search.

---

## Unigram vs BPE

| Property | Unigram LM | BPE |
|---|---|---|
| **Algorithm** | Probabilistic EM on a shrinking vocabulary | Deterministic greedy merge of the most frequent pair |
| **Segmentation** | Samples or Viterbi-decodes the most probable segmentation | Single deterministic segmentation |
| **Multiple segmentations** | Supported natively (lattice) — useful for data augmentation | Not supported |
| **Vocabulary quality** | Optimizes likelihood directly — pieces earn their place | Greedy merges can include high-frequency but low-information pairs |
| **Morphologically rich text** | Strong — probabilistic model naturally handles inflections | Weaker — merges driven by raw frequency, not linguistic structure |
| **Mathematical / LaTeX text** | Moderate — rare symbols may be over-segmented without pre-tokenization | Consistent — byte-level fallback handles any symbol |
| **Training speed** | Slower (forward-backward per sentence per EM iteration) | Fast (single pass over bigrams) |
| **Hyperparameter sensitivity** | High — vocab size and shrinking_factor interact non-linearly | Lower — vocab size is the main knob |
| **Convergence guarantee** | Local optimum only | Deterministic result for a given vocab size |
| **Compression efficiency** | Generally better on morphologically diverse corpora | Better on short, fixed-form tokens (code, URLs) |

**Why Unigram for scientific text**: arXiv papers contain dense morphological
variation (nominalization, compounding, Latin/Greek roots), mathematical
notation, and rare domain terms.  The Unigram model's probabilistic foundation
better captures the long-tail distribution of these tokens compared to
frequency-driven BPE merges.

---

## Scoring Objective

```
score = 0.25 × H₁_norm                   # token diversity
      + 0.25 × chars_per_token_norm       # compression efficiency
      + 0.15 × capacity_utilization       # vocab exploitation η = H₁/log₂V
      + 0.20 × marginal_ll_norm           # model fit quality (Viterbi log-prob)
      + 0.15 × single_token_retention     # fraction of words encoded as 1 token
```

**Overlap analysis**:
- H₁ and η are correlated (η = H₁/log₂V) but not redundant: η adds the
  vocab-size dimension, rewarding a compact vocabulary with high diversity.
- H₁ (empirical entropy) and MLL (model log-prob) diverge under aggressive
  pruning, surfacing the gap between empirical coverage and model confidence.
  Both are retained as independent diagnostic signals.

**Proxy model** (disabled by default, set `USE_PROXY_MODEL = True` in
`src/proxy_model.py`): adds perplexity, training throughput, and generative
task accuracy from a small 2-layer transformer trained on the tokenized corpus.
Weights are rebalanced automatically when the proxy is enabled.

---

## 2D Search Space

The two hyperparameters form a 2D landscape:

- **vocab_size** ∈ {4096, 8192, 12288, 16384, 24576, 32768}
- **shrinking_factor** ∈ {0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95}

Because EM finds local optima, different starting points in this space
converge to different tokenizers.  The grid search evaluates all combinations,
producing two heatmaps:
- **Log-likelihood surface** — shows where the Unigram model fits the corpus best
- **Composite score surface** — shows where the overall tokenizer quality peaks

The global optimum on the score surface may differ from the log-likelihood
optimum, which is intentional: maximizing log-likelihood alone can lead to
over-large vocabularies with poor compression.

---

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Step 1: download corpus (runs once)
python -c "from src.corpus import load_corpus; load_corpus()"

# Step 2: run 2D grid search
python run_optimizer.py

# Step 3: launch dashboard
python -m src.demo
```

## CLI Options

| Flag | Default | Description |
|---|---|---|
| `--vocab_sizes` | 4096 8192 12288 16384 24576 32768 | Vocabulary sizes to evaluate |
| `--shrinking_factors` | 0.60 0.70 0.75 0.80 0.85 0.90 0.95 | Pruning rates per EM iteration |
| `--max_chars` | 1,000,000 | Corpus size cap (chars) |

## Project Layout

```
unigram_optimizer/
├── src/
│   ├── corpus.py        # arXiv corpus download + validation split
│   ├── tokenizer.py     # UnigramWrapper + build_unigram (cached SPM training)
│   ├── metrics.py       # H₁, chars/token, capacity η, MLL, STR + composite score
│   ├── proxy_model.py   # small transformer scaffolding (USE_PROXY_MODEL flag)
│   ├── optimizer.py     # 2D grid search + SQLite persistence + grid_arrays()
│   └── demo.py          # Gradio dashboard (heatmaps + point inspector)
├── run_optimizer.py     # CLI entrypoint
├── requirements.txt
└── README.md
```
