# Architecture

## Component diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        Meta-Token-Optimizer                             │
│                                                                         │
│  ┌──────────────┐     ┌───────────────────────────────────────────────┐ │
│  │  corpus.py   │────▶│              tokenizer_factory.py             │ │
│  │              │     │                                               │ │
│  │ arXiv (:5%)  │     │  build_bpe()        → TokenizerWrapper (HF)  │ │
│  │ abstracts +  │     │  build_bbpe()       → TokenizerWrapper (HF)  │ │
│  │ LaTeX eqns   │     │  build_unigram()    → TokenizerWrapper (SPM) │ │
│  │              │     │  build_morph_hybrid()→TokenizerWrapper (HF)  │ │
│  └──────────────┘     │  build_fsp_unigram()→TokenizerWrapper (SPM)  │ │
│                        └───────────────┬───────────────────────────────┘ │
│                                        │ TokenizerWrapper                │
│                                        ▼                                 │
│  ┌──────────────────────────────────────────────────────────────────┐    │
│  │                          evolver.py                              │    │
│  │                                                                  │    │
│  │  Generation loop:                                                │    │
│  │    for each individual:                                          │    │
│  │      entropy_metrics.py → H₁, H₂, chars/token, η               │    │
│  │      proxy_evaluator.py → token count on held-out snippet        │    │
│  │      composite score → persist to SQLite                         │    │
│  │    elite selection (top 50%)                                     │    │
│  │    meta-biased mutation (vocab size from top configs)            │    │
│  │    ◀────────────────── self-feedback loop ──────────────────▶    │    │
│  └─────────────────────────────┬────────────────────────────────────┘    │
│                                │ best TokenizerWrapper                   │
│                                ▼                                         │
│  ┌──────────────────┐   ┌──────────────────┐   ┌───────────────────┐    │
│  │  injector.py     │   │  evolution.db    │   │  demo.py          │    │
│  │                  │   │  (SQLite)        │   │  (Gradio)         │    │
│  │  saves model +   │   │                  │   │                   │    │
│  │  provenance.json │   │  full generation │   │  entropy plots    │    │
│  │  for downstream  │   │  history         │   │  comparison tab   │    │
│  │  agents          │   │                  │   │  injector tab     │    │
│  └──────────────────┘   └──────────────────┘   └───────────────────┘    │
└─────────────────────────────────────────────────────────────────────────┘
```

## Data flow

```
arXiv dataset (HuggingFace)
        │
        ▼
  load_corpus()                          → data/scientific_corpus.txt
        │
        ▼
  build_*(corpus, vocab_size)            → TokenizerWrapper
        │
        ▼
  wrapper.encode(corpus)                 → List[int]  (token IDs)
        │
        ├──▶ compute_entropy_metrics()   → H₁, H₂, chars/token, η
        │
        └──▶ proxy_score()              → token count on held-out snippet
                    │
                    ▼
            _composite_score()          → scalar fitness
                    │
                    ▼
            SQLite persist              → data/evolution.db
                    │
              ┌─────┴──────┐
              │ elite select│
              │ + mutate    │◀─── meta-feedback: top vocab sizes
              └─────┬───────┘
                    │ next generation
                    ▼
             (repeat N generations)
                    │
                    ▼
            best.wrapper.save()         → tokenizers/best_tokenizer/
            inject()                    → provenance.json
```

## Key design decisions

**Unified TokenizerWrapper** — HF `Tokenizer` and SentencePiece `SentencePieceProcessor` are both wrapped behind a `TokenizerWrapper` with `.encode(text) -> list[int]` and `.save(path)`. The evolver never needs to know which backend a variant uses.

**Training happens once per (variant, vocab_size) pair** — SentencePiece models are cached by filename; HF tokenizers are retrained in-memory. Calling `build_unigram(corpus, 16384)` twice reuses the `.model` file.

**Real mutation** — each generation produces new tokenizers with randomly sampled variant types and vocab sizes, biased toward the vocab sizes of elite survivors. This is genuine search, not just re-scoring the same 4 configs.

**Global best tracking** — `evolver.best` holds the highest-scoring individual seen across all generations, not just the last generation's winner.

**No model download required** — the proxy evaluator measures token counts on a canonical scientific text snippet. A language model is deliberately excluded to keep the MVP fast and dependency-light.
