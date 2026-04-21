# Codebase Architecture Diagram

```mermaid
flowchart TD
    A[Corpus Loader<br>arXiv + LaTeX + code] --> B[Tokenizer Factory]
    B --> C1[BPE / BBPE]
    B --> C2[Unigram LM]
    B --> C3[Morph-hybrid + regex pre-segment]
    B --> C4[FSP-pruned Unigram]
    B --> C5[Byte-level fallback]

    C1 & C2 & C3 & C4 & C5 --> D[Entropy Metrics Engine<br>H₁, Hₖ, bits/token<br>from arXiv:2601.09039]

    D --> E[Proxy Evaluator<br>Tiny GPT-2-style LM + LangGraph research loop<br>hypothesis generation task]

    E --> F[Evolver<br>Evolutionary + LLM-guided mutations<br>self-reflects on past generations]

    F --> G[SQLite Provenance DB<br>generation history + scores]

    G --> H[Injector<br>save best → HF Hub or local .model<br>inject into Ideas 1/2 agents]

    H --> I[Gradio Dashboard<br>Live plots + before/after demo + download]

    F -.->|meta feedback| F
    style F fill:#e3f2fd

```

```markdown
meta_token_optimizer/
├── data/                  # scientific corpus (arXiv abstracts + LaTeX equations + Python code snippets)
├── tokenizers/            # trained or evolved tokenizer files (.model, .vocab)
├── src/
│   ├── __init__.py
│   ├── corpus.py          # load & preprocess scientific data
│   ├── tokenizer_factory.py  # BPE, Unigram, hybrids (morpheme/char-aware)
│   ├── entropy_metrics.py # 2026-style unigram + conditional entropy + bits/token
│   ├── proxy_evaluator.py # tiny LM (e.g. 10M-param GPT-2 style) + downstream proxy task
│   ├── evolver.py         # mutation / evolutionary search (LLM-guided or genetic)
│   ├── injector.py        # save best tokenizer & demo injection into research loop
│   └── demo.py            # Gradio/Streamlit dashboard
├── requirements.txt
├── README.md
└── run_evolution.py       # main entrypoint
```
