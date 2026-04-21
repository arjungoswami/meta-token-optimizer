# References

State-of-the-art tokenization research as of April 2026 that directly informs this project.

---

## Core information-theoretic framework

**[1] Erdogan, M., et al. (2026).** "An Information-Theoretic Perspective on LLM Tokenizers."
*arXiv:2601.09039.*
→ Primary source for the entropy framework used throughout: unigram entropy H₁ growth with training scale, higher-order conditional entropies Hₖ collapse, bits/token redistribution, and capacity utilization η. The composite scoring objective in `evolver.py` is directly derived from this paper.

---

## Tokenization algorithms

**[2] Rajaraman, N., et al. (2025).** "Toward a Theory of Tokenization in LLMs."
*arXiv:2404.08335.*
→ Theoretical grounding: tokenization enables near-optimal modeling of Markov text sources. Motivates treating tokenizer choice as a principled optimisation problem.

**[3] Vemula, S. R., et al. (2025).** "Rethinking Tokenization for Rich Morphology: The Dominance of Unigram over BPE."
*arXiv:2508.08424.*
→ Empirical evidence that Unigram LM consistently outperforms BPE on morphologically rich and scientific corpora. Justifies the inclusion of Unigram and FSP-Unigram variants.

**[4] (Anonymous). (2025).** "Which Pieces Does Unigram Tokenization Really Need?"
*arXiv:2512.12641.*
→ Introduces Flat Score Pruning (FSP): removing the lowest EM-score Unigram pieces achieves better compression with minimal NLL penalty. Basis for the `fsp-unigram` variant (approximated via SentencePiece's `shrinking_factor`).

**[5] Asgari, E., et al. (2025).** "MorphBPE: A Morpho-Aware Tokenizer Bridging Linguistic Complexity and LLM Training Efficiency Across Diverse Languages."
*arXiv:2502.00894.*
→ Morpheme-aware pre-segmentation before BPE. Informs the LaTeX/math pre-tokenizer in `build_morph_hybrid()`, which isolates `\commands` and `$...$` blocks before applying byte-level BPE.

---

## Information density & efficiency

**[6] Bai, B. (2025).** "Forget BIT, It is All about TOKEN: Towards Semantic Information Theory for LLMs."
*arXiv:2511.01202.*
→ Reframes information theory around tokens as the fundamental unit, motivating maximizing bits-per-token rather than bits-per-character.

**[7] (Authors TBC). (2026).** "InfoTok: Information-Bottleneck Regularization for Tokenizer Training."
*arXiv:2602.01554.*
→ Information-bottleneck perspective on tokenizer regularization; informs the capacity utilization η term in the scoring objective.

---

## Agentic context & motivation

**[8] CALM (Continuous and Adaptive Language Modeling). (2025).**
→ Continuous-vector tokenization approaches that highlight the information-density ceiling of discrete BPE-style schemes (~15–18 bits/token). The gap between this ceiling and the theoretical maximum motivates the optimization target.

**[9] Karpathy, A. (2024–2025).** "Autoresearch loops / nanoGPT-style self-improving pipelines."
→ Demonstrates that agentic research pipelines running hundreds of self-improving experiments in days are now production-viable — the prerequisite for treating tokenization as an optimizable meta-subject.
