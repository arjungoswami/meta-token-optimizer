# References — 2026 State-of-the-Art Tokenization Research

1. **Erdogan, M., et al.** (2026). "An Information-Theoretic Perspective on LLM Tokenizers." arXiv:2601.09039.  
   → Core entropy framework (H₁ unigram growth + conditional Hₖ collapse, bits/token redistribution).

2. **Rajaraman, N., et al.** (2025). "Toward a Theory of Tokenization in LLMs." arXiv:2404.08335.  
   → Theoretical justification why tokenization enables near-optimal modeling of Markov sources.

3. **Vemula, S.R., et al.** (2025). "Rethinking Tokenization for Rich Morphology: The Dominance of Unigram over BPE." arXiv:2508.08424.  
   → Unigram consistently outperforms BPE on scientific/morphological corpora.

4. **(Anonymous / arXiv team)** (2025). "Which Pieces Does Unigram Tokenization Really Need?" arXiv:2512.12641.  
   → Flat Score Pruning (FSP) for better compression with minimal NLL penalty.

5. **Asgari, E., et al.** (2025). "MorphBPE: A Morpho-Aware Tokenizer Bridging Linguistic Complexity." arXiv:2502.00894.  
   → Hybrid morphology-aware extension used in our Morph-hybrid variant.

6. **Bai, B.** (2025). "Forget BIT, It is All about TOKEN: Towards Semantic Information Theory for LLMs." arXiv:2511.01202.  
   → Semantic information view that motivates treating tokens as the fundamental unit.

Additional inspiration: InfoTok (arXiv:2602.01554) for information-bottleneck regularization and CALM-style density ceiling discussions (2025–2026).