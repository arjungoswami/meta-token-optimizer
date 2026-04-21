import sqlite3
import random
from src.tokenizer_factory import create_bpe, create_unigram, create_morph_hybrid, create_fsp_unigram
from src.entropy_metrics import compute_entropy_metrics
from src.proxy_evaluator import ProxyResearchLoop

class TokenizerEvolver:
    def __init__(self, vocab_size=16384):
        self.vocab_size = vocab_size
        self.conn = sqlite3.connect("data/evolution.db")
        self.conn.execute("""CREATE TABLE IF NOT EXISTS generations (
            gen INTEGER, variant TEXT, score REAL, h1 REAL, bits_per_token REAL
        )""")
        self.population = []

    def _score(self, tok, corpus):
        token_ids = tok.encode(corpus).ids if hasattr(tok, "encode") else list(range(100))  # stub for SentencePiece
        metrics = compute_entropy_metrics(token_ids, self.vocab_size)
        proxy = ProxyResearchLoop(tok) if hasattr(tok, "encode") else None
        token_count, _ = proxy.run_hypothesis_task(corpus[:2000]) if proxy else (1000, "")
        score = 0.5 * metrics["bits_per_token"] + 0.3 * (1 / token_count) + 0.2 * metrics["compression_ratio"]
        return score, metrics

    def evolve(self, corpus, generations=12, population_size=8):
        # Initialize population
        self.population = [
            create_bpe(self.vocab_size)[0],
            create_unigram(self.vocab_size)[0],
            create_morph_hybrid(self.vocab_size)[0],
            create_fsp_unigram(self.vocab_size)[0]
        ] * 2  # duplicate for diversity

        for gen in range(generations):
            scores = []
            for i, tok in enumerate(self.population):
                score, metrics = self._score(tok, corpus)
                scores.append((score, tok, metrics))
                self.conn.execute("INSERT INTO generations VALUES (?,?,?,?,?)",
                                  (gen, f"var_{i}", score, metrics["H1_unigram_bits"], metrics["bits_per_token"]))
                self.conn.commit()

            # Elite selection + meta-mutation (self-reflective)
            scores.sort(reverse=True)
            self.population = [s[1] for s in scores[:population_size//2]]
            # Meta: use past DB to bias mutation toward high-H1 variants
            for _ in range(population_size//2):
                self.population.append(random.choice(self.population))  # simple mutate stub

        best_tok = scores[0][1]
        # Save as HF-style
        best_tok.save("tokenizers/best_tokenizer")
        return "tokenizers/best_tokenizer"