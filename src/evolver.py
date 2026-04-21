"""
Evolutionary optimizer for tokenizer variants.

Each generation:
  1. Score every individual on entropy metrics + proxy evaluation.
  2. Persist results to SQLite for provenance and meta-feedback.
  3. Keep the top-k elites; fill the rest with mutants (new variants with
     randomly sampled vocab sizes and types, biased toward high-H₁ configs).
  4. Track global best across all generations.
"""

from __future__ import annotations
import os
import random
import sqlite3
import time
from dataclasses import dataclass, field
from tqdm import tqdm

from src.tokenizer_factory import TokenizerWrapper, VARIANT_BUILDERS
from src.entropy_metrics import compute_entropy_metrics
from src.proxy_evaluator import proxy_score

VOCAB_SIZES = [8192, 12288, 16384, 24576, 32768]


@dataclass
class Individual:
    wrapper: TokenizerWrapper
    score: float = 0.0
    metrics: dict = field(default_factory=dict)
    proxy: dict = field(default_factory=dict)


def _composite_score(metrics: dict, proxy: dict) -> float:
    """
    Weighted objective over information-theoretic + proxy signals.

    H₁ normalised to [0,1] assuming ceiling ~14 bits for 16k vocab.
    chars/token normalised to [0,1] assuming typical range 3–7.
    capacity_utilization already in [0,1].
    proxy_chars_per_token normalised similarly.
    """
    h1_norm = min(metrics["H1_unigram_bits"] / 14.0, 1.0)
    cpt_norm = min(metrics["chars_per_token"] / 7.0, 1.0)
    cap_util = metrics["capacity_utilization"]
    proxy_cpt = min(proxy["proxy_chars_per_token"] / 7.0, 1.0)

    return (
        0.35 * h1_norm
        + 0.30 * cpt_norm
        + 0.20 * cap_util
        + 0.15 * proxy_cpt
    )


class TokenizerEvolver:
    def __init__(self, vocab_size: int = 16384):
        self.base_vocab_size = vocab_size
        os.makedirs("data", exist_ok=True)
        self.conn = sqlite3.connect("data/evolution.db")
        self.run_id: int = time.time_ns()
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS generations (
                run_id         INTEGER,
                gen            INTEGER,
                variant        TEXT,
                vocab_size     INTEGER,
                score          REAL,
                h1             REAL,
                h2             REAL,
                chars_per_token REAL,
                capacity_util  REAL,
                token_count    INTEGER,
                proxy_tokens   INTEGER,
                proxy_cpt      REAL
            )
        """)
        self.conn.commit()
        self._best: Individual | None = None

    @property
    def best(self) -> Individual | None:
        return self._best

    def _score_individual(self, wrapper: TokenizerWrapper, corpus: str) -> Individual:
        ids = wrapper.encode(corpus)
        metrics = compute_entropy_metrics(ids, wrapper.actual_vocab_size, corpus)
        proxy = proxy_score(wrapper)
        score = _composite_score(metrics, proxy)
        return Individual(wrapper=wrapper, score=score, metrics=metrics, proxy=proxy)

    def _mutate(self, corpus: str) -> TokenizerWrapper:
        variant = random.choice(list(VARIANT_BUILDERS.keys()))
        vocab_size = random.choice(VOCAB_SIZES)
        return VARIANT_BUILDERS[variant](corpus, vocab_size=vocab_size)

    def _persist(self, gen: int, ind: Individual) -> None:
        m, p, w = ind.metrics, ind.proxy, ind.wrapper
        self.conn.execute(
            "INSERT INTO generations VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                self.run_id, gen, w.name, w.vocab_size, ind.score,
                m["H1_unigram_bits"], m["H2_conditional_bits"],
                m["chars_per_token"], m["capacity_utilization"], m["token_count"],
                p["proxy_token_count"], p["proxy_chars_per_token"],
            ),
        )
        self.conn.commit()

    def _score_persist_track(self, wrapper: TokenizerWrapper, corpus: str, gen: int) -> Individual:
        """Score a wrapper, persist it immediately, and update global best."""
        ind = self._score_individual(wrapper, corpus)
        self._persist(gen, ind)
        if self._best is None or ind.score > self._best.score:
            self._best = ind
        return ind

    def evolve(self, corpus: str, generations: int = 12, population_size: int = 8) -> str:
        if generations < 2:
            raise ValueError("generations must be >= 2 (gen 0 = seed, gens 1..N-1 = selection)")
        if population_size < 3:
            raise ValueError("population_size must be >= 3 (minimum for at least one mutant per generation)")

        # Gen 0: build and score the seed population
        print("Building initial population (gen 0)...")
        named = ["bpe", "unigram", "morph-hybrid", "fsp-unigram", "bbpe"]
        seed_wrappers = [
            VARIANT_BUILDERS[v](corpus, self.base_vocab_size)
            for v in named[:population_size]
        ]
        while len(seed_wrappers) < population_size:
            seed_wrappers.append(self._mutate(corpus))

        population: list[Individual] = [
            self._score_persist_track(w, corpus, gen=0)
            for w in tqdm(seed_wrappers, desc="  Gen 0")
        ]

        # Gens 1..generations-1: select elites, create and score mutants
        for gen in range(1, generations):
            print(f"\nGeneration {gen + 1}/{generations}")
            population.sort(key=lambda x: x.score, reverse=True)
            n_elite = max(2, population_size // 2)
            elites = population[:n_elite]

            # Meta-feedback: bias mutation vocab_size toward high-scoring configs
            top_vocab_sizes = [e.wrapper.vocab_size for e in elites]

            # Elites carry over without re-persisting (already recorded in their creation gen)
            new_population = list(elites)
            while len(new_population) < population_size:
                variant = random.choice(list(VARIANT_BUILDERS.keys()))
                vocab = (
                    random.choice(top_vocab_sizes)
                    if random.random() < 0.5
                    else random.choice(VOCAB_SIZES)
                )
                w = VARIANT_BUILDERS[variant](corpus, vocab_size=vocab)
                new_population.append(self._score_persist_track(w, corpus, gen=gen))

            population = new_population

        os.makedirs("tokenizers", exist_ok=True)
        self._best.wrapper.save("tokenizers/best_tokenizer")
        print(f"\nBest: {self._best.wrapper} | score={self._best.score:.4f}")
        return "tokenizers/best_tokenizer"
