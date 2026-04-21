"""
Evolutionary optimizer for tokenizer variants.

Each generation:
  1. Score every individual on entropy metrics + proxy evaluation.
  2. Persist results to SQLite for provenance and meta-feedback.
  3. Keep the top-k elites; fill the rest with mutants (new variants with
     randomly sampled vocab sizes, types, and algorithm hyperparameters,
     biased toward high-scoring configs).
  4. Track global best across all generations.
"""

from __future__ import annotations
import json
import os
import random
import sqlite3
import time
from dataclasses import dataclass, field
from tqdm import tqdm

from src.tokenizer_factory import TokenizerWrapper, VARIANT_BUILDERS
from src.entropy_metrics import compute_entropy_metrics
from src.proxy_evaluator import proxy_score

VOCAB_SIZES        = [8192, 12288, 16384, 24576, 32768]
MIN_FREQUENCIES    = [1, 2, 3, 5]
CHAR_COVERAGES     = [0.9990, 0.9995, 0.9998, 0.9999]
SHRINKING_FACTORS  = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]

# morph-hybrid pre-segments on LaTeX patterns — irrelevant for Chinese
VARIANTS_BY_LANGUAGE = {
    "en": list(VARIANT_BUILDERS.keys()),
    "zh": [v for v in VARIANT_BUILDERS.keys() if v != "morph-hybrid"],
}

_VARIANT_HYPERPARAM_KEYS = {
    "bpe":          ["min_frequency"],
    "bbpe":         ["min_frequency"],
    "morph-hybrid": ["min_frequency"],
    "unigram":      ["character_coverage", "shrinking_factor"],
    "fsp-unigram":  ["character_coverage", "shrinking_factor"],
}

# Language-specific normalization ceilings for the composite score.
# English scientific: chars/token typically peaks ~7, H₁ ceiling ~14 bits.
# Chinese: chars/token typically peaks ~4 (Chinese chars carry more meaning),
# H₁ ceiling remains ~14 bits (same theoretical max for a 16k vocab).
_NORM = {
    "en": {"h1": 14.0, "cpt": 7.0},
    "zh": {"h1": 14.0, "cpt": 4.0},
}


def _sample_hyperparams(variant: str) -> dict:
    keys = _VARIANT_HYPERPARAM_KEYS[variant]
    hp = {}
    if "min_frequency" in keys:
        hp["min_frequency"] = random.choice(MIN_FREQUENCIES)
    if "character_coverage" in keys:
        hp["character_coverage"] = random.choice(CHAR_COVERAGES)
    if "shrinking_factor" in keys:
        hp["shrinking_factor"] = random.choice(SHRINKING_FACTORS)
    return hp


def _bias_hyperparams(variant: str, elites: list) -> dict:
    keys = _VARIANT_HYPERPARAM_KEYS[variant]
    hp = {}
    elite_hps = [e.wrapper.hyperparams for e in elites if e.wrapper.hyperparams]
    for key in keys:
        matching = [h[key] for h in elite_hps if key in h]
        if matching and random.random() < 0.5:
            hp[key] = random.choice(matching)
        else:
            if key == "min_frequency":
                hp[key] = random.choice(MIN_FREQUENCIES)
            elif key == "character_coverage":
                hp[key] = random.choice(CHAR_COVERAGES)
            elif key == "shrinking_factor":
                hp[key] = random.choice(SHRINKING_FACTORS)
    return hp


@dataclass
class Individual:
    wrapper: TokenizerWrapper
    score: float = 0.0
    metrics: dict = field(default_factory=dict)
    proxy: dict = field(default_factory=dict)


def _composite_score(metrics: dict, proxy: dict, language: str = "en") -> float:
    norm = _NORM.get(language, _NORM["en"])
    h1_norm   = min(metrics["H1_unigram_bits"] / norm["h1"], 1.0)
    cpt_norm  = min(metrics["chars_per_token"]  / norm["cpt"], 1.0)
    cap_util  = metrics["capacity_utilization"]
    proxy_cpt = min(proxy["proxy_chars_per_token"] / norm["cpt"], 1.0)

    return (
        0.35 * h1_norm
        + 0.30 * cpt_norm
        + 0.20 * cap_util
        + 0.15 * proxy_cpt
    )


class TokenizerEvolver:
    def __init__(self, vocab_size: int = 16384, language: str = "en"):
        self.base_vocab_size = vocab_size
        self.language = language
        os.makedirs("data", exist_ok=True)
        self.conn = sqlite3.connect("data/evolution.db")
        self.run_id: int = time.time_ns()
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS generations (
                run_id          INTEGER,
                gen             INTEGER,
                variant         TEXT,
                vocab_size      INTEGER,
                score           REAL,
                h1              REAL,
                h2              REAL,
                chars_per_token REAL,
                capacity_util   REAL,
                token_count     INTEGER,
                proxy_tokens    INTEGER,
                proxy_cpt       REAL,
                hyperparams     TEXT
            )
        """)
        existing = {row[1] for row in self.conn.execute("PRAGMA table_info(generations)")}
        if "hyperparams" not in existing:
            self.conn.execute("ALTER TABLE generations ADD COLUMN hyperparams TEXT")
        self.conn.commit()
        self._best: Individual | None = None

    @property
    def best(self) -> Individual | None:
        return self._best

    def _score_individual(self, wrapper: TokenizerWrapper, corpus: str) -> Individual:
        ids = wrapper.encode(corpus)
        metrics = compute_entropy_metrics(ids, wrapper.actual_vocab_size, corpus)
        proxy = proxy_score(wrapper, language=self.language)
        score = _composite_score(metrics, proxy, language=self.language)
        return Individual(wrapper=wrapper, score=score, metrics=metrics, proxy=proxy)

    def _build_mutant(self, corpus: str, elites: list | None = None) -> TokenizerWrapper:
        variants = VARIANTS_BY_LANGUAGE[self.language]
        variant = random.choice(variants)
        vocab = (
            random.choice([e.wrapper.vocab_size for e in elites])
            if elites and random.random() < 0.5
            else random.choice(VOCAB_SIZES)
        )
        hp = _bias_hyperparams(variant, elites) if elites else _sample_hyperparams(variant)
        # Pass language to SPM builders for cache key disambiguation
        if variant in ("unigram", "fsp-unigram"):
            hp["language"] = self.language
        return VARIANT_BUILDERS[variant](corpus, vocab_size=vocab, **hp)

    def _persist(self, gen: int, ind: Individual) -> None:
        m, p, w = ind.metrics, ind.proxy, ind.wrapper
        self.conn.execute(
            "INSERT INTO generations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                self.run_id, gen, w.name, w.vocab_size, ind.score,
                m["H1_unigram_bits"], m["H2_conditional_bits"],
                m["chars_per_token"], m["capacity_utilization"], m["token_count"],
                p["proxy_token_count"], p["proxy_chars_per_token"],
                json.dumps(w.hyperparams),
            ),
        )
        self.conn.commit()

    def _score_persist_track(self, wrapper: TokenizerWrapper, corpus: str, gen: int) -> Individual:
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

        variants = VARIANTS_BY_LANGUAGE[self.language]

        print("Building initial population (gen 0)...")
        seed_wrappers = [
            VARIANT_BUILDERS[v](corpus, self.base_vocab_size,
                                **{"language": self.language} if v in ("unigram", "fsp-unigram") else {})
            for v in variants[:population_size]
        ]
        while len(seed_wrappers) < population_size:
            seed_wrappers.append(self._build_mutant(corpus))

        population: list[Individual] = [
            self._score_persist_track(w, corpus, gen=0)
            for w in tqdm(seed_wrappers, desc="  Gen 0")
        ]

        for gen in range(1, generations):
            print(f"\nGeneration {gen + 1}/{generations}")
            population.sort(key=lambda x: x.score, reverse=True)
            n_elite = max(2, population_size // 2)
            elites = population[:n_elite]

            new_population = list(elites)
            while len(new_population) < population_size:
                w = self._build_mutant(corpus, elites=elites)
                new_population.append(self._score_persist_track(w, corpus, gen=gen))

            population = new_population

        os.makedirs("tokenizers", exist_ok=True)
        self._best.wrapper.save("tokenizers/best_tokenizer")
        print(f"\nBest: {self._best.wrapper} | score={self._best.score:.4f}")
        return "tokenizers/best_tokenizer"
