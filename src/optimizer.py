"""
2D grid search over (vocab_size × shrinking_factor) to find the global optimum
of the Unigram tokenizer composite score.

Because SentencePiece's Unigram EM always improves log-likelihood but is not
guaranteed to find a global optimum, the landscape over (vocab_size,
shrinking_factor) may have multiple local optima.  This module:

  1. Evaluates every point on a user-defined grid.
  2. Persists all results to SQLite (data/optimizer.db) for provenance.
  3. Returns 2D arrays suitable for plotting:
       - z_ll    : mean Viterbi log-likelihood per token
       - z_score : composite score
  4. Reports the global optimum (highest composite score across all points).
"""

from __future__ import annotations
import json
import os
import sqlite3
import time
from dataclasses import dataclass

import numpy as np
from tqdm import tqdm

from src.tokenizer import build_unigram
from src.metrics import compute_metrics, composite_score
from src.proxy_model import USE_PROXY_MODEL, train_proxy_and_score

DEFAULT_VOCAB_SIZES       = [4096, 8192, 12288, 16384, 24576, 32768]
DEFAULT_SHRINKING_FACTORS = [0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]


@dataclass
class GridPoint:
    vocab_size:       int
    shrinking_factor: float
    metrics:          dict
    proxy_metrics:    dict
    score:            float


class UnigramOptimizer:
    def __init__(self):
        os.makedirs("data", exist_ok=True)
        self.conn   = sqlite3.connect("data/optimizer.db")
        self.run_id = time.time_ns()
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS results (
                run_id           INTEGER,
                vocab_size       INTEGER,
                shrinking_factor REAL,
                score            REAL,
                h1               REAL,
                chars_per_token  REAL,
                capacity_util    REAL,
                marginal_ll      REAL,
                str_rate         REAL,
                token_count      INTEGER,
                proxy_metrics    TEXT
            )
        """)
        self.conn.commit()
        self._results: list[GridPoint] = []

    @property
    def results(self) -> list[GridPoint]:
        return self._results

    @property
    def best(self) -> GridPoint | None:
        return max(self._results, key=lambda p: p.score) if self._results else None

    def _persist(self, pt: GridPoint) -> None:
        m = pt.metrics
        self.conn.execute(
            "INSERT INTO results VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                self.run_id,
                pt.vocab_size, pt.shrinking_factor, pt.score,
                m["h1_bits"], m["chars_per_token"], m["capacity_utilization"],
                m["marginal_log_likelihood"], m["single_token_retention"],
                m["token_count"],
                json.dumps(pt.proxy_metrics),
            ),
        )
        self.conn.commit()

    def run(
        self,
        corpus: str,
        vocab_sizes: list[int]         = DEFAULT_VOCAB_SIZES,
        shrinking_factors: list[float] = DEFAULT_SHRINKING_FACTORS,
        valid_corpus: str              = "",
    ) -> None:
        """
        Evaluate every (vocab_size, shrinking_factor) combination.
        Each point is a fresh Unigram model trained from scratch — different
        initial conditions in the 2D parameter space.
        """
        total = len(vocab_sizes) * len(shrinking_factors)
        print(f"Running {total} grid points "
              f"({len(vocab_sizes)} vocab sizes × {len(shrinking_factors)} shrinking factors)...")

        with tqdm(total=total) as pbar:
            for vs in vocab_sizes:
                for sf in shrinking_factors:
                    pbar.set_description(f"vocab={vs}, sf={sf}")
                    wrapper = build_unigram(corpus, vocab_size=vs, shrinking_factor=sf)
                    metrics = compute_metrics(wrapper, corpus)

                    proxy_metrics: dict = {}
                    if USE_PROXY_MODEL and valid_corpus:
                        proxy_metrics = train_proxy_and_score(wrapper, corpus, valid_corpus)

                    score = composite_score(metrics, use_proxy=USE_PROXY_MODEL,
                                            proxy_metrics=proxy_metrics)
                    pt = GridPoint(vs, sf, metrics, proxy_metrics, score)
                    self._results.append(pt)
                    self._persist(pt)
                    pbar.update(1)

        best = self.best
        print(f"\nGlobal optimum: vocab={best.vocab_size}, "
              f"shrinking_factor={best.shrinking_factor}, score={best.score:.4f}")

    def grid_arrays(
        self,
        vocab_sizes: list[int],
        shrinking_factors: list[float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns (VS, SF, Z_ll, Z_score) arrays shaped (len(SF), len(VS))
        for use with matplotlib imshow / pcolormesh.
        """
        VS = np.array(vocab_sizes)
        SF = np.array(shrinking_factors)
        Z_ll    = np.full((len(SF), len(VS)), np.nan)
        Z_score = np.full((len(SF), len(VS)), np.nan)

        lookup = {(p.vocab_size, p.shrinking_factor): p for p in self._results}
        for j, vs in enumerate(vocab_sizes):
            for i, sf in enumerate(shrinking_factors):
                pt = lookup.get((vs, sf))
                if pt:
                    Z_ll[i, j]    = pt.metrics["marginal_log_likelihood"]
                    Z_score[i, j] = pt.score

        return VS, SF, Z_ll, Z_score
