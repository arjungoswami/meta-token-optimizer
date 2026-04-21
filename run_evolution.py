import argparse
from src.corpus import load_corpus
from src.evolver import TokenizerEvolver
from src.injector import inject

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Meta-Token Optimizer — evolutionary tokenizer search")
    parser.add_argument("--generations", type=int, default=12)
    parser.add_argument("--pop",         type=int, default=8)
    parser.add_argument("--vocab_size",  type=int, default=16384)
    parser.add_argument("--max_chars",   type=int, default=1_000_000)
    args = parser.parse_args()

    if args.generations < 2:
        parser.error("--generations must be >= 2 (gen 0 = seed, gens 1..N-1 = selection)")
    if args.pop < 3:
        parser.error("--pop must be >= 3 (minimum for at least one mutant per generation)")

    corpus = load_corpus(max_chars=args.max_chars)
    evolver = TokenizerEvolver(vocab_size=args.vocab_size)
    best_path = evolver.evolve(
        corpus,
        generations=args.generations,
        population_size=args.pop,
    )
    inject(evolver.best.wrapper)
    print(f"\nDone. Best tokenizer at: {best_path}")
