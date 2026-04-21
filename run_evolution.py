import argparse
from src.evolver import TokenizerEvolver
from src.corpus import load_corpus

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=int, default=12)
    parser.add_argument("--pop", type=int, default=8)
    parser.add_argument("--vocab_size", type=int, default=16384)
    args = parser.parse_args()

    corpus = load_corpus(max_chars=500_000)  # small but realistic scientific subset
    evolver = TokenizerEvolver(vocab_size=args.vocab_size)
    best = evolver.evolve(corpus, generations=args.generations, population_size=args.pop)
    print(f"Best tokenizer saved: {best}")