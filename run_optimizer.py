import argparse
from src.corpus import load_corpus
from src.optimizer import UnigramOptimizer, DEFAULT_VOCAB_SIZES, DEFAULT_SHRINKING_FACTORS

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unigram Tokenizer Optimizer — 2D grid search")
    parser.add_argument(
        "--vocab_sizes", type=int, nargs="+",
        default=DEFAULT_VOCAB_SIZES,
        help="Vocabulary sizes to evaluate",
    )
    parser.add_argument(
        "--shrinking_factors", type=float, nargs="+",
        default=DEFAULT_SHRINKING_FACTORS,
        help="Shrinking factors (pruning rate per EM iteration) to evaluate",
    )
    parser.add_argument("--max_chars", type=int, default=5_000_000)
    args = parser.parse_args()

    corpus    = load_corpus(max_chars=args.max_chars)
    optimizer = UnigramOptimizer()
    optimizer.run(
        corpus,
        vocab_sizes=sorted(set(args.vocab_sizes)),
        shrinking_factors=sorted(set(args.shrinking_factors)),
    )

    best = optimizer.best
    print(f"\nBest configuration:")
    print(f"  vocab_size       = {best.vocab_size}")
    print(f"  shrinking_factor = {best.shrinking_factor}")
    print(f"  score            = {best.score:.4f}")
    print(f"  H₁               = {best.metrics['h1_bits']} bits")
    print(f"  chars/token      = {best.metrics['chars_per_token']}")
    print(f"  capacity η       = {best.metrics['capacity_utilization']}")
    print(f"  MLL              = {best.metrics['marginal_log_likelihood']} nats/tok")
    print(f"  STR              = {best.metrics['single_token_retention']:.4f}")
    print(f"\nResults persisted to data/optimizer.db")
