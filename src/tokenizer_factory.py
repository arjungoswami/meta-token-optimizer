from tokenizers import Tokenizer, models, trainers, pre_tokenizers
import sentencepiece as spm
import os

def create_bpe(vocab_size=16384):
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=["<unk>", "<s>", "</s>"])
    return tok, trainer, "bpe"

def create_unigram(vocab_size=16384):
    # Train via SentencePiece for full Unigram
    model_prefix = "unigram"
    spm.SentencePieceTrainer.train(
        input="data/scientific_corpus.txt",
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        model_type="unigram",
        character_coverage=1.0
    )
    return f"{model_prefix}.model", None, "unigram"

def create_morph_hybrid(vocab_size=16384):
    # Simple regex pre-segment for LaTeX/code + BPE
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(pattern=r"(\\[a-zA-Z]+|[\{\}\[\]])", behavior="isolated"),  # LaTeX
        pre_tokenizers.ByteLevel()
    ])
    trainer = trainers.BpeTrainer(vocab_size=vocab_size)
    return tok, trainer, "morph-hybrid"

def create_fsp_unigram(vocab_size=16384):
    # Flat Score Pruning variant (2025 arXiv)
    # For demo we train Unigram then prune lowest 10% prob tokens
    model_file, _, _ = create_unigram(vocab_size)
    # (In real MVP you would implement pruning here; stubbed)
    return model_file, None, "fsp-unigram"