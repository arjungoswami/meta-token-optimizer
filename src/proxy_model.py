"""
Proxy model scaffolding for tokenizer evaluation.

Set USE_PROXY_MODEL = True to enable training a small transformer and
evaluating perplexity, training speed, and downstream task accuracy.
This is expensive (~minutes per tokenizer point) and disabled by default.

When enabled, the proxy model contributes three terms to the composite score:
  - proxy_perplexity_norm  : 1 - clamp(perplexity / PPL_CEIL, 1)
  - proxy_speed_norm       : clamp(tokens_per_sec / SPEED_CEIL, 1)
  - proxy_task_accuracy    : exact-match accuracy on a generative snippet task

The generative task is more sensitive to tokenization quality than perplexity
alone because it requires the model to produce specific token sequences, which
exposes over-segmentation of rare scientific terms and numbers.
"""

from __future__ import annotations

USE_PROXY_MODEL = False   # ← flip to True to enable

# Normalization ceilings (tune after first proxy run)
_PPL_CEIL   = 200.0   # perplexity above this → score = 0
_SPEED_CEIL = 50_000  # tokens/sec above this → score = 1


def train_proxy_and_score(
    tokenizer,
    train_corpus: str,
    valid_corpus: str,
) -> dict:
    """
    Train a small transformer on `train_corpus` tokenized by `tokenizer`,
    evaluate perplexity on `valid_corpus`, measure training throughput, and
    run a generative snippet accuracy task.

    Returns a dict with keys:
      proxy_perplexity        — raw perplexity on validation set
      proxy_perplexity_norm   — normalized to [0, 1] (higher = better)
      proxy_speed_norm        — normalized tokens/sec [0, 1] (higher = better)
      proxy_task_accuracy     — exact-match accuracy [0, 1] on generative task
    """
    if not USE_PROXY_MODEL:
        return {
            "proxy_perplexity":      None,
            "proxy_perplexity_norm": 0.0,
            "proxy_speed_norm":      0.0,
            "proxy_task_accuracy":   0.0,
        }

    # ── Imports deferred so torch is not required when USE_PROXY_MODEL=False ──
    import time
    import math
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    vocab_size  = tokenizer.actual_vocab_size
    device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Tokenize corpora ──────────────────────────────────────────────────────
    train_ids = tokenizer.encode(train_corpus)
    valid_ids = tokenizer.encode(valid_corpus)

    seq_len    = 128
    batch_size = 32

    def to_dataset(ids):
        ids_t = torch.tensor(ids, dtype=torch.long)
        n = (len(ids_t) // seq_len) * seq_len
        ids_t = ids_t[:n].view(-1, seq_len)
        return TensorDataset(ids_t[:, :-1], ids_t[:, 1:])

    train_loader = DataLoader(to_dataset(train_ids), batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(to_dataset(valid_ids), batch_size=batch_size)

    # ── Small transformer (2 layers, 128 d_model, 4 heads) ───────────────────
    model = _SmallTransformer(vocab_size=vocab_size, d_model=128, nhead=4, num_layers=2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    criterion = nn.CrossEntropyLoss()

    # ── Training (3 epochs) ───────────────────────────────────────────────────
    model.train()
    total_tokens = 0
    t0 = time.time()
    for _ in range(3):
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss   = criterion(logits.reshape(-1, vocab_size), y.reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_tokens += x.numel()
    elapsed = time.time() - t0
    tokens_per_sec = total_tokens / max(elapsed, 1e-6)

    # ── Perplexity on validation set ──────────────────────────────────────────
    model.eval()
    total_loss, total_n = 0.0, 0
    with torch.no_grad():
        for x, y in valid_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss   = criterion(logits.reshape(-1, vocab_size), y.reshape(-1))
            total_loss += loss.item() * y.numel()
            total_n    += y.numel()
    perplexity = math.exp(total_loss / max(total_n, 1))

    # ── Generative snippet task ───────────────────────────────────────────────
    task_accuracy = _generative_task_accuracy(model, tokenizer, device, vocab_size)

    return {
        "proxy_perplexity":      round(perplexity, 2),
        "proxy_perplexity_norm": max(0.0, 1.0 - perplexity / _PPL_CEIL),
        "proxy_speed_norm":      min(1.0, tokens_per_sec / _SPEED_CEIL),
        "proxy_task_accuracy":   task_accuracy,
    }


def _generative_task_accuracy(model, tokenizer, device, vocab_size: int) -> float:
    """
    Greedy-decode the next 10 tokens for each prompt and measure exact-match
    accuracy against a reference completion. Scientific prompts are chosen to
    be sensitive to over-segmentation (rare terms, math notation, numbers).
    """
    import torch

    TASKS = [
        ("The transformer architecture relies on self-", "attention mechanisms"),
        ("The gradient descent update rule is x =",    "x - learning_rate"),
        ("In quantum mechanics, the Hamiltonian H =",  "T + V"),
        ("The BLEU score measures overlap between",    "candidate and reference"),
        ("Stochastic gradient descent uses a",         "mini-batch of samples"),
    ]

    correct = 0
    model.eval()
    with torch.no_grad():
        for prompt, reference in TASKS:
            prompt_ids  = tokenizer.encode(prompt)
            ref_ids     = tokenizer.encode(reference)
            gen_len     = len(ref_ids)
            context     = torch.tensor([prompt_ids], dtype=torch.long).to(device)
            generated   = []
            for _ in range(gen_len):
                logits  = model(context)
                next_id = logits[0, -1].argmax().item()
                generated.append(next_id)
                context = torch.cat(
                    [context, torch.tensor([[next_id]], device=device)], dim=1
                )
            if generated == ref_ids:
                correct += 1

    return correct / len(TASKS)


class _SmallTransformer(object if not True else object):
    """Placeholder — real class is only defined when USE_PROXY_MODEL=True."""

try:
    import torch.nn as nn
    import torch

    class _SmallTransformer(nn.Module):  # type: ignore[no-redef]
        def __init__(self, vocab_size: int, d_model: int, nhead: int, num_layers: int):
            super().__init__()
            self.embed = nn.Embedding(vocab_size, d_model)
            self.pos   = nn.Embedding(512, d_model)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
                batch_first=True, dropout=0.1,
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
            self.head = nn.Linear(d_model, vocab_size)

        def forward(self, x):
            pos  = torch.arange(x.size(1), device=x.device).unsqueeze(0)
            out  = self.embed(x) + self.pos(pos)
            out  = self.transformer(out)
            return self.head(out)

except ImportError:
    pass  # torch not installed — proxy model disabled
