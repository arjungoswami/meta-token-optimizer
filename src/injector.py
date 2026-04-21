"""
Injector: saves the winning tokenizer and writes a provenance manifest so
downstream agents (Ideas 1 & 2) can load it with a single import.
"""

from __future__ import annotations
import json
import os
from datetime import datetime, timezone
from src.tokenizer_factory import TokenizerWrapper


def inject(wrapper: TokenizerWrapper, save_dir: str = "tokenizers/best_tokenizer") -> str:
    os.makedirs(save_dir, exist_ok=True)
    wrapper.save(save_dir)

    provenance = {
        "name": wrapper.name,
        "vocab_size": wrapper.vocab_size,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "load_snippet": {
            "hf_variants": (
                f"from tokenizers import Tokenizer; "
                f"tok = Tokenizer.from_file('{save_dir}/{wrapper.name}.json')"
            ),
            "spm_variants": (
                f"import sentencepiece as spm; "
                f"sp = spm.SentencePieceProcessor(model_file='{save_dir}/{wrapper.name}.model')"
            ),
            "unified": (
                "from src.tokenizer_factory import TokenizerWrapper  # see save_dir for files"
            ),
        },
    }
    manifest_path = os.path.join(save_dir, "provenance.json")
    with open(manifest_path, "w") as f:
        json.dump(provenance, f, indent=2)

    print(f"Injected {wrapper} → {save_dir}/")
    print(f"Provenance manifest → {manifest_path}")
    return save_dir
