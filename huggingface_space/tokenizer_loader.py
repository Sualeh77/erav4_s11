# huggingface_space/tokenizer_loader.py
import base64
import json
from pathlib import Path
from typing import Tuple

from tokenizer import Tokenizer


def load_tokenizer(assets_dir: Path) -> Tuple[Tokenizer, dict]:
    with open(assets_dir / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    tokenizer = Tokenizer(pattern=meta["pattern"])

    with open(assets_dir / "merges.json", "r", encoding="utf-8") as f:
        merges_payload = json.load(f)
    tokenizer.merges = {tuple(item["pair"]): item["id"] for item in merges_payload}

    with open(assets_dir / "vocab.json", "r", encoding="utf-8") as f:
        vocab_payload = json.load(f)
    tokenizer.vocab = {
        item["id"]: base64.b64decode(item["token"]) for item in vocab_payload
    }

    tokenizer.special_tokens = meta.get("special_tokens", {})
    tokenizer.inverse_special_tokens = {
        v: k for k, v in tokenizer.special_tokens.items()
    }

    return tokenizer, meta