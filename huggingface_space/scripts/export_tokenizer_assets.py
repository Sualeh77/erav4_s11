# huggingface_space/scripts/export_tokenizer_assets.py
import base64
import json
from pathlib import Path

def export(tokenizer, pattern, output_dir="huggingface_space/tokenizer_assets", meta=None):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    merges = [
        {"id": idx, "pair": list(pair)}
        for pair, idx in sorted(tokenizer.merges.items(), key=lambda kv: kv[1])
    ]
    with open(output / "merges.json", "w", encoding="utf-8") as f:
        json.dump(merges, f, ensure_ascii=False, indent=2)

    vocab = [
        {
            "id": idx,
            "token": base64.b64encode(tokenizer.vocab[idx]).decode("ascii"),
            "byte_len": len(tokenizer.vocab[idx]),
        }
        for idx in sorted(tokenizer.vocab.keys())
    ]
    with open(output / "vocab.json", "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)

    meta_payload = {
        "pattern": pattern.pattern if hasattr(pattern, "pattern") else pattern,
        "vocab_size": len(tokenizer.vocab),
        "special_tokens": tokenizer.special_tokens,
    }
    if meta:
        meta_payload.update(meta)

    with open(output / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta_payload, f, ensure_ascii=False, indent=2)

    print(f"Assets written to {output.resolve()}")