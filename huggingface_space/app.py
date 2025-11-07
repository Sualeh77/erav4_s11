# huggingface_space/app.py
import html
from pathlib import Path
from typing import List

import gradio as gr

from tokenizer import render_token
from tokenizer_loader import load_tokenizer

ROOT = Path(__file__).parent
TOKENIZER, META = load_tokenizer(ROOT / "tokenizer_assets")

COLOR_PALETTE = [
    "#D8B4FE", "#FDE68A", "#FCA5A5", "#E5E7EB", "#BFDBFE",
    "#BBF7D0", "#FBCFE8", "#FCD34D", "#C7D2FE", "#F9A8D4",
]


def format_token_rows(ids: List[int]):
    rows = []
    highlight_spans = []
    cursor = 0
    for position, token_id in enumerate(ids):
        token_bytes = TOKENIZER.vocab[token_id]
        token_str = render_token(token_bytes)
        rows.append(
            [
                position,
                token_str,
                token_id,
                " ".join(f"{byte:02X}" for byte in token_bytes),
                len(token_bytes),
            ]
        )
        color = COLOR_PALETTE[position % len(COLOR_PALETTE)]
        safe_str = html.escape(token_str)
        highlight_spans.append(
            f'<span class="token-chip" style="background:{color}">{safe_str}</span>'
        )
        cursor += len(token_bytes)
    return rows, "".join(highlight_spans)


def tokenize_text(text: str):
    text = text or ""
    utf8_bytes = text.encode("utf-8")
    token_ids = TOKENIZER.encode(text) if text else []

    token_rows, highlighted = format_token_rows(token_ids)

    n_tokens = len(token_ids)
    n_chars = len(text)
    n_bytes = len(utf8_bytes)
    ratio = f"{(n_bytes / n_tokens):.2f}×" if n_tokens else "—"

    summary = (
        f"**Tokens:** {n_tokens:,}  "
        f"**Characters:** {n_chars:,}  "
        f"**UTF-8 bytes:** {n_bytes:,}  "
        f"**Compression:** {ratio}"
    )

    return summary, highlighted, token_rows


def load_examples():
    examples_file = ROOT / "examples" / "examples.json"
    if examples_file.exists():
        import json

        with open(examples_file, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


custom_css = (ROOT / "static" / "style.css").read_text(encoding="utf-8")

with gr.Blocks(
    css=custom_css,
    title="Urdu BPE Tokenizer",
    theme=gr.themes.Soft(),
) as demo:
    gr.HTML(
        "<h1>Urdu Byte-Pair Tokenizer</h1>"
        "<p class='subtitle'>Interactive playground inspired by the tiktokenizer UI.</p>"
    )

    examples = load_examples()

    with gr.Row():
        with gr.Column(scale=3):
            input_box = gr.Textbox(
                label="Input Text",
                placeholder="اپنی عبارت یہاں چسپاں کریں…",
                lines=12,
                value=examples[0] if examples else "",
            )
            if examples:
                gr.Examples(
                    examples=examples,
                    inputs=input_box,
                    label="Examples",
                )

        with gr.Column(scale=2):
            stats = gr.Markdown(label="Summary", value="Type to tokenize…")
            preview = gr.HTML(label="Token Preview")

    table = gr.Dataframe(
    headers=["#", "Token", "Token ID", "UTF-8 (hex)", "Bytes"],
    datatype=["number", "str", "number", "str", "number"],
    interactive=False,
    wrap=True,
    label="Token Breakdown",
    )

    input_box.change(
        tokenize_text,
        inputs=input_box,
        outputs=[stats, preview, table],
        queue=False,
    )

    gr.Markdown(
        "<small>"
        f"Vocabulary size {META.get('vocab_size', '–')} • Compression ratio target {META.get('compression_ratio', '–')} "
        "</small>"
    )

if __name__ == '__main__':
    demo.launch()