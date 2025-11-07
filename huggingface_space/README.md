# huggingface_space/README.md
# Urdu Byte-Pair Tokenizer Space

An interactive demo for the custom Urdu BPE tokenizer.  
The interface mirrors the Tiktokenizer playground while highlighting byte-level token behaviour for Urdu text.

## Local development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

## Deploy to Hugging Face

1. `huggingface-cli login`
2. `huggingface-cli repo create <username>/urdu-bpe-tokenizer --type space --sdk gradio`
3. `git remote add space https://huggingface.co/spaces/<username>/urdu-bpe-tokenizer`
4. Push the contents of `huggingface_space/`.

Assets in `tokenizer_assets/` are generated from the training notebook via `scripts/export_tokenizer_assets.py`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py
```


## Deploy to Hugging Face

1. `huggingface-cli login`
2. `huggingface-cli repo create <username>/urdu-bpe-tokenizer --type space --sdk gradio`
3. `git remote add space https://huggingface.co/spaces/<username>/urdu-bpe-tokenizer`
4. Push the contents of `huggingface_space/`.

Assets in `tokenizer_assets/` are generated from the training notebook via `scripts/export_tokenizer_assets.py`.