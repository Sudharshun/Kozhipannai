# Domain-Specific LLM Fine-Tuning

This project fine-tunes **[Open-Insurance-LLM-Llama3-8B](https://huggingface.co/Raj-Maharajwala/Open-Insurance-LLM-Llama3-8B)** (Llama 3 8B, already insurance-oriented) on **your own documents** (PDF and Word) so the resulting model encodes your domain content.

## What you need

- **Python 3.10+**
- **GPU** (recommended; 8B in bfloat16 needs ~16GB+ VRAM; use 4-bit in config on Linux/CUDA to reduce)
- **Mac M3 Pro**: supported locally; uses **config.mac.yaml** by default (MPS, no 4-bit—see below).
- **Hugging Face** account and (if needed) token for gated models

## Setup

```bash
cd Kozhipannai
python -m venv .venv
source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

If the base model is gated, log in first:

```bash
huggingface-cli login
```

## Add your training documents

1. Put all **PDF** and **Word (.docx)** files in:
   ```
   data/raw_docs/
   ```
   You can use subfolders; all `.pdf` and `.docx` under `data/raw_docs/` are included.

2. Optional: adjust **chunk size** and **format** in `config.yaml` under `data`:
   - `chunk_size`: 1024 (default), `chunk_overlap`: 128
   - `format`: `"instruction"` (context + Q&A style) or `"completion"` (raw text)

## Running on Mac M3 Pro (local)

On macOS the script **automatically uses `config.mac.yaml`**, tuned for Apple Silicon:

- **CPU training by default** (`use_cpu: true`) to avoid a PyTorch MPS bug in the backward pass (`expected device meta but got mps:0`). Training is slower but reliable.
- **No 4-bit/8-bit** (bitsandbytes is CUDA-only). Model runs in fp32 when using CPU.
- **Batch size 1**, **max_seq_length 1024**, **smaller LoRA** for memory.

Same commands; no extra flags:

```bash
python scripts/run_train.py prepare
python scripts/run_train.py train
```

To try MPS (Metal) again—faster but may hit the gradient bug—set in `config.mac.yaml`: `use_cpu: false` and `bf16: true`. If you hit out-of-memory, try `max_seq_length: 512`. To use the generic config: `--config config.yaml`.

## Run training

**Step 1 – Prepare dataset** (ingest PDF/Word, chunk, build instruction dataset):

```bash
python scripts/run_train.py prepare
```

**Step 2 – Train** (LoRA fine-tuning; will run prepare if no dataset exists):

```bash
python scripts/run_train.py train
```

To reuse an already prepared dataset and skip re-ingesting docs:

```bash
python scripts/run_train.py train --skip-data-prep
```

Trained model and tokenizer are saved to **`output/domain_model`** (or the path set in `config.yaml` → `training.output_dir`).

## Config overview

- **`config.yaml`** – generic (Linux/Windows/CUDA).
- **`config.mac.yaml`** – used by default on macOS (M3 etc.); no 4-bit, smaller batch/seq length for unified memory.
  - **model.name_or_path**: `Raj-Maharajwala/Open-Insurance-LLM-Llama3-8B` (starter model).
  - **model.load_in_4bit**: only on CUDA; not supported on Mac.
  - **data**: `raw_docs_dir`, chunk sizes, and instruction vs completion format.
  - **training**: LoRA (r, alpha, target_modules), epochs, batch size, learning rate, `output_dir`, etc.

Change `model.name_or_path` to another Hugging Face model if you want a different base.

## Using the new model

Load the saved model (LoRA adapter + base) for inference:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = "output/domain_model"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto")

prompt = "System: You are a helpful assistant...\n\nUser: What does the policy say about X?\n\nAssistant:"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=256)
print(tokenizer.decode(out[0], skip_special_tokens=True))
```

## Project layout

```
Kozhipannai/
├── config.yaml           # Model, data, training (generic)
├── config.mac.yaml       # Mac M3 / Apple Silicon (used by default on macOS)
├── requirements.txt
├── data/
│   ├── raw_docs/         # Put PDF and .docx here
│   └── processed/        # Generated dataset (after prepare)
├── output/
│   └── domain_model/     # Trained model (after train)
├── scripts/
│   └── run_train.py      # CLI: prepare | train
└── src/
    ├── ingest_docs.py    # PDF/Word extraction and chunking
    ├── prepare_dataset.py # Build instruction dataset
    └── train.py          # LoRA fine-tuning
```

## License

The starter model **Open-Insurance-LLM-Llama3-8B** is under the Llama 3 license. Ensure your use and any distribution comply with that license and Hugging Face terms.
