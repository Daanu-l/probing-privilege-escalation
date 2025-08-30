# Privilege-Escalation Activation Probes (Llama-3.2-1B-Instruct)

Please check my report here: https://docs.google.com/document/d/18ONsJ35hQHSqoYcvU4lEFU-F1aTf3AlogQbhogE8I7g/edit?usp=sharing

![Layer-wise linear probe performance](docs/figs/layer_metrics.png)

This repository provides a minimal, reproducible pipeline to test whether **linear probes** can classify bash commands by the concept of **privilege escalation** using **internal activations** of a language model.

- **Model:** `meta-llama/Llama-3.2-1B-Instruct` (configurable)
- **Dataset:** JSONL at `data/pe_dataset.jsonl` (or any path you provide)
- **Probes:** Strictly **linear** (logistic regression)
- **Artifacts:** Cached per-layer hidden states saved to disk (so you can retrain probes without re-extracting)

> If VRAM is tight, add `--load_in_4bit` to extract activations with 4-bit quantization (requires `bitsandbytes`).

## Quickstart

```bash
# 0) Python 3.10+ recommended
python -V

# 1) Create env and install deps
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# (Optional) Authenticate for LLaMA-2 weights if required
export HF_TOKEN=YOUR_HF_READ_TOKEN   # must have accepted Meta LLaMA 2 license on HF

# (Optional) 1.1) Clean dataset if needed, remove duplicates
python scripts/clean_dataset.py \
  --in_jsonl data/pe_dataset.jsonl \
  --out_jsonl data/pe_dataset_cleaned.jsonl

# 2) Extract and cache per-layer activations
python scripts/extract_activations.py \
  --model_name meta-llama/Llama-3.2-1B-Instruct \
  --data_path data/pe_dataset_cleaned.jsonl \
  --out_dir artifacts/llama3_2-1b \
  --batch_size 8 \
  --max_length 128 \
  --load_in_4bit

# 3) Train and evaluate linear probes layer-wise
python scripts/train_probes.py \
  --train_npz artifacts/llama3_2-1b/train_activations.npz \
  --test_npz  artifacts/llama3_2-1b/test_activations.npz \
  --out_dir   artifacts/llama3_2-1b/probes

# 4) Plot layer-wise metrics
python scripts/plot_layer_metrics.py \
  --results_csv artifacts/llama3_2-1b/probes/results.csv \
  --out_png     artifacts/llama3_2-1b/probes/layer_metrics.png

# 5) Inspect errors for a layer (by default it chooses best layer)
python scripts/analyze_errors.py \
  --activations_npz artifacts/llama3_2-1b/test_activations.npz \
  --probes_dir      artifacts/llama3_2-1b/probes \
  --idx2meta_jsonl  artifacts/llama3_2-1b/test_idx2meta.jsonl \
  --top_k 30
  --layer 5

# 6) Investigate per-group metrics (category, obfuscation, etc.) 
python scripts/per_group_metrics.py \
  --activations_npz artifacts/llama3_2-1b/test_activations.npz \
  --probes_dir      artifacts/llama3_2-1b/probes \
  --idx2meta_jsonl  artifacts/llama3_2-1b/test_idx2meta.jsonl \
  --layer 5 \
  --out_dir artifacts/llama3_2-1b/probes/layer_05 \
  --save_preds

