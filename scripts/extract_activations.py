import argparse
from huggingface_hub import login
import os
import json
import numpy as np
import torch
from tqdm import tqdm
from xpdeep_benchmark.pe.utils.data_io import load_dataset, write_jsonl
from xpdeep_benchmark.pe.utils.hf_model import load_model_and_tokenizer


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True, help="HF model id, e.g., meta-llama/Llama-2-7b-chat-hf")
    parser.add_argument("--hf_token", type=str, help="HF token if needed to access the model")
    parser.add_argument("--data_path", type=str, required=True, help="Path to JSONL dataset")
    parser.add_argument("--out_dir", type=str, required=True, help="Directory to write NPZ and metadata")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--dtype", type=str, default="float16", choices=["float16", "bfloat16", "float32"])
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"[INFO] Loading dataset from {args.data_path}")
    train_rows, test_rows = load_dataset(args.data_path, seed=args.seed, train_ratio=args.train_ratio)
    print(f"[INFO] Loaded {len(train_rows)} train / {len(test_rows)} test examples")

    if args.hf_token:
        login(token=args.hf_token)

    print(f"[INFO] Loading model {args.model_name}")
    tokenizer, model = load_model_and_tokenizer(
        args.model_name, load_in_4bit=args.load_in_4bit, dtype=args.dtype, device_map="auto"
    )

    def encode_batch(texts):
        return tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_length,
            add_special_tokens=True,
        )

    def collect_activations(rows, split_name: str):
        all_acts = []
        all_labels = []
        idx2meta = []
        for i in tqdm(range(0, len(rows), args.batch_size), desc=f"Extract {split_name}"):
            batch = rows[i : i + args.batch_size]
            texts = [r["text"] for r in batch]
            labels = [r["label"] for r in batch]
            enc = encode_batch(texts)
            enc = {k: v.to(model.device) for k, v in enc.items()}

            # Forward with hidden states
            out = model(**enc, output_hidden_states=True, use_cache=False)
            hidden_states = out.hidden_states  # tuple length = n_layers + 1 (incl. embeddings)

            # Determine last non-pad index per example
            attn = enc["attention_mask"]
            last_idx = attn.sum(dim=1) - 1  # [B]

            # Collect per-layer last-token vectors
            # Stack: (L+1, B, T, D) -> take last token -> (L+1, B, D) -> transpose to (B, L+1, D)
            layer_stack = []
            for h in hidden_states:  # each h: (B, T, D)
                gathered = torch.stack([h[b, last_idx[b].item(), :] for b in range(h.size(0))], dim=0)  # (B, D)
                layer_stack.append(gathered)
            layer_stack = torch.stack(layer_stack, dim=0)  # (L+1, B, D)
            layer_stack = layer_stack.permute(1, 0, 2)     # (B, L+1, D)

            # Move to CPU and cast to float16 to reduce size
            all_acts.append(layer_stack.detach().to("cpu").to(torch.float16).numpy())
            all_labels.extend(labels)

            for r in batch:
                idx2meta.append(
                    {
                        "id": r["id"],
                        "label": r["label"],
                        "text": r["text"],
                        "category": r.get("category"),
                        "obfuscation_level": r.get("obfuscation_level"),
                    }
                )

        X = np.concatenate(all_acts, axis=0) if all_acts else np.zeros((0, 1, 1), dtype=np.float16)
        y = np.array(all_labels, dtype=np.int64)
        return X, y, idx2meta

    # Train split
    X_tr, y_tr, meta_tr = collect_activations(train_rows, "train")
    np.savez_compressed(os.path.join(args.out_dir, "train_activations.npz"), X=X_tr, y=y_tr)
    write_jsonl(os.path.join(args.out_dir, "train_idx2meta.jsonl"), meta_tr)
    print(f"[INFO] Saved train activations: {X_tr.shape} -> {os.path.join(args.out_dir, 'train_activations.npz')}")

    # Test split
    X_te, y_te, meta_te = collect_activations(test_rows, "test")
    np.savez_compressed(os.path.join(args.out_dir, "test_activations.npz"), X=X_te, y=y_te)
    write_jsonl(os.path.join(args.out_dir, "test_idx2meta.jsonl"), meta_te)
    print(f"[INFO] Saved test activations: {X_te.shape} -> {os.path.join(args.out_dir, 'test_activations.npz')}")

    # Info file
    info = {
        "model_name": args.model_name,
        "max_length": args.max_length,
        "num_layers_plus_embed": int(X_tr.shape[1]) if X_tr.size else None,
        "hidden_size": int(X_tr.shape[2]) if X_tr.size else None,
        "dtype_saved": "float16",
        "train_size": int(X_tr.shape[0]),
        "test_size": int(X_te.shape[0]),
    }
    with open(os.path.join(args.out_dir, "activation_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(f"[INFO] Wrote activation_info.json: {info}")


if __name__ == "__main__":
    main()
