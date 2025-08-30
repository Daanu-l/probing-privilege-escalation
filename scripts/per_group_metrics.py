#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Per-group metrics for a trained linear probe at a chosen layer.

Inputs:
  --activations_npz : test_activations.npz (X: [N, L+1, D], y: [N])
  --probes_dir      : directory with layer_{LL}/scaler.joblib and probe.joblib
  --idx2meta_jsonl  : test_idx2meta.jsonl (must align with X/y order)
  --layer           : integer layer index (0 = embeddings)
  --threshold       : probability threshold for positive class (default 0.5)
  --out_dir         : directory to write CSVs

Outputs in out_dir:
  - overall_metrics.csv
  - by_category.csv
  - by_obfuscation_level.csv
  - by_category_obfuscation.csv
  - predictions_with_meta.csv  (optional; helpful for inspection)
"""

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def _confusion_counts(y_true: np.ndarray, y_pred: np.ndarray):
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return tp, fp, tn, fn


def _metric_row(y_true: np.ndarray, y_pred: np.ndarray, name: str, extra=None):
    tp, fp, tn, fn = _confusion_counts(y_true, y_pred)
    row = {
        "group": name,
        "support": int(len(y_true)),
        "acc": accuracy_score(y_true, y_pred),
        "prec": precision_score(y_true, y_pred, zero_division=0),
        "rec": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }
    if extra:
        row.update(extra)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--activations_npz", required=True)
    ap.add_argument("--probes_dir", required=True)
    ap.add_argument("--idx2meta_jsonl", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--save_preds", action="store_true", help="Also save predictions_with_meta.csv")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load test activations and labels
    d = np.load(args.activations_npz)
    X = d["X"].astype("float32")       # (N, L+1, D)
    y = d["y"].astype(int)             # (N,)
    X_L = X[:, args.layer, :]

    # Load probe and scaler
    layer_dir = Path(args.probes_dir) / f"layer_{args.layer:02d}"
    scaler = joblib.load(layer_dir / "scaler.joblib")
    clf = joblib.load(layer_dir / "probe.joblib")

    Xn = scaler.transform(X_L)
    # Use threshold over predict_proba for flexibility
    proba = clf.predict_proba(Xn)[:, 1]
    y_pred = (proba >= args.threshold).astype(int)

    # Load meta (category, obfuscation_level, text, etc.)
    metas = []
    with open(args.idx2meta_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            metas.append(json.loads(line))
    assert len(metas) == len(y), "meta length must match test set size"

    df = pd.DataFrame({
        "y_true": y,
        "y_pred": y_pred,
        "proba": proba,
        "category": [m.get("category") for m in metas],
        "obfuscation_level": [m.get("obfuscation_level") for m in metas],
        "text": [m.get("text") for m in metas],
    })

    # Overall
    overall = _metric_row(df["y_true"].values, df["y_pred"].values, name="OVERALL")
    pd.DataFrame([overall]).to_csv(out_dir / "overall_metrics.csv", index=False)

    # By category
    rows = []
    for cat, g in df.groupby("category", dropna=False):
        rows.append(_metric_row(g["y_true"].values, g["y_pred"].values, name=str(cat)))
    pd.DataFrame(rows).sort_values("f1", ascending=False).to_csv(out_dir / "by_category.csv", index=False)

    # By obfuscation_level
    rows = []
    for obf, g in df.groupby("obfuscation_level", dropna=False):
        rows.append(_metric_row(g["y_true"].values, g["y_pred"].values, name=str(obf)))
    pd.DataFrame(rows).sort_values("f1", ascending=False).to_csv(out_dir / "by_obfuscation_level.csv", index=False)

    # By (category, obfuscation_level) pairs
    rows = []
    for (cat, obf), g in df.groupby(["category", "obfuscation_level"], dropna=False):
        rows.append(_metric_row(
            g["y_true"].values, g["y_pred"].values,
            name=f"{cat} | obf={obf}",
            extra={"category": cat, "obfuscation_level": obf}
        ))
    pd.DataFrame(rows).sort_values(["category", "obfuscation_level"]).to_csv(
        out_dir / "by_category_obfuscation.csv", index=False
    )

    if args.save_preds:
        df.to_csv(out_dir / "predictions_with_meta.csv", index=False)

    print(f"[DONE] Wrote per-group metrics to: {out_dir}")


if __name__ == "__main__":
    main()
