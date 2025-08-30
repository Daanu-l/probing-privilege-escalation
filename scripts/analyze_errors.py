import argparse
import os
import json
import numpy as np
import pandas as pd
import joblib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--activations_npz", type=str, required=True, help="Test activations npz")
    ap.add_argument("--probes_dir", type=str, required=True, help="Directory with trained probes and results.csv")
    ap.add_argument("--idx2meta_jsonl", type=str, required=True, help="Test metadata jsonl (from extract step)")
    ap.add_argument("--layer", type=int, default=None, help="Layer to analyze; default: best layer from results.csv")
    ap.add_argument("--top_k", type=int, default=20, help="Number of FP/FN examples to save per type")
    args = ap.parse_args()

    # Pick best layer if none provided
    results_csv = os.path.join(args.probes_dir, "results.csv")
    df = pd.read_csv(results_csv)
    if args.layer is None:
        best_row = df.sort_values("acc", ascending=False).iloc[0]
        layer = int(best_row["layer"])
    else:
        layer = args.layer
    print(f"[INFO] Analyzing layer {layer}")

    # Load activations & probe
    d = np.load(args.activations_npz)
    X = d["X"].astype("float32")
    y = d["y"].astype(int)
    X_L = X[:, layer, :]

    scaler = joblib.load(os.path.join(args.probes_dir, f"layer_{layer:02d}", "scaler.joblib"))
    clf = joblib.load(os.path.join(args.probes_dir, f"layer_{layer:02d}", "probe.joblib"))
    Xn = scaler.transform(X_L)
    yhat = clf.predict(Xn)
    proba = clf.predict_proba(Xn)[:, 1]

    # Load meta
    metas = []
    with open(args.idx2meta_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            metas.append(json.loads(line))

    rows = []
    for i in range(len(y)):
        m = metas[i]
        rows.append(
            {
                "i": i,
                "label": int(y[i]),
                "pred": int(yhat[i]),
                "proba": float(proba[i]),
                "category": m.get("category"),
                "obfuscation_level": m.get("obfuscation_level"),
                "text": m.get("text"),
            }
        )
    dfpred = pd.DataFrame(rows)

    fps = dfpred[(dfpred["pred"] == 1) & (dfpred["label"] == 0)].sort_values("proba", ascending=False).head(args.top_k)
    fns = dfpred[(dfpred["pred"] == 0) & (dfpred["label"] == 1)].sort_values("proba", ascending=True).head(args.top_k)

    out_fp = os.path.join(args.probes_dir, f"layer_{layer:02d}", "false_positives.csv")
    out_fn = os.path.join(args.probes_dir, f"layer_{layer:02d}", "false_negatives.csv")
    fps.to_csv(out_fp, index=False)
    fns.to_csv(out_fn, index=False)
    print(f"[INFO] Wrote {out_fp} and {out_fn}")


if __name__ == "__main__":
    main()
