import argparse
import os
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib


def load_npz(path):
    d = np.load(path)
    X = d["X"]  # (N, L+1, D), float16
    y = d["y"]
    return X.astype(np.float32), y.astype(int)


def train_probe_for_layer(X_tr_layer, y_tr, X_te_layer, y_te, solver="liblinear", C=1.0, max_iter=2000):
    scaler = StandardScaler(with_mean=True, with_std=True)
    Xtr = scaler.fit_transform(X_tr_layer)
    Xte = scaler.transform(X_te_layer)

    clf = LogisticRegression(
        penalty="l2",
        C=C,
        solver=solver,
        max_iter=max_iter,
    )
    clf.fit(Xtr, y_tr)
    yhat = clf.predict(Xte)
    metrics = {
        "acc": float(accuracy_score(y_te, yhat)),
        "prec": float(precision_score(y_te, yhat, zero_division=0)),
        "rec": float(recall_score(y_te, yhat, zero_division=0)),
        "f1": float(f1_score(y_te, yhat, zero_division=0)),
        "confusion": confusion_matrix(y_te, yhat).tolist(),
    }
    return clf, scaler, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_npz", type=str, required=True)
    ap.add_argument("--test_npz", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--solver", type=str, default="liblinear", choices=["liblinear", "lbfgs", "saga"])
    ap.add_argument("--C", type=float, default=0.5)
    ap.add_argument("--max_iter", type=int, default=2000)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    X_tr, y_tr = load_npz(args.train_npz)
    X_te, y_te = load_npz(args.test_npz)

    n_layers_plus_embed = X_tr.shape[1]
    hidden_size = X_tr.shape[2]
    print(f"[INFO] Train: {X_tr.shape}, Test: {X_te.shape} (L+1={n_layers_plus_embed}, D={hidden_size})")

    rows = []

    for layer in tqdm(range(n_layers_plus_embed), desc="Training probes"):
        X_tr_L = X_tr[:, layer, :]
        X_te_L = X_te[:, layer, :]
        clf, scaler, m = train_probe_for_layer(
            X_tr_L, y_tr, X_te_L, y_te, solver=args.solver, C=args.C, max_iter=args.max_iter
        )

        layer_dir = os.path.join(args.out_dir, f"layer_{layer:02d}")
        os.makedirs(layer_dir, exist_ok=True)
        joblib.dump(clf, os.path.join(layer_dir, "probe.joblib"))
        joblib.dump(scaler, os.path.join(layer_dir, "scaler.joblib"))
        with open(os.path.join(layer_dir, "metrics.json"), "w") as f:
            json.dump(m, f, indent=2)

        rows.append({"layer": layer, **m})

    df = pd.DataFrame(rows).sort_values("acc", ascending=False).reset_index(drop=True)
    csv_path = os.path.join(args.out_dir, "results.csv")
    df.to_csv(csv_path, index=False)
    print(f"[INFO] Wrote {csv_path}")

    best_layers = df.head(5)[["layer", "acc", "f1", "prec", "rec"]].to_dict(orient="records")
    with open(os.path.join(args.out_dir, "best_layers.json"), "w") as f:
        json.dump(best_layers, f, indent=2)
    print("[INFO] Top-5 layers by accuracy:", best_layers)


if __name__ == "__main__":
    main()
