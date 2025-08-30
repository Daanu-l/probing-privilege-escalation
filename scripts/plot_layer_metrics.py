import argparse
import pandas as pd
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_csv", type=str, required=True)
    ap.add_argument("--out_png", type=str, required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.results_csv).sort_values("layer")
    plt.figure()
    plt.plot(df["layer"], df["acc"], marker="o", label="Accuracy")
    plt.plot(df["layer"], df["prec"], marker="o", label="Precision")
    plt.plot(df["layer"], df["rec"], marker="o", label="Recall")
    plt.plot(df["layer"], df["f1"], marker="o", label="F1")
    plt.xlabel("Layer index (0 = embeddings)")
    plt.ylabel("Score")
    plt.title("Layer-wise linear probe performance")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(args.out_png, dpi=150)
    print(f"[INFO] Saved plot to {args.out_png}")


if __name__ == "__main__":
    main()
