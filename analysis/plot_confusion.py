"""
Report figures from the evaluator's confusion_matrix_raw.csv.

Rows are ground truth, columns are predictions. Index 0 ("background") means
"no matching object": a ground-truth box in the background column was missed,
and the background row counts predictions on empty regions (false positives).

Usage
-----
    python -m analysis.plot_confusion \
        --csv metrics/deformable/deformable_sampler/evaluation_final_test/confusion_matrix_raw.csv \
        --out figures/turbine_confusion.pdf --title "Deformable DETR V1 (Turbine test)" \
        --drop canada_goose northern_flicker_yellow_shafted other_songbird

The figure shows the row-normalised matrix (share of each true class). With
``--counts`` every cell is also annotated with its raw count, which is only
readable for small matrices such as Caribou.
"""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def pretty(name: str) -> str:
    return name.replace("_", " ").replace("harriss", "harris's").replace("brewers", "brewer's") \
        .replace("franklins", "franklin's").replace("coopers", "cooper's").capitalize()


def load(csv_path: str, drop: Sequence[str]) -> pd.DataFrame:
    df = pd.read_csv(csv_path, index_col=0)
    drop = [d for d in drop if d in df.index]
    return df.drop(index=drop, columns=drop)


def plot(df: pd.DataFrame, out: str, title: str, counts: bool, include_bg_row: bool) -> None:
    mat = df.values.astype(float)
    labels = [pretty(c) for c in df.columns]
    rows = mat if include_bg_row else mat[1:]
    row_labels = labels if include_bg_row else labels[1:]
    norm = rows / np.maximum(rows.sum(axis=1, keepdims=True), 1)

    n_r, n_c = norm.shape
    size = max(4.5, 0.19 * n_c + 2.5)
    fig, ax = plt.subplots(figsize=(size, size * n_r / n_c + 0.6))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    fs = 11 if n_c <= 6 else 5.5
    ax.set_xticks(range(n_c), labels, rotation=90, fontsize=fs)
    ax.set_yticks(range(n_r), row_labels, fontsize=fs)
    ax.set_xlabel("Predicted class", fontsize=fs + 2)
    ax.set_ylabel("True class", fontsize=fs + 2)
    ax.set_title(title, fontsize=fs + 3)
    if counts:
        for i in range(n_r):
            for j in range(n_c):
                ax.text(j, i, f"{norm[i, j]:.2f}\n({int(rows[i, j])})", ha="center", va="center",
                        fontsize=fs - 1, color="white" if norm[i, j] > 0.5 else "black")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("Share of true class", fontsize=fs + 1)
    cb.ax.tick_params(labelsize=fs)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def summary(df: pd.DataFrame, top: int = 10) -> None:
    mat = df.values.astype(float)
    names = list(df.index)
    gt = mat[1:]
    total = gt.sum()
    correct = np.trace(mat[1:, 1:])
    missed = gt[:, 0].sum()
    print(f"GT boxes {int(total)}: correct {correct / total:.1%}, missed {missed / total:.1%}, "
          f"wrong class {(total - correct - missed) / total:.1%}; FP on background {int(mat[0, 1:].sum())}")
    off = mat[1:, 1:].copy()
    np.fill_diagonal(off, 0)
    order = np.argsort(-off.ravel())[:top]
    for k in order:
        i, j = divmod(int(k), off.shape[1])
        if off[i, j] == 0:
            break
        print(f"  {names[i + 1]:30s} -> {names[j + 1]:30s} {int(off[i, j])} of {int(gt[i].sum())}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True, help="output file (.pdf or .png)")
    ap.add_argument("--title", default="")
    ap.add_argument("--drop", nargs="*", default=[], help="class names to remove (e.g. classes absent from the data)")
    ap.add_argument("--counts", action="store_true", help="annotate cells with share and raw count")
    ap.add_argument("--bg-row", action="store_true", help="also show the background (false-positive) row")
    args = ap.parse_args(argv)

    df = load(args.csv, args.drop)
    summary(df)
    plot(df, args.out, args.title, args.counts, args.bg_row)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
