"""
Class-level hypothesis testing across the ablation grid.

Each run is evaluated once, so a single headline mAP carries no uncertainty.
Here every class is treated as a paired observation: for two runs A and B we
compare AP_A(c) vs AP_B(c) over all classes c of the test set.

Tests performed
---------------
* Pairwise two-sided Wilcoxon signed-rank test (variants within an
  architecture, and architectures at a fixed variant).
* Holm-Bonferroni correction over all pairwise tests.
* Matched-pairs rank-biserial correlation as effect size (-1 .. +1).
* Friedman omnibus test (classes as blocks) for groups of >= 3 runs.
* Percentile bootstrap 95% CI of the mean per-class AP.

Input: ``metrics/<run>/evaluation_final_test/performance_summary.txt`` files
written by the trainer.

Usage
-----
    python -m analysis.hypothesis_testing                    # Turbine grid
    python -m analysis.hypothesis_testing --exclude-all-zero # drop classes with AP=0 in every run
    python -m analysis.hypothesis_testing --out-dir analysis/results/turbine

Note: with only a handful of classes (e.g. Caribou, 3 classes) class-level
tests have no power; use ``analysis/caribou_bootstrap.py`` instead.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

# (architecture, variant) -> run folder under metrics/
# V1 = Adaptive Sampler only, V2 = Inner-SIoU only, V3 = both, V0 = neither.
# Add V0 / Deformable DETR entries here once those final test evaluations exist.
TURBINE_RUNS: Dict[Tuple[str, str], str] = {
    ("Faster R-CNN", "V1"): "faster_rcnn/faster_rcnn_adaptive",
    ("Faster R-CNN", "V2"): "faster_rcnn/faster_rcnn_inner",
    ("Faster R-CNN", "V3"): "faster_rcnn/faster_rcnn_adaptive_inner",
    ("Standard DETR", "V1"): "detr/detr_adaptive",
    ("Standard DETR", "V2"): "detr/detr_inner",
    # SAHI re-runs from batch_scripts/train_turbine_sahi_reruns.sh (skipped until results exist).
    # detr/detr_adaptive_inner_siou, dfine/detr_adaptive and dfine/detr_adaptive_inner_siou were
    # trained on the older full-image split (turbine_split_stratified), not the SAHI tiles,
    # so they are not comparable with the runs above and are excluded.
    ("Standard DETR", "V3"): "detr/detr_sampler_inner_sahi",
    ("Deformable DETR", "V1"): "deformable/deformable_sampler",
    ("Deformable DETR", "V3"): "deformable/detr_adaptive_sampler",
    ("DFINE", "V1"): "dfine/dfine_sampler_sahi",
    ("DFINE", "V3"): "dfine/dfine_sampler_inner_sahi",
}

VARIANTS = ["V0", "V1", "V2", "V3"]

# Classes in the 55-entry model class list that have no annotations anywhere in the SAHI
# Turbine tiles (train, val or test). Every run scores AP = 0 on them, so they are dropped
# and the tests run over the 52 classes that exist in the data.
ABSENT_CLASSES = {"canada_goose", "northern_flicker_yellow_shafted", "other_songbird"}

_ROW_RE = re.compile(r"^(\d+)\s+(\S+)\s+([\d.]+)\s*$", re.M)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def parse_performance_summary(text: str) -> Dict[str, float]:
    """Parse the 'All Classes' table of a performance_summary.txt into {class_name: AP}."""
    if "All Classes" not in text:
        raise ValueError("performance summary has no 'All Classes' section")
    section = text.split("All Classes", 1)[1]
    return {name: float(ap) for _cid, name, ap in _ROW_RE.findall(section)}


def load_run(metrics_root: str, run_dir: str) -> Optional[Dict[str, float]]:
    path = os.path.join(metrics_root, run_dir, "evaluation_final_test", "performance_summary.txt")
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return parse_performance_summary(f.read())


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def rank_biserial(a: Sequence[float], b: Sequence[float]) -> float:
    """Matched-pairs rank-biserial correlation for a - b (zero differences dropped)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def holm(pvalues: Sequence[float]) -> List[float]:
    """Holm-Bonferroni adjusted p-values, returned in the input order."""
    p = np.asarray(pvalues, float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adj[idx] = running
    return adj.tolist()


def paired_wilcoxon(a: Sequence[float], b: Sequence[float]) -> dict:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    d = a - b
    out = {
        "n": int(d.size),
        "mean_diff": float(d.mean()),
        "median_diff": float(np.median(d)),
        "wins": int((d > 0).sum()),
        "losses": int((d < 0).sum()),
        "ties": int((d == 0).sum()),
        "rank_biserial": rank_biserial(a, b),
        "W": float("nan"),
        "p": 1.0,
    }
    if out["wins"] + out["losses"] > 0:
        res = stats.wilcoxon(a, b, zero_method="wilcox")
        out["W"], out["p"] = float(res.statistic), float(res.pvalue)
    return out


def bootstrap_mean_ci(x: Sequence[float], n_boot: int = 10000, alpha: float = 0.05,
                      rng: Optional[np.random.Generator] = None) -> Tuple[float, float, float]:
    """Percentile bootstrap CI of the mean. Returns (mean, low, high)."""
    rng = rng or np.random.default_rng(0)
    x = np.asarray(x, float)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    means = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(x.mean()), float(lo), float(hi)


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def align(runs: Dict[Tuple[str, str], Dict[str, float]], keys: Sequence[Tuple[str, str]],
          exclude_all_zero: bool) -> Tuple[List[str], np.ndarray]:
    """Matrix (len(keys) x n_classes) over the classes shared by all given runs."""
    classes = sorted(set.intersection(*[set(runs[k]) for k in keys]))
    mat = np.array([[runs[k][c] for c in classes] for k in keys])
    if exclude_all_zero:
        keep = mat.any(axis=0)
        classes = [c for c, k in zip(classes, keep) if k]
        mat = mat[:, keep]
    return classes, mat


def run_analysis(runs: Dict[Tuple[str, str], Dict[str, float]], exclude_all_zero: bool = False,
                 n_boot: int = 10000, seed: int = 0) -> dict:
    archs = list(dict.fromkeys(a for a, _ in runs))
    pairs: List[Tuple[str, Tuple[str, str], Tuple[str, str]]] = []

    # H2: component effect within each architecture
    for arch in archs:
        present = [v for v in VARIANTS if (arch, v) in runs]
        for va, vb in itertools.combinations(present, 2):
            pairs.append(("within_arch", (arch, va), (arch, vb)))
    # H3: architecture effect at a fixed variant
    for v in VARIANTS:
        present = [a for a in archs if (a, v) in runs]
        for aa, ab in itertools.combinations(present, 2):
            pairs.append(("across_arch", (aa, v), (ab, v)))

    pairwise = []
    for group, ka, kb in pairs:
        _, mat = align(runs, [ka, kb], exclude_all_zero)
        res = paired_wilcoxon(mat[0], mat[1])
        pairwise.append({"group": group, "A": " ".join(ka), "B": " ".join(kb), **res})
    for row, adj in zip(pairwise, holm([r["p"] for r in pairwise])):
        row["p_holm"] = adj
        row["significant"] = adj < 0.05

    friedman = []
    groups = [(f"{a} variants", [(a, v) for v in VARIANTS if (a, v) in runs]) for a in archs]
    groups += [(f"{v} architectures", [(a, v) for a in archs if (a, v) in runs]) for v in VARIANTS]
    for name, keys in groups:
        if len(keys) < 3:
            continue
        classes, mat = align(runs, keys, exclude_all_zero)
        res = stats.friedmanchisquare(*mat)
        friedman.append({"test": name, "runs": "; ".join(" ".join(k) for k in keys),
                         "n_classes": len(classes), "chi2": float(res.statistic), "p": float(res.pvalue)})

    rng = np.random.default_rng(seed)
    ci = []
    for key in runs:
        _, mat = align(runs, [key], exclude_all_zero)
        mean, lo, hi = bootstrap_mean_ci(mat[0], n_boot=n_boot, rng=rng)
        ci.append({"run": " ".join(key), "n_classes": mat.shape[1], "mean_ap": mean, "ci_low": lo, "ci_high": hi})

    return {"pairwise": pairwise, "friedman": friedman, "bootstrap_ci": ci}


def _write_csv(path: str, rows: List[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metrics-root", default="metrics")
    ap.add_argument("--out-dir", default="analysis/results/turbine")
    ap.add_argument("--exclude-all-zero", action="store_true",
                    help="drop classes whose AP is 0 in every compared run (proxy for classes absent from the test set)")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    runs = {}
    for key, run_dir in TURBINE_RUNS.items():
        data = load_run(args.metrics_root, run_dir)
        if data is None:
            print(f"⚠️  skipping {' '.join(key)}: no final test summary in {run_dir}")
            continue
        runs[key] = {c: ap for c, ap in data.items() if c not in ABSENT_CLASSES}

    res = run_analysis(runs, args.exclude_all_zero, args.n_boot, args.seed)

    print("\nPairwise Wilcoxon signed-rank (two-sided, Holm-corrected)")
    print(f"{'A':22s} {'B':22s} {'meanΔ':>8s} {'W/L':>7s} {'p':>10s} {'p_holm':>10s} {'r_rb':>6s}")
    for r in res["pairwise"]:
        print(f"{r['A']:22s} {r['B']:22s} {r['mean_diff']:+8.4f} {r['wins']:>3d}/{r['losses']:<3d} "
              f"{r['p']:10.3g} {r['p_holm']:10.3g} {r['rank_biserial']:+6.2f} {'*' if r['significant'] else ''}")
    print("\nFriedman omnibus (classes as blocks)")
    for r in res["friedman"]:
        print(f"  {r['test']:28s} chi2={r['chi2']:7.2f}  p={r['p']:.3g}  (n={r['n_classes']})")
    print("\nBootstrap 95% CI of mean per-class AP")
    for r in res["bootstrap_ci"]:
        print(f"  {r['run']:22s} {r['mean_ap']:.4f}  [{r['ci_low']:.4f}, {r['ci_high']:.4f}]")

    os.makedirs(args.out_dir, exist_ok=True)
    for name, rows in res.items():
        _write_csv(os.path.join(args.out_dir, f"{name}.csv"), rows)
    print(f"\n💾 CSVs written to {args.out_dir}")


if __name__ == "__main__":
    main()
