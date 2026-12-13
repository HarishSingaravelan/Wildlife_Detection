"""
Report figures from the TensorBoard logs in runs/.

Writes (into --out-dir, default figures/):
    turbine_val_curves.pdf      validation mAP@0.5 / recall / F1 and relative training loss, Turbine runs
    turbine_scale_curves.pdf    validation mAP_Medium / mAP_Large, Turbine runs
    turbine_sampler_weights.pdf Adaptive Sampler class weights and background ratio over training
    top5_ap_progress.pdf        validation AP of the 5 best test classes (best Turbine model)
    bottom5_ap_progress.pdf     validation AP of the 5 worst test classes with data (best Turbine model)
    caribou_val_curves.pdf      validation mAP@0.5 / recall / F1 / background accuracy, Caribou V0 vs V1
    caribou_class_ap.pdf        per-class validation AP of the best Caribou model

Usage
-----
    python -m analysis.plot_training_curves --out-dir figures
"""

from __future__ import annotations

import argparse
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402

# label -> TensorBoard run directory (from the "TensorBoard logging to:" line of each training log)
TURBINE_TB = {
    "Faster R-CNN V1": "runs/faster_rcnn_AdaptSampler_BaseLoss_2026-09-28_22-57-18",
    "Standard DETR V1": "runs/standard_detr_AdaptSampler_BaseLoss_2026-08-25_11-06-26",
    "Standard DETR V2": "runs/standard_detr_NoSampler_InnerSIoU_2026-08-18_15-20-42",
    "Deformable DETR V1": "runs/deformable_detr_AdaptSampler_BaseLoss_2026-10-19_14-40-55",
}
CARIBOU_TB = {
    "Faster R-CNN V0": "runs/faster_rcnn_NoSampler_BaseLoss_2026-12-11_09-41-34",
    "Faster R-CNN V1": "runs/faster_rcnn_AdaptSampler_BaseLoss_2026-10-23_11-10-34",
    "Standard DETR V0": "runs/standard_detr_NoSampler_BaseLoss_2026-12-11_09-54-26",
    "Standard DETR V1": "runs/standard_detr_AdaptSampler_BaseLoss_2026-10-26_22-56-52",
}
BEST_TURBINE = "Deformable DETR V1"
BEST_CARIBOU = "Standard DETR V1"
TURBINE_TOP5 = ["other_bat", "harriss_sparrow", "yellow_headed_blackbird", "red_headed_woodpecker", "franklins_gull"]
TURBINE_BOTTOM5 = ["ovenbird", "cedar_waxwing", "mourning_dove", "barn_swallow", "unknown"]
ABSENT_CLASSES = {"canada_goose", "northern_flicker_yellow_shafted", "other_songbird"}

COLORS = {"Faster R-CNN": "#1f77b4", "Standard DETR": "#d62728", "Deformable DETR": "#2ca02c", "D-FINE": "#9467bd"}


def style(label: str) -> dict:
    arch, var = label.rsplit(" ", 1)
    return {"color": COLORS.get(arch, "gray"), "linestyle": "--" if var in ("V0", "V2") else "-", "linewidth": 1.4}


def pretty(name: str) -> str:
    name = re.sub(r"^\d+_", "", name)
    return name.replace("_", " ").replace("harriss", "harris's").replace("franklins", "franklin's").capitalize()


class Run:
    def __init__(self, path: str):
        self.ea = EventAccumulator(path, size_guidance={"scalars": 0})
        self.ea.Reload()
        self.tags = self.ea.Tags()["scalars"]

    def series(self, tag: str) -> Tuple[np.ndarray, np.ndarray]:
        if tag not in self.tags:
            return np.array([]), np.array([])
        ev = self.ea.Scalars(tag)
        return np.array([e.step for e in ev]), np.array([e.value for e in ev])

    def find(self, group: str, name: str) -> Optional[str]:
        """Tag for a class name, allowing an optional '<index>_' prefix and any capitalisation."""
        want = name.lower().replace(" ", "_")
        for t in self.tags:
            if t.startswith(group + "/") and re.sub(r"^\d+_", "", t.split("/", 1)[1]).lower() == want:
                return t
        return None


def load(table: Dict[str, str]) -> Dict[str, Run]:
    return {k: Run(v) for k, v in table.items() if os.path.isdir(v)}


def metric_grid(runs: Dict[str, Run], panels: Sequence[Tuple[str, str]], out: str, ncols: int,
                xmax: Optional[int] = None) -> None:
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.2 * nrows), squeeze=False)
    for ax, (tag, title) in zip(axes.ravel(), panels):
        for label, run in runs.items():
            x, y = run.series(tag)
            if tag == "Loss/Train_Epoch_Average" and y.size:
                y = y / y[0]
            if y.size:
                ax.plot(x, y, label=label, **style(label))
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Epoch", fontsize=9)
        if xmax:
            ax.set_xlim(0, xmax)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=8)
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def class_curves(run: Run, classes: Sequence[str], title: str, out: str) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for c in classes:
        tag = run.find("Validation_Per_Class_AP", c)
        if tag:
            x, y = run.series(tag)
            ax.plot(x, y, marker="o", markersize=2.5, linewidth=1.3, label=pretty(c))
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Epoch", fontsize=9)
    ax.set_ylabel("Validation AP@0.5", fontsize=9)
    ax.grid(alpha=0.3)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def sampler_weights(run: Run, title: str, out: str) -> None:
    tags = [t for t in run.tags if t.startswith("Sampler_Weights/") and not t.endswith("Background_Ratio")]
    tags = [t for t in tags if re.sub(r"^\d+_", "", t.split("/", 1)[1]) not in ABSENT_CLASSES]
    series = {t: run.series(t) for t in tags}
    steps = sorted(set().union(*[set(x.tolist()) for x, _ in series.values()]))
    mat = np.full((len(tags), len(steps)), np.nan)
    for i, t in enumerate(tags):
        x, y = series[t]
        for s, v in zip(x, y):
            mat[i, steps.index(s)] = v
    order = np.argsort(-np.nan_to_num(mat[:, -1]))
    mat = mat[order]
    names = [pretty(tags[i].split("/", 1)[1]) for i in order]

    fig, ax = plt.subplots(figsize=(8, 8.5))
    im = ax.imshow(mat, aspect="auto", cmap="viridis", interpolation="nearest")
    ax.set_yticks(range(len(names)), names, fontsize=5.5)
    tick_idx = np.linspace(0, len(steps) - 1, min(10, len(steps))).astype(int)
    ax.set_xticks(tick_idx, [steps[i] for i in tick_idx], fontsize=8)
    ax.set_xlabel("Epoch", fontsize=9)
    ax.set_title(title, fontsize=10)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("Sampling weight", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    x, y = run.series("Sampler_Weights/Background_Ratio")
    if y.size:
        ax.set_title(f"{title}\nbackground-tile ratio: {y[0]:.2f} at epoch {int(x[0])}, {y[-1]:.2f} at epoch {int(x[-1])}",
                     fontsize=10)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="figures")
    args = ap.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    out = lambda name: os.path.join(args.out_dir, name)  # noqa: E731

    turbine = load(TURBINE_TB)
    caribou = load(CARIBOU_TB)
    written: List[str] = []

    metric_grid(turbine, [("Validation_Metrics/mAP_0.5", "Validation mAP@0.5"),
                          ("Validation_Metrics/Recall", "Validation recall"),
                          ("Validation_Metrics/F1_Score", "Validation F1"),
                          ("Loss/Train_Epoch_Average", "Training loss (relative to epoch 1)")],
                out("turbine_val_curves.pdf"), ncols=2, xmax=160)
    metric_grid(turbine, [("Validation_Scale/mAP_Medium", "Validation mAP, medium objects"),
                          ("Validation_Scale/mAP_Large", "Validation mAP, large objects")],
                out("turbine_scale_curves.pdf"), ncols=2, xmax=160)
    written += ["turbine_val_curves.pdf", "turbine_scale_curves.pdf"]

    best = turbine.get(BEST_TURBINE)
    if best:
        sampler_weights(best, f"Adaptive Sampler class weights during training ({BEST_TURBINE}, Turbine)",
                        out("turbine_sampler_weights.pdf"))
        class_curves(best, TURBINE_TOP5, f"Top 5 test classes ({BEST_TURBINE})", out("top5_ap_progress.pdf"))
        class_curves(best, TURBINE_BOTTOM5, f"Bottom 5 test classes ({BEST_TURBINE})", out("bottom5_ap_progress.pdf"))
        written += ["turbine_sampler_weights.pdf", "top5_ap_progress.pdf", "bottom5_ap_progress.pdf"]

    metric_grid(caribou, [("Validation_Metrics/mAP_0.5", "Validation mAP@0.5"),
                          ("Validation_Metrics/Recall", "Validation recall"),
                          ("Validation_Metrics/F1_Score", "Validation F1"),
                          ("Validation_Metrics/Background_Accuracy", "Validation background accuracy (%)")],
                out("caribou_val_curves.pdf"), ncols=2, xmax=160)
    written.append("caribou_val_curves.pdf")
    bc = caribou.get(BEST_CARIBOU)
    if bc:
        class_curves(bc, ["Adult_Caribou", "Calf_Caribou", "Ghost_Caribou"],
                     f"Per-class validation AP ({BEST_CARIBOU}, Caribou)", out("caribou_class_ap.pdf"))
        written.append("caribou_class_ap.pdf")

    for w in written:
        print("saved", out(w))


if __name__ == "__main__":
    main()
