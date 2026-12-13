"""
Image-level paired significance tests for datasets with few classes (Caribou).

With 3 classes a class-level Wilcoxon test can never reach p < 0.25, so the
unit of resampling here is the *test image*.

Tests performed
---------------
* Paired bootstrap of ΔmAP@0.5 = mAP(A) - mAP(B): the same resampled image
  set is scored for both models; reports the 95% CI and a one-sided p-value
  (fraction of resamples with Δ <= 0).
* Exact McNemar test on background (no ground truth) images: an image is
  "correct" when the model makes no prediction above ``--score-thr``.

Inputs
------
* ``--gt``: COCO-format ground-truth JSON of the test split.
* ``--pred-a`` / ``--pred-b``: COCO *results* format JSON, i.e. a list of
  ``{"image_id", "category_id", "bbox": [x, y, w, h], "score"}``.
  (Per-image prediction export from the saved checkpoints is still to be
  added to the inference scripts.)

Usage
-----
    python -m analysis.caribou_bootstrap \
        --gt data/caribou/test.json \
        --pred-a preds/faster_rcnn_inner.json --name-a "FRCNN V2" \
        --pred-b preds/faster_rcnn_sampler.json --name-b "FRCNN V1"

AP is computed per class with greedy IoU>=0.5 matching and COCO-style 101-point
interpolation, then averaged over classes that have ground truth.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

RECALL_POINTS = np.linspace(0.0, 1.0, 101)


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------
def iou_xywh(box: Sequence[float], boxes: np.ndarray) -> np.ndarray:
    """IoU of one [x, y, w, h] box against an (N, 4) array of [x, y, w, h] boxes."""
    if boxes.size == 0:
        return np.zeros(0)
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[0] + box[2], boxes[:, 0] + boxes[:, 2])
    y2 = np.minimum(box[1] + box[3], boxes[:, 1] + boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    union = box[2] * box[3] + boxes[:, 2] * boxes[:, 3] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


class MatchedDetections:
    """Per-class arrays of (image index, score, is_tp) plus per-image GT counts.

    Matching is done once; each bootstrap resample only reweights images.
    """

    def __init__(self, gt: dict, preds: List[dict], iou_thr: float = 0.5):
        self.image_ids = [img["id"] for img in gt["images"]]
        idx_of = {iid: i for i, iid in enumerate(self.image_ids)}
        self.categories = sorted(c["id"] for c in gt["categories"])
        n_img = len(self.image_ids)

        gt_boxes: Dict[Tuple[int, int], List] = defaultdict(list)
        self.gt_count = {c: np.zeros(n_img) for c in self.categories}
        for a in gt["annotations"]:
            if a.get("iscrowd", 0):
                continue
            i = idx_of[a["image_id"]]
            gt_boxes[(i, a["category_id"])].append(a["bbox"])
            self.gt_count[a["category_id"]][i] += 1

        by_img_cat: Dict[Tuple[int, int], List[dict]] = defaultdict(list)
        for p in preds:
            if p["image_id"] in idx_of:
                by_img_cat[(idx_of[p["image_id"]], p["category_id"])].append(p)

        self.dets = {}
        for c in self.categories:
            img_idx, scores, tps = [], [], []
            for (i, cat), plist in by_img_cat.items():
                if cat != c:
                    continue
                g = np.asarray(gt_boxes.get((i, c), []), float).reshape(-1, 4)
                used = np.zeros(len(g), bool)
                for p in sorted(plist, key=lambda d: -d["score"]):
                    ious = iou_xywh(p["bbox"], g)
                    ious[used] = -1
                    j = int(np.argmax(ious)) if ious.size else -1
                    tp = j >= 0 and ious[j] >= iou_thr
                    if tp:
                        used[j] = True
                    img_idx.append(i)
                    scores.append(p["score"])
                    tps.append(tp)
            order = np.argsort(-np.asarray(scores, float), kind="stable")
            self.dets[c] = (np.asarray(img_idx, int)[order], np.asarray(tps, bool)[order])

        # Background images: no ground truth of any class.
        total_gt = sum(self.gt_count.values())
        self.background = np.where(total_gt == 0)[0]
        self.max_score = np.zeros(n_img)
        for p in preds:
            if p["image_id"] in idx_of:
                i = idx_of[p["image_id"]]
                self.max_score[i] = max(self.max_score[i], p["score"])

    def map50(self, weights: Optional[np.ndarray] = None) -> float:
        """mAP@0.5 with each image counted ``weights[i]`` times (bootstrap multiplicity)."""
        if weights is None:
            weights = np.ones(len(self.image_ids))
        aps = []
        for c in self.categories:
            n_gt = float((self.gt_count[c] * weights).sum())
            if n_gt == 0:
                continue
            img_idx, tp = self.dets[c]
            aps.append(weighted_ap(tp, weights[img_idx], n_gt))
        return float(np.mean(aps)) if aps else 0.0


def weighted_ap(tp: np.ndarray, w: np.ndarray, n_gt: float) -> float:
    """101-point interpolated AP for score-sorted detections with per-detection weights."""
    if tp.size == 0 or n_gt <= 0:
        return 0.0
    ctp = np.cumsum(w * tp)
    cfp = np.cumsum(w * ~tp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-12)
    # monotone precision envelope
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    idx = np.searchsorted(recall, RECALL_POINTS, side="left")
    prec_at = np.where(idx < precision.size, precision[np.minimum(idx, precision.size - 1)], 0.0)
    return float(prec_at.mean())


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def paired_bootstrap(a: MatchedDetections, b: MatchedDetections, n_boot: int = 1000,
                     seed: int = 0) -> dict:
    if a.image_ids != b.image_ids:
        raise ValueError("both models must be evaluated on the same ground truth")
    n = len(a.image_ids)
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot)
    for k in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        deltas[k] = a.map50(w) - b.map50(w)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {
        "map_a": a.map50(),
        "map_b": b.map50(),
        "delta": a.map50() - b.map50(),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_one_sided": float((deltas <= 0).mean()),
        "deltas": deltas,
    }


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Exact (binomial) McNemar test on paired boolean outcomes."""
    correct_a = np.asarray(correct_a, bool)
    correct_b = np.asarray(correct_b, bool)
    only_a = int((correct_a & ~correct_b).sum())
    only_b = int((~correct_a & correct_b).sum())
    n = only_a + only_b
    p = 1.0 if n == 0 else float(stats.binomtest(only_a, n, 0.5).pvalue)
    return {"only_a_correct": only_a, "only_b_correct": only_b, "p": p}


def background_mcnemar(a: MatchedDetections, b: MatchedDetections, score_thr: float = 0.5) -> dict:
    bg = a.background
    res = mcnemar_exact(a.max_score[bg] < score_thr, b.max_score[bg] < score_thr)
    res.update(n_background=int(bg.size),
               bg_acc_a=float((a.max_score[bg] < score_thr).mean()) if bg.size else float("nan"),
               bg_acc_b=float((b.max_score[bg] < score_thr).mean()) if bg.size else float("nan"))
    return res


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred-a", required=True)
    ap.add_argument("--pred-b", required=True)
    ap.add_argument("--name-a", default="A")
    ap.add_argument("--name-b", default="B")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--score-thr", type=float, default=0.5, help="threshold for background McNemar test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-deltas", help="optional .npy path for the bootstrap Δ distribution (for plotting)")
    args = ap.parse_args(argv)

    with open(args.gt) as f:
        gt = json.load(f)
    with open(args.pred_a) as f:
        pa = json.load(f)
    with open(args.pred_b) as f:
        pb = json.load(f)

    ma, mb = MatchedDetections(gt, pa), MatchedDetections(gt, pb)
    boot = paired_bootstrap(ma, mb, args.n_boot, args.seed)
    mc = background_mcnemar(ma, mb, args.score_thr)

    print(f"\n{args.name_a} vs {args.name_b}  ({len(ma.image_ids)} test images, {args.n_boot} resamples)")
    print(f"  mAP@0.5     : {boot['map_a']:.4f} vs {boot['map_b']:.4f}")
    print(f"  ΔmAP@0.5    : {boot['delta']:+.4f}  95% CI [{boot['ci_low']:+.4f}, {boot['ci_high']:+.4f}]")
    print(f"  p (Δ <= 0)  : {boot['p_one_sided']:.4f}")
    print(f"  Background  : {mc['n_background']} images, acc {mc['bg_acc_a']:.3f} vs {mc['bg_acc_b']:.3f}, "
          f"McNemar p = {mc['p']:.4g} (only-A {mc['only_a_correct']}, only-B {mc['only_b_correct']})")
    if args.save_deltas:
        np.save(args.save_deltas, boot["deltas"])
        print(f"💾 bootstrap deltas saved to {args.save_deltas}")


if __name__ == "__main__":
    main()
