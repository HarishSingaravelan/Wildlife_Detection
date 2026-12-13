# 📊 Statistical Analysis (Hypothesis Testing)

Each ablation configuration is trained once, so a single headline mAP has no error bar.
The scripts in `analysis/` test whether differences between runs are statistically real.

| Script | Unit of pairing | Use for |
|--------|-----------------|---------|
| `hypothesis_testing.py` | class (per-class test AP) | Turbine (52 classes with data; 3 empty classes dropped) |
| `caribou_bootstrap.py` | test image | Caribou (3 classes): class-level tests have no power with n = 3 |

## 1. Class-level tests: `hypothesis_testing.py`

Reads `metrics/<run>/evaluation_final_test/performance_summary.txt` for every run listed in
`TURBINE_RUNS` and performs:

- **Wilcoxon signed-rank** (paired, two-sided) for every pair of variants within an architecture (H2) and every pair of architectures at a fixed variant (H3)
- **Holm–Bonferroni** correction over all pairwise tests (α = 0.05)
- **Rank-biserial correlation** effect size (−1 … +1; ±1 means one run wins on every non-tied class)
- **Friedman** omnibus test (classes as blocks) for groups of ≥ 3 runs
- **Bootstrap 95% CI** of mean per-class AP

```bash
python -m analysis.hypothesis_testing
python -m analysis.hypothesis_testing --exclude-all-zero   # drop classes with AP = 0 in every compared run
```

Results are printed and written as CSV to `analysis/results/turbine/`
(`pairwise.csv`, `friedman.csv`, `bootstrap_ci.csv`).

**Adding runs:** when V0 baselines or Deformable DETR final test results exist, add their
`(architecture, variant) → metrics folder` entries to `TURBINE_RUNS`.

## 2. Image-level tests: `caribou_bootstrap.py`

Given COCO ground truth and two prediction files in COCO *results* format
(`[{"image_id", "category_id", "bbox": [x, y, w, h], "score"}]`):

- **Paired bootstrap** over test images: 95% CI of ΔmAP@0.5 and a one-sided p-value
- **Exact McNemar test** on background tiles (correct = no prediction above `--score-thr`)

```bash
python -m analysis.caribou_bootstrap \
    --gt <caribou_test_coco.json> \
    --pred-a preds/faster_rcnn_inner.json   --name-a "FRCNN V2" \
    --pred-b preds/faster_rcnn_sampler.json --name-b "FRCNN V1" \
    --n-boot 1000 --save-deltas preds/frcnn_v2_vs_v1.npy
```

> ⚠️ The inference scripts do not yet export per-image test predictions in this format; that
> export is required before this script can be run on real models.

## Tests

```bash
pytest Tests/test_hypothesis_testing.py
```
