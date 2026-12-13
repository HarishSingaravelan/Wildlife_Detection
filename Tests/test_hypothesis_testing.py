import numpy as np
import pytest

from analysis.hypothesis_testing import (
    bootstrap_mean_ci,
    holm,
    paired_wilcoxon,
    parse_performance_summary,
    rank_biserial,
    run_analysis,
)
from analysis.caribou_bootstrap import (
    MatchedDetections,
    mcnemar_exact,
    paired_bootstrap,
    weighted_ap,
)

SUMMARY = """
Overall mAP: 0.2
Top 10 Best Performing Classes:
1      2          gull                                0.4000
======================================================================
All Classes (Sorted by AP):
----------------------------------------------------------------------
Class ID   Class Name                               AP
----------------------------------------------------------------------
2          gull                                     0.4000
1          hawk                                     0.0000
"""


def test_parse_summary_reads_only_all_classes_table():
    assert parse_performance_summary(SUMMARY) == {"gull": 0.4, "hawk": 0.0}


def test_holm_matches_manual_computation():
    adj = holm([0.01, 0.04, 0.03])
    assert adj == pytest.approx([0.03, 0.06, 0.06])


def test_rank_biserial_extremes():
    assert rank_biserial([2, 3, 4], [1, 1, 1]) == 1.0
    assert rank_biserial([1, 1, 1], [2, 3, 4]) == -1.0
    assert rank_biserial([1, 1], [1, 1]) == 0.0


def test_paired_wilcoxon_identical_runs():
    res = paired_wilcoxon([0.1, 0.2], [0.1, 0.2])
    assert res["p"] == 1.0 and res["ties"] == 2


def test_bootstrap_ci_contains_mean():
    mean, lo, hi = bootstrap_mean_ci(np.arange(20.0), n_boot=2000)
    assert lo < mean < hi


def test_run_analysis_detects_consistent_winner():
    rng = np.random.default_rng(1)
    base = rng.uniform(0.1, 0.5, 30)
    runs = {
        ("M", "V1"): {f"c{i}": v + 0.1 for i, v in enumerate(base)},
        ("M", "V2"): {f"c{i}": v for i, v in enumerate(base)},
        ("M", "V3"): {f"c{i}": v + 0.05 for i, v in enumerate(base)},
    }
    res = run_analysis(runs, n_boot=200)
    v1_v2 = next(r for r in res["pairwise"] if r["A"] == "M V1" and r["B"] == "M V2")
    assert v1_v2["significant"] and v1_v2["wins"] == 30
    assert res["friedman"][0]["p"] < 0.001


# ---------------------------------------------------------------- caribou bootstrap
GT = {
    "images": [{"id": 1}, {"id": 2}, {"id": 3}],
    "categories": [{"id": 1}],
    "annotations": [
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10]},
        {"image_id": 2, "category_id": 1, "bbox": [0, 0, 10, 10]},
    ],
}


def test_weighted_ap_perfect_and_empty():
    assert weighted_ap(np.array([True, True]), np.ones(2), 2) == pytest.approx(1.0)
    assert weighted_ap(np.array([], bool), np.array([]), 2) == 0.0


def test_matched_detections_perfect_model():
    preds = [
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.9},
        {"image_id": 2, "category_id": 1, "bbox": [1, 1, 10, 10], "score": 0.8},
    ]
    m = MatchedDetections(GT, preds)
    assert m.map50() == pytest.approx(1.0)
    assert list(m.background) == [2]


def test_paired_bootstrap_prefers_better_model():
    good = [
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.9},
        {"image_id": 2, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.8},
    ]
    bad = [{"image_id": 3, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.9}]
    res = paired_bootstrap(MatchedDetections(GT, good), MatchedDetections(GT, bad), n_boot=200)
    assert res["delta"] == pytest.approx(1.0)
    assert res["ci_low"] >= 0


def test_mcnemar_exact():
    a = np.array([True] * 10 + [False] * 2)
    b = np.array([False] * 10 + [True] * 2)
    res = mcnemar_exact(a, b)
    assert res["only_a_correct"] == 10 and res["only_b_correct"] == 2
    assert res["p"] < 0.05
