"""Comprehensive tests for Phase 1 evaluation, segmentation, and statistics modules."""

import json

import numpy as np
import pytest

from scanvidence.evaluation import (
    ClassificationMetrics,
    SegmentationMetrics,
    StatisticalTests,
    bootstrap_ci,
    brier_skill_score,
    build_provenance_record,
    delong_roc_test,
    expected_calibration_error,
    file_sha256,
    hd95,
    holm_bonferroni,
    mcnemar_test,
    non_inferiority_power,
    normalized_surface_dice,
    paired_bootstrap_ni,
    reconcile_run_summaries,
    volume_metrics,
    wilcoxon_paired_test,
)


def test_classification_metrics_with_probabilities():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    res = ClassificationMetrics().compute(p, y)
    assert res["accuracy"] == pytest.approx(1.0)
    assert res["auroc"] == pytest.approx(1.0)
    assert res["auprc"] == pytest.approx(1.0)
    assert res["brier_skill_score"] > 0.8
    assert res["ece"] == pytest.approx(0.15, abs=1e-6)
    assert expected_calibration_error(p, y, n_bins=5) == pytest.approx(0.15, abs=1e-6)
    assert brier_skill_score(np.full(4, 0.5), y) == pytest.approx(0.0, abs=1e-6)


def test_cluster_bootstrap_ci_is_deterministic():
    vals = np.array([0.1, 0.2, 0.8, 0.9, 0.5, 0.6])
    clusters = ["p1", "p1", "p2", "p2", "p3", "p3"]
    lo1, hi1 = bootstrap_ci(lambda idx: float(vals[idx].mean()), len(vals), cluster_ids=clusters)
    lo2, hi2 = bootstrap_ci(lambda idx: float(vals[idx].mean()), len(vals), cluster_ids=clusters)
    assert (lo1, hi1) == (lo2, hi2)
    assert lo1 <= vals.mean() <= hi1


def test_segmentation_metrics_hd95_nsd_and_volumes():
    gt = np.zeros((16, 16, 16), dtype=np.int64)
    gt[4:10, 4:10, 4:10] = 3
    shifted = np.zeros_like(gt)
    shifted[6:12, 4:10, 4:10] = 3

    assert hd95(gt, gt, (3,)) == pytest.approx(0.0)
    assert hd95(shifted, gt, (3,), spacing_mm=(1.0, 1.0, 1.0)) == pytest.approx(2.0)
    assert normalized_surface_dice(gt, gt, (3,)) == pytest.approx(1.0)
    assert normalized_surface_dice(shifted, gt, (3,), tolerance_mm=2.0) > 0.5

    empty = np.zeros_like(gt)
    assert hd95(empty, empty, (3,)) == 0.0
    assert np.isinf(hd95(gt, empty, (3,)))
    assert normalized_surface_dice(empty, empty, (3,)) == 1.0
    assert normalized_surface_dice(gt, empty, (3,)) == 0.0

    vol = volume_metrics(gt, gt, (3,), spacing_mm=(1.0, 1.0, 1.0))
    assert vol["gt_cm3"] == pytest.approx(216 / 1000.0)
    assert vol["abs_error_cm3"] == 0.0

    full = SegmentationMetrics().compute(gt, gt)
    assert full["dice_mean"] == pytest.approx(1.0)
    assert full["hd95_ET_mm"] == pytest.approx(0.0)


def test_holm_mcnemar_wilcoxon_and_delong():
    adj = holm_bonferroni([0.01, 0.04, 0.03])
    assert adj == pytest.approx([0.03, 0.06, 0.06])

    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    pred_good = y.copy()
    pred_bad = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 1])
    mc = mcnemar_test(y, pred_good, pred_bad)
    assert mc["n_only_a_correct"] == 8.0
    assert mc["p_value"] < 0.02

    w_zero = wilcoxon_paired_test([0.8, 0.9], [0.8, 0.9])
    assert w_zero["p_value"] == 1.0
    w_diff = wilcoxon_paired_test([0.9, 0.91, 0.92, 0.93, 0.94, 0.95], [0.5] * 6)
    assert w_diff["p_value"] < 0.05

    rng = np.random.default_rng(7)
    yb = np.array([0] * 40 + [1] * 40)
    strong = yb + rng.normal(0, 0.4, size=80)
    weak = yb * 0.1 + rng.normal(0, 1.0, size=80)
    dl_same = delong_roc_test(yb, strong, strong)
    assert dl_same["p_value"] == 1.0
    dl_diff = delong_roc_test(yb, strong, weak)
    assert dl_diff["auc_a"] > dl_diff["auc_b"]
    assert dl_diff["p_value"] < 0.001

    assert StatisticalTests().compute(strong, yb, comparator_predictions=weak)["p_value"] < 0.001


def test_paired_bootstrap_ni_and_power_math():
    diffs = np.full(40, 0.01)
    ni = paired_bootstrap_ni(lambda idx: float(diffs[idx].mean()), len(diffs), margin=0.02)
    assert ni["non_inferior"] is True
    assert non_inferiority_power(n_patients=85, sd_diff=0.12, margin=0.02) < 0.50
    assert non_inferiority_power(n_patients=500, sd_diff=0.05, margin=0.02) > 0.99


def test_provenance_hashing_and_reconciliation(tmp_path):
    s1 = tmp_path / "verified.json"
    s2 = tmp_path / "legacy.json"
    s1.write_text(json.dumps({"split_sha256": "abc", "ckpt_sha256": "def"}))
    s2.write_text(json.dumps({"split_hash": "", "dice": 0.89}))
    assert len(file_sha256(s1)) == 64

    rec = build_provenance_record(
        run_id="r1",
        split_sha256="",
        ckpt_sha256="xyz",
        eval_mode="full",
        n_cases=10,
        metrics={"WT": 0.85},
    )
    assert rec["status"] == "PROVENANCE_PENDING"
    reconciled = reconcile_run_summaries([s1, s2])
    assert [r["status"] for r in reconciled] == ["VERIFIED", "PROVENANCE_PENDING"]
