"""Tests for the 13-corruption MRI robustness suite and baseline reconciler."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from scanvidence.robustness import CORRUPTION_NAMES, CorruptionSuite, apply_corruption


def test_all_13_corruptions_preserve_shape_and_stay_finite():
    rng = np.random.default_rng(17)
    vol = rng.normal(0.0, 1.0, size=(4, 12, 12, 12)).astype(np.float32)
    assert len(CORRUPTION_NAMES) == 13
    for name in CORRUPTION_NAMES:
        for sev in (1, 5):
            out = apply_corruption(vol, name, severity=sev, seed=7)
            assert out.shape == vol.shape, name
            assert np.isfinite(out).all(), name


def test_severity_monotonicity_and_drop_modality():
    rng = np.random.default_rng(0)
    vol = rng.uniform(0.2, 1.0, size=(4, 10, 10, 10)).astype(np.float32)
    err_s1 = float(np.mean(np.abs(apply_corruption(vol, "gaussian_noise", severity=1) - vol)))
    err_s5 = float(np.mean(np.abs(apply_corruption(vol, "gaussian_noise", severity=5) - vol)))
    assert err_s5 > err_s1

    dropped_t1c = apply_corruption(vol, "drop_modality", severity=1)
    np.testing.assert_array_equal(dropped_t1c[1], 0.0)
    assert np.all(dropped_t1c[0] > 0.0)


def test_corruption_suite_invalid_inputs_and_benchmark():
    vol = np.ones((4, 8, 8, 8), dtype=np.float32)
    with pytest.raises(ValueError, match="Unknown corruption"):
        apply_corruption(vol, "not_real")
    with pytest.raises(ValueError, match="severity"):
        apply_corruption(vol, "rician_noise", severity=6)
    suite = CorruptionSuite(corruptions=("gaussian_noise", "drop_modality"), severities=(1, 3))
    report = suite.run_benchmark(vol, score_fn=lambda x: float(np.mean(x)))
    assert report["clean_score"] == pytest.approx(1.0)
    assert set(report["results"].keys()) == {"gaussian_noise", "drop_modality"}


def test_reconcile_baselines_detects_leakage_and_pending_runs(tmp_path):
    path = Path(__file__).resolve().parents[2] / "scripts" / "reconcile_baselines.py"
    spec = importlib.util.spec_from_file_location("reconcile_baselines", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    split_bad = tmp_path / "split_bad.json"
    split_bad.write_text(
        json.dumps(
            {
                "train": ["BraTS-GLI-00001-000"],
                "val": ["BraTS-GLI-00001-001"],
                "calibration": [],
                "test": [],
            }
        )
    )
    run_sum = tmp_path / "summary.json"
    run_sum.write_text(json.dumps({"dice": 0.85}))
    reg = mod.build_registry([split_bad], [run_sum])
    assert reg["manifests"][0]["status"] == "LEAKAGE_DETECTED"
    assert reg["runs"][0]["status"] == "PROVENANCE_PENDING"
