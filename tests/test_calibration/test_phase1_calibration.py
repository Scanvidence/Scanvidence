"""Phase 1 tests for calibration, Shannon entropy, MC-Dropout, CRC, and OOD gating."""

import numpy as np
import pytest
import torch
from scipy.special import expit
from torch import nn

from scanvidence.calibration import (
    ConformalRiskControl,
    MCDropout,
    OODGate,
    TemperatureScaling,
    binary_uncertainty_summary,
    free_energy_score,
    has_active_dropout,
)


def test_temperature_scaling_reduces_nll_on_overconfident_logits():
    rng = np.random.default_rng(17)
    y = np.array([0] * 100 + [1] * 100)
    # Overconfident logits (scale=6) where true signal is noisy.
    logits = (y * 2 - 1) * 3.0 + rng.normal(0, 4.0, size=200)

    def bce(probs, labels):
        p = np.clip(probs, 1e-12, 1.0 - 1e-12)
        return float(-np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p)))

    raw_nll = bce(expit(logits), y)
    ts = TemperatureScaling()
    ts.fit(logits, y)
    assert ts.temperature > 1.0
    cal_nll = bce(ts.calibrated_probabilities(logits), y)
    assert cal_nll < raw_nll


def test_binary_uncertainty_summary_exposes_true_entropy():
    summary = binary_uncertainty_summary(0.57)
    assert summary["margin_error"] == pytest.approx(0.43, abs=1e-4)
    assert summary["normalized_entropy"] == pytest.approx(0.9858, abs=1e-3)
    assert summary["high_uncertainty"] is True
    assert summary["flag"] == "ABSTAIN_LOW_CONFIDENCE"


def test_mc_dropout_active_vs_zero_dropout():
    net_active = nn.Sequential(nn.Linear(4, 8), nn.Dropout(0.5), nn.Linear(8, 2))
    assert has_active_dropout(net_active) is True
    out = MCDropout(net_active, n_samples=12).predict_with_uncertainty(torch.randn(3, 4))
    assert out["has_active_dropout"] is True
    assert out["epistemic_variance"].sum() > 0.0
    assert (out["mutual_information"] >= 0.0).all()

    net_zero = nn.Sequential(nn.Linear(4, 2))
    assert has_active_dropout(net_zero) is False
    with pytest.warns(UserWarning, match="no active dropout"):
        out_zero = MCDropout(net_zero, n_samples=4).predict_with_uncertainty(torch.randn(2, 4))
    assert out_zero["has_active_dropout"] is False
    assert np.allclose(out_zero["epistemic_variance"], 0.0)


def test_conformal_risk_control_volume_and_fnr():
    crc = ConformalRiskControl(alpha=0.10)
    pred_v = np.linspace(10.0, 50.0, 20)
    true_v = pred_v + np.linspace(-2.0, 2.0, 20)
    radius = crc.fit_volume_intervals(pred_v, true_v)
    lo, hi = crc.predict_volume_interval(25.0)
    assert radius >= 2.0
    assert lo == pytest.approx(25.0 - radius)
    assert hi == pytest.approx(25.0 + radius)

    probs = [np.array([0.8, 0.9, 0.7, 0.1]) for _ in range(25)]
    masks = [np.array([1, 1, 1, 0], dtype=bool) for _ in range(25)]
    lam = crc.fit_fnr_threshold(probs, masks)
    assert lam >= 0.65


def test_ood_gate_physics_and_energy_abstention():
    gate = OODGate(expected_channels=4, max_anisotropy_ratio=4.0, energy_threshold=-1.0)
    good = np.random.default_rng(0).normal(0, 1, size=(4, 8, 8, 8)).astype(np.float32)
    assert gate.assess_volume(good, spacing_mm=(1.0, 1.0, 1.0)).status == "PASS"
    assert gate.assess_volume(good, spacing_mm=(1.0, 1.0, 5.0)).status == "WARN"

    bad = good.copy()
    bad[0, 0, 0, 0] = np.nan
    assert gate.assess_volume(bad).status == "ABSTAIN_OOD"
    assert gate.assess_volume(np.zeros((4, 8, 8, 8), dtype=np.float32)).status == "ABSTAIN_OOD"
    assert gate.assess_volume(good[:2]).status == "ABSTAIN_OOD"

    high_e = free_energy_score(np.array([[0.0, 0.0]]))
    assert high_e.shape == (1,)
    assert high_e[0] == pytest.approx(-np.log(2.0), abs=1e-6)
    assert gate.assess_volume(good, logits=np.array([[0.0, 0.0]])).status == "ABSTAIN_OOD"
