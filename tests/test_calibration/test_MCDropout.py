"""Tests for MC-Dropout uncertainty estimation."""

import numpy as np

from scanvidence.calibration import BaseCalibrator, MCDropout


def test_mc_dropout_is_base_calibrator_subclass():
    assert issubclass(MCDropout, BaseCalibrator)


def test_default_number_of_mc_samples():
    assert MCDropout().n_samples == 30


def test_custom_number_of_mc_samples():
    assert MCDropout(n_samples=10).n_samples == 10


def test_fit_marks_calibrator_as_fitted():
    dropout = MCDropout()
    dropout.fit(np.array([1.0]), np.array([1]))
    assert dropout._fitted


def test_calibrate_passes_logits_through():
    dropout = MCDropout()
    logits = np.array([0.1, 0.9])
    np.testing.assert_allclose(dropout.calibrate(logits), logits)


def test_mc_dropout_sigmoid_mode_for_nested_regions():
    import pytest
    import torch
    from torch import nn

    net = nn.Sequential(nn.Conv3d(4, 4, 1), nn.Dropout3d(0.5), nn.Conv3d(4, 3, 1))
    out = MCDropout(net, n_samples=6, mode="sigmoid").predict_with_uncertainty(
        torch.randn(1, 4, 4, 4, 4)
    )
    assert out["mode"] == "sigmoid"
    assert out["mean_probs"].shape == (1, 3, 4, 4, 4)
    assert (out["predictive_entropy"] >= 0.0).all()
    assert (out["predictive_entropy"] <= 1.0 + 1e-6).all()
    assert not np.allclose(out["mean_probs"].sum(axis=1), 1.0)
    assert out["epistemic_variance"].sum() > 0.0

    with pytest.raises(ValueError, match="mode must be"):
        MCDropout(net, mode="invalid")
