"""Temperature scaling calibration and true Shannon-entropy uncertainty summaries."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_softmax, softmax

from .base import BaseCalibrator


def _to_numpy(value: Any) -> np.ndarray:
    """Convert numpy arrays, lists, or torch tensors to float64 numpy arrays."""
    if hasattr(value, "detach"):
        return np.asarray(value.detach().cpu().numpy(), dtype=np.float64)
    return np.asarray(value, dtype=np.float64)


def binary_uncertainty_summary(
    prob_positive: float,
    *,
    high_entropy_threshold: float = 0.80,
) -> dict[str, float | bool | str]:
    """Summarize binary predictive uncertainty honestly using Shannon entropy.

    Unlike ``1 - max(p)`` (which reads 43% for ``p = 0.57`` and hides near-coin-flip
    uncertainty), normalized binary Shannon entropy ``H2(p)`` reads ``0.9858``.
    """
    p = float(np.clip(prob_positive, 1e-12, 1.0 - 1e-12))
    max_prob = max(p, 1.0 - p)
    margin_error = 1.0 - max_prob
    entropy_bits = -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))
    high_unc = bool(entropy_bits >= high_entropy_threshold)
    return {
        "prob_positive": round(float(prob_positive), 6),
        "max_prob": round(max_prob, 6),
        "margin_error": round(margin_error, 6),
        "normalized_entropy": round(float(entropy_bits), 6),
        "high_uncertainty": high_unc,
        "flag": "ABSTAIN_LOW_CONFIDENCE" if high_unc else "PASS",
    }


class TemperatureScaling(BaseCalibrator):
    """Post-hoc temperature scaling minimizing NLL on a calibration subset.

    Supports both 1D binary logits ``(N,)`` and 2D multi-class logits ``(N, C)``.
    Optimizes ``log(temperature)`` with L-BFGS-B so ``temperature`` stays strictly
    positive and never touches the locked test set.
    """

    def __init__(self, model: Any = None, *, min_temp: float = 0.05, max_temp: float = 20.0):
        super().__init__(model)
        self.temperature: float = 1.0
        self.min_temp = float(min_temp)
        self.max_temp = float(max_temp)

    def fit(self, logits: Any, labels: Any) -> None:
        """Fit scalar temperature on calibration logits and integer labels."""
        z = _to_numpy(logits)
        y = np.asarray(_to_numpy(labels), dtype=np.int64)
        if z.size == 0 or len(y) != z.shape[0]:
            raise ValueError("logits and labels must be non-empty and aligned on axis 0")

        # Degenerate single-sample fixtures (e.g. smoke tests) keep unit temperature.
        if len(y) < 2 or (z.ndim == 1 and len(np.unique(y)) < 2):
            self.temperature = 1.0
            self._fitted = True
            return

        def nll(log_t: np.ndarray) -> float:
            temp = float(np.exp(log_t[0]))
            scaled = z / temp
            if scaled.ndim == 1:
                p = np.clip(expit(scaled), 1e-12, 1.0 - 1e-12)
                return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1.0 - p)))
            lsm = log_softmax(scaled, axis=1)
            return float(-np.mean(lsm[np.arange(len(y)), y]))

        bounds = [(float(np.log(self.min_temp)), float(np.log(self.max_temp)))]
        res = minimize(nll, x0=np.array([0.0]), method="L-BFGS-B", bounds=bounds)
        self.temperature = float(np.exp(res.x[0]))
        self._fitted = True

    def calibrate(self, logits: Any) -> Any:
        """Divide logits by the learned positive temperature."""
        return logits / self.temperature

    def calibrated_probabilities(self, logits: Any) -> np.ndarray:
        """Return calibrated probabilities after temperature scaling."""
        scaled = _to_numpy(self.calibrate(logits))
        if scaled.ndim == 1:
            return np.asarray(expit(scaled), dtype=np.float64)
        return np.asarray(softmax(scaled, axis=1), dtype=np.float64)
