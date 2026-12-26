"""Split-conformal volume intervals and Conformal Risk Control (CRC) thresholds."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


class ConformalRiskControl:
    """Distribution-free risk control and split-conformal prediction intervals.

    Provides:
    1. Finite-sample split-conformal volume intervals ``[V_low, V_high]`` (cm³)
       covering true tumor volume with probability >= ``1 - alpha``.
    2. Conformal Risk Control (Angelopoulos et al., ICLR 2024) threshold tuning
       guaranteeing expected false-negative rate ``E[FNR(lambda)] <= alpha`` on
       exchangeable calibration patients.
    """

    def __init__(self, alpha: float = 0.05) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
        self.alpha = float(alpha)
        self.volume_radius_cm3: float | None = None
        self.fnr_threshold: float | None = None

    def fit_volume_intervals(
        self,
        pred_volumes_cm3: Sequence[float] | np.ndarray,
        true_volumes_cm3: Sequence[float] | np.ndarray,
    ) -> float:
        """Fit symmetric conformal residual radius ``q_hat`` in cm³."""
        pred = np.asarray(pred_volumes_cm3, dtype=float)
        true = np.asarray(true_volumes_cm3, dtype=float)
        if len(pred) != len(true) or len(pred) == 0:
            raise ValueError("pred_volumes_cm3 and true_volumes_cm3 must be non-empty and aligned")
        residuals = np.abs(true - pred)
        n = len(residuals)
        level = min(1.0, np.ceil((n + 1) * (1.0 - self.alpha)) / n)
        self.volume_radius_cm3 = float(np.quantile(residuals, level, method="higher"))
        return self.volume_radius_cm3

    def predict_volume_interval(self, pred_volume_cm3: float) -> tuple[float, float]:
        """Return non-negative conformal interval ``[V_low, V_high]`` in cm³."""
        if self.volume_radius_cm3 is None:
            raise RuntimeError("Call fit_volume_intervals() before predict_volume_interval()")
        low = max(0.0, float(pred_volume_cm3) - self.volume_radius_cm3)
        high = float(pred_volume_cm3) + self.volume_radius_cm3
        return low, high

    def fit_fnr_threshold(
        self,
        prob_maps: Sequence[np.ndarray],
        target_masks: Sequence[np.ndarray],
        *,
        candidate_thresholds: Sequence[float] | None = None,
    ) -> float:
        """Select highest probability threshold guaranteeing finite-sample ``E[FNR] <= alpha``.

        Uses the CRC upper bound ``(n * R_hat(lambda) + 1) / (n + 1) <= alpha`` over
        calibration cases with non-empty target masks.
        """
        if len(prob_maps) != len(target_masks) or len(prob_maps) == 0:
            raise ValueError("prob_maps and target_masks must be non-empty and aligned")
        non_empty = [
            (np.asarray(p, dtype=float), np.asarray(m, dtype=bool))
            for p, m in zip(prob_maps, target_masks, strict=True)
            if np.any(m)
        ]
        if not non_empty:
            raise ValueError("At least one calibration mask must be non-empty")

        grid = (
            sorted(float(t) for t in candidate_thresholds)
            if candidate_thresholds is not None
            else np.linspace(0.01, 0.99, 99).tolist()
        )
        n = len(non_empty)
        chosen = 0.0
        for lam in grid:
            fnrs = [float(np.sum(p[m] < lam) / np.sum(m)) for p, m in non_empty]
            upper_risk = (float(np.sum(fnrs)) + 1.0) / (n + 1.0)
            if upper_risk <= self.alpha:
                chosen = float(lam)
            else:
                break
        self.fnr_threshold = chosen
        return self.fnr_threshold
