"""Classification evaluation metrics with calibration and bootstrap CIs."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .base import BaseMetric


def expected_calibration_error(
    probs: np.ndarray | Sequence[float],
    targets: np.ndarray | Sequence[int],
    n_bins: int = 15,
) -> float:
    """Compute top-label Expected Calibration Error (ECE).

    Parameters
    ----------
    probs : array-like of shape (n_samples,) or (n_samples, n_classes)
        Binary positive-class probabilities or multi-class probability matrix.
    targets : array-like of shape (n_samples,)
        Integer ground-truth class labels.
    n_bins : int, default=15
        Number of equal-width confidence bins in ``[0, 1]``.

    Returns
    -------
    float
        Sample-weighted mean absolute gap between confidence and accuracy.
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    p = np.asarray(probs, dtype=float)
    y = np.asarray(targets, dtype=int)
    if p.ndim == 1:
        conf = np.maximum(p, 1.0 - p)
        pred = (p >= 0.5).astype(int)
    elif p.ndim == 2:
        conf = np.max(p, axis=1)
        pred = np.argmax(p, axis=1)
    else:
        raise ValueError(f"probs must be 1D or 2D, got shape {p.shape}")
    if len(conf) != len(y) or len(y) == 0:
        raise ValueError("probs and targets must be non-empty and equal length")

    correct = (pred == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(
                float(np.mean(correct[mask])) - float(np.mean(conf[mask]))
            )
    return float(ece)


def brier_skill_score(
    probs: np.ndarray | Sequence[float],
    targets: np.ndarray | Sequence[int],
) -> float:
    """Compute Brier Skill Score relative to a constant-prevalence baseline.

    A positive score means better probability accuracy than always predicting
    the sample prevalence; zero means no skill; negative means worse than prior.
    """
    p = np.asarray(probs, dtype=float)
    y = np.asarray(targets, dtype=float)
    brier = float(brier_score_loss(y, p))
    prevalence = float(np.mean(y))
    ref_brier = prevalence * (1.0 - prevalence)
    if ref_brier <= 1e-12:
        return 0.0
    return float(1.0 - brier / ref_brier)


def bootstrap_ci(
    values_fn: Callable[[np.ndarray], float],
    n_samples: int,
    *,
    cluster_ids: Sequence[Any] | None = None,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 17,
) -> tuple[float, float]:
    """Compute a two-sided percentile bootstrap confidence interval.

    When ``cluster_ids`` is supplied (e.g. canonical patient IDs), resampling
    occurs at the cluster level so correlated repeated scans move together.
    """
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")
    rng = np.random.default_rng(seed)
    stats: list[float] = []

    if cluster_ids is not None:
        if len(cluster_ids) != n_samples:
            raise ValueError("cluster_ids length must equal n_samples")
        groups: dict[Any, list[int]] = {}
        for idx, cid in enumerate(cluster_ids):
            groups.setdefault(cid, []).append(idx)
        group_keys = sorted(groups.keys(), key=str)
        n_groups = len(group_keys)
        for _ in range(n_boot):
            drawn = rng.integers(0, n_groups, size=n_groups)
            indices = np.concatenate([np.asarray(groups[group_keys[i]]) for i in drawn])
            val = float(values_fn(indices))
            if np.isfinite(val):
                stats.append(val)
    else:
        for _ in range(n_boot):
            indices = rng.integers(0, n_samples, size=n_samples)
            val = float(values_fn(indices))
            if np.isfinite(val):
                stats.append(val)

    if not stats:
        return float("nan"), float("nan")
    lo = float(np.percentile(stats, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(stats, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi


class ClassificationMetrics(BaseMetric):
    """Standard classification metrics with optional calibration diagnostics.

    Computes accuracy, precision, recall, F1, and — when continuous
    probabilities are passed — AUROC, AUPRC, Brier score, Brier Skill Score,
    and Expected Calibration Error (ECE).
    """

    def compute(
        self,
        predictions: Sequence[float] | np.ndarray,
        targets: Sequence[int] | np.ndarray,
        *,
        probabilities: Sequence[float] | np.ndarray | None = None,
        threshold: float = 0.5,
        n_bins: int = 15,
    ) -> dict[str, float]:
        """Compute classification metrics.

        Parameters
        ----------
        predictions : array-like of shape (n_samples,)
            Discrete class labels (or binary probabilities if floats in [0, 1]).
        targets : array-like of shape (n_samples,)
            Ground-truth integer labels.
        probabilities : array-like or None, optional
            Positive-class probabilities for binary calibration and ranking metrics.
        threshold : float, default=0.5
            Decision threshold when binarizing ``probabilities`` or float predictions.
        n_bins : int, default=15
            Number of bins for ECE.

        Returns
        -------
        dict[str, float]
            Dictionary of scalar metric values.
        """
        y_true = np.asarray(targets, dtype=int)
        pred_arr = np.asarray(predictions)
        if len(y_true) == 0 or len(pred_arr) != len(y_true):
            raise ValueError("predictions and targets must be non-empty and equal length")

        probs_arr: np.ndarray | None = None
        if probabilities is not None:
            probs_arr = np.asarray(probabilities, dtype=float)
            y_pred = (
                (probs_arr >= threshold).astype(int)
                if probs_arr.ndim == 1
                else np.argmax(probs_arr, axis=1)
            )
        elif np.issubdtype(pred_arr.dtype, np.floating):
            probs_arr = pred_arr.astype(float)
            y_pred = (probs_arr >= threshold).astype(int)
        else:
            y_pred = pred_arr.astype(int)

        binary = len(np.unique(y_true)) <= 2 and set(np.unique(y_true)).issubset({0, 1})
        average = "binary" if binary else "macro"

        result: dict[str, float] = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, average=average, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, average=average, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, average=average, zero_division=0)),
        }

        if probs_arr is not None and probs_arr.ndim == 1 and binary:
            result["brier_score"] = float(brier_score_loss(y_true, np.clip(probs_arr, 0.0, 1.0)))
            result["brier_skill_score"] = brier_skill_score(np.clip(probs_arr, 0.0, 1.0), y_true)
            result["ece"] = expected_calibration_error(
                np.clip(probs_arr, 0.0, 1.0), y_true, n_bins=n_bins
            )
            if len(np.unique(y_true)) == 2:
                result["auroc"] = float(roc_auc_score(y_true, probs_arr))
                result["auprc"] = float(average_precision_score(y_true, probs_arr))
        return result
