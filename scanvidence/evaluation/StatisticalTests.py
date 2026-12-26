"""Statistical hypothesis tests for paired model comparisons (H1a–H3)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from scipy.stats import binomtest, norm, rankdata, wilcoxon

from .base import BaseMetric


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Apply step-down Holm–Bonferroni multiplicity adjustment.

    Returns adjusted p-values in the original input order, capped at ``1.0``.
    """
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(np.asarray(p_values, dtype=float))
    adjusted = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * float(p_values[idx])
        running_max = max(running_max, val)
        adjusted[idx] = min(1.0, running_max)
    return adjusted.tolist()


def mcnemar_test(
    targets: Sequence[int] | np.ndarray,
    preds_a: Sequence[int] | np.ndarray,
    preds_b: Sequence[int] | np.ndarray,
) -> dict[str, float]:
    """Run exact two-sided binomial McNemar test on discordant predictions."""
    y = np.asarray(targets, dtype=int)
    a = np.asarray(preds_a, dtype=int)
    b = np.asarray(preds_b, dtype=int)
    if not (len(y) == len(a) == len(b)):
        raise ValueError("targets, preds_a, and preds_b must have equal length")

    a_right = a == y
    b_right = b == y
    n_01 = int(np.sum((~a_right) & b_right))
    n_10 = int(np.sum(a_right & (~b_right)))
    n_disc = n_01 + n_10
    p_value = 1.0 if n_disc == 0 else float(binomtest(min(n_01, n_10), n_disc, 0.5).pvalue)
    return {
        "n_only_a_correct": float(n_10),
        "n_only_b_correct": float(n_01),
        "p_value": p_value,
    }


def wilcoxon_paired_test(
    scores_a: Sequence[float] | np.ndarray,
    scores_b: Sequence[float] | np.ndarray,
) -> dict[str, float]:
    """Run paired two-sided Wilcoxon signed-rank test, handling zero differences."""
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("scores_a and scores_b must be non-empty and equal length")
    diff = a - b
    if np.allclose(diff, 0.0):
        return {"statistic": 0.0, "p_value": 1.0, "median_diff": 0.0}
    res = wilcoxon(diff, zero_method="wilcox")
    return {
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "median_diff": float(np.median(diff)),
    }


def _fast_delong_components(
    pos_scores: np.ndarray, neg_scores: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute AUCs and DeLong structural components (V10, V01) for K models."""
    k, m = pos_scores.shape
    n = neg_scores.shape[1]
    aucs = np.empty(k, dtype=float)
    v10 = np.empty((k, m), dtype=float)
    v01 = np.empty((k, n), dtype=float)
    for i in range(k):
        tx = rankdata(pos_scores[i])
        ty = rankdata(neg_scores[i])
        tz = rankdata(np.concatenate([pos_scores[i], neg_scores[i]]))
        tz_pos = tz[:m]
        tz_neg = tz[m:]
        aucs[i] = (float(np.sum(tz_pos)) - m * (m + 1.0) / 2.0) / (m * n)
        v10[i] = (tz_pos - tx) / n
        v01[i] = 1.0 - (tz_neg - ty) / m
    return aucs, v10, v01


def delong_roc_test(
    targets: Sequence[int] | np.ndarray,
    scores_a: Sequence[float] | np.ndarray,
    scores_b: Sequence[float] | np.ndarray,
) -> dict[str, float]:
    """Fast paired DeLong test comparing two correlated binary AUROCs (Sun & Xu 2014)."""
    y = np.asarray(targets, dtype=int)
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if not (len(y) == len(a) == len(b)):
        raise ValueError("targets, scores_a, and scores_b must have equal length")

    pos_mask = y == 1
    neg_mask = y == 0
    m, n = int(np.sum(pos_mask)), int(np.sum(neg_mask))
    if m < 2 or n < 2:
        raise ValueError("delong_roc_test requires at least 2 positive and 2 negative samples")

    pos = np.vstack([a[pos_mask], b[pos_mask]])
    neg = np.vstack([a[neg_mask], b[neg_mask]])
    aucs, v10, v01 = _fast_delong_components(pos, neg)
    s10 = np.cov(v10, ddof=1)
    s01 = np.cov(v01, ddof=1)
    cov = s10 / m + s01 / n
    diff = float(aucs[0] - aucs[1])
    var_diff = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var_diff <= 1e-15:
        return {
            "auc_a": float(aucs[0]),
            "auc_b": float(aucs[1]),
            "diff": diff,
            "z_score": 0.0,
            "p_value": 1.0 if abs(diff) <= 1e-12 else 0.0,
        }
    z = diff / float(np.sqrt(var_diff))
    p = float(2.0 * norm.sf(abs(z)))
    return {
        "auc_a": float(aucs[0]),
        "auc_b": float(aucs[1]),
        "diff": diff,
        "z_score": float(z),
        "p_value": p,
    }


def paired_bootstrap_ni(
    metric_diff_fn: Callable[[np.ndarray], float],
    n_samples: int,
    *,
    margin: float,
    alpha: float = 0.025,
    n_boot: int = 2000,
    seed: int = 17,
    cluster_ids: Sequence[Any] | None = None,
) -> dict[str, float | bool]:
    """One-sided paired (or patient-clustered) bootstrap non-inferiority test.

    Tests ``H1: E[metric_new - metric_ref] > -abs(margin)`` using the lower
    ``1 - alpha`` one-sided bootstrap quantile.
    """
    ni_bound = -abs(margin)
    rng = np.random.default_rng(seed)
    diffs: list[float] = []

    if cluster_ids is not None:
        if len(cluster_ids) != n_samples:
            raise ValueError("cluster_ids length must equal n_samples")
        groups: dict[Any, list[int]] = {}
        for idx, cid in enumerate(cluster_ids):
            groups.setdefault(cid, []).append(idx)
        keys = sorted(groups.keys(), key=str)
        n_groups = len(keys)
        for _ in range(n_boot):
            drawn = rng.integers(0, n_groups, size=n_groups)
            indices = np.concatenate([np.asarray(groups[keys[i]]) for i in drawn])
            val = float(metric_diff_fn(indices))
            if np.isfinite(val):
                diffs.append(val)
    else:
        for _ in range(n_boot):
            indices = rng.integers(0, n_samples, size=n_samples)
            val = float(metric_diff_fn(indices))
            if np.isfinite(val):
                diffs.append(val)

    if not diffs:
        return {
            "point_diff": float("nan"),
            "lower_bound": float("nan"),
            "margin": float(ni_bound),
            "non_inferior": False,
        }
    point = float(metric_diff_fn(np.arange(n_samples)))
    lower = float(np.percentile(diffs, 100.0 * alpha))
    return {
        "point_diff": point,
        "lower_bound": lower,
        "margin": float(ni_bound),
        "non_inferior": bool(lower > ni_bound),
    }


def non_inferiority_power(
    n_patients: int,
    sd_diff: float,
    margin: float,
    *,
    true_diff: float = 0.0,
    alpha: float = 0.025,
) -> float:
    """Analytical one-sided normal-approximation power for paired NI tests."""
    if n_patients < 1 or sd_diff <= 0.0:
        raise ValueError("n_patients must be >= 1 and sd_diff > 0")
    se = sd_diff / float(np.sqrt(n_patients))
    z_alpha = float(norm.ppf(1.0 - alpha))
    ncp = (true_diff + abs(margin)) / se
    return float(norm.cdf(ncp - z_alpha))


class StatisticalTests(BaseMetric):
    """Paired statistical tests: DeLong, McNemar, Wilcoxon, and Holm correction."""

    def compute(
        self,
        predictions: Sequence[float] | np.ndarray,
        targets: Sequence[int] | np.ndarray,
        *,
        comparator_predictions: Sequence[float] | np.ndarray | None = None,
    ) -> dict[str, float]:
        """Run paired comparison tests when ``comparator_predictions`` is given.

        When called with only ``(predictions, targets)``, returns basic agreement
        counts so single-model sanity calls remain valid.
        """
        y = np.asarray(targets)
        a = np.asarray(predictions)
        if len(y) != len(a) or len(y) == 0:
            raise ValueError("predictions and targets must be non-empty and equal length")
        if comparator_predictions is None:
            return {"n_samples": float(len(y)), "exact_match_rate": float(np.mean(a == y))}
        b = np.asarray(comparator_predictions)
        if np.issubdtype(a.dtype, np.floating) and np.issubdtype(b.dtype, np.floating):
            return delong_roc_test(y, a, b)
        return mcnemar_test(y, a, b)
