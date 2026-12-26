"""3D volumetric and surface-distance segmentation evaluation metrics."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

from scanvidence.training.Metrics import REGION_CLASSES, REGION_ORDER, dice_score

from .base import BaseMetric


def _surface_points_mm(mask: np.ndarray, spacing_mm: tuple[float, float, float]) -> np.ndarray:
    """Extract boundary voxel coordinates scaled into millimeters."""
    if not np.any(mask):
        return np.empty((0, mask.ndim), dtype=float)
    eroded = binary_erosion(mask, border_value=0)
    surface = np.logical_and(mask, ~eroded)
    coords = np.argwhere(surface).astype(float)
    spacing = np.asarray(spacing_mm[: mask.ndim], dtype=float)
    return coords * spacing


def _bidirectional_surface_distances(
    pred_mask: np.ndarray,
    target_mask: np.ndarray,
    spacing_mm: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute symmetric nearest-neighbor surface distances in millimeters."""
    p_pts = _surface_points_mm(pred_mask, spacing_mm)
    t_pts = _surface_points_mm(target_mask, spacing_mm)
    if len(p_pts) == 0 or len(t_pts) == 0:
        return np.empty((0,), dtype=float), np.empty((0,), dtype=float)
    dist_p_to_t, _ = cKDTree(t_pts).query(p_pts)
    dist_t_to_p, _ = cKDTree(p_pts).query(t_pts)
    return np.asarray(dist_p_to_t, dtype=float), np.asarray(dist_t_to_p, dtype=float)


def hd95(
    pred: np.ndarray,
    target: np.ndarray,
    classes: tuple[int, ...],
    spacing_mm: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> float:
    """Compute the symmetric 95th-percentile Hausdorff distance (HD95) in mm.

    Returns ``0.0`` when both masks are empty and ``float('inf')`` when exactly
    one mask is empty.
    """
    pred_mask = np.isin(pred, classes)
    target_mask = np.isin(target, classes)
    if not np.any(pred_mask) and not np.any(target_mask):
        return 0.0
    if not np.any(pred_mask) or not np.any(target_mask):
        return float("inf")
    d_pt, d_tp = _bidirectional_surface_distances(pred_mask, target_mask, spacing_mm)
    return float(max(np.percentile(d_pt, 95), np.percentile(d_tp, 95)))


def normalized_surface_dice(
    pred: np.ndarray,
    target: np.ndarray,
    classes: tuple[int, ...],
    spacing_mm: tuple[float, float, float] = (1.0, 1.0, 1.0),
    tolerance_mm: float = 2.0,
) -> float:
    """Compute Normalized Surface Dice (NSD) at tolerance ``tolerance_mm``."""
    pred_mask = np.isin(pred, classes)
    target_mask = np.isin(target, classes)
    if not np.any(pred_mask) and not np.any(target_mask):
        return 1.0
    if not np.any(pred_mask) or not np.any(target_mask):
        return 0.0
    d_pt, d_tp = _bidirectional_surface_distances(pred_mask, target_mask, spacing_mm)
    matched = int(np.sum(d_pt <= tolerance_mm)) + int(np.sum(d_tp <= tolerance_mm))
    total = len(d_pt) + len(d_tp)
    return float(matched / total) if total > 0 else 1.0


def volume_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    classes: tuple[int, ...],
    spacing_mm: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> dict[str, float]:
    """Compute volumetric agreement (cm³) and absolute/relative errors."""
    voxel_cm3 = float(np.prod(spacing_mm[: pred.ndim])) / 1000.0
    pred_cm3 = float(np.sum(np.isin(pred, classes))) * voxel_cm3
    gt_cm3 = float(np.sum(np.isin(target, classes))) * voxel_cm3
    abs_err = abs(pred_cm3 - gt_cm3)
    rel_err = (100.0 * abs_err / gt_cm3) if gt_cm3 > 0 else (0.0 if pred_cm3 == 0 else float("inf"))
    return {
        "pred_cm3": round(pred_cm3, 4),
        "gt_cm3": round(gt_cm3, 4),
        "abs_error_cm3": round(abs_err, 4),
        "rel_error_pct": round(rel_err, 4) if np.isfinite(rel_err) else rel_err,
    }


class SegmentationMetrics(BaseMetric):
    """BraTS regional segmentation metrics: Dice, HD95, NSD, and volumes."""

    def compute(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
        *,
        spacing_mm: tuple[float, float, float] = (1.0, 1.0, 1.0),
        tolerance_mm: float = 2.0,
        regions: tuple[str, ...] = REGION_ORDER,
    ) -> dict[str, float]:
        """Compute ET/TC/WT Dice, HD95, NSD, and volumes for one 3D scan."""
        pred = np.asarray(predictions)
        target = np.asarray(targets)
        if pred.shape != target.shape:
            raise ValueError(f"Shape mismatch: pred {pred.shape} vs target {target.shape}")

        out: dict[str, float] = {}
        dices: list[float] = []
        for region in regions:
            classes = REGION_CLASSES[region]
            d = dice_score(pred, target, classes)
            dices.append(d)
            out[f"dice_{region}"] = d
            out[f"hd95_{region}_mm"] = hd95(pred, target, classes, spacing_mm=spacing_mm)
            out[f"nsd_{region}"] = normalized_surface_dice(
                pred, target, classes, spacing_mm=spacing_mm, tolerance_mm=tolerance_mm
            )
            vol = volume_metrics(pred, target, classes, spacing_mm=spacing_mm)
            out[f"vol_{region}_pred_cm3"] = vol["pred_cm3"]
            out[f"vol_{region}_gt_cm3"] = vol["gt_cm3"]
            out[f"vol_{region}_abs_error_cm3"] = vol["abs_error_cm3"]
        out["dice_mean"] = float(np.mean(dices)) if dices else float("nan")
        return out
