"""Statistical evaluation harness: classification & segmentation metrics,
bootstrap confidence intervals, paired DeLong/McNemar/Wilcoxon tests,
Holm multiplicity correction, provenance checks, and non-inferiority rules.
"""

from .base import BaseMetric
from .ClassificationMetrics import (
    ClassificationMetrics,
    bootstrap_ci,
    brier_skill_score,
    expected_calibration_error,
)
from .provenance import build_provenance_record, file_sha256, reconcile_run_summaries
from .SegmentationMetrics import (
    SegmentationMetrics,
    hd95,
    normalized_surface_dice,
    volume_metrics,
)
from .StatisticalTests import (
    StatisticalTests,
    delong_roc_test,
    holm_bonferroni,
    mcnemar_test,
    non_inferiority_power,
    paired_bootstrap_ni,
    wilcoxon_paired_test,
)

__all__ = [
    "BaseMetric",
    "ClassificationMetrics",
    "SegmentationMetrics",
    "StatisticalTests",
    "bootstrap_ci",
    "brier_skill_score",
    "build_provenance_record",
    "delong_roc_test",
    "expected_calibration_error",
    "file_sha256",
    "hd95",
    "holm_bonferroni",
    "mcnemar_test",
    "non_inferiority_power",
    "normalized_surface_dice",
    "paired_bootstrap_ni",
    "reconcile_run_summaries",
    "volume_metrics",
    "wilcoxon_paired_test",
]
