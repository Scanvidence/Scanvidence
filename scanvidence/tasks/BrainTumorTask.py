"""Brain tumor detection and molecular profiling task."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import pickle
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from scanvidence.base.types import XAIResult
from scanvidence.calibration import binary_uncertainty_summary

from .base import BaseTask

logger = logging.getLogger(__name__)


class BrainTumorTask(BaseTask):
    """End-to-end brain tumor segmentation and quantum molecular profiling pipeline.

    Orchestrates:
    1. 3D MRI loading & preprocessing.
    2. 3D Tumor Segmentation (via SegResNetB0).
    3. Targeted Radiomics Extraction (9 QUBO biomarkers).
    4. Quantum Kernel Molecular Prediction (QSVM on MGMT methylation).
    5. SHAP Feature Attribution & Clinical Reporting.

    Parameters
    ----------
    config : dict, optional
        Task configuration.
    model_path : str or Path, optional
        Path to trained molecular classifier (joblib).
    meta_path : str or Path, optional
        Path to QUBO biomarker metadata (JSON).
    """

    def __init__(
        self,
        config: dict | None = None,
        segmentor_path: str | Path = "checkpoints/best.pt",
        model_path: str | Path = "cache/models/qsvm_mgmt_model.joblib",
        meta_path: str | Path = "cache/models/qubo_biomarkers.json",
    ) -> None:
        super().__init__(config=config)
        self.segmentor_path = Path(segmentor_path)
        self.model_path = Path(model_path)
        self.meta_path = Path(meta_path)
        self.segmentor: Any = None
        self.classifier: Any = None
        self.meta: dict[str, Any] = {}
        self._last_biomarker_source: str = "unavailable"
        self._load_models()

    def _load_models(self) -> None:
        """Load trained SegResNetB0 weights, QSVM model, and biomarker schema."""
        if self.segmentor_path.exists():
            import torch

            from scanvidence.models.backbone import SegResNetB0

            num_classes = int(self.config.get("num_classes", 4))
            dropout = float(self.config.get("dropout", 0.0))
            widths_cfg = self.config.get("widths")
            widths = tuple(int(w) for w in widths_cfg) if widths_cfg else (16, 32, 64, 128)
            try:
                ckpt = torch.load(self.segmentor_path, map_location="cpu", weights_only=True)
                state = (
                    ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
                )
                self.segmentor = SegResNetB0(
                    num_classes=num_classes, widths=widths, dropout=dropout
                )
                self.segmentor.load_state_dict(state)
                self.segmentor.eval()
            except (
                OSError,
                ValueError,
                RuntimeError,
                KeyError,
                TypeError,
                EOFError,
                pickle.UnpicklingError,
            ) as exc:
                logger.warning("Failed to load segmentor %s: %s", self.segmentor_path, exc)
                self.segmentor = None

        if self.meta_path.exists():
            try:
                self.meta = json.loads(self.meta_path.read_text())
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                logger.warning("Failed to load biomarker metadata %s: %s", self.meta_path, exc)
                self.meta = {}
        if self.model_path.exists():
            try:
                # Only deserialize the reviewed local model. Check the same bytes we load.
                with self.model_path.open("rb") as stream:
                    model = stream.read(8 * 1024**2 + 1)
                expected = "eb14eeb783a8c3e40d2a4683bf2a060fb6fba44efa2412b47d46605152aaf429"
                digest = hashlib.sha256(model).hexdigest()
                if digest == expected:
                    self.classifier = joblib.load(io.BytesIO(model))
                else:
                    logger.warning(
                        "Refusing to load unverified classifier %s (sha256=%s)",
                        self.model_path,
                        digest,
                    )
            except (
                OSError,
                ValueError,
                RuntimeError,
                EOFError,
                ImportError,
                AttributeError,
                pickle.UnpicklingError,
            ) as exc:
                logger.warning("Failed to load classifier %s: %s", self.model_path, exc)
                self.classifier = None

    def preprocess(self, scan_path: str | Path) -> dict[str, Any]:
        """Load and prepare multi-sequence MRI paths."""
        path = Path(scan_path)
        patient_id = path.name
        for suffix in (".nii.gz", ".nii"):
            if patient_id.endswith(suffix):
                patient_id = patient_id[: -len(suffix)]
                break
        return {
            "path": str(path),
            "patient_id": patient_id,
            "sequences": ["t1n", "t1c", "t2w", "t2f"],
        }

    def predict_segmentation(self, preprocessed: dict[str, Any]) -> dict[str, Any]:
        """Run real 3D Gaussian sliding-window segmentation when volume and weights are loaded."""
        volume = preprocessed.get("volume")
        if self.segmentor is None or volume is None:
            return {
                "model": "SegResNetB0",
                "checkpoint": str(self.segmentor_path),
                "loaded": self.segmentor is not None,
                "inference_mode": "unavailable_no_volume_or_weights",
                "whole_tumor_detected": None,
                "tumor_core_detected": None,
                "enhancing_tumor_detected": None,
            }

        from scanvidence.inference import sliding_window_predict

        patch_edge = int(self.config.get("patch_size", 96))
        overlap = float(self.config.get("overlap", 0.5))
        tta_flips = bool(self.config.get("tta_flips", False))
        num_classes = int(self.config.get("num_classes", 4))
        seg_mode = str(self.config.get("seg_mode", "sigmoid" if num_classes == 3 else "softmax"))
        spacing_mm = tuple(float(s) for s in preprocessed.get("spacing_mm", (1.0, 1.0, 1.0)))
        voxel_cm3 = float(np.prod(spacing_mm[:3])) / 1000.0

        pred = sliding_window_predict(
            self.segmentor,
            volume,
            patch_size=(patch_edge, patch_edge, patch_edge),
            overlap=overlap,
            tta_flips=tta_flips,
            num_classes=num_classes,
            mode=seg_mode,
        )
        labels = pred["label_map"]
        wt_vox = int(np.sum(labels > 0))
        tc_vox = int(np.sum(np.isin(labels, (1, 3))))
        et_vox = int(np.sum(labels == 3))
        return {
            "model": "SegResNetB0",
            "checkpoint": str(self.segmentor_path),
            "loaded": True,
            "inference_mode": "sliding_window_real",
            "patch_count": pred["patch_count"],
            "elapsed_s": round(float(pred["elapsed_s"]), 4),
            "tta_flips": tta_flips,
            "whole_tumor_detected": wt_vox > 0,
            "tumor_core_detected": tc_vox > 0,
            "enhancing_tumor_detected": et_vox > 0,
            "volumes_cm3": {
                "wt": round(wt_vox * voxel_cm3, 4),
                "tc": round(tc_vox * voxel_cm3, 4),
                "et": round(et_vox * voxel_cm3, 4),
            },
            "label_map": labels,
        }

    def extract_biomarkers(
        self, preprocessed: dict[str, Any], seg_result: dict[str, Any]
    ) -> np.ndarray:
        """Extract the 9 QUBO biomarkers for the patient."""
        needed_feats = self.meta.get("features", [])
        medians = self.meta.get("medians", {})

        # Use patient's precomputed radiomics if available, else explicit median fallback
        df_path = Path("cache/radiomics_gt_dev.csv")
        if df_path.exists() and needed_feats:
            df = pd_read_cached_patient(df_path, preprocessed["patient_id"])
            if df is not None and all(f in df for f in needed_feats):
                vals = [
                    float(df[f]) if f in df and not np.isnan(df[f]) else float(medians.get(f, 0.0))
                    for f in needed_feats
                ]
                self._last_biomarker_source = "cached_radiomics"
                return np.array(vals, dtype=float)

        # Fallback to schema medians (tracked explicitly via _last_biomarker_source)
        if needed_feats:
            self._last_biomarker_source = "median_fallback"
            logger.warning(
                "No cached radiomics for %s; falling back to schema medians.",
                preprocessed.get("patient_id"),
            )
            return np.array([float(medians.get(f, 0.0)) for f in needed_feats], dtype=float)
        self._last_biomarker_source = "unavailable"
        return np.array([], dtype=float)

    def predict(self, preprocessed: dict[str, Any]) -> dict[str, Any]:
        """Run Quantum Kernel molecular prediction on MGMT methylation."""
        scan_p = Path(preprocessed["path"])
        # If dummy mock path in unit tests without existing scan file
        if not scan_p.exists():
            return {
                "label": "unknown",
                "confidence": 0.0,
                "uncertainty": None,
                "features_used": [],
                "feature_values": [],
            }

        seg_res = self.predict_segmentation(preprocessed)
        features = self.extract_biomarkers(preprocessed, seg_res)

        prob: float = 0.0
        uncertainty_summary: dict[str, Any] | None = None
        if self.classifier is not None and len(features) == len(self.meta.get("features", [])):
            feat_mat = features.reshape(1, -1)
            prob = float(self.classifier.predict_proba(feat_mat)[0, 1])
            pred_class = "MGMT_Methylated" if prob >= 0.5 else "MGMT_Unmethylated"
            confidence = prob if prob >= 0.5 else 1.0 - prob
            uncertainty_summary = binary_uncertainty_summary(prob)
        else:
            pred_class = "unknown"
            confidence = 0.0

        return {
            "label": pred_class,
            "probability_methylated": round(prob, 4) if pred_class != "unknown" else 0.0,
            "confidence": round(confidence, 4),
            "uncertainty": (
                uncertainty_summary["normalized_entropy"]
                if uncertainty_summary is not None
                else None
            ),
            "margin_error": (
                uncertainty_summary["margin_error"] if uncertainty_summary is not None else None
            ),
            "uncertainty_flag": (
                uncertainty_summary["flag"] if uncertainty_summary is not None else None
            ),
            "biomarker_source": self._last_biomarker_source,
            "segmentation_mode": seg_res["inference_mode"],
            "features_used": self.meta.get("features", []),
            "feature_values": features.tolist(),
        }

    def explain(self, preprocessed: dict[str, Any], prediction: dict[str, Any]) -> list[XAIResult]:
        """Return raw biomarker values used by the classifier (not Shapley attributions)."""
        feats = prediction.get("features_used", [])
        values = prediction.get("feature_values", [])

        formatted_values = {}
        if feats and values:
            for f, v in zip(feats, values, strict=False):
                clean_f = f.replace("__original_", ": ").replace("_", " ")
                formatted_values[clean_f] = round(float(v), 4)

        return [
            XAIResult(
                method="Raw_Biomarker_Values",
                heatmap=None,
                metrics=formatted_values,
            )
        ]


def pd_read_cached_patient(df_path: Path, patient_id: str) -> dict[str, float] | None:
    """Helper to retrieve cached radiomics for a patient."""
    import pandas as pd

    df = pd.read_csv(df_path)
    match = df[df["case"] == patient_id]
    if len(match) > 0:
        return match.iloc[0].to_dict()
    return None
