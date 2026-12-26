"""Tests for the brain tumor detection task orchestrator."""

from scanvidence.tasks import BrainTumorTask


def test_brain_tumor_task_instantiates():
    task = BrainTumorTask(config={"model": "resnet50"})
    assert task.config == {"model": "resnet50"}


def test_explain_labels_raw_biomarkers_honestly():
    task = BrainTumorTask()
    explanations = task.explain(
        {"patient_id": "p1"},
        {"features_used": ["flair__original_shape_Volume"], "feature_values": [12.3456]},
    )
    assert len(explanations) == 1
    assert explanations[0].method == "Raw_Biomarker_Values"
    assert explanations[0].metrics == {"flair: shape Volume": 12.3456}


def test_preprocess_strips_nifti_suffixes():
    task = BrainTumorTask()
    assert task.preprocess("/data/BraTS-GLI-00001-000.nii.gz")["patient_id"] == (
        "BraTS-GLI-00001-000"
    )
    assert task.preprocess("/data/BraTS-GLI-00002-000.nii")["patient_id"] == "BraTS-GLI-00002-000"


def test_task_loads_b0_plus_three_class_weights_and_uses_entropy(tmp_path, monkeypatch):
    import numpy as np
    import torch

    from scanvidence.models.backbone import SegResNetB0

    model = SegResNetB0(num_classes=3, widths=(2, 4, 8, 16), dropout=0.1)
    ckpt = tmp_path / "b0_plus.pt"
    torch.save(model.state_dict(), ckpt)
    task = BrainTumorTask(
        config={"num_classes": 3, "widths": [2, 4, 8, 16], "dropout": 0.1, "patch_size": 16},
        segmentor_path=ckpt,
        model_path=tmp_path / "missing.joblib",
        meta_path=tmp_path / "missing.json",
    )
    assert task.segmentor is not None
    vol = np.zeros((4, 16, 16, 16), dtype=np.float32)
    seg = task.predict_segmentation({"patient_id": "p1", "volume": vol})
    assert seg["inference_mode"] == "sliding_window_real"

    class _StubClassifier:
        def predict_proba(self, _x):
            return np.array([[0.43, 0.57]])

    scan = tmp_path / "BraTS-GLI-99999-000.nii.gz"
    scan.write_bytes(b"placeholder")
    task.classifier = _StubClassifier()
    task.meta = {"features": ["f1"], "medians": {"f1": 1.0}}
    monkeypatch.chdir(tmp_path)
    out = task.predict(task.preprocess(scan))
    assert out["biomarker_source"] == "median_fallback"
    assert abs(out["margin_error"] - 0.43) < 1e-4
    assert abs(out["uncertainty"] - 0.9858) < 1e-3
    assert out["uncertainty_flag"] == "ABSTAIN_LOW_CONFIDENCE"
