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
