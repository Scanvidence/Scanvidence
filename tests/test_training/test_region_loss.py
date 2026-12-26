"""Tests for RegionSegmentationLoss, .npy cache, and real BrainTumorTask inference."""

import numpy as np
import torch

from scanvidence.data.datasets import BraTSDataset
from scanvidence.models.backbone import SegResNetB0
from scanvidence.tasks import BrainTumorTask
from scanvidence.training import BraTSPatchDataset, RegionSegmentationLoss


def test_region_segmentation_loss_backward_and_empty_handling():
    loss_fn = RegionSegmentationLoss(dice_weight=1.0, bce_weight=1.0)
    logits = torch.randn(1, 3, 8, 8, 8, requires_grad=True)
    target = torch.zeros(1, 8, 8, 8, dtype=torch.long)
    target[:, 2:5, 2:5, 2:5] = 2
    target[:, 3:4, 3:4, 3:4] = 3

    loss = loss_fn(logits, target)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    # Empty target must stay finite and non-negative.
    empty_loss = loss_fn(logits.detach(), torch.zeros_like(target))
    assert float(empty_loss) >= 0.0 and torch.isfinite(empty_loss)


def test_patch_dataset_npy_cache_round_trip(synthetic_brats, tmp_path):
    root, _ = synthetic_brats
    records = BraTSDataset(root, track="GLI").discover()
    cache_dir = tmp_path / "npy_cache"
    ds1 = BraTSPatchDataset(records, patch_size=16, seed=7, augment=False, cache_dir=cache_dir)
    p1, s1 = ds1[0]
    assert list(cache_dir.glob("*_img.npy"))
    assert list(cache_dir.glob("*_seg.npy"))

    ds2 = BraTSPatchDataset(records, patch_size=16, seed=7, augment=False, cache_dir=cache_dir)
    p2, s2 = ds2[0]
    assert torch.equal(p1, p2)
    assert torch.equal(s1, s2)


def test_brain_tumor_task_runs_real_sliding_window(tmp_path):
    model = SegResNetB0(in_channels=4, num_classes=4, widths=(2, 4, 8, 16))
    task = BrainTumorTask(
        config={"patch_size": 16, "overlap": 0.5},
        segmentor_path=tmp_path / "missing.pt",
        model_path=tmp_path / "missing.joblib",
        meta_path=tmp_path / "missing.json",
    )
    # Without weights or volume, must NOT fabricate hardcoded Dice or *_detected=True.
    empty_res = task.predict_segmentation({"patient_id": "p1"})
    assert empty_res["inference_mode"] == "unavailable_no_volume_or_weights"
    assert empty_res["whole_tumor_detected"] is None
    assert "best_val_dice" not in empty_res

    task.segmentor = model.eval()
    vol = np.random.default_rng(0).normal(0, 1, size=(4, 16, 16, 16)).astype(np.float32)
    res = task.predict_segmentation({"patient_id": "p1", "volume": vol})
    assert res["inference_mode"] == "sliding_window_real"
    assert res["patch_count"] == 1
    assert set(res["volumes_cm3"].keys()) == {"wt", "tc", "et"}
    assert res["label_map"].shape == (16, 16, 16)
