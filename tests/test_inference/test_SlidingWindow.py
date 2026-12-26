"""Tests for 3D Gaussian sliding-window inference and ET post-processing."""

import numpy as np
import torch
from torch import nn

from scanvidence.inference import (
    SlidingWindow,
    gaussian_importance_map_3d,
    postprocess_et_threshold,
    sliding_window_predict,
)


class _ConstantClassModel(nn.Module):
    """Tiny deterministic model returning high logits for one class."""

    def __init__(self, target_class: int = 3, num_classes: int = 4) -> None:
        super().__init__()
        self.target_class = target_class
        self.num_classes = num_classes
        self.anchor = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, d, h, w = x.shape
        out = torch.zeros((b, self.num_classes, d, h, w), dtype=x.dtype, device=x.device)
        out[:, self.target_class] = 5.0
        return out + 0.0 * self.anchor


def test_gaussian_map_properties():
    g = gaussian_importance_map_3d((8, 8, 8))
    assert g.shape == (8, 8, 8)
    assert float(g.min()) > 0.0
    assert float(g.max()) == 1.0


def test_sliding_window_overlapping_and_small_volume():
    model = _ConstantClassModel(target_class=2, num_classes=4)
    vol = np.random.default_rng(0).normal(0, 1, size=(4, 12, 10, 14)).astype(np.float32)
    out = sliding_window_predict(model, vol, patch_size=(8, 8, 8), overlap=0.5, tta_flips=True)
    assert out["label_map"].shape == (12, 10, 14)
    assert out["patch_count"] >= 8
    assert out["tta_flips"] is True
    assert np.all(out["label_map"] == 2)
    assert np.allclose(out["probs"].sum(axis=0), 1.0, atol=1e-5)

    small = np.zeros((4, 5, 6, 7), dtype=np.float32)
    small_out = SlidingWindow(model, patch_size=(8, 8, 8), overlap=0.5).predict(small)
    assert small_out["label_map"].shape == (5, 6, 7)
    assert small_out["patch_count"] == 1


def test_sliding_window_sigmoid_mode_and_et_postprocess():
    model = _ConstantClassModel(target_class=2, num_classes=3)
    vol = np.zeros((4, 8, 8, 8), dtype=np.float32)
    out = sliding_window_predict(model, vol, patch_size=(8, 8, 8), num_classes=3, mode="sigmoid")
    assert set(np.unique(out["label_map"]).tolist()) == {2}

    lbl = np.zeros((10, 10, 10), dtype=np.int64)
    lbl[0:2, 0:2, 0:2] = 3  # 8 voxels < threshold 20
    pp = postprocess_et_threshold(lbl, min_et_voxels=20)
    assert int(np.sum(pp == 3)) == 0
    assert int(np.sum(pp == 1)) == 8
