"""Tests for the Grad-CAM explainer."""

import numpy as np
import torch
from torch import nn

from scanvidence.xai import BaseExplainer
from scanvidence.xai.GradCAM import GradCAM


def test_gradcam_is_base_explainer_subclass():
    assert issubclass(GradCAM, BaseExplainer)


def test_gradcam_outputs_normalized_map_and_handles_zero_relu():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Conv3d(4, 4, kernel_size=1))
    cam = GradCAM(model)
    try:
        x = torch.randn(1, 4, 4, 4, 4)
        heatmap = cam.generate_heatmap(x, target_class=2)
        assert heatmap.shape == (4, 4, 4)
        assert np.isfinite(heatmap).all()
        assert heatmap.min() >= 0.0 and heatmap.max() <= 1.0

        # Negative activations with positive gradient must yield all zeros (no abs() sign-flip).
        with torch.no_grad():
            model[0].weight.zero_()
            model[0].bias.zero_()
        zero_map = cam.generate_heatmap(-torch.ones(1, 4, 4, 4, 4), target_class=0)
        np.testing.assert_array_equal(zero_map, np.zeros((4, 4, 4), dtype=np.float32))
    finally:
        cam.remove_hooks()
