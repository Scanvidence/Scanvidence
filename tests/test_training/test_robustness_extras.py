"""Additional robustness tests for GradCAM, CLI flags, and QSVM edge cases."""

import numpy as np
import pytest
import torch

from scanvidence.models.backbone import SegResNetB0
from scanvidence.training.cli import _build_parser
from scanvidence.xai.GradCAM import GradCAM


def test_gradcam_explain_and_string_target_layer_on_segresnet():
    torch.manual_seed(0)
    model = SegResNetB0(in_channels=4, num_classes=4, widths=(2, 4, 8, 16))
    cam = GradCAM(model, target_layer="decoder.3.block.conv2")
    try:
        x_4d = torch.randn(4, 16, 16, 16)
        result = cam.explain(x_4d, target_class=3)
        assert result["method"] == "GradCAM_3D"
        assert result["target_class"] == 3
        assert result["heatmap"].shape == (16, 16, 16)
        assert np.isfinite(result["heatmap"]).all()
        assert len(result["max_activation_coords"]) == 3
    finally:
        cam.remove_hooks()


def test_training_cli_accepts_cosine_lr_flag():
    args = _build_parser().parse_args(["train", "--cosine-lr"])
    assert args.cosine_lr is True
    defaults = _build_parser().parse_args(["train"])
    assert defaults.cosine_lr is False


def test_qsvm_unfitted_and_invalid_feature_map():
    pytest.importorskip("qiskit")
    from scanvidence.quantum import QSVMClassifier

    with pytest.raises(ValueError, match="Unknown feature map"):
        QSVMClassifier(n_qubits=2, feature_map_type="Invalid")  # type: ignore[arg-type]

    clf = QSVMClassifier(n_qubits=2, feature_map_type="PauliFeatureMap")
    with pytest.raises(ValueError, match="not fitted"):
        clf.predict(np.zeros((1, 2)))
    with pytest.raises(ValueError, match="not fitted"):
        clf.decision_function(np.zeros((1, 2)))
