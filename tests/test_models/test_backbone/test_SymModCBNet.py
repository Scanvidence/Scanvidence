"""Tests for the SymMod-CBNet prototype backbone."""

import torch

from scanvidence.models import SymModCBNet


def test_symmod_cbnet_forward_aux_and_missing_modality_invariance():
    torch.manual_seed(0)
    model = SymModCBNet(in_channels=4, num_classes=3, widths=(4, 8, 16, 32), dropout=0.1)
    model.eval()
    x = torch.randn(2, 4, 16, 16, 16)
    mask = torch.tensor([[1.0, 0.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1.0]])

    logits, aux = model(x, modality_mask=mask, return_aux=True)
    assert logits.shape == (2, 3, 16, 16, 16)
    assert aux["sdf"].shape == (2, 3, 16, 16, 16)
    assert torch.isfinite(logits).all()

    # Corrupting a masked-out modality (even with huge values) must have EXACT zero effect.
    x_corrupt = x.clone()
    x_corrupt[0, 1] = 1e6
    x_corrupt[1, 2] = -1e6
    logits_corrupt = model(x_corrupt, modality_mask=mask, return_aux=False)
    torch.testing.assert_close(logits, logits_corrupt, atol=0.0, rtol=0.0)


def test_symmod_cbnet_gradients_and_compact_default_budget():
    model = SymModCBNet(widths=(4, 8, 16), num_heads=2, dropout=0.0)
    x = torch.randn(1, 4, 8, 8, 8)
    out = model(x)
    out.pow(2).mean().backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and torch.isfinite(g).all() for g in grads)

    default_model = SymModCBNet()
    assert default_model.parameter_count < 3_500_000
