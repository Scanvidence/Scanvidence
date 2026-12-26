"""3D Gaussian-weighted sliding-window inference with optional flip TTA."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .base import BasePredictor


def gaussian_importance_map_3d(
    patch_size: tuple[int, int, int],
    *,
    sigma_scale: float = 0.125,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Build a strictly positive 3D Gaussian blending kernel for patch stitching."""
    axes: list[Tensor] = []
    for size in patch_size:
        center = (size - 1) / 2.0
        sigma = max(1e-3, size * sigma_scale)
        coords = torch.arange(size, dtype=dtype, device=device) - center
        w = torch.exp(-0.5 * (coords / sigma) ** 2)
        axes.append(torch.clamp(w, min=1e-4))
    kernel = axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]
    return kernel / kernel.max()


def _starts(length: int, patch: int, stride: int) -> list[int]:
    if length <= patch:
        return [0]
    coords = list(range(0, length - patch + 1, stride))
    if coords[-1] != length - patch:
        coords.append(length - patch)
    return coords


def postprocess_et_threshold(
    label_map: np.ndarray,
    *,
    et_label: int = 3,
    ncr_label: int = 1,
    min_et_voxels: int = 200,
) -> np.ndarray:
    """Convert tiny spurious enhancing-tumor islands below ``min_et_voxels`` to NCR."""
    if min_et_voxels <= 0:
        return label_map
    out = label_map.copy()
    et_mask = out == et_label
    if 0 < int(np.sum(et_mask)) < min_et_voxels:
        out[et_mask] = ncr_label
    return out


def sliding_window_predict(
    model: nn.Module,
    volume: Tensor | np.ndarray,
    *,
    patch_size: tuple[int, int, int] = (96, 96, 96),
    overlap: float = 0.5,
    tta_flips: bool = False,
    device: torch.device | str | None = None,
    min_et_voxels: int = 0,
    num_classes: int = 4,
    mode: str = "softmax",
) -> dict[str, Any]:
    """Run Gaussian-blended 3D sliding-window inference on a full MRI volume.

    Parameters
    ----------
    model : nn.Module
        3D segmentation model emitting ``(B, C, D, H, W)`` logits.
    volume : Tensor or np.ndarray
        Single case tensor of shape ``(C_in, D, H, W)`` or ``(1, C_in, D, H, W)``.
    patch_size : tuple of int, default=(96, 96, 96)
        Cubic or anisotropic patch size compatible with ``model``.
    overlap : float, default=0.5
        Fractional overlap between adjacent patches in ``[0, 0.9]``.
    tta_flips : bool, default=False
        If True, averages logits across all 8 spatial flip combinations.
    device : torch.device, str, or None
        Inference device; defaults to the model's current parameter device.
    min_et_voxels : int, default=0
        Optional enhancing-tumor suppression threshold (``0`` disables).
    num_classes : int, default=4
        Number of output channels expected from ``model``.
    mode : {'softmax', 'sigmoid'}, default='softmax'
        Probability conversion applied after blending raw logits.
    """
    if not 0.0 <= overlap < 1.0:
        raise ValueError(f"overlap must lie in [0, 1), got {overlap}")
    start_t = time.monotonic()

    x = (
        torch.from_numpy(np.asarray(volume, dtype=np.float32))
        if not isinstance(volume, Tensor)
        else volume.float()
    )
    if x.ndim == 4:
        x = x.unsqueeze(0)
    if x.ndim != 5:
        raise ValueError(f"Expected 4D or 5D volume, got shape {tuple(x.shape)}")

    if device is None:
        try:
            dev: torch.device = next(model.parameters()).device
        except StopIteration:
            dev = torch.device("cpu")
    else:
        dev = torch.device(device)

    orig_shape = tuple(int(s) for s in x.shape[2:])
    pad_pairs = [max(0, p - s) for p, s in zip(patch_size, orig_shape, strict=True)]
    if any(pad_pairs):
        # F.pad expects (W_l, W_r, H_l, H_r, D_l, D_r).
        pad_args = (0, pad_pairs[2], 0, pad_pairs[1], 0, pad_pairs[0])
        x = F.pad(x, pad_args, mode="constant", value=0.0)

    padded_shape = tuple(int(s) for s in x.shape[2:])
    strides = [max(1, int(round(p * (1.0 - overlap)))) for p in patch_size]
    z_starts = _starts(padded_shape[0], patch_size[0], strides[0])
    y_starts = _starts(padded_shape[1], patch_size[1], strides[1])
    x_starts = _starts(padded_shape[2], patch_size[2], strides[2])

    gauss = gaussian_importance_map_3d(patch_size, device=dev, dtype=torch.float32)
    logit_sum = torch.zeros((num_classes, *padded_shape), dtype=torch.float32, device=dev)
    weight_sum = torch.zeros(padded_shape, dtype=torch.float32, device=dev)

    flip_combos: list[tuple[int, ...]] = (
        [(), (2,), (3,), (4,), (2, 3), (2, 4), (3, 4), (2, 3, 4)] if tta_flips else [()]
    )

    model.eval()
    patch_count = 0
    with torch.no_grad():
        for zs in z_starts:
            for ys in y_starts:
                for xs in x_starts:
                    ze, ye, xe = zs + patch_size[0], ys + patch_size[1], xs + patch_size[2]
                    patch = x[:, :, zs:ze, ys:ye, xs:xe].to(dev)
                    pred_accum: Tensor | None = None
                    for dims in flip_combos:
                        p_in = torch.flip(patch, dims=dims) if dims else patch
                        out = model(p_in)
                        if dims:
                            out = torch.flip(out, dims=dims)
                        pred_accum = out if pred_accum is None else pred_accum + out
                    assert pred_accum is not None
                    patch_logits = (pred_accum / float(len(flip_combos))).squeeze(0)
                    logit_sum[:, zs:ze, ys:ye, xs:xe] += patch_logits * gauss.unsqueeze(0)
                    weight_sum[zs:ze, ys:ye, xs:xe] += gauss
                    patch_count += 1

    blended = logit_sum / torch.clamp(weight_sum.unsqueeze(0), min=1e-6)
    blended = blended[:, : orig_shape[0], : orig_shape[1], : orig_shape[2]]

    if mode == "sigmoid":
        probs = torch.sigmoid(blended)
        # Region-order convention: [ET, TC, WT].
        label_map = torch.zeros(orig_shape, dtype=torch.int64)
        if probs.shape[0] >= 3:
            wt = probs[2] > 0.5
            tc = probs[1] > 0.5
            et = probs[0] > 0.5
            label_map[wt.cpu()] = 2
            label_map[tc.cpu()] = 1
            label_map[et.cpu()] = 3
    else:
        probs = F.softmax(blended, dim=0)
        label_map = probs.argmax(dim=0).cpu()

    label_np = postprocess_et_threshold(label_map.numpy(), min_et_voxels=min_et_voxels)
    elapsed_s = time.monotonic() - start_t
    return {
        "logits": blended.cpu().numpy(),
        "probs": probs.cpu().numpy(),
        "label_map": label_np,
        "patch_count": patch_count,
        "elapsed_s": elapsed_s,
        "tta_flips": tta_flips,
    }


class SlidingWindow(BasePredictor):
    """Stateful wrapper executing Gaussian-blended 3D sliding-window inference."""

    def __init__(
        self,
        model: nn.Module,
        *,
        patch_size: tuple[int, int, int] = (96, 96, 96),
        overlap: float = 0.5,
        tta_flips: bool = False,
        min_et_voxels: int = 0,
        num_classes: int = 4,
        mode: str = "softmax",
    ) -> None:
        self.model = model
        self.patch_size = patch_size
        self.overlap = overlap
        self.tta_flips = tta_flips
        self.min_et_voxels = min_et_voxels
        self.num_classes = num_classes
        self.mode = mode

    def predict(self, volume: Tensor | np.ndarray, **kwargs: Any) -> dict[str, Any]:
        """Run sliding-window prediction on a single volume."""
        return sliding_window_predict(
            self.model,
            volume,
            patch_size=kwargs.get("patch_size", self.patch_size),
            overlap=kwargs.get("overlap", self.overlap),
            tta_flips=kwargs.get("tta_flips", self.tta_flips),
            device=kwargs.get("device"),
            min_et_voxels=kwargs.get("min_et_voxels", self.min_et_voxels),
            num_classes=kwargs.get("num_classes", self.num_classes),
            mode=kwargs.get("mode", self.mode),
        )
