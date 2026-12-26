"""13-corruption S1–S5 stress-test suite for multi-parametric brain MRI."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter, zoom

from .base import BaseCorruption

CORRUPTION_NAMES: tuple[str, ...] = (
    "rician_noise",
    "gaussian_noise",
    "bias_field",
    "gamma_shift",
    "intensity_scale",
    "intensity_offset",
    "kspace_ghosting",
    "motion_blur",
    "gibbs_ringing",
    "anisotropic_downsample",
    "low_field_1p5t_snr",
    "drop_modality",
    "spike_artifact",
)


def _check_inputs(volume: np.ndarray, severity: int) -> np.ndarray:
    arr = np.asarray(volume, dtype=np.float32)
    if arr.ndim != 4:
        raise ValueError(f"Expected 4D volume (C, D, H, W), got shape {arr.shape}")
    if not 1 <= severity <= 5:
        raise ValueError(f"severity must be in 1..5, got {severity}")
    return arr.copy()


def _rician_noise(arr: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    sigma = (0.04, 0.08, 0.14, 0.22, 0.32)[severity - 1]
    scale = max(float(np.std(arr)), 1.0)
    n1 = rng.normal(0.0, sigma * scale, size=arr.shape).astype(np.float32)
    n2 = rng.normal(0.0, sigma * scale, size=arr.shape).astype(np.float32)
    mag = np.sqrt((arr + n1) ** 2 + n2**2)
    return mag.astype(np.float32)


def _gaussian_noise(arr: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    sigma = (0.05, 0.10, 0.18, 0.28, 0.40)[severity - 1]
    scale = max(float(np.std(arr)), 1.0)
    return (arr + rng.normal(0.0, sigma * scale, size=arr.shape)).astype(np.float32)


def _bias_field(arr: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    amp = (0.10, 0.20, 0.35, 0.50, 0.65)[severity - 1]
    _, d, h, w = arr.shape
    zz, yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, d, dtype=np.float32),
        np.linspace(-1.0, 1.0, h, dtype=np.float32),
        np.linspace(-1.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )
    coeffs = rng.uniform(-1.0, 1.0, size=3).astype(np.float32)
    field = 1.0 + amp * (coeffs[0] * zz + coeffs[1] * yy + coeffs[2] * xx)
    field = np.clip(field, 0.25, 2.0)
    return (arr * field[None, ...]).astype(np.float32)


def _gamma_shift(arr: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    gamma = (1.15, 1.35, 1.6, 1.9, 2.25)[severity - 1]
    if rng.random() < 0.5:
        gamma = 1.0 / gamma
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo <= 1e-8:
        return arr
    normed = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    return (lo + (hi - lo) * np.power(normed, gamma)).astype(np.float32)


def _intensity_scale(arr: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    delta = (0.08, 0.16, 0.25, 0.35, 0.45)[severity - 1]
    factors = np.asarray(rng.choice([-1.0, 1.0], size=arr.shape[0]) * delta + 1.0, dtype=np.float32)
    return (arr * factors[:, None, None, None]).astype(np.float32)


def _intensity_offset(arr: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    delta = (0.08, 0.16, 0.28, 0.42, 0.60)[severity - 1]
    scale = max(float(np.std(arr)), 1.0)
    shifts = np.asarray(
        rng.choice([-1.0, 1.0], size=arr.shape[0]) * delta * scale, dtype=np.float32
    )
    return (arr + shifts[:, None, None, None]).astype(np.float32)


def _kspace_ghosting(arr: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    alpha = (0.08, 0.16, 0.26, 0.38, 0.50)[severity - 1]
    shift = max(1, arr.shape[2] // 4)
    ghost = np.roll(arr, shift=shift, axis=2)
    return (arr + alpha * ghost).astype(np.float32)


def _motion_blur(arr: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    sigma = (0.5, 0.9, 1.4, 2.0, 2.7)[severity - 1]
    out = np.empty_like(arr)
    for c in range(arr.shape[0]):
        out[c] = gaussian_filter(arr[c], sigma=(0.0, sigma, sigma))
    return out


def _gibbs_ringing(arr: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    frac = (0.85, 0.72, 0.60, 0.48, 0.36)[severity - 1]
    out = np.empty_like(arr)
    for c in range(arr.shape[0]):
        k = np.fft.fftshift(np.fft.fftn(arr[c]))
        mask = np.zeros_like(k, dtype=np.float32)
        d, h, w = k.shape
        zd = max(1, int(round(d * frac / 2)))
        zh = max(1, int(round(h * frac / 2)))
        zw = max(1, int(round(w * frac / 2)))
        cd, ch, cw = d // 2, h // 2, w // 2
        mask[
            max(0, cd - zd) : min(d, cd + zd),
            max(0, ch - zh) : min(h, ch + zh),
            max(0, cw - zw) : min(w, cw + zw),
        ] = 1.0
        out[c] = np.real(np.fft.ifftn(np.fft.ifftshift(k * mask))).astype(np.float32)
    return out


def _anisotropic_downsample(arr: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    factor = (1.5, 2.0, 2.5, 3.5, 4.5)[severity - 1]
    d = arr.shape[1]
    if d < 4:
        return arr
    down_z = max(2, int(round(d / factor)))
    scale_down = down_z / d
    out = np.empty_like(arr)
    for c in range(arr.shape[0]):
        low = zoom(arr[c], zoom=(scale_down, 1.0, 1.0), order=1)
        up = zoom(low, zoom=(d / low.shape[0], 1.0, 1.0), order=1)
        # Ensure exact original depth after rounding.
        if up.shape[0] >= d:
            out[c] = up[:d]
        else:
            pad = ((0, d - up.shape[0]), (0, 0), (0, 0))
            out[c] = np.pad(up, pad, mode="edge")
    return out.astype(np.float32)


def _low_field_1p5t_snr(arr: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    blurred = _motion_blur(arr, max(1, min(3, (severity + 1) // 2)), rng)
    return _rician_noise(blurred, severity, rng)


def _drop_modality(arr: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    # Severity 1..4 drops single modality (S1=T1c, S2=T2w, S3=T1n, S4=FLAIR); S5 drops T1c+T2w.
    if arr.shape[0] < 4:
        arr[0] = 0.0
        return arr
    mapping = {1: (1,), 2: (2,), 3: (0,), 4: (3,), 5: (1, 2)}
    for ch in mapping[severity]:
        arr[ch] = 0.0
    return arr


def _spike_artifact(arr: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    n_spikes = severity
    scale = max(float(np.abs(arr).max()), 1.0)
    out = np.empty_like(arr)
    for c in range(arr.shape[0]):
        k = np.fft.fftshift(np.fft.fftn(arr[c]))
        for _ in range(n_spikes):
            iz = int(rng.integers(0, k.shape[0]))
            iy = int(rng.integers(0, k.shape[1]))
            ix = int(rng.integers(0, k.shape[2]))
            k[iz, iy, ix] += scale * 0.35 * k.size**0.5
        out[c] = np.real(np.fft.ifftn(np.fft.ifftshift(k))).astype(np.float32)
    return out


_REGISTRY: dict[str, Callable[[np.ndarray, int, np.random.Generator], np.ndarray]] = {
    "rician_noise": _rician_noise,
    "gaussian_noise": _gaussian_noise,
    "bias_field": _bias_field,
    "gamma_shift": _gamma_shift,
    "intensity_scale": _intensity_scale,
    "intensity_offset": _intensity_offset,
    "kspace_ghosting": _kspace_ghosting,
    "motion_blur": _motion_blur,
    "gibbs_ringing": _gibbs_ringing,
    "anisotropic_downsample": _anisotropic_downsample,
    "low_field_1p5t_snr": _low_field_1p5t_snr,
    "drop_modality": _drop_modality,
    "spike_artifact": _spike_artifact,
}


def apply_corruption(
    volume: np.ndarray,
    name: str,
    *,
    severity: int = 1,
    seed: int = 0,
) -> np.ndarray:
    """Apply a named corruption from the 13-corruption suite at severity ``1..5``."""
    if name not in _REGISTRY:
        raise ValueError(f"Unknown corruption {name!r}. Valid: {list(CORRUPTION_NAMES)}")
    arr = _check_inputs(volume, severity)
    rng = np.random.default_rng(seed)
    return _REGISTRY[name](arr, severity, rng)


class CorruptionSuite(BaseCorruption):
    """Benchmark harness evaluating model degradation across corruptions and severities."""

    def __init__(
        self,
        corruptions: tuple[str, ...] = CORRUPTION_NAMES,
        severities: tuple[int, ...] = (1, 2, 3, 4, 5),
    ) -> None:
        self.corruptions = corruptions
        self.severities = severities

    def apply(
        self,
        volume: np.ndarray,
        *,
        severity: int = 1,
        seed: int = 0,
        name: str = "rician_noise",
    ) -> np.ndarray:
        """Apply a single named corruption."""
        return apply_corruption(volume, name, severity=severity, seed=seed)

    def run_benchmark(
        self,
        volume: np.ndarray,
        score_fn: Callable[[np.ndarray], float],
        *,
        seed: int = 17,
    ) -> dict[str, Any]:
        """Measure clean score and per-corruption / per-severity score drops."""
        clean_score = float(score_fn(volume))
        results: dict[str, dict[int, dict[str, float]]] = {}
        drops: list[float] = []
        for idx, name in enumerate(self.corruptions):
            per_sev: dict[int, dict[str, float]] = {}
            for sev in self.severities:
                corrupted = apply_corruption(volume, name, severity=sev, seed=seed + idx * 10 + sev)
                score = float(score_fn(corrupted))
                drop = clean_score - score
                per_sev[sev] = {"score": round(score, 6), "drop": round(drop, 6)}
                drops.append(drop)
            results[name] = per_sev
        return {
            "clean_score": round(clean_score, 6),
            "mean_drop": round(float(np.mean(drops)) if drops else 0.0, 6),
            "results": results,
        }
