"""Pre-flight physics and free-energy Out-of-Distribution (OOD) gate."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.special import logsumexp


@dataclass(frozen=True)
class OODAssessment:
    """Structured OOD / input-quality triage decision."""

    status: str  # "PASS" | "WARN" | "ABSTAIN_OOD"
    reasons: list[str] = field(default_factory=list)
    energy_score: float | None = None


def free_energy_score(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Compute Liu et al. (NeurIPS 2020) energy score ``-T * logsumexp(logits / T)``.

    Lower energy corresponds to more in-distribution samples; higher energy flags
    potential OOD inputs.
    """
    z = np.asarray(logits, dtype=np.float64)
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if z.ndim == 1:
        # Promote binary logit to two-class representation [0, z].
        z = np.stack([np.zeros_like(z), z], axis=-1)
    return -float(temperature) * np.asarray(logsumexp(z / temperature, axis=-1), dtype=np.float64)


class OODGate:
    """Physics pre-flight + optional energy-threshold OOD abstention gate."""

    def __init__(
        self,
        *,
        expected_channels: int = 4,
        max_anisotropy_ratio: float = 4.0,
        energy_threshold: float | None = None,
        temperature: float = 1.0,
    ) -> None:
        self.expected_channels = int(expected_channels)
        self.max_anisotropy_ratio = float(max_anisotropy_ratio)
        self.energy_threshold = energy_threshold
        self.temperature = float(temperature)

    def assess_volume(
        self,
        volume: np.ndarray,
        *,
        spacing_mm: tuple[float, float, float] | None = None,
        logits: np.ndarray | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> OODAssessment:
        """Inspect a 4D ``(C, D, H, W)`` MRI tensor for physics or OOD violations."""
        arr = np.asarray(volume, dtype=np.float32)
        abstain_reasons: list[str] = []
        warn_reasons: list[str] = []

        if arr.ndim != 4:
            abstain_reasons.append(f"expected 4D tensor (C,D,H,W), got shape {arr.shape}")
        elif arr.shape[0] != self.expected_channels:
            abstain_reasons.append(
                f"expected {self.expected_channels} modalities, got {arr.shape[0]}"
            )

        if not np.isfinite(arr).all():
            abstain_reasons.append("non-finite voxels (NaN or Inf) detected")
        elif arr.size == 0 or float(np.std(arr)) <= 1e-8:
            abstain_reasons.append("empty or constant-intensity volume")

        if spacing_mm is not None:
            sp = np.asarray(spacing_mm, dtype=float)
            if np.any(sp <= 0):
                abstain_reasons.append(f"invalid non-positive spacing_mm={spacing_mm}")
            else:
                ratio = float(sp.max() / sp.min())
                if ratio > self.max_anisotropy_ratio:
                    warn_reasons.append(
                        f"high slice anisotropy ratio {ratio:.2f} > {self.max_anisotropy_ratio:.2f}"
                    )

        energy_val: float | None = None
        if logits is not None:
            e = free_energy_score(np.asarray(logits), temperature=self.temperature)
            energy_val = float(np.mean(e))
            if self.energy_threshold is not None and energy_val > self.energy_threshold:
                abstain_reasons.append(
                    f"free-energy score {energy_val:.3f} exceeds "
                    f"threshold {self.energy_threshold:.3f}"
                )

        if abstain_reasons:
            return OODAssessment(
                status="ABSTAIN_OOD",
                reasons=abstain_reasons + warn_reasons,
                energy_score=energy_val,
            )
        if warn_reasons:
            return OODAssessment(status="WARN", reasons=warn_reasons, energy_score=energy_val)
        return OODAssessment(status="PASS", reasons=[], energy_score=energy_val)
