"""Monte Carlo Dropout epistemic uncertainty estimation."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from .base import BaseCalibrator

_DROPOUT_TYPES = ("Dropout", "Dropout1d", "Dropout2d", "Dropout3d", "AlphaDropout")


def has_active_dropout(model: Any) -> bool:
    """Return True if ``model`` has at least one dropout module with ``p > 0``."""
    if model is None or not hasattr(model, "modules"):
        return False
    for module in model.modules():
        if module.__class__.__name__ in _DROPOUT_TYPES and float(getattr(module, "p", 0.0)) > 0.0:
            return True
    return False


def enable_dropout_only(model: Any) -> int:
    """Switch model to ``eval()`` and re-enable ONLY dropout layers (keeps norms frozen)."""
    model.eval()
    count = 0
    for module in model.modules():
        if module.__class__.__name__ in _DROPOUT_TYPES and float(getattr(module, "p", 0.0)) > 0.0:
            module.train()
            count += 1
    return count


class MCDropout(BaseCalibrator):
    """Monte Carlo Dropout for epistemic uncertainty estimation.

    Runs multiple stochastic forward passes with dropout enabled (while keeping
    normalization layers in eval mode) to decompose predictive entropy into
    aleatoric (expected entropy) and epistemic (mutual information) terms.
    """

    def __init__(
        self,
        model: Any = None,
        n_samples: int = 30,
        mode: str = "softmax",
    ) -> None:
        super().__init__(model)
        if n_samples < 2:
            raise ValueError(f"n_samples must be >= 2, got {n_samples}")
        if mode not in {"softmax", "sigmoid"}:
            raise ValueError(f"mode must be 'softmax' or 'sigmoid', got {mode!r}")
        self.n_samples = int(n_samples)
        self.mode = mode

    def fit(self, logits: Any, labels: Any) -> None:
        """No fitting needed for MC-Dropout."""
        self._fitted = True

    def calibrate(self, logits: Any) -> Any:
        """Pass-through when operating on precomputed logits (legacy API compatibility)."""
        return logits

    def predict_with_uncertainty(self, x: Any) -> dict[str, Any]:
        """Run ``n_samples`` stochastic forward passes and decompose uncertainty."""
        if self.model is None:
            raise ValueError("MCDropout.predict_with_uncertainty requires a PyTorch model")

        import torch
        import torch.nn.functional as F

        active_layers = enable_dropout_only(self.model)
        if active_layers == 0:
            warnings.warn(
                "Model contains no active dropout layers (p > 0); "
                "MC-Dropout epistemic uncertainty will be identically zero.",
                UserWarning,
                stacklevel=2,
            )

        prob_passes: list[np.ndarray] = []
        use_sigmoid = False
        with torch.no_grad():
            for _ in range(self.n_samples):
                logits = self.model(x)
                use_sigmoid = self.mode == "sigmoid" or logits.ndim == 1 or logits.shape[1] == 1
                probs = torch.sigmoid(logits) if use_sigmoid else F.softmax(logits, dim=1)
                prob_passes.append(probs.detach().cpu().numpy())

        self.model.eval()
        stack = np.stack(prob_passes, axis=0)  # (S, B, ...)
        mean_probs = np.mean(stack, axis=0)
        epistemic_var = np.var(stack, axis=0)

        eps = 1e-12
        if use_sigmoid:
            p_bar = np.clip(mean_probs, eps, 1.0 - eps)
            p_s = np.clip(stack, eps, 1.0 - eps)
            pred_entropy = -(p_bar * np.log2(p_bar) + (1.0 - p_bar) * np.log2(1.0 - p_bar))
            exp_entropy = np.mean(-(p_s * np.log2(p_s) + (1.0 - p_s) * np.log2(1.0 - p_s)), axis=0)
        else:
            p_bar = np.clip(mean_probs, eps, 1.0)
            p_s = np.clip(stack, eps, 1.0)
            pred_entropy = -np.sum(p_bar * np.log2(p_bar), axis=1)
            exp_entropy = np.mean(-np.sum(p_s * np.log2(p_s), axis=2), axis=0)

        mutual_info = np.maximum(0.0, pred_entropy - exp_entropy)
        return {
            "mode": "sigmoid" if use_sigmoid else "softmax",
            "mean_probs": mean_probs,
            "epistemic_variance": epistemic_var,
            "predictive_entropy": pred_entropy,
            "expected_entropy": exp_entropy,
            "mutual_information": mutual_info,
            "active_dropout_layers": active_layers,
            "has_active_dropout": active_layers > 0,
        }
