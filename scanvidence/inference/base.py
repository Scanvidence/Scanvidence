"""Base class for volumetric segmentation inference engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BasePredictor(ABC):
    """Abstract base class for 3D volumetric inference predictors."""

    @abstractmethod
    def predict(self, volume: Any, **kwargs: Any) -> dict[str, Any]:
        """Run inference on a single ``(C, D, H, W)`` or ``(1, C, D, H, W)`` volume."""
