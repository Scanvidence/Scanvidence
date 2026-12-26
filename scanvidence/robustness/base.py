"""Base class for MRI corruption and robustness stress-test transforms."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseCorruption(ABC):
    """Abstract base class for deterministic severity-graded MRI corruptions."""

    @abstractmethod
    def apply(self, volume: np.ndarray, *, severity: int = 1, seed: int = 0) -> np.ndarray:
        """Apply a corruption at severity ``1..5`` to a ``(C, D, H, W)`` array."""
