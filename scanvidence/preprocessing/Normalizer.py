"""Intensity normalization for MRI volumes."""

import numpy as np

from .base import BaseTransform


class Normalizer(BaseTransform):
    """Normalize MRI intensity values.

    Parameters
    ----------
    method : str
        Normalization method. Options: ``"zscore"``, ``"minmax"``,
        ``"nyul"`` (Nyul histogram standardization).
    """

    def __init__(self, method: str = "zscore"):
        self.method = method

    def __call__(self, array, metadata=None):
        """Apply intensity normalization."""
        if self.method == "zscore":
            mask = array > 0
            if mask.any():
                # Normalize positive brain voxels only; leave background/non-positive voxels intact.
                out = (
                    array.copy()
                    if np.issubdtype(array.dtype, np.floating)
                    else array.astype(np.float32, copy=True)
                )
                out[mask] = (out[mask] - out[mask].mean()) / (out[mask].std() + 1e-8)
                array = out
        elif self.method == "minmax":
            array = (array - array.min()) / (array.max() - array.min() + 1e-8)
        elif self.method == "nyul":
            raise NotImplementedError(
                "Nyul histogram standardization is not implemented yet; "
                "use method='zscore' or method='minmax'."
            )
        else:
            raise ValueError(
                f"Unknown normalization method: {self.method!r}. "
                "Expected 'zscore', 'minmax', or 'nyul'."
            )
        return array, metadata or {}
