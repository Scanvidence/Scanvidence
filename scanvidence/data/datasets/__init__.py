"""Dataset adapters for specific medical imaging benchmarks."""

from .base import BaseDataset
from .BraTSDataset import BraTSDataset

__all__ = ["BaseDataset", "BraTSDataset"]
