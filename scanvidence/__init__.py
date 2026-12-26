"""Scanvidence: Explainable, uncertainty-aware brain tumor MRI analysis.

Platform for 3D brain tumor segmentation, radiomics, explainability,
uncertainty calibration, and quantum-vs-classical feature selection.

See docs/ARCHITECTURE.md for the pipeline map and README.md for setup.
"""

from importlib.metadata import version

from .global_vars import config, logger

__all__ = ["config", "logger"]
__version__ = version("scanvidence")
