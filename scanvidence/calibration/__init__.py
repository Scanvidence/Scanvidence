"""Post-hoc probability calibration, MC-Dropout, conformal risk control, and OOD gating."""

from .base import BaseCalibrator
from .ConformalRiskControl import ConformalRiskControl
from .MCDropout import MCDropout, enable_dropout_only, has_active_dropout
from .OODGate import OODAssessment, OODGate, free_energy_score
from .TemperatureScaling import TemperatureScaling, binary_uncertainty_summary

__all__ = [
    "BaseCalibrator",
    "ConformalRiskControl",
    "MCDropout",
    "OODAssessment",
    "OODGate",
    "TemperatureScaling",
    "binary_uncertainty_summary",
    "enable_dropout_only",
    "free_energy_score",
    "has_active_dropout",
]
