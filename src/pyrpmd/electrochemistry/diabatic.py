"""Compatibility re-exports for unified constant-potential diabatic adapters."""

from .nonadiabatic import (
    ElectrodeDiabaticEvaluation,
    StateIndependentElectrodeDiabaticPotential,
)

__all__ = ["StateIndependentElectrodeDiabaticPotential", "ElectrodeDiabaticEvaluation"]
