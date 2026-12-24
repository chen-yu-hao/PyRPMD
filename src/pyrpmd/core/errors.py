"""Shared exception hierarchy for PyRPMD."""

from __future__ import annotations


class PyRPMDError(Exception):
    """Base exception for PyRPMD user-facing and runtime errors."""


class InputError(PyRPMDError, ValueError):
    """Actionable input error before any production simulation starts."""


class NativeUnavailableError(PyRPMDError, RuntimeError):
    """Requested native semantics cannot be provided without Python callbacks."""


class NotNative(NativeUnavailableError, ValueError):
    """CV, bias, or configuration cannot execute on the native fast path."""


class PotentialError(PyRPMDError, RuntimeError):
    """Error raised when building or evaluating a potential energy surface."""


class BackendUnavailableError(PotentialError):
    """Requested potential provider backend is unavailable."""


__all__ = [
    "PyRPMDError",
    "InputError",
    "NotNative",
    "NativeUnavailableError",
    "PotentialError",
    "BackendUnavailableError",
]
