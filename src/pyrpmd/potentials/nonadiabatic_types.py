"""Shared adiabatic and diabatic electronic-structure result contracts."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from ..core.validation import positive_integer as _positive_integer
from .base import PotentialError


@dataclass
class DiabaticResult:
    """Hermitian V[B,S,S] and positive dV/dq[B,S,S,N,3], in atomic units."""
    matrix: np.ndarray
    gradients: np.ndarray
    status: np.ndarray | None = None
    messages: tuple[str, ...] | None = None


def validate_diabatic_result(result, shape, nstates=None):
    """Validate real-symmetric or complex-Hermitian matrix evaluations."""
    if isinstance(result, (tuple, list)) and 2 <= len(result) <= 4:
        result = DiabaticResult(*result)
    if not isinstance(result, DiabaticResult):
        if not all(hasattr(result, key) for key in ("matrix", "gradients")):
            raise PotentialError("diabatic PES must return matrix and gradients")
        result = DiabaticResult(result.matrix, result.gradients,
                                getattr(result, "status", None), getattr(result, "messages", None))
    matrix, gradients = np.asarray(result.matrix), np.asarray(result.gradients)
    if matrix.dtype.kind not in "fciu" or gradients.dtype.kind not in "fciu":
        raise PotentialError("diabatic matrix and gradients must be numerical arrays")
    if len(shape) != 3 or shape[-1] != 3 or min(shape) < 1:
        raise PotentialError("expected nonempty coordinates [B,N,3]")
    if matrix.ndim != 3 or matrix.shape[0] != shape[0] or matrix.shape[1] < 1 or matrix.shape[1] != matrix.shape[2]:
        raise PotentialError("diabatic matrix shape must be [B,S,S]")
    if nstates is not None and matrix.shape[1] != _positive_integer(nstates, "nstates"):
        raise PotentialError("diabatic matrix nstates mismatch")
    if gradients.shape != (*matrix.shape, *shape[1:]):
        raise PotentialError("diabatic gradients shape must be [B,S,S,N,3]")
    status = np.zeros(shape[0], dtype=int) if result.status is None else np.asarray(result.status)
    if status.shape != (shape[0],) or status.dtype.kind not in "iu" or np.any(status < 0):
        raise PotentialError("diabatic status must be nonnegative integers [B]")
    messages = ("",) * shape[0] if result.messages is None else tuple(result.messages)
    if len(messages) != shape[0]:
        raise PotentialError("diabatic messages shape mismatch")
    if np.any(status):
        raise PotentialError(f"diabatic PES frames failed: {np.flatnonzero(status).tolist()}")
    if not np.isfinite(matrix).all() or not np.isfinite(gradients).all():
        raise PotentialError("diabatic PES returned nonfinite values")
    if not np.allclose(matrix, matrix.swapaxes(1, 2).conj(), rtol=0, atol=1e-12):
        raise PotentialError("diabatic matrix must be Hermitian (real symmetric is allowed)")
    if not np.allclose(gradients, gradients.swapaxes(1, 2).conj(), rtol=0, atol=1e-12):
        raise PotentialError("diabatic gradients must be Hermitian (real symmetric is allowed)")
    dtype = complex if np.iscomplexobj(matrix) or np.iscomplexobj(gradients) else float
    return DiabaticResult(np.ascontiguousarray(0.5*(matrix+matrix.swapaxes(1, 2).conj()), dtype=dtype),
                         np.ascontiguousarray(0.5*(gradients+gradients.swapaxes(1, 2).conj()), dtype=dtype),
                         status.copy(), messages)


@dataclass(frozen=True)
class AdiabaticResult:
    """E[B,S], +grad E[B,S,N,3], d_ij=<i|grad j>[B,S,S,N,3]."""
    energies: np.ndarray
    gradients: np.ndarray
    couplings: np.ndarray | None = None
    overlaps: np.ndarray | None = None
    status: np.ndarray | None = None
    context: object = None
    messages: tuple[str, ...] | None = None
