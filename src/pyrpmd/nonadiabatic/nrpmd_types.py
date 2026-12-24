"""Shared NRPMD state and diabatic validation helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ..core.validation import positive_integer as _positive_integer
from ..engine.dynamics import State
from ..potentials.nonadiabatic_types import validate_diabatic_result  # noqa: F401


@dataclass
class NRPMDState(State):
    mapping_q: np.ndarray | None = None
    mapping_p: np.ndarray | None = None

    def __post_init__(self):
        super().__post_init__()
        for key in ("mapping_q", "mapping_p"):
            value = np.asarray(getattr(self, key))
            if value.dtype.kind not in "fiu" or value.ndim != 2 or value.shape[0] != len(self.q) or value.shape[1] < 1:
                raise ValueError("mapping_q/mapping_p must be real [P,S] arrays")
            if not np.isfinite(value).all():
                raise ValueError("mapping variables must be finite")
            setattr(self, key, np.array(value, dtype=float, order="C", copy=True))
        if self.mapping_q.shape != self.mapping_p.shape:
            raise ValueError("mapping_q/mapping_p shapes must agree")

    @classmethod
    def from_nuclear(cls, state, nstates, initial_state, rng):
        nstates = _positive_integer(nstates, "nstates")
        if isinstance(initial_state, bool) or not isinstance(initial_state, (int, np.integer)) or not 0 <= initial_state < nstates:
            raise ValueError("initial_state must be an integer in [0,nstates)")
        rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        phase = rng.uniform(0, 2*np.pi, (len(state.q), nstates))
        radius = np.ones(nstates)
        radius[initial_state] = np.sqrt(3.0)
        return cls(state.q, state.p, state.step, state.time,
                   radius*np.cos(phase), radius*np.sin(phase))

    def copy(self):
        return NRPMDState(self.q, self.p, self.step, self.time, self.mapping_q, self.mapping_p)

    def populations(self):
        """Bead-averaged MMST estimator; negative values are retained."""
        return np.mean(0.5*(self.mapping_q**2 + self.mapping_p**2 - 1), axis=0)


_SELF_VALIDATING_DIABATIC = None


def _is_stateless_diabatic(potential):
    """Return False if potential (or any wrapped provider) declares stateful/time/history dependence."""

    seen = set()
    stack = [potential]
    keys = ("stateful", "time_dependent", "history_dependent")
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        meta = getattr(cur, "metadata", None)
        if not isinstance(meta, Mapping):
            meta = {}
        caps = meta.get("capabilities")
        if not isinstance(caps, Mapping):
            caps = {}
        if any(getattr(cur, k, False) or meta.get(k, False) or caps.get(k, False) for k in keys):
            return False
        for attr in ("obj", "potential", "inner", "matrix_potential", "relative_diabatic",
                     "electrode_potential", "electrode", "model"):
            child = getattr(cur, attr, None)
            if child is not None and id(child) not in seen:
                stack.append(child)
    return True


def _is_self_validating_diabatic(potential, nstates):
    """True for exact built-in analytic models that already return validated arrays."""
    global _SELF_VALIDATING_DIABATIC
    if _SELF_VALIDATING_DIABATIC is None:
        from ..potentials.nonadiabatic_models import (
            DiscreteSpinBoson,
            LinearVibronicCoupling,
            TullyModelOne,
            TullyModelThree,
            TullyModelTwo,
        )
        _SELF_VALIDATING_DIABATIC = frozenset({
            TullyModelOne, TullyModelTwo, TullyModelThree,
            LinearVibronicCoupling, DiscreteSpinBoson,
        })
    return (
        type(potential) in _SELF_VALIDATING_DIABATIC
        and potential.nstates == nstates
        and "evaluate" not in potential.__dict__
    )


def _mint(state, result, duration, *, eigensystem=None):
    """Exact fixed-q flow, including integrated nuclear momentum impulse."""
    from .electronic_backends import _numpy_flow_from_eigh

    if eigensystem is None:
        energies, vectors = np.linalg.eigh(result.matrix)
    else:
        energies, vectors = eigensystem
    z = state.mapping_q + 1j * state.mapping_p
    rotated, delta = _numpy_flow_from_eigh(
        z, energies, vectors, result.gradients, duration, 1.0
    )
    state.p += delta
    state.mapping_q[:] = rotated.real
    state.mapping_p[:] = rotated.imag
    return energies, vectors


