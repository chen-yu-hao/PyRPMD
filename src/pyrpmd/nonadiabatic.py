"""Experimental MMST NRPMD for state-selected diabatic scattering.

Atomic units (hbar=1), real nuclear masses and one mapping vector per bead.
The electronic estimate is signed; it is not a surface-hopping probability.
This module does not prepare an electronic thermal trace or a QTST rate.
"""

from dataclasses import dataclass

import numpy as np

from .dynamics import CayleyIntegrator, State
from .potentials.base import PESResult, Potential, PotentialError, coordinates
from .validation import positive_integer as _positive_integer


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
    # A fixed absolute tolerance prevents a large common energy offset from
    # masking a physically meaningful antisymmetric coupling.
    if not np.allclose(matrix, matrix.swapaxes(1, 2).conj(), rtol=0, atol=1e-12):
        raise PotentialError("diabatic matrix must be Hermitian (real symmetric is allowed)")
    if not np.allclose(gradients, gradients.swapaxes(1, 2).conj(), rtol=0, atol=1e-12):
        raise PotentialError("diabatic gradients must be Hermitian (real symmetric is allowed)")
    dtype = complex if np.iscomplexobj(matrix) or np.iscomplexobj(gradients) else float
    return DiabaticResult(np.ascontiguousarray(0.5*(matrix+matrix.swapaxes(1, 2).conj()), dtype=dtype),
                         np.ascontiguousarray(0.5*(gradients+gradients.swapaxes(1, 2).conj()), dtype=dtype),
                         status.copy(), messages)


class DiagonalPotential(Potential):
    """Prepare nuclear reactants on one selected diabatic diagonal surface."""
    def __init__(self, matrix_potential, state, nstates):
        self.matrix_potential = matrix_potential
        self.nstates = _positive_integer(nstates, "nstates")
        if isinstance(state, bool) or not isinstance(state, (int, np.integer)) or not 0 <= state < nstates:
            raise ValueError("initial_state must be an integer in [0,nstates)")
        self.state = int(state)
        self.metadata = {**getattr(matrix_potential, "metadata", {}),
                         "execution_device": "cpu", "nonadiabatic_diagonal_state": self.state}

    def evaluate(self, q):
        q = coordinates(q)
        result = validate_diabatic_result(self.matrix_potential.evaluate(q), q.shape, self.nstates)
        return PESResult(result.matrix[:, self.state, self.state].real.copy(),
                         -result.gradients[:, self.state, self.state].real)

    def close(self):
        # Borrowed provider: the workflow owns and closes the matrix PES.
        pass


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
    from collections.abc import Mapping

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
        from .potentials.nonadiabatic_models import (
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


class NRPMDDynamics:
    """Reversible MInt/free-ring/MInt splitting of the MMST Hamiltonian."""
    def __init__(self, potential, masses, beta, nbeads, dt, nstates, threads=1,
                 native=True, integrator="cayley-bcb", electronic_backend="numpy",
                 electronic_device="cpu"):
        from .electronic_backends import validate_electronic_backend
        from .potentials.diabatic import as_diabatic_potential
        validate_electronic_backend(electronic_backend, electronic_device)
        self.electronic_backend, self.electronic_device = electronic_backend, electronic_device
        self._electronic_parameters = (electronic_backend, electronic_device)
        self.nstates = _positive_integer(nstates, "nstates")
        self.potential = as_diabatic_potential(potential)
        self.integrator = CayleyIntegrator(masses, beta, nbeads, dt, threads=threads,
                                          native=native, scheme=integrator)
        self.masses = self.integrator.masses
        self.beta, self.dt, self.nbeads = float(beta), float(dt), int(nbeads)
        self.integrator_name = self.integrator.scheme
        self.native = self.integrator.native

    def _check(self, state):
        if (self.electronic_backend, self.electronic_device) != self._electronic_parameters:
            raise ValueError("NRPMDDynamics electronic backend parameters are immutable")
        if (self.dt != self.integrator.dt or self.beta != self.integrator.beta
                or self.nbeads != self.integrator.nbeads or self.integrator_name != self.integrator.scheme):
            raise ValueError("NRPMDDynamics parameters are immutable")
        if not isinstance(state, NRPMDState):
            raise ValueError("NRPMDDynamics requires NRPMDState")
        self.integrator._check(state.q, state.p)
        if (isinstance(state.step, bool) or not isinstance(state.step, (int, np.integer))
                or state.step < 0 or not np.isfinite(state.time)):
            raise ValueError("invalid state clock")
        for value in (state.mapping_q, state.mapping_p):
            if value.shape != (self.nbeads, self.nstates) or value.dtype != np.float64 or not value.flags.writeable or not value.flags.c_contiguous or not np.isfinite(value).all():
                raise ValueError("invalid mapping variables")
        arrays = (state.q, state.p, state.mapping_q, state.mapping_p)
        if any(np.shares_memory(a, b) for i, a in enumerate(arrays) for b in arrays[i+1:]):
            raise ValueError("state arrays must not share memory")

    def _evaluate(self, q):
        if _is_self_validating_diabatic(self.potential, self.nstates):
            return self.potential.evaluate(q)
        return validate_diabatic_result(self.potential.evaluate(q), q.shape, self.nstates)

    def _mapping_step(self, state, duration):
        result = self._evaluate(state.q)
        if self.electronic_backend == "numpy":
            _mint(state, result, duration)
        else:
            from .electronic_backends import electronic_mapping_flow
            z, change = electronic_mapping_flow(
                state.mapping_q + 1j * state.mapping_p, result.matrix, result.gradients,
                duration, backend=self.electronic_backend, device=self.electronic_device,
                threads=self.integrator.threads, validate=False)
            state.p += change
            state.mapping_q[:], state.mapping_p[:] = z.real, z.imag

    def step(self, state):
        self._check(state)
        trial = state.copy()
        self._mapping_step(trial, 0.5*self.dt)
        self.integrator.free_step(trial.q, trial.p)
        self._mapping_step(trial, 0.5*self.dt)
        trial.step = int(trial.step) + 1
        trial.time += self.dt
        self._check(trial)
        for key in ("q", "p", "mapping_q", "mapping_p"):
            getattr(state, key)[:] = getattr(trial, key)
        state.step, state.time = trial.step, trial.time
        return state

    def energy(self, state):
        """Sum-bead propagation Hamiltonian, not a quantum thermal estimator."""
        self._check(state)
        result = self._evaluate(state.q)
        z = state.mapping_q + 1j*state.mapping_p
        electronic = 0.5*(np.einsum("bi,bij,bj->", z.conj(), result.matrix, z)
                          - np.trace(result.matrix, axis1=1, axis2=2).sum()).real
        kinetic = np.sum(state.p**2/(2*self.masses[None, :, None]))
        dq = state.q-np.roll(state.q, -1, axis=0)
        spring = 0.5*(self.nbeads/self.beta)**2*np.sum(self.masses[None, :, None]*dq**2)
        return float(electronic+kinetic+spring)

    def populations(self, state):
        self._check(state)
        return state.populations()

    def asymptotic_coupling(self, state):
        self._check(state)
        matrix = self._evaluate(state.q).matrix.copy()
        index = np.arange(self.nstates)
        matrix[:, index, index] = 0
        return float(np.max(np.abs(matrix)))


# Keep the historical implementation available as the base for the unified
# adapter while defining the public class in this module.  Existing private
# helpers therefore remain importable from their historical location.
_LegacyNRPMDDynamics = NRPMDDynamics
from .nrpmd_auxiliary import (  # noqa: E402
    NRPMD_COMPATIBILITY,
    NRPMDAuxiliaryOperator,
    _NRPMDAdapterMixin,
)


class NRPMDDynamics(_NRPMDAdapterMixin, _LegacyNRPMDDynamics):
    """NRPMD adapter using the auxiliary propagation core."""

    pass

__all__ = [
    "DiabaticResult",
    "validate_diabatic_result",
    "DiagonalPotential",
    "NRPMDState",
    "NRPMDAuxiliaryOperator",
    "NRPMDDynamics",
    "NRPMD_COMPATIBILITY",
]
