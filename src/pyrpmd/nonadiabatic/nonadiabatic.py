"""Experimental MMST NRPMD for state-selected diabatic scattering.

Atomic units (hbar=1), real nuclear masses and one mapping vector per bead.
The electronic estimate is signed; it is not a surface-hopping probability.
This module does not prepare an electronic thermal trace or a QTST rate.
"""


import numpy as np

from ..potentials.base import PESResult, Potential, coordinates
from ..core.validation import positive_integer as _positive_integer


from ..potentials.nonadiabatic_types import DiabaticResult, validate_diabatic_result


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


from .nrpmd_types import (  # noqa: F401
    NRPMDState,
    _is_self_validating_diabatic,
    _is_stateless_diabatic,
    _mint,
)

from .nrpmd_auxiliary import (  # noqa: E402
    NRPMD_COMPATIBILITY,
    NRPMDAuxiliaryOperator,
    NRPMDOptions,
    _NRPMDAdapterMixin,
)


class NRPMDDynamics(_NRPMDAdapterMixin):
    """Reversible MInt/free-ring/MInt splitting of the MMST Hamiltonian."""

    def __init__(
        self, potential, masses, beta, nbeads, dt, nstates,
        threads=1, native=True, integrator="cayley-bcb",
        electronic_backend="numpy", electronic_device="cpu",
        *, options: NRPMDOptions | None = None, **kwargs,
    ):
        if options is None:
            valid = set(NRPMDOptions.__dataclass_fields__) - {
                "threads", "native", "integrator", "electronic_backend", "electronic_device",
            }
            unknown = set(kwargs) - valid
            if unknown:
                first = sorted(unknown)[0]
                raise TypeError(f"NRPMDDynamics() got an unexpected keyword argument {first!r}")
            opts = NRPMDOptions(
                threads=threads, native=native, integrator=integrator,
                electronic_backend=electronic_backend, electronic_device=electronic_device,
                **kwargs,
            )
        else:
            if kwargs:
                raise TypeError("cannot pass keyword options alongside options=NRPMDOptions(...)")
            opts = options
        self._init_nrpmd(potential, masses, beta, nbeads, dt, nstates, opts)


positive_integer = _positive_integer

__all__ = [
    "DiabaticResult",
    "validate_diabatic_result",
    "DiagonalPotential",
    "NRPMDState",
    "NRPMDAuxiliaryOperator",
    "NRPMDOptions",
    "NRPMDDynamics",
    "NRPMD_COMPATIBILITY",
    "positive_integer",
]
