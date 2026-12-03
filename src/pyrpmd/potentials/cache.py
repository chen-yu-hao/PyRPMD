"""Short-lived reuse of a physical PES evaluation within one accepted step.

No result survives a transaction boundary. Providers, native bindings and
their process-local lifetimes remain owned by the caller. This is intended
for fixed-Hamiltonian workflows whose energy and force consumers evaluate
the same geometry during one integration/observation transaction.
"""

from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

from .base import (
    PESResult,
    _fast_pes_result,
    _self_validating_evaluate,
    coordinates,
    evaluate_checked,
)


_ATTRIBUTE_LOOKUPS = ContextVar("pyrpmd_cache_attribute_lookups", default=frozenset())


class StepEvaluationCache:
    """Forward a provider, reusing its last geometry only inside ``step()``.

    Own both the coordinate key and returned arrays: some external providers
    reuse their output buffers. Exact coordinate comparison avoids stale
    hits when an integrator updates an array in place. A failed step clears
    all cached data, so retries always consult the provider again.
    """

    def __init__(self, provider):
        self._provider = provider
        self._active = False
        self._coordinates = None
        self._result = None

    def __getattr__(self, name):
        lookup = (id(self), name)
        active = _ATTRIBUTE_LOOKUPS.get()
        if lookup in active:
            # Optional capability probes must terminate even on a malformed
            # wrapper graph. Static-workflow preflight reports the cycle.
            raise AttributeError(name)
        token = _ATTRIBUTE_LOOKUPS.set(active | {lookup})
        try:
            return getattr(object.__getattribute__(self, "_provider"), name)
        finally:
            _ATTRIBUTE_LOOKUPS.reset(token)

    def set_cell(self, cell):
        """Invalidate geometry-only reuse before a variable-cell PES update.

        A cell change can alter energy and virial even at identical Cartesian
        coordinates. Clear first so a failed provider update cannot leave a
        stale successful evaluation available to a rollback or retry.
        """
        self._coordinates = self._result = None
        setter = getattr(self._provider, "set_cell", None)
        if not callable(setter):
            from .base import PotentialError
            raise PotentialError("PES does not support variable-cell set_cell(cell_bohr)")
        setter(cell)

    @contextmanager
    def step(self):
        if self._active:
            raise RuntimeError("PES evaluation transactions cannot be nested")
        self._active = True
        try:
            yield self
        finally:
            self._coordinates = self._result = None
            self._active = False

    def evaluate(self, q):
        if not self._active:
            return self._provider.evaluate(q)
        q = coordinates(q)
        if self._coordinates is not None and np.array_equal(q, self._coordinates):
            return self._result
        result = evaluate_checked(self._provider, q)
        if _self_validating_evaluate(self._provider):
            # Trusted built-in adapters already allocate fresh owned arrays.
            owned = result
        else:
            owned = _fast_pes_result(
                result.energy.copy(),
                result.forces.copy(),
                None if result.virial is None else result.virial.copy(),
                status=result.status.copy(),
                messages=result.messages,
            )
        for array in (owned.energy, owned.forces, owned.status, owned.virial):
            if array is not None:
                array.flags.writeable = False
        self._coordinates = q.copy()
        self._result = owned
        return owned
