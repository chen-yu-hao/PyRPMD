"""Bounded-workspace MBAR solve, using native or NumPy block reductions."""
from __future__ import annotations

from ..core.mbar_core import (
    Reduction as _CoreReduction,
    finite_logsumexp as _finite_logsumexp,
    solve as _core_solve,
)


class Reduction(_CoreReduction):
    def __init__(self, problem, counts, target, backend, threads):
        super().__init__(problem, counts, target, backend, threads, logsumexp_fn=_finite_logsumexp)


def solve(problem, counts, target, initial, *, tolerance, max_iterations,
          overlap_threshold, combine_identical_states, return_state_weights, backend, threads,
          warm_start=False):
    return _core_solve(
        problem, counts, target, initial,
        tolerance=tolerance, max_iterations=max_iterations,
        overlap_threshold=overlap_threshold,
        combine_identical_states=combine_identical_states,
        return_state_weights=return_state_weights,
        backend=backend, threads=threads, warm_start=warm_start,
        logsumexp_fn=_finite_logsumexp,
    )
