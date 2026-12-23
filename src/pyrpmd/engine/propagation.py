"""Native block propagation and conservative Python compatibility dispatch.

The direct path accepts ONLY explicitly exported stateless native PES bindings
and exact supported built-in CV/bias types. A subclass is not silently treated
as its parent: overridden Python mathematics must remain in the Python path.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager
from dataclasses import dataclass
from collections.abc import Mapping

import numpy as np

from ..core.errors import NativeUnavailableError, NotNative
from ..core.validation import checked_integer as _integer
from ..cv.lowering import (
    bias_descriptors as _lower_bias_descriptors,
    cv_descriptor as _lower_cv_descriptor,
    cv_descriptors as _lower_cv_descriptors,
)
from ..potentials.native import resolve_native_binding
from ..potentials.native import NativePESBinding, descriptor_binding


def empty_propagation_stats():
    """Return the JSON shape used for propagation accounting.

    Keeping construction in one place lets workflow summaries expose an
    explicit zero-count record even when a stage completed without advancing
    a trajectory (for example, a disconnected PMF).
    """
    return {"native_steps": 0, "python_steps": 0, "fallback_reasons": {}}


def combine_propagation_stats(records):
    """Combine per-stream propagation counters without mutating inputs."""
    result = empty_propagation_stats()
    for record in records or ():
        if not isinstance(record, Mapping):
            continue
        for key in ("native_steps", "python_steps"):
            value = record.get(key, 0)
            if isinstance(value, (int, float, np.integer, np.floating)):
                result[key] += int(value)
        if "untracked_steps" in record:
            value = record.get("untracked_steps")
            if isinstance(value, (int, float, np.integer, np.floating)):
                result["untracked_steps"] = result.get("untracked_steps", 0) + int(value)
        reasons = record.get("fallback_reasons", {})
        if isinstance(reasons, Mapping):
            for reason, count in reasons.items():
                if isinstance(reason, str) and isinstance(count, (int, float, np.integer, np.floating)):
                    result["fallback_reasons"][reason] = (
                        result["fallback_reasons"].get(reason, 0) + int(count)
                    )
    return result


class _CapsuleBindingLease:
    """Adapt unified NativePESBinding to a _native.bind_pes capsule lease."""

    def __init__(self, binding: NativePESBinding):
        self._binding = binding

    @property
    def owner(self):
        return self._binding.owner

    @property
    def lock(self):
        return self._binding.lock

    @property
    def kind(self):
        return self._binding.kind

    @property
    def natoms(self):
        return self._binding.natoms

    @contextmanager
    def acquire(self):
        from .. import _native

        kinds = {"cabi-v1": 0, "fortran-batch-v1": 1}
        with self._binding.acquire() as (kind, address, context, natoms):
            if kind not in kinds:
                raise NativeUnavailableError("unsupported native PES binding version")
            yield _native.bind_pes(kinds[kind], address, context, natoms, self._binding.owner)


def _atomic_binding(binding):
    """Accept unified NativePESBinding while retaining owner, lock and open check."""
    if isinstance(binding, _CapsuleBindingLease):
        return binding
    try:
        normalized = descriptor_binding(binding)
    except Exception as exc:
        raise NativeUnavailableError("PES has no usable stateless native binding") from exc
    if normalized.kind not in ("cabi-v1", "fortran-batch-v1"):
        raise NativeUnavailableError("unsupported native PES binding version")
    return _CapsuleBindingLease(normalized)


from .plan import _check_dynamics_methods, fixed_descriptor  # noqa: F401


@dataclass
class PropagationResult:
    steps: np.ndarray
    energies: np.ndarray
    centroids: np.ndarray | None
    values: np.ndarray | None
    initial_energy: float
    minimum_energy: float
    maximum_energy: float
    backend: str
    fallback_reason: str | None = None


from .plan import _original_methods, original_methods  # noqa: F401


def cv_descriptor(cv, n, memo=None):
    try:
        return _lower_cv_descriptor(cv, n, memo)
    except NotNative as exc:
        raise NativeUnavailableError(str(exc)) from exc


def _cvs(cv, n, memo=None):
    try:
        return _lower_cv_descriptors(cv, n, memo)
    except NotNative as exc:
        raise NativeUnavailableError(str(exc)) from exc


def _biases(bias, n, masses, beta=None, *, history_api=0, memo=None):
    try:
        return _lower_bias_descriptors(
            bias,
            n,
            masses,
            float(beta) if beta is not None else float(getattr(bias, "beta", 1.0)),
            memo=memo,
            history_api=history_api,
        )
    except NotNative as exc:
        raise NativeUnavailableError(str(exc)) from exc

def propagate(dynamics, state, steps, *, bias=None, observe=None, sample_interval=1,
              record_centroids=True, backend=None, fragment_data=()):
    """Advance a transactional block with the explicitly selected ring map.

    Every physical step is checked for finite energy, even when observations are
    decimated. The final step is always sampled. On failure q/p/clock are unchanged
    for the ENTIRE block. No thermostat/RNG or constraint method is substituted.
    The native loop starts each step from the previous step's endpoint PES/bias
    force, one PES call per step, unless the provider declares itself stateful,
    history- or time-dependent or fragment projections move q after that call.
    """
    kwargs = dict(bias=bias, observe=observe, sample_interval=sample_interval,
                  record_centroids=record_centroids, backend=backend, fragment_data=fragment_data)
    composed = getattr(dynamics, "plan", None) is not None and dynamics.plan.active
    if not composed and not getattr(dynamics, "_stochastic_propagation", False):
        return _propagate(dynamics, state, steps, **kwargs)
    operators = dynamics._operator_rollback_token() if composed else None
    rng_state = None if composed else copy.deepcopy(dynamics.rng.bit_generator.state)
    stats = copy.deepcopy(dynamics.propagation_stats)
    try:
        return _propagate(dynamics, state, steps, **kwargs)
    except BaseException:
        if operators is not None:
            dynamics._restore_operator_rollback_token(operators)
        else:
            dynamics.rng.bit_generator.state = rng_state
        dynamics.propagation_stats = stats
        raise


def _propagate(dynamics, state, steps, *, bias=None, observe=None, sample_interval=1,
               record_centroids=True, backend=None, fragment_data=()):
    steps = _integer(steps, "steps")
    stride = _integer(sample_interval, "sample_interval")
    backend = dynamics.loop_backend if backend is None else backend
    if backend not in ("auto", "native", "python"):
        raise ValueError("loop backend must be auto/native/python")
    dynamics._check_parameters()
    dynamics.integrator._check(state.q, state.p)
    dynamics._check_fixed(state.q, state.p)
    if getattr(dynamics, "plan", None) is not None and dynamics.plan.active:
        return _propagate_composed(dynamics, state, steps, bias=bias, observe=observe,
                                   sample_interval=stride, record_centroids=record_centroids,
                                   backend=backend, fragment_data=fragment_data)
    offsets = np.arange(stride, steps + 1, stride, dtype=np.int64)
    if not len(offsets) or offsets[-1] != steps:
        offsets = np.append(offsets, steps)
    rows, n = len(offsets), len(dynamics.masses)
    dimension = 0 if observe is None else _integer(observe.dimension, "CV dimension")
    es = np.empty(rows, dtype=float)
    cs = np.empty((rows, n, 3), dtype=float) if record_centroids else None
    vs = np.empty((rows, dimension), dtype=float) if observe is not None else None
    reason = None
    binding = None
    if backend != "python":
        try:
            _check_dynamics_methods(dynamics)
            if dynamics.integrator._native is None or not hasattr(dynamics.integrator._native, "run_block"):
                raise NativeUnavailableError(dynamics.integrator.native_fallback_reason or "fused extension unavailable or native=False")
            factory = getattr(dynamics.potential, "native_binding", None)
            if factory is None:
                raise NativeUnavailableError("PES has no explicit native binding")
            binding = _atomic_binding(resolve_native_binding(dynamics.potential, n))
            memo = {}
            history_api = getattr(dynamics.integrator._native, "NATIVE_HISTORY_BIAS_API", 0)
            spec = {"observers": [] if observe is None else _cvs(observe, n, memo),
                    "biases": _biases(bias, n, dynamics.masses, dynamics.beta, history_api=history_api, memo=memo),
                    "fragments": [{"atoms": ix.tolist(), "reference": ref.tolist()}
                                  for ix, _m, _total, ref in fragment_data],
                    "beta": float(dynamics.beta),
                    "time": float(state.time)}
            from .block_propagation import stateless_provider as _stateless_provider
            # Endpoint-force reuse is bitwise identical for a deterministic
            # provider; an older extension ignores this optional field.
            spec["reuse_forces"] = bool(not fragment_data and _stateless_provider(dynamics))
            spec.update(fixed_descriptor(dynamics))
        except NativeUnavailableError as exc:
            if backend == "native":
                raise
            reason = str(exc)
            binding = None
    else:
        reason = "explicit Python loop backend"
    initial_step = state.step
    if binding is not None:
        q, p = state.q.copy(), state.p.copy()
        with binding.acquire() as capsule, dynamics.integrator._lock:
            initial, minimum, maximum, clock = dynamics.integrator._native.run_block(
                dynamics.integrator._context, capsule, q, p, steps, stride, es, cs, vs, spec
            )
        state.q[:] = q; state.p[:] = p
        state.step += steps; state.time = clock
        used = "native"
    else:
        trial = state.copy()
        initial = dynamics.energy(trial, bias)
        minimum, maximum = np.inf, -np.inf
        sample = 0
        for i in range(1, steps + 1):
            if fragment_data:
                dynamics._propagate(trial, bias, fragment_data)
            else:
                dynamics.step(trial, bias)
            e = dynamics.energy(trial, bias)
            if not np.isfinite(e):
                raise FloatingPointError("nonfinite ring-polymer energy")
            minimum, maximum = min(minimum, e), max(maximum, e)
            if i == offsets[sample]:
                es[sample] = e
                if cs is not None:
                    cs[sample] = trial.q.mean(axis=0)
                if vs is not None:
                    value = np.asarray(observe.value(trial.q), dtype=float)
                    if value.shape != (dimension,) or not np.isfinite(value).all():
                        raise ValueError("CV returned invalid observation")
                    vs[sample] = value
                sample += 1
        state.q[:] = trial.q; state.p[:] = trial.p
        state.step, state.time = trial.step, trial.time
        used = "python"
    dynamics.propagation_stats[used + "_steps"] += steps
    if reason:
        reasons = dynamics.propagation_stats["fallback_reasons"]
        reasons[reason] = reasons.get(reason, 0) + steps
    return PropagationResult(initial_step + offsets, es, cs, vs, float(initial),
                             float(minimum), float(maximum), used, reason)


_COMPOSED_NATIVE_BUFFER_BYTES = 256 * 1024**2


def _propagate_composed(dynamics, state, steps, *, bias, observe,
                        sample_interval, record_centroids, backend, fragment_data):
    """Lower a common operator plan to a block or to per-step callbacks.

    The enclosing propagate() owns whole-block bath/RNG rollback. Nuclear
    state is committed here only after every requested observation succeeds.
    """
    from .plan import _state_clock
    start_step, clock = _state_clock(state.step, state.time)
    component = dynamics._composition
    offsets = np.arange(sample_interval, steps + 1, sample_interval, dtype=np.int64)
    if not len(offsets) or offsets[-1] != steps:
        offsets = np.append(offsets, steps)
    rows, natoms = len(offsets), len(dynamics.masses)
    dimension = 0 if observe is None else _integer(observe.dimension, "CV dimension")
    if rows * (1 + 3 * natoms * bool(record_centroids) + dimension) * 8 > 256 * 1024**2:
        raise ValueError("block observation buffers exceed 256 MiB; shorten the block")
    energies = np.empty(rows)
    centroids = np.empty((rows, natoms, 3)) if record_centroids else None
    values = np.empty((rows, dimension)) if observe is not None else None
    if backend == "native" and observe is not None:
        raise NativeUnavailableError("composed native blocks require Python scheduling for CV observations")
    engine = component._prepare_native(state, bias, fragment_data, backend)
    minimum, maximum = np.inf, -np.inf
    if engine is not None and observe is None:
        # Energy extrema inspect every endpoint. Request only the public
        # positions, never unused momenta/radii; older extensions retain the
        # original observer. Bound temporary records independently of the
        # requested result size and the caller's block_steps setting.
        from .native_ensemble import _COLUMNS
        positions_only = getattr(engine._native, "COMMON_POSITION_OBSERVATIONS_API", 0) >= 1
        native_row_bytes = (len(_COLUMNS) + (3 * natoms * bool(record_centroids)
                                          if positions_only else 7 * natoms)) * 8
        native_chunk_limit = _COMPOSED_NATIVE_BUFFER_BYTES // native_row_bytes
        if not native_chunk_limit:
            raise ValueError("one native observation exceeds the block buffer budget")
        initial = engine._initial_energy(state.q, state.p, dynamics.masses, dynamics.beta)
        if not np.isfinite(initial):
            raise FloatingPointError("nonfinite ring-polymer energy")
        completed, row = 0, 0
        used = "native"
        while completed < steps:
            count = min(steps - completed, dynamics.block_steps, native_chunk_limit)
            # Request the common nuclear observations, not NativeEnsemble's
            # thermal estimators. This API owns whole-block rollback, so the
            # native call needs one snapshot, not a snapshot before each step.
            result = engine.run_prefix(count, record_energy=True, check_energy=True,
                                       record_centroids=record_centroids if positions_only else True,
                                       record_moments=not positions_only, _positions_only=positions_only,
                                       _outer_transaction=True, _atomic=True)
            if result["error"] is not None:
                raise RuntimeError(result["error"])
            column = result["columns"].index("ring_polymer_hamiltonian")
            samples = result["samples"][:, column]
            minimum, maximum = min(minimum, float(samples.min())), max(maximum, float(samples.max()))
            last = np.searchsorted(offsets, completed + count, side="right")
            selected = offsets[row:last] - completed - 1
            energies[row:last] = samples[selected]
            if centroids is not None:
                centroids[row:last] = result["centroids"][selected]
            # Match repeated accepted-step clock addition, including a caller's
            # nonzero time origin, without a Python propagation loop.
            clock = float(np.add.accumulate(np.r_[clock, np.full(count, dynamics.dt)])[-1])
            if not np.isfinite(clock):
                raise FloatingPointError("nonfinite integration clock")
            row, completed = last, completed + count
            if result.get("python_step_callbacks", 0):
                used = "python"
        final = engine._physical_state()
        component._native_state = final
        final_q, final_p = final["q"], final["p"]
        final_step, final_time = start_step + steps, clock
        if dynamics._initial_cell is not None:
            dynamics.cell = final["cell"].copy()
    else:
        trial = state.copy()
        initial = dynamics.energy(trial, bias)
        if not np.isfinite(initial):
            raise FloatingPointError("nonfinite ring-polymer energy")
        cache, row = {}, 0
        for i in range(1, steps + 1):
            component.step(trial, bias, fragment_data, cache=cache, backend=backend)
            energy = dynamics.energy(trial, bias)
            if not np.isfinite(energy):
                raise FloatingPointError("nonfinite ring-polymer energy")
            minimum, maximum = min(minimum, energy), max(maximum, energy)
            if i == offsets[row]:
                energies[row] = energy
                if centroids is not None:
                    centroids[row] = trial.q.mean(axis=0)
                if values is not None:
                    value = np.asarray(observe.value(trial.q), dtype=float)
                    if value.shape != (dimension,) or not np.isfinite(value).all():
                        raise ValueError("CV returned invalid observation")
                    values[row] = value
                row += 1
        used = "python"
        final_q, final_p, final_step, final_time = trial.q, trial.p, trial.step, trial.time
    state.q[:], state.p[:] = final_q, final_p
    state.step, state.time = final_step, final_time
    dynamics.last_step_backend = used
    dynamics.propagation_stats[used + "_steps"] += steps
    reason = None if used == "native" else "composed Python force/operator scheduling"
    if reason:
        reasons = dynamics.propagation_stats["fallback_reasons"]
        reasons[reason] = reasons.get(reason, 0) + steps
    return PropagationResult(start_step + offsets, energies, centroids, values,
                             float(initial), float(minimum), float(maximum), used, reason)


from .plan import loop_options  # noqa: F401


def _check_native_support(dynamics, *, bias=None, observe=None):
    if getattr(dynamics, "plan", None) is not None and dynamics.plan.active:
        component = dynamics._composition
        component.validate_binding()
        if (observe is not None or not dynamics.native
                or not component._can_native(bias, ()) or not component._has_native_binding()):
            raise NativeUnavailableError("requested operators/observations require Python scheduling")
        return
    _check_dynamics_methods(dynamics)
    if dynamics.integrator._native is None or not hasattr(dynamics.integrator._native, "run_block"):
        raise NativeUnavailableError(
            dynamics.integrator.native_fallback_reason or "fused extension unavailable or native=False"
        )
    if getattr(dynamics.potential, "native_binding", None) is None:
        raise NativeUnavailableError("PES has no explicit stateless native binding")
    _atomic_binding(resolve_native_binding(dynamics.potential, len(dynamics.masses)))
    n = len(dynamics.masses)
    history_api = getattr(dynamics.integrator._native, "NATIVE_HISTORY_BIAS_API", 0)
    memo = {}
    _biases(bias, n, dynamics.masses, dynamics.beta, history_api=history_api, memo=memo)
    if observe is not None:
        _cvs(observe, n, memo)


def native_supported(dynamics, *, bias=None, observe=None):
    if dynamics.loop_backend == "python":
        return False
    try:
        _check_native_support(dynamics, bias=bias, observe=observe)
    except NativeUnavailableError:
        if dynamics.loop_backend == "native":
            raise
        return False
    return True


def native_support_reason(dynamics, *, bias=None, observe=None):
    """Return the first reason a dynamics object cannot use fused native steps.

    This is deliberately a read-only companion to :func:`native_supported`
    for validation and diagnostics.  It does not evaluate a PES or mutate a
    dynamics object.  ``None`` means the requested combination is native
    capable; an explicit Python backend reports its selection as a reason.
    """
    if dynamics.loop_backend == "python":
        return "explicit Python loop backend"
    try:
        _check_native_support(dynamics, bias=bias, observe=observe)
    except NativeUnavailableError as exc:
        return str(exc)
    return None


from ..core.provenance import scientific_config  # noqa: F401


# The valid-prefix API is additive; propagate() retains whole-block rollback.
from .block_propagation import BlockResult, PropagationError, propagate_block  # noqa: F401
