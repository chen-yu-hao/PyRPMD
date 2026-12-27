"""Transactional native PILE-L/TRPMD sampling blocks.

The native entry point receives NumPy-generated noise and therefore never owns
or advances a random-number generator. This preserves the historical
one-step ``Dynamics.sample_step`` random stream.
"""
from __future__ import annotations

import copy
import numbers

import numpy as np

from ..core.errors import NativeUnavailableError, NotNative
from .block_propagation import (
    BlockResult,
    PropagationError,
    bias_descriptors,
    cv_descriptors,
    endpoint_force as _endpoint_force,
    pure_bias as _pure_bias,
    stateless_provider as _stateless_provider,
)
from .plan import original_methods as _original_methods
from ..potentials.native import descriptor_binding
from ..potentials.native import resolve_native_binding
# Shared pre-drawn noise budget (R6), defined once by the momentum-refresh planner.
from .momentum_refresh import MAX_PREDRAWN_BYTES


MAX_SAMPLING_STEPS = 4096


def _mask(observe, steps):
    if observe is None:
        return np.ones(steps, dtype=np.uint8)
    values = np.asarray(observe)
    if (values.shape != (steps,) or values.dtype.kind not in "bui"
            or np.any((values != 0) & (values != 1))):
        raise ValueError("observe must be a boolean/binary mask with length steps")
    return np.array(values, dtype=np.uint8, order="C", copy=True)


def _sampling_parameters(dynamics, thermostat, gamma_centroid, friction_scale, method):
    if thermostat not in ("pile-l", "trpmd"):
        raise ValueError("thermostat must be pile-l or trpmd")
    if (isinstance(friction_scale, (bool, np.bool_))
            or not isinstance(friction_scale, numbers.Real)
            or not np.isfinite(friction_scale) or friction_scale < 0):
        raise ValueError("friction_scale must be a finite nonnegative number")
    friction_scale = float(friction_scale)
    if thermostat == "pile-l" and friction_scale != 1.0:
        raise ValueError("friction_scale is a TRPMD option; PILE-L retains gamma_k=2*omega_k")
    if gamma_centroid is None:
        gamma_centroid = 0.0 if thermostat == "trpmd" else 1.0
    if (isinstance(gamma_centroid, (bool, np.bool_))
            or not isinstance(gamma_centroid, numbers.Real)
            or not np.isfinite(gamma_centroid)):
        raise ValueError("gamma_centroid must be a finite real number")
    gamma_centroid = float(gamma_centroid)
    if thermostat == "trpmd" and gamma_centroid != 0.0:
        raise ValueError("TRPMD requires gamma_centroid=0")
    if thermostat == "pile-l" and gamma_centroid <= 0:
        raise ValueError("gamma_centroid must be positive")
    if dynamics.dt <= 0:
        raise ValueError("thermostatted sampling requires positive dt")
    expected = {"cayley-bcb": "bcocb", "normal-mode-bab": "baoab"}.get(
        dynamics.integrator_name)
    if expected is None:
        raise ValueError("velocity-verlet sampling uses Andersen; BCOCB/BAOAB require their matching integrator")
    selected = expected if method is None else str(method).lower()
    if selected not in ("bcocb", "baoab"):
        raise ValueError("sampling method must be bcocb or baoab")
    if selected != expected and method is not None:
        raise ValueError("sampling method must match the configured Cayley integrator")
    return gamma_centroid, friction_scale, selected


def _eligibility(dynamics, bias, cv):
    """Return native objects without consuming RNG or changing state."""
    from .plan import (CayleyIntegrator,
                       PILE_INTEGRATOR_METHODS as _PILE_INTEGRATOR_METHODS)

    if dynamics.loop_backend == "python":
        raise NativeUnavailableError("explicit Python loop backend")
    if getattr(dynamics, "bond_constraints", ()):
        raise NativeUnavailableError("bond constraints require the Python sampling loop")
    if getattr(dynamics, "plan", None) is not None and dynamics.plan.active:
        raise NativeUnavailableError("configured operators require the Python sampling loop")
    if getattr(dynamics.plan, "sampling_integrator", None) is not None:
        raise NativeUnavailableError("composed sampling integrators require the Python path")
    dyn_cls = getattr(type(dynamics), "_IS_STANDARD_DYNAMICS_CLS", None)
    if dyn_cls is None or type(dynamics) is not dyn_cls:
        raise NativeUnavailableError("custom Dynamics methods require the Python path")
    kernel = dynamics.integrator
    if type(kernel) is not CayleyIntegrator:
        raise NativeUnavailableError("custom integrators require the Python path")
    _PILE_DYNAMICS_METHODS = type(dynamics)._PILE_DYNAMICS_METHODS
    _BLOCK_DYNAMICS_METHODS = type(dynamics)._BLOCK_DYNAMICS_METHODS
    _SAMPLING_STEP_METHODS = type(dynamics)._SAMPLING_STEP_METHODS
    if not all(name not in dynamics.__dict__ and getattr(dyn_cls, name, None) is original
               for name, original in _PILE_DYNAMICS_METHODS.items()):
        raise NativeUnavailableError("custom sampling methods require the Python path")
    if not _original_methods(dynamics, _SAMPLING_STEP_METHODS):
        raise NativeUnavailableError("custom sampling step methods require the Python path")
    if ("energy" in dynamics.__dict__
            or getattr(dyn_cls, "energy", None) is not _BLOCK_DYNAMICS_METHODS["energy"]):
        raise NativeUnavailableError("custom energy method requires the Python path")
    if not all(name not in kernel.__dict__ and getattr(CayleyIntegrator, name, None) is original
               for name, original in _PILE_INTEGRATOR_METHODS.items()):
        raise NativeUnavailableError("custom sampling integrator methods require the Python path")
    if not kernel._supports_native_sampling_size:
        raise NativeUnavailableError("native sampling requires P<=8, a power-of-two ring or a supported mixed-radix FFT")
    if dynamics.native is not True:
        raise NativeUnavailableError("compiled native sampling was not requested")
    native = getattr(kernel, "_native", None)
    if native is None or not hasattr(native, "advance_sampling"):
        raise NativeUnavailableError("compiled sampling block extension is unavailable")
    if getattr(native, "SAMPLING_BLOCK_API", 0) < 1:
        raise NativeUnavailableError("installed native extension lacks sampling block support; rebuild it")
    factory = getattr(dynamics.potential, "native_binding", None)
    if not callable(factory):
        raise NativeUnavailableError("PES has no explicit native binding")
    binding = descriptor_binding(resolve_native_binding(dynamics.potential, len(dynamics.masses)))
    # Descriptor lowering rejects Python callbacks before any random draw.
    memo = {}
    bias_specs = bias_descriptors(bias, dynamics, memo)
    cv_specs = [] if cv is None else cv_descriptors(cv, len(dynamics.masses), memo)
    return kernel, bias_specs, cv_specs, binding


def _result(start_step, requested, completed, backend, reason, records,
            mask, nd, ncv, error, step_energies):
    records = np.asarray(records, dtype=float)
    written = records.shape[0]
    if written:
        steps = start_step + np.flatnonzero(mask[:completed]) + 1
        times = records[:, 0].copy()
        energies = records[:, 1].copy()
        centroids = records[:, 2:2 + nd].reshape(written, nd // 3, 3).copy()
        momenta = records[:, 2 + nd:2 + 2 * nd].reshape(written, nd // 3, 3).copy()
        values = records[:, 2 + 2 * nd:].reshape(written, ncv).copy()
    else:
        steps = np.empty(0, dtype=np.int64)
        times = np.empty(0, dtype=float)
        energies = np.empty(0, dtype=float)
        centroids = np.empty((0, nd // 3, 3), dtype=float)
        momenta = np.empty((0, nd // 3, 3), dtype=float)
        values = np.empty((0, ncv), dtype=float)
    return BlockResult(
        requested, completed, backend, reason, steps, times, energies,
        centroids, momenta, values, None, None, error,
        step_energies=None if step_energies is None else np.asarray(step_energies)[:completed],
    )


def _draw_noise(dynamics, shape, scale):
    noise = dynamics.rng.normal(size=shape)
    noise *= scale
    if len(dynamics._fixed_indices):
        noise[:, dynamics._fixed_indices, :] = 0.0
    return np.ascontiguousarray(noise, dtype=np.float64)


def _draw_noise_block(dynamics, shape, scale, count):
    """Draw ``count`` scaled real-mode noise frames in exact per-step stream order."""
    if count <= 0:
        return np.empty((0, *shape), dtype=np.float64)
    if isinstance(dynamics.rng, np.random.Generator):
        # NumPy Generator.normal fills sequentially via Ziggurat with no
        # cross-call Box-Muller buffer, so one bulk call is bit-identical to
        # ``count`` per-step calls while avoiding Python loop overhead.
        noise = dynamics.rng.normal(size=(count, *shape))
        noise *= scale
        if len(dynamics._fixed_indices):
            noise[:, :, dynamics._fixed_indices, :] = 0.0
        return np.ascontiguousarray(noise, dtype=np.float64)
    noise = np.empty((count, *shape), dtype=np.float64)
    for j in range(count):
        noise[j] = _draw_noise(dynamics, shape, scale)
    return noise


def _redraw(dynamics, shape, scale, count):
    if count <= 0:
        return
    if isinstance(dynamics.rng, np.random.Generator):
        dynamics.rng.normal(size=(count, *shape))
        return
    for _ in range(count):
        _draw_noise(dynamics, shape, scale)


def _fast_python_sampling_supported(dynamics, bias):
    """Whether the Python sampling block can reuse endpoint force/energy safely."""
    from .plan import (
        BLOCK_INTEGRATOR_METHODS as _BLOCK_INTEGRATOR_METHODS,
        CayleyIntegrator,
        PILE_INTEGRATOR_METHODS as _PILE_INTEGRATOR_METHODS,
    )

    dyn_cls = getattr(type(dynamics), "_IS_STANDARD_DYNAMICS_CLS", None)
    if (dyn_cls is None or type(dynamics) is not dyn_cls
            or getattr(dynamics, "bond_constraints", ())
            or (getattr(dynamics, "plan", None) is not None and dynamics.plan.active)
            or getattr(dynamics.plan, "sampling_integrator", None) is not None
            or getattr(dynamics, "force_splitting", None) is not None
            or getattr(dynamics, "_sampling_compositions", None)):
        return False
    kernel = dynamics.integrator
    if type(kernel) is not CayleyIntegrator:
        return False
    _BLOCK_DYNAMICS_METHODS = type(dynamics)._BLOCK_DYNAMICS_METHODS
    _PILE_DYNAMICS_METHODS = type(dynamics)._PILE_DYNAMICS_METHODS
    _SAMPLING_STEP_METHODS = type(dynamics)._SAMPLING_STEP_METHODS
    if (not _original_methods(dynamics, _BLOCK_DYNAMICS_METHODS)
            or not _original_methods(dynamics, _PILE_DYNAMICS_METHODS)
            or not _original_methods(dynamics, _SAMPLING_STEP_METHODS)
            or not _original_methods(kernel, _BLOCK_INTEGRATOR_METHODS)
            or not _original_methods(kernel, _PILE_INTEGRATOR_METHODS)):
        return False
    if bias is not None and not _pure_bias(bias):
        return False
    return _stateless_provider(dynamics)


def _ring_energy_from_potential(dynamics, q, p, potential_energy, bias_energy=None):
    """Match Dynamics.energy() reduction order without re-evaluating the PES."""
    energy = float(potential_energy)
    energy += float(np.sum(p * p / (2 * dynamics.masses[None, :, None])))
    dq = q - np.roll(q, -1, axis=0)
    energy += float(
        0.5
        * (dynamics.nbeads / dynamics.beta) ** 2
        * np.sum(dynamics.masses[None, :, None] * dq * dq)
    )
    if bias_energy is not None:
        energy += float(bias_energy)
    return energy


def _exact_ring_energies(dynamics, energy_states, energy_potentials, count, has_bias):
    """Reconstruct total energies in exact Dynamics.energy() NumPy order without PES calls."""
    if count <= 0:
        return np.empty(0, dtype=np.float64)
    nbeads = dynamics.nbeads
    out = np.empty(count, dtype=np.float64)
    for idx in range(count):
        pot_sum = float(np.sum(np.ascontiguousarray(energy_potentials[idx, :nbeads], dtype=np.float64)))
        bias_val = float(energy_potentials[idx, nbeads]) if has_bias else None
        out[idx] = _ring_energy_from_potential(
            dynamics, energy_states[idx, 0], energy_states[idx, 1], pot_sum, bias_val
        )
    return out


def _python_sampling_block(dynamics, state, steps, *, thermostat, method,
                           gamma_centroid, friction_scale, bias, cv, mask,
                           record_energy, check_energy, record_step_energies,
                           reuse_forces, reason, raise_on_error,
                           endpoint_potential=None):
    start_step = state.step
    nd = 3 * len(dynamics.masses)
    ncv = 0 if cv is None else int(cv.dimension)
    records = []
    step_energies = np.full(steps, np.nan) if record_step_energies else None
    completed = 0
    error = None

    if _fast_python_sampling_supported(dynamics, bias):
        kernel = dynamics.integrator
        P = dynamics.nbeads
        dt = dynamics.dt
        h = 0.5 * dt
        stochastic = not (thermostat == "trpmd" and (P == 1 or friction_scale == 0.0))
        fused_sampler = (
            stochastic and dynamics.loop_backend == "auto"
            and hasattr(kernel._native, "sample_free")
            and kernel._supports_native_sampling_size
        )
        if fused_sampler:
            decay, amplitude, scale, fixed = dynamics._pile_coefficients(
                kernel, gamma_centroid, friction_scale)
        elif stochastic:
            if dynamics._cached_normal_modes is None:
                j = np.arange(P)
                rows = [np.ones(P) / np.sqrt(P)]
                freq = [0.0]
                for k in range(1, (P + 1) // 2):
                    rows.extend([
                        np.sqrt(2 / P) * np.cos(2 * np.pi * k * j / P),
                        np.sqrt(2 / P) * np.sin(2 * np.pi * k * j / P),
                    ])
                    freq.extend([2 * P / dynamics.beta * np.sin(np.pi * k / P)] * 2)
                if P % 2 == 0:
                    rows.append((-1.0) ** j / np.sqrt(P))
                    freq.append(2 * P / dynamics.beta)
                dynamics._cached_normal_modes = (np.asarray(rows), np.asarray(freq))
            C, freq = dynamics._cached_normal_modes
            gamma = (2 * friction_scale) * np.asarray(freq)
            gamma[0] = gamma_centroid
            c_decay = np.exp(-gamma * dt)
            c_col = c_decay[:, None, None]
            noise_amp = np.sqrt(1 - c_decay * c_decay)[:, None, None]
            py_scale = np.sqrt(dynamics.masses[None, :, None] * P / dynamics.beta)

        force = np.empty_like(state.q)
        trial_q = np.empty_like(state.q)
        trial_p = np.empty_like(state.p)
        force_valid = False
        pot_e = np.nan
        bias_e = None
        noise_scale = scale if fused_sampler else (py_scale if stochastic else None)
        bytes_per_step = int(np.prod(state.p.shape, dtype=np.int64)) * 8
        use_bulk_noise = (stochastic and isinstance(dynamics.rng, np.random.Generator)
                          and bytes_per_step > 0 and steps * bytes_per_step <= MAX_PREDRAWN_BYTES)
        bulk_rng0 = dynamics.rng.bit_generator.state if use_bulk_noise else None
        bulk_noise = (_draw_noise_block(dynamics, state.p.shape, noise_scale, steps)
                      if use_bulk_noise else None)
        for index in range(steps):
            rng0 = None if (not stochastic or use_bulk_noise) else (
                dynamics.rng.bit_generator.state if isinstance(dynamics.rng, np.random.Generator)
                else copy.deepcopy(dynamics.rng.bit_generator.state)
            )
            np.copyto(trial_q, state.q)
            np.copyto(trial_p, state.p)
            step0, time0 = state.step, state.time
            try:
                next_time = time0 + dt
                if not np.isfinite(next_time):
                    raise FloatingPointError("nonfinite integration clock")
                if not force_valid:
                    pot_e, bias_e = _endpoint_force(dynamics, trial_q, force, bias)
                if check_energy and index == 0:
                    initial = _ring_energy_from_potential(
                        dynamics, trial_q, trial_p, pot_e, bias_e)
                    if not np.isfinite(initial):
                        raise FloatingPointError("nonfinite total ring energy")
                kernel.kick(trial_p, force, h)
                if not stochastic:
                    dynamics._project_fixed(trial_q, trial_p)
                    kernel.free_step(trial_q, trial_p)
                    dynamics._project_fixed(trial_q, trial_p)
                elif fused_sampler:
                    noise = bulk_noise[index] if use_bulk_noise else _draw_noise(dynamics, trial_p.shape, scale)
                    with kernel._lock:
                        kernel._native.sample_free(
                            kernel._context, trial_q, trial_p, noise, decay, amplitude, fixed)
                    dynamics._project_fixed(trial_q, trial_p)
                else:
                    kernel.half_step(trial_q, trial_p)
                    dynamics._project_fixed(trial_q, trial_p)
                    pk = np.einsum("kb,bac->kac", C, trial_p)
                    noise = bulk_noise[index] if use_bulk_noise else _draw_noise(dynamics, trial_p.shape, py_scale)
                    pk = c_col * pk + noise_amp * noise
                    trial_p[:] = np.einsum("kb,kac->bac", C, pk)
                    dynamics._project_fixed(trial_q, trial_p)
                    kernel.half_step(trial_q, trial_p)
                    dynamics._project_fixed(trial_q, trial_p)
                pot_e, bias_e = _endpoint_force(dynamics, trial_q, force, bias)
                kernel.kick(trial_p, force, h)
                dynamics._project_fixed(trial_q, trial_p)
                if not np.isfinite(trial_q).all() or not np.isfinite(trial_p).all():
                    raise FloatingPointError("nonfinite integration state")
                need_energy = bool(check_energy or record_step_energies
                                   or (record_energy and mask[index]))
                energy = np.nan
                if need_energy:
                    energy = _ring_energy_from_potential(
                        dynamics, trial_q, trial_p, pot_e, bias_e)
                    if not np.isfinite(energy):
                        raise FloatingPointError("nonfinite total ring energy")
                if mask[index]:
                    center = trial_q.mean(axis=0)
                    momentum = trial_p.mean(axis=0)
                    value = np.empty(ncv, dtype=float)
                    if cv is not None:
                        value[:] = np.asarray(cv.value(trial_q), dtype=float)
                        if value.shape != (ncv,) or not np.isfinite(value).all():
                            raise ValueError("CV returned invalid observation")
                np.copyto(state.q, trial_q)
                np.copyto(state.p, trial_p)
                state.step, state.time = step0 + 1, next_time
                if step_energies is not None:
                    step_energies[index] = energy
                if mask[index]:
                    records.append(np.r_[state.time, energy, center.ravel(), momentum.ravel(), value])
                if endpoint_potential is not None:
                    endpoint_potential["potential"] = float(pot_e)
                    endpoint_potential["bias"] = 0.0 if bias_e is None else float(bias_e)
                completed += 1
                force_valid = bool(reuse_forces)
            except Exception as exc:
                if use_bulk_noise:
                    dynamics.rng.bit_generator.state = bulk_rng0
                    _redraw(dynamics, state.p.shape, noise_scale, completed)
                elif rng0 is not None:
                    dynamics.rng.bit_generator.state = rng0
                if endpoint_potential is not None:
                    endpoint_potential["exception"] = exc
                error = f"{type(exc).__name__}: {exc}"
                break
    else:
        if check_energy:
            try:
                initial = dynamics.energy(state, bias)
                if not np.isfinite(initial):
                    raise FloatingPointError("nonfinite total ring energy")
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        for index in range(steps if error is None else 0):
            q0, p0 = state.q.copy(), state.p.copy()
            step0, time0 = state.step, state.time
            rng0 = copy.deepcopy(dynamics.rng.bit_generator.state)
            try:
                if thermostat == "trpmd":
                    dynamics.trpmd_step(state, bias, friction_scale=friction_scale, method=method)
                else:
                    dynamics.sample_step(state, bias, method=method,
                                         gamma_centroid=gamma_centroid,
                                         thermostat="pile-l")
                need_energy = bool(check_energy or record_step_energies
                                   or (record_energy and mask[index]))
                energy = np.nan
                if need_energy:
                    energy = float(dynamics.energy(state, bias))
                    if not np.isfinite(energy):
                        raise FloatingPointError("nonfinite total ring energy")
                    if step_energies is not None:
                        step_energies[index] = energy
                if mask[index]:
                    center = state.q.mean(axis=0)
                    momentum = state.p.mean(axis=0)
                    value = np.empty(ncv, dtype=float)
                    if cv is not None:
                        value[:] = np.asarray(cv.value(state.q), dtype=float)
                        if value.shape != (ncv,) or not np.isfinite(value).all():
                            raise ValueError("CV returned invalid observation")
                    records.append(np.r_[state.time, energy, center.ravel(), momentum.ravel(), value])
                completed += 1
            except Exception as exc:
                state.q[:], state.p[:] = q0, p0
                state.step, state.time = step0, time0
                dynamics.rng.bit_generator.state = rng0
                if endpoint_potential is not None:
                    endpoint_potential["exception"] = exc
                error = f"{type(exc).__name__}: {exc}"
                break
    dynamics.last_step_backend = "python"
    dynamics.propagation_stats["python_steps"] += completed
    reasons = dynamics.propagation_stats["fallback_reasons"]
    reasons[reason] = reasons.get(reason, 0) + completed
    width = 2 + 2 * nd + ncv
    array = np.asarray(records, dtype=float).reshape(-1, width)
    result = _result(start_step, steps, completed, "python", reason, array,
                     mask, nd, ncv, error, step_energies)
    if error and raise_on_error:
        raise PropagationError(result)
    return result


def propagate_sampling_block(
    dynamics, state, steps, *, thermostat="pile-l", method=None,
    gamma_centroid=None, friction_scale=1.0, bias=None, cv=None, observe=None,
    record_energy=True, check_energy=False, record_step_energies=False,
    reuse_forces=None, raise_on_error=True, _endpoint_potential=None,
):
    """Advance PILE-L or TRPMD in a transactional native sampling block."""
    if (isinstance(steps, (bool, np.bool_))
            or not isinstance(steps, (int, np.integer))
            or not 0 <= steps <= MAX_SAMPLING_STEPS):
        raise ValueError("steps must be an integer in [0, 4096]")
    steps = int(steps)
    for value, name in ((record_energy, "record_energy"),
                        (check_energy, "check_energy"),
                        (record_step_energies, "record_step_energies"),
                        (raise_on_error, "raise_on_error")):
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} must be boolean")
    if reuse_forces is not None and not isinstance(reuse_forces, (bool, np.bool_)):
        raise ValueError("reuse_forces must be boolean or None")
    if reuse_forces is None:
        reuse_forces = _stateless_provider(dynamics)
    gamma_centroid, friction_scale, selected = _sampling_parameters(
        dynamics, thermostat, gamma_centroid, friction_scale, method)
    mask = _mask(observe, steps)
    if cv is not None and (isinstance(cv.dimension, (bool, np.bool_))
                           or not isinstance(cv.dimension, numbers.Integral)
                           or cv.dimension < 1):
        raise ValueError("observation dimension must be a positive integer")
    ncv = 0 if cv is None else int(cv.dimension)
    dynamics._check_parameters()
    dynamics.integrator._check(state.q, state.p)
    dynamics._check_fixed(state.q, state.p)
    start_step = state.step
    nd = 3 * len(dynamics.masses)
    empty = np.empty((0, 2 + 2 * nd + ncv), dtype=float)
    if steps == 0:
        return _result(start_step, 0, 0, "native", None, empty, mask, nd, ncv, None, None)

    reason = None
    if thermostat == "trpmd" and (dynamics.nbeads == 1 or friction_scale == 0.0):
        native_plan = None
        reason = "TRPMD has no stochastic ring modes"
    else:
        try:
            native_plan = _eligibility(dynamics, bias, cv)
        except (NativeUnavailableError, NotNative) as exc:
            native_plan = None
            reason = str(exc)
            if dynamics.loop_backend == "native":
                raise RuntimeError("native sampling block required but unsupported: " + reason) from exc
    if native_plan is None:
        return _python_sampling_block(
            dynamics, state, steps, thermostat=thermostat, method=selected,
            gamma_centroid=gamma_centroid, friction_scale=friction_scale,
            bias=bias, cv=cv, mask=mask, record_energy=bool(record_energy),
            check_energy=bool(check_energy),
            record_step_energies=bool(record_step_energies),
            reuse_forces=bool(reuse_forces) if reuse_forces is not None else False,
            reason=reason or "Python sampling fallback", raise_on_error=bool(raise_on_error),
            endpoint_potential=_endpoint_potential,
        )

    kernel, bias_specs, cv_specs, binding = native_plan
    decay, amplitude, scale, fixed = dynamics._pile_coefficients(
        kernel, gamma_centroid, friction_scale)
    bytes_per_step = int(np.prod(state.p.shape, dtype=np.int64)) * 8
    if bytes_per_step <= 0:
        raise ValueError("invalid sampling state size")
    width = 2 + 2 * nd + ncv
    # Reconstruct requested total energies in Python from C++-captured endpoint
    # (q, p, pes.energies, bias_energy) using NumPy's exact host-ISA reduction
    # order, guaranteeing bitwise parity with Dynamics.energy() across CPUs
    # (AVX2/AVX-512/NEON) while performing zero extra PES or bias evaluations.
    need_exact_energy = bool(record_step_energies or (record_energy and mask.any()))
    energy_bytes_per_step = (2 * bytes_per_step + (dynamics.nbeads + 1) * 8) if need_exact_energy else 0
    total_bytes_per_step = (bytes_per_step + width * 8
                            + (8 if record_step_energies else 0)
                            + energy_bytes_per_step)
    if total_bytes_per_step > 256 * 1024**2:
        raise ValueError("sampling block buffers exceed 256 MiB; shorten the block or observations")
    chunk_limit = max(1, min(steps, MAX_PREDRAWN_BYTES // bytes_per_step,
                             (256 * 1024**2) // total_bytes_per_step))
    records = []
    all_step_energies = np.full(steps, np.nan) if record_step_energies else None
    completed_total = 0
    error = None
    while completed_total < steps:
        chunk = min(chunk_limit, steps - completed_total)
        chunk_mask = np.ascontiguousarray(mask[completed_total:completed_total + chunk], dtype=np.uint8)
        rows = int(chunk_mask.sum())
        rng0 = (dynamics.rng.bit_generator.state
                if isinstance(dynamics.rng, np.random.Generator)
                else copy.deepcopy(dynamics.rng.bit_generator.state))
        q0, p0 = state.q.copy(), state.p.copy()
        time0 = float(state.time)
        noise_block = _draw_noise_block(dynamics, state.p.shape, scale, chunk)
        block_records = np.full((rows, width), np.nan, dtype=np.float64)
        block_step_energies = np.full(chunk, np.nan, dtype=np.float64) if record_step_energies else None
        energy_rows = chunk if record_step_energies else (rows if record_energy else 0)
        energy_states = (np.empty((energy_rows, 2, *state.q.shape), dtype=np.float64)
                         if energy_rows > 0 else None)
        energy_potentials = (np.empty((energy_rows, dynamics.nbeads + 1), dtype=np.float64)
                             if energy_rows > 0 else None)
        final_pot = (np.full(2, np.nan, dtype=np.float64)
                     if _endpoint_potential is not None else None)
        spec = {
            "beta": float(dynamics.beta), "time": float(state.time),
            "cvs": cv_specs, "biases": bias_specs,
            "record_energy": bool(record_energy), "check_energy": bool(check_energy),
            "reuse_forces": bool(reuse_forces) if reuse_forces is not None else False,
            "step_energies": block_step_energies if block_step_energies is not None else None,
            "energy_states": energy_states,
            "energy_potentials": energy_potentials,
            "final_potential_energies": final_pot,
        }
        try:
            with binding.acquire() as descriptor, kernel._lock:
                outcome = kernel._native.advance_sampling(
                    kernel._context, descriptor, state.q, state.p, noise_block,
                    decay, amplitude, fixed, chunk_mask, block_records, spec,
                )
            completed, written, clock, message = outcome[:4]
            completed, written = int(completed), int(written)
            if completed < 0 or completed > chunk or written < 0 or written > rows:
                raise RuntimeError("native sampling block returned an invalid prefix")
            if final_pot is not None and completed and np.isfinite(final_pot[0]):
                _endpoint_potential["potential"] = float(final_pot[0])
                _endpoint_potential["bias"] = float(final_pot[1])
            if record_step_energies and completed and energy_states is not None:
                exact = _exact_ring_energies(
                    dynamics, energy_states, energy_potentials, completed, bias is not None)
                all_step_energies[completed_total:completed_total + completed] = exact
                if record_energy and written:
                    block_records[:written, 1] = exact[chunk_mask[:completed].astype(bool)]
            elif record_energy and written and energy_states is not None:
                block_records[:written, 1] = _exact_ring_energies(
                    dynamics, energy_states, energy_potentials, written, bias is not None)
            if written:
                records.append(block_records[:written].copy())
            state.step += completed
            state.time = float(clock)
            completed_total += completed
            if message:
                error = str(message)
                if completed < chunk:
                    dynamics.rng.bit_generator.state = rng0
                    _redraw(dynamics, state.p.shape, scale, completed)
                break
            if completed != chunk:
                error = "native sampling block returned a short successful prefix"
                break
        except Exception:
            state.q[:], state.p[:] = q0, p0
            state.step, state.time = start_step + completed_total, time0
            dynamics.rng.bit_generator.state = rng0
            raise
    dynamics.last_step_backend = "native"
    dynamics.propagation_stats["native_steps"] += completed_total
    merged = np.concatenate(records, axis=0) if records else empty
    result = _result(start_step, steps, completed_total, "native", None, merged,
                     mask, nd, ncv, error, all_step_energies)
    if error and raise_on_error:
        raise PropagationError(result)
    return result


ring_energy_from_potential = _ring_energy_from_potential
sampling_eligibility = _eligibility
