"""Shared scheduling and transactional propagation for biased CV sampling.

Algorithms supply a bias update policy and their reconstruction.  This module
owns the integration/sample clock, CV observations, thermostat, rollback and
checkpoint boundaries.  Fixed biases retain the native block fast path.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from ..engine.block_propagation import (
    PropagationError,
    NotNative,
    fast_python_step_supported as _fast_python_step_supported,
    native_plan as _native_plan,
    stateless_provider as _stateless_provider,
)
from ..engine.momentum_refresh import plan_refresh
from ..potentials.base import evaluate_checked
from ..engine.propagation import original_methods as _original_methods
from ..engine.sampling_block import (
    ring_energy_from_potential as _ring_energy_from_potential,
    propagate_sampling_block,
    sampling_eligibility as _sampling_native_eligibility,
)
from ..engine.dynamics import (
    SAMPLING_STEP_METHODS as _SAMPLING_STEP_METHODS,
    BLOCK_DYNAMICS_METHODS as _BLOCK_DYNAMICS_METHODS,
    BLOCK_INTEGRATOR_METHODS as _BLOCK_INTEGRATOR_METHODS,
    CayleyIntegrator,
    Dynamics,
    PILE_DYNAMICS_METHODS as _PILE_DYNAMICS_METHODS,
    PILE_INTEGRATOR_METHODS as _PILE_INTEGRATOR_METHODS,
    State,
)
from ..parallel import run_tasks
from ..engine.thermostats import NoseHooverChain, nhc_options
from ..engine.trajectory_batch import map_trajectory_tasks
from ..core.units import parse_quantity
from .sampling import AndersenSchedule, FESSampler

_FES_SAMPLER_METHODS = {"step": FESSampler.step}


def _copy_rng_state(rng):
    """Fast deep copy of a NumPy BitGenerator state dictionary."""
    state = rng.bit_generator.state
    if type(state) is dict:
        inner = state.get("state")
        if (type(inner) is dict
                and all(isinstance(v, (int, float, str, bool, type(None))) for v in inner.values())
                and all(k == "state" or isinstance(v, (int, float, str, bool, type(None)))
                        for k, v in state.items())):
            copied = dict(state)
            copied["state"] = dict(inner)
            return copied
    return copy.deepcopy(state)


def _copy_propagation_stats(stats):
    """Fast deep copy of Dynamics.propagation_stats."""
    copied = dict(stats)
    reasons = stats.get("fallback_reasons")
    if type(reasons) is dict:
        copied["fallback_reasons"] = dict(reasons)
    return copied


def _rollback_token(dynamics):
    fn = getattr(dynamics, "_operator_rollback_token", None)
    if callable(fn):
        return ("token", fn())
    return ("dict", dynamics.operator_state_dict())


def _restore_rollback_token(dynamics, saved):
    kind, payload = saved
    if kind == "token":
        dynamics._restore_operator_rollback_token(payload)
    else:
        dynamics.load_operator_state_dict(payload)


def _pile_block_eligible(runtime, dynamics, sampler, composed):
    """Whether fixed-bias PILE-L can safely delegate to propagate_sampling_block."""
    return (
        sampler is not None
        and sampler.thermostat == "pile-l"
        and getattr(sampler, "thermostat_spec", None) is None
        and not runtime.operator_checkpoint
        and runtime.centroid_accumulator is None
        and not composed
        and not getattr(dynamics, "bond_constraints", ())
        and getattr(dynamics.plan, "sampling_integrator", None) is None
        and type(sampler) is FESSampler
        and _original_methods(sampler, _FES_SAMPLER_METHODS)
        and _original_methods(dynamics, _SAMPLING_STEP_METHODS)
    )


class _HistoryFSAL:
    """Per-run FSAL Python integrator for history-dependent biased sampling.

    Caches physical PES (pot_e, pot_f) and total (bias_e, force) separately at
    the committed state.q so:
    - Unchanged-bias steps do 1 PES + 1 bias evaluation (1.0 PES/st, 0 extra on observe).
    - Bias-mutating steps reuse pot_f/pot_e at unchanged state.q and only re-evaluate
      the updated bias (still 1.0 PES/st!).
    Bitwise identical to _history_step for unmodified Dynamics/CayleyIntegrator/FESSampler.
    """

    def __init__(self, dynamics, state, thermostat, gamma_centroid, andersen_interval):
        self.dynamics = dynamics
        self.kernel = dynamics.integrator
        self.thermostat = thermostat
        self.dt = float(dynamics.dt)
        self.h = 0.5 * self.dt
        self.andersen_interval = int(andersen_interval)
        self.fixed_indices = dynamics._fixed_indices
        self.has_fixed = bool(len(self.fixed_indices))
        self.trial_q = np.empty_like(state.q)
        self.trial_p = np.empty_like(state.p)
        self.backup_q = np.empty_like(state.q)
        self.backup_p = np.empty_like(state.p)
        self.pot_f = np.empty_like(state.q)
        self.force = np.empty_like(state.q)
        self.pot_e = np.nan
        self.bias_e = None
        self.pot_valid = False
        self.bias_valid = False
        self.last_bias = None
        self.fused_sampler = False
        if thermostat == "pile-l":
            P = dynamics.nbeads
            self.fused_sampler = (
                dynamics.loop_backend == "auto"
                and hasattr(self.kernel._native, "sample_free")
                and self.kernel._supports_native_sampling_size
            )
            if self.fused_sampler:
                self.decay, self.amplitude, self.scale, self.fixed_mask = dynamics._pile_coefficients(
                    self.kernel, gamma_centroid, 1.0
                )
            else:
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
                gamma = 2.0 * np.asarray(freq)
                gamma[0] = gamma_centroid
                c_decay = np.exp(-gamma * self.dt)
                self.C = C
                self.c_col = c_decay[:, None, None]
                self.noise_amp = np.sqrt(1.0 - c_decay * c_decay)[:, None, None]
                self.py_scale = np.sqrt(dynamics.masses[None, :, None] * P / dynamics.beta)

    def invalidate(self):
        self.pot_valid = False
        self.bias_valid = False
        self.last_bias = None

    def _eval_potential(self, q):
        res = evaluate_checked(self.dynamics.potential, q)
        self.pot_e = float(np.sum(res.energy))
        np.copyto(self.pot_f, res.forces)
        self.pot_valid = True

    def _combine_bias(self, q, force_bias):
        np.copyto(self.force, self.pot_f)
        if force_bias is not None:
            be, extra = force_bias.energy_force(q)
            if np.shape(extra) != q.shape or not np.isfinite(extra).all():
                raise ValueError("bias returned invalid forces")
            self.force += extra
            self.bias_e = float(be)
        else:
            self.bias_e = None
        if self.has_fixed:
            self.force[:, self.fixed_indices, :] = 0.0
        self.last_bias = force_bias
        self.bias_valid = True

    def step(self, runtime, cv, update, *, neq, interval, active_bias, energy_bias, fallback_reason):
        dynamics = self.dynamics
        kernel = self.kernel
        state = runtime.state
        step0, time0 = state.step, state.time
        np.copyto(self.backup_q, state.q)
        np.copyto(self.backup_p, state.p)
        old_rng = _copy_rng_state(dynamics.rng)
        production = runtime.elapsed + 1 - neq
        record = production > 0 and production % interval == 0
        due = production > 0 and update.due(production)
        old_bias = update.snapshot() if due else None
        try:
            dynamics._check_parameters()
            next_time = time0 + self.dt
            if not np.isfinite(next_time):
                raise FloatingPointError("nonfinite integration clock")
            np.copyto(self.trial_q, state.q)
            np.copyto(self.trial_p, state.p)
            kernel._check(self.trial_q, self.trial_p)
            dynamics._check_fixed(self.trial_q, self.trial_p)
            force_bias = active_bias(runtime.elapsed, update.bias) if active_bias else update.bias
            if self.thermostat == "andersen" and step0 % self.andersen_interval == 0:
                self.trial_p[:] = dynamics.sample_momenta()
            if not self.pot_valid:
                self._eval_potential(self.trial_q)
                self.bias_valid = False
            if not self.bias_valid or self.last_bias is not force_bias:
                self._combine_bias(self.trial_q, force_bias)
            kernel.kick(self.trial_p, self.force, self.h)
            if self.thermostat == "andersen":
                if self.has_fixed:
                    dynamics._project_fixed(self.trial_q, self.trial_p)
                kernel.free_step(self.trial_q, self.trial_p)
                if self.has_fixed:
                    dynamics._project_fixed(self.trial_q, self.trial_p)
            elif self.fused_sampler:
                noise = dynamics.rng.normal(size=self.trial_p.shape) * self.scale
                if self.has_fixed:
                    noise[:, self.fixed_indices, :] = 0.0
                with kernel._lock:
                    kernel._native.sample_free(
                        kernel._context, self.trial_q, self.trial_p, noise,
                        self.decay, self.amplitude, self.fixed_mask,
                    )
                if self.has_fixed:
                    dynamics._project_fixed(self.trial_q, self.trial_p)
            else:
                kernel.half_step(self.trial_q, self.trial_p)
                if self.has_fixed:
                    dynamics._project_fixed(self.trial_q, self.trial_p)
                pk = np.einsum("kb,bac->kac", self.C, self.trial_p)
                noise = dynamics.rng.normal(size=self.trial_p.shape) * self.py_scale
                if self.has_fixed:
                    noise[:, self.fixed_indices, :] = 0.0
                pk = self.c_col * pk + self.noise_amp * noise
                self.trial_p[:] = np.einsum("kb,kac->bac", self.C, pk)
                if self.has_fixed:
                    dynamics._project_fixed(self.trial_q, self.trial_p)
                kernel.half_step(self.trial_q, self.trial_p)
                if self.has_fixed:
                    dynamics._project_fixed(self.trial_q, self.trial_p)
            self._eval_potential(self.trial_q)
            self._combine_bias(self.trial_q, force_bias)
            kernel.kick(self.trial_p, self.force, self.h)
            if self.has_fixed:
                dynamics._project_fixed(self.trial_q, self.trial_p)
            if not np.isfinite(self.trial_q).all() or not np.isfinite(self.trial_p).all():
                raise FloatingPointError("nonfinite integration state")
            value = cv.value(self.trial_q) if record or due else None
            if record:
                observed = float(update.bias.physical_energy(value))
                eb = energy_bias(update.bias) if energy_bias else update.bias
                if eb is force_bias:
                    eb_e = self.bias_e
                elif eb is None:
                    eb_e = None
                else:
                    eb_e = float(eb.energy_force(self.trial_q)[0])
                energy = _ring_energy_from_potential(
                    dynamics, self.trial_q, self.trial_p, self.pot_e, eb_e
                )
                if not np.isfinite(observed) or not np.isfinite(energy):
                    raise ValueError("biased sampling observables must be finite")
            else:
                observed = energy = None
            np.copyto(state.q, self.trial_q)
            np.copyto(state.p, self.trial_p)
            state.step = step0 + 1
            state.time = next_time
            if due:
                tracks = getattr(update, "_version_tracks_mutation", False)
                ver_before = update.bias_version() if tracks else None
                update.apply(value, state)
                if not tracks or update.bias_version() != ver_before:
                    self.bias_valid = False
        except BaseException:
            np.copyto(state.q, self.backup_q)
            np.copyto(state.p, self.backup_p)
            state.step = step0
            state.time = time0
            dynamics.rng.bit_generator.state = old_rng
            self.invalidate()
            if due:
                update.restore(old_bias)
            raise
        runtime.elapsed += 1
        dynamics._record_python_steps(1)
        if fallback_reason:
            reasons = dynamics.propagation_stats.setdefault("fallback_reasons", {})
            reasons[fallback_reason] = reasons.get(fallback_reason, 0) + 1
        if record:
            runtime.values.append(value.copy())
            runtime.clocks.append(state.step)
            runtime.biases.append(observed)
            runtime.energies.append(energy)
            if runtime.configurations is not None:
                runtime.configurations.append(state.q.copy())


def _make_history_fsal(runtime, dynamics, sampling, sampler, composed, pile_gamma):
    """Build a _HistoryFSAL helper when unmodified built-in mechanics apply."""
    if runtime.chain is not None:
        return None
    thermostat = (getattr(sampler, "thermostat", None)
                  if sampler is not None else sampling.get("thermostat", "andersen"))
    if thermostat not in ("andersen", "pile-l"):
        return None
    if sampler is not None:
        if (type(sampler) is not FESSampler
                or sampler.thermostat_spec is not None
                or not _original_methods(sampler, _FES_SAMPLER_METHODS)):
            return None
    if (type(dynamics) is not Dynamics
            or type(dynamics.integrator) is not CayleyIntegrator
            or composed
            or getattr(dynamics, "bond_constraints", ())
            or getattr(dynamics.plan, "sampling_integrator", None) is not None
            or getattr(dynamics, "force_splitting", None) is not None
            or getattr(dynamics, "_sampling_compositions", None)):
        return None
    if runtime.operator_checkpoint and dynamics.loop_backend == "native":
        return None
    if thermostat == "pile-l":
        if dynamics.loop_backend == "native" or dynamics.dt <= 0:
            return None
        expected = {"cayley-bcb": "bcocb", "normal-mode-bab": "baoab"}.get(dynamics.integrator_name)
        method = sampler.integrator if sampler is not None else sampling.get("integrator")
        if expected is None or (method is not None and str(method).lower() != expected):
            return None
        if not np.isfinite(pile_gamma) or pile_gamma <= 0:
            return None
    if (not _original_methods(dynamics, _BLOCK_DYNAMICS_METHODS)
            or not _original_methods(dynamics, _PILE_DYNAMICS_METHODS)
            or not _original_methods(dynamics, _SAMPLING_STEP_METHODS)
            or not _original_methods(dynamics.integrator, _BLOCK_INTEGRATOR_METHODS)
            or not _original_methods(dynamics.integrator, _PILE_INTEGRATOR_METHODS)):
        return None
    if not _stateless_provider(dynamics):
        return None
    return _HistoryFSAL(
        dynamics, runtime.state, thermostat, pile_gamma,
        sampling.get("andersen_interval", 10),
    )


@dataclass
class SamplingRuntime:
    state: object
    elapsed: int = 0
    values: list = field(default_factory=list)
    clocks: list = field(default_factory=list)
    biases: list = field(default_factory=list)
    energies: list = field(default_factory=list)
    chain: object = None
    configurations: list | None = None
    collision_clock: AndersenSchedule | None = None
    operator_checkpoint: bool = False
    # R10 execution-contract marker. A missing marker means a legacy
    # checkpoint and must retain the scalar history path byte-for-byte.
    native_path_contract: int = 0
    # Optional pyrpmd.analysis.centroid_path.CentroidAccumulator. It sees the
    # bead positions of every recorded production sample (fixed bias only).
    centroid_accumulator: object | None = None


def _pair_distance_report(q):
    """Smallest bead and centroid interatomic distances of a ring polymer."""
    q = np.asarray(q, float)
    if q.ndim != 3 or q.shape[1] < 2:
        return None
    i, j = np.triu_indices(q.shape[1], 1)
    bead = np.linalg.norm(q[:, i] - q[:, j], axis=-1)            # [P, pairs]
    centroid = q.mean(axis=0)
    centroid_pairs = np.linalg.norm(centroid[i] - centroid[j], axis=-1)
    flat = int(np.argmin(bead))
    b, pair = np.unravel_index(flat, bead.shape)
    return {
        "unit": "bohr",
        "minimum_bead_pair_distance": float(bead[b, pair]),
        "minimum_bead": int(b),
        "minimum_pair": [int(i[pair]), int(j[pair])],
        "per_pair_bead_minimum": {f"{int(a)}-{int(c)}": float(v)
                                  for a, c, v in zip(i, j, bead.min(axis=0), strict=False)},
        "centroid_pair_distances": {f"{int(a)}-{int(c)}": float(v)
                                    for a, c, v in zip(i, j, centroid_pairs, strict=False)},
    }


def _record_pair_distance(path, runtime, start):
    """Record every accepted state in an explicitly requested short preflight."""
    import json
    from pathlib import Path

    report = _pair_distance_report(runtime.state.q)
    if report is None:
        raise ValueError("pair-distance monitoring requires at least two atoms")
    minimum = report["minimum_bead_pair_distance"]
    row = {"start_step": int(start), "end_step": int(runtime.elapsed),
           "minimum_bead_pair_distance": minimum, "finite": bool(np.isfinite(minimum))}
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a") as handle:
        handle.write(json.dumps(row, allow_nan=False) + "\n")


def sampling_failure_record(runtime, dynamics, cv, error, *, identity, neq, nprod,
                            bias_state=None, checkpoint=None):
    """Structured evidence for a biased history that could not continue.

    The recorded state is the last committed one: failed steps are rolled
    back and completed native steps are kept, so it is the final geometry
    that was accepted before the failing force/PES evaluation.
    """
    state = runtime.state
    record = {
        "schema_version": 1,
        "status": "history_failed",
        "history": dict(identity),
        "error": {"type": type(error).__name__, "message": str(error)},
        "state": {
            "role": "last_committed_state_before_failure",
            "elapsed_steps": int(runtime.elapsed),
            "equilibration_steps": int(neq),
            "production_steps": int(nprod),
            "production_elapsed_steps": max(0, int(runtime.elapsed) - int(neq)),
            "step": int(state.step),
            "time_au": float(state.time),
            "timestep_au": float(getattr(dynamics, "dt", float("nan"))),
            "recorded_samples": len(runtime.values),
        },
        "geometry": _pair_distance_report(state.q),
        "propagation": copy.deepcopy(dict(getattr(dynamics, "propagation_stats", {}))),
        "checkpoint": None if checkpoint is None else {
            "path": str(checkpoint), "committed_elapsed_steps": int(runtime.elapsed)},
        "partial_history_policy": (
            "This history is incomplete. The method is incomplete; completed "
            "histories must not be selected to form the final PMF."
        ),
    }
    result = getattr(error, "result", None)
    if getattr(error, "branch", None) is not None:
        record["attempted_branch"] = dict(error.branch)
    if isinstance(error, PropagationError) and result is not None:
        record["error"].update(backend=getattr(result, "backend", None),
                               completed_steps=int(getattr(result, "completed", 0)),
                               requested_steps=int(getattr(result, "requested", 0)),
                               detail=str(getattr(result, "error", "")))
    try:
        value = np.asarray(cv.value(state.q), float).reshape(-1)
        record["centroid_cv"] = value.tolist()
    except Exception as cv_error:  # report, never mask the original failure
        record["centroid_cv"] = None
        record["centroid_cv_error"] = f"{type(cv_error).__name__}: {cv_error}"
    if runtime.values:
        record["last_recorded_cv"] = np.asarray(runtime.values[-1], float).reshape(-1).tolist()
    if bias_state is not None:
        try:
            record["bias_state"] = bias_state()
        except Exception as bias_error:
            record["bias_state"] = {"error": f"{type(bias_error).__name__}: {bias_error}"}
    return record


def failure_writer(path, dynamics, cv, *, identity, neq, nprod, bias_state=None, checkpoint=None):
    """Return a ``run_biased_sampling`` failure hook writing ``path`` atomically."""
    from pathlib import Path

    from ..core.io import write_report_json

    def write(runtime, error):
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        write_report_json(target, sampling_failure_record(
            runtime, dynamics, cv, error, identity=identity, neq=neq, nprod=nprod,
            bias_state=bias_state, checkpoint=checkpoint))

    return write


def history_failures(output):
    """Saved failure records of biased histories below ``output``."""
    import json
    from pathlib import Path

    records = []
    for path in sorted((Path(output) / "failures").glob("*.json")):
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError):
            record = {"status": "unreadable_failure_record"}
        if record.get("status") == "superseded":
            continue
        record["file"] = str(path)
        records.append(record)
    return records


def supersede_failure(path, *, checkpoint, elapsed_steps):
    """Retain failure evidence after the same history durably completes."""
    import json
    from pathlib import Path

    from ..core.io import write_report_json

    target = Path(path)
    if not target.exists():
        return
    record = json.loads(target.read_text())
    if record.get("status") != "history_failed":
        return
    record["status"] = "superseded"
    record["resolution"] = {"status": "history_completed", "checkpoint": str(checkpoint),
                            "elapsed_steps": int(elapsed_steps)}
    write_report_json(target, record)


def dispatch_replicas(config, system, output, worker, executor=None, *, task_fields=None):
    """Schedule independent stream identities without changing their seeds."""
    tasks = [{"config": copy.deepcopy(config), "system": system,
              "output": str(output), "replica": replica, **(task_fields or {})}
             for replica in range(config.get("sampling", {}).get("replicas", 1))]
    return dispatch_tasks(worker, tasks, config, executor)


def dispatch_tasks(worker, tasks, config, executor=None, *, batch_trajectories=False):
    """Use the same serial/process/MPI scheduler for windows and walkers."""
    if batch_trajectories:
        return map_trajectory_tasks(worker, tasks, config, executor)
    return (executor.map(worker, tasks) if executor is not None else
            run_tasks(worker, tasks, config.get("parallel", {})))


def _fixed_step(runtime, dynamics, cv, bias, *, neq, total, interval,
                checkpoint_steps, sampling, sampler, fused,
                python_block=False, force_cache=None, pile_block=False):
    """Advance an unchanged bias, retaining already committed block steps."""
    state = runtime.state
    collision_clock = runtime.collision_clock
    initial_elapsed = runtime.elapsed
    thermostat_p = thermostat_rng = None
    thermostat_deadline = collision_clock.next_collision_step
    if sampler.thermostat == "andersen" and collision_clock.due(state.step):
        thermostat_p = state.p.copy()
        thermostat_rng = _copy_rng_state(dynamics.rng)
    try:
        if thermostat_p is not None:
            state.p[:] = dynamics.sample_momenta()
            collision_clock.refreshed(state.step, dynamics.rng)
        if fused or python_block:
            count = min(dynamics.block_steps, 4096, total - runtime.elapsed,
                        collision_clock.steps_until_collision(state.step),
                        checkpoint_steps - runtime.elapsed % checkpoint_steps)
            production = runtime.elapsed + np.arange(1, count + 1) - neq
            observe = (production > 0) & (production % interval == 0)
            accumulator = runtime.centroid_accumulator
            block_options = {}
            if accumulator is not None:
                block_options["record_states"] = True
            if fused:
                block_options["check_energy"] = True
            else:
                block_options.update(
                    backend="python",
                    check_energy=False,
                    record_step_energies=True,
                    _force_cache=force_cache,
                )
            block = dynamics.propagate_block(
                state, count, bias=bias, cv=cv, observe=observe,
                raise_on_error=False, **block_options,
            )
            runtime.elapsed += block.completed
            runtime.values.extend(block.values.copy())
            runtime.energies.extend(block.energies.tolist())
            if accumulator is not None:
                if block.q is None or len(block.q) != len(block.values):
                    raise RuntimeError("centroid path accumulation needs the recorded ring states")
                for q, value in zip(block.q, block.values, strict=False):
                    accumulator.add(q, float(np.asarray(value).reshape(-1)[0]))
            if block.error is not None:
                raise PropagationError(block)
        elif pile_block:
            count = min(dynamics.block_steps, 4096, total - runtime.elapsed,
                        checkpoint_steps - runtime.elapsed % checkpoint_steps)
            production = runtime.elapsed + np.arange(1, count + 1) - neq
            observe = (production > 0) & (production % interval == 0)
            prev_reasons = (dict(dynamics.propagation_stats.get("fallback_reasons", {}))
                            if not dynamics.native else None)
            block = propagate_sampling_block(
                dynamics, state, count, thermostat="pile-l",
                method=sampler.integrator, gamma_centroid=sampler.gamma_centroid,
                bias=bias, cv=cv, observe=observe,
                record_energy=True, check_energy=False, raise_on_error=False,
            )
            if prev_reasons is not None:
                dynamics.propagation_stats["fallback_reasons"] = prev_reasons
            runtime.elapsed += block.completed
            runtime.values.extend(block.values.copy())
            runtime.energies.extend(block.energies.tolist())
            if block.error is not None:
                raise PropagationError(block)
        else:
            previous = state.copy()
            previous_rng = _copy_rng_state(dynamics.rng)
            previous_operators = (_rollback_token(dynamics)
                                  if runtime.operator_checkpoint else None)
            previous_stats = _copy_propagation_stats(dynamics.propagation_stats)
            try:
                sampler.step(dynamics, state, bias)
                production = runtime.elapsed + 1 - neq
                record = production > 0 and production % interval == 0
                if record:
                    value = np.asarray(cv.value(state.q), dtype=float)
                    if value.shape != (cv.dimension,) or not np.isfinite(value).all():
                        raise ValueError("CV returned invalid observation")
                    energy = float(dynamics.energy(state, bias))
                    if not np.isfinite(energy):
                        raise FloatingPointError("nonfinite total ring energy")
            except Exception:
                state.q[:] = previous.q
                state.p[:] = previous.p
                state.step, state.time = previous.step, previous.time
                if previous_operators is not None:
                    _restore_rollback_token(dynamics, previous_operators)
                dynamics.rng.bit_generator.state = previous_rng
                dynamics.propagation_stats = previous_stats
                raise
            if record:
                runtime.values.append(value.copy())
                runtime.energies.append(energy)
                if runtime.centroid_accumulator is not None:
                    runtime.centroid_accumulator.add(state.q, float(value[0]))
            runtime.elapsed += 1
            if (dynamics.propagation_stats["python_steps"] == previous_stats["python_steps"]
                    and dynamics.propagation_stats["native_steps"] == previous_stats["native_steps"]):
                if runtime.operator_checkpoint and getattr(dynamics, "last_step_backend", "python") == "native":
                    dynamics.propagation_stats["native_steps"] += 1
                else:
                    dynamics._record_python_steps(1)
    except Exception:
        if runtime.elapsed == initial_elapsed and thermostat_p is not None:
            state.p[:] = thermostat_p
            dynamics.rng.bit_generator.state = thermostat_rng
            collision_clock.next_collision_step = thermostat_deadline
        raise


def _history_step(runtime, dynamics, cv, update, *, neq, interval, sampling,
                  sampler, active_bias, energy_bias, fallback_reason, pile_gamma=None):
    """Integrate with frozen history, observe, then commit a bias update."""
    state = runtime.state
    previous = state.copy()
    old_rng = _copy_rng_state(dynamics.rng)
    old_stats = _copy_propagation_stats(dynamics.propagation_stats)
    old_bath = runtime.chain.state_dict() if runtime.chain else None
    old_operators = _rollback_token(dynamics) if runtime.operator_checkpoint else None
    production = runtime.elapsed + 1 - neq
    record = production > 0 and production % interval == 0
    due = production > 0 and update.due(production)
    old_bias = update.snapshot() if due else None
    try:
        if (runtime.chain is not None and runtime.elapsed == neq
                and sampling.get("thermostat_params", {}).get("reset_after_equilibration", False)):
            runtime.chain = NoseHooverChain(dynamics, **nhc_options(sampling))
        force_bias = active_bias(runtime.elapsed, update.bias) if active_bias else update.bias
        thermostat = sampling.get("thermostat", "andersen")
        if thermostat == "andersen" and state.step % sampling.get("andersen_interval", 10) == 0:
            state.p[:] = dynamics.sample_momenta()
        if sampler is not None:
            sampler.step(dynamics, state, force_bias)
        elif runtime.chain is not None:
            runtime.chain.step(state, force_bias)
        elif thermostat == "pile-l":
            gamma = (pile_gamma if pile_gamma is not None else
                     parse_quantity(sampling.get("gamma_centroid", "0.01 fs^-1"), "frequency"))
            dynamics.sample_step(state, force_bias, gamma_centroid=gamma,
                                 method=sampling.get("integrator"))
        else:
            dynamics.step(state, force_bias)
        value = cv.value(state.q) if record or due else None
        observed = float(update.bias.physical_energy(value)) if record else None
        energy = float(dynamics.energy(state, energy_bias(update.bias) if energy_bias else update.bias)) if record else None
        if record and not np.isfinite([observed, energy]).all():
            raise ValueError("biased sampling observables must be finite")
        if due:
            update.apply(value, state)
    except BaseException:
        runtime.state = previous
        if old_operators is not None:
            _restore_rollback_token(dynamics, old_operators)
        dynamics.rng.bit_generator.state = old_rng
        dynamics.propagation_stats = old_stats
        if runtime.chain is not None:
            runtime.chain.load_state_dict(old_bath)
        if due:
            update.restore(old_bias)
        raise
    runtime.elapsed += 1
    dynamics._record_python_steps(1)
    if fallback_reason:
        reasons = dynamics.propagation_stats.setdefault("fallback_reasons", {})
        reasons[fallback_reason] = reasons.get(fallback_reason, 0) + 1
    if record:
        runtime.values.append(value.copy())
        runtime.clocks.append(state.step)
        runtime.biases.append(observed)
        runtime.energies.append(energy)
        if runtime.configurations is not None:
            runtime.configurations.append(state.q.copy())



def _history_block(runtime, dynamics, cv, update, *, neq, total, interval,
                   checkpoint_steps, sampling, sampler, active_bias,
                   energy_bias):
    """Run one frozen-history native block when NP7's contract is available."""
    if runtime.native_path_contract != 1:
        return False
    if runtime.chain is not None:
        return False
    thermostat = (getattr(sampler, "thermostat", None)
                  if sampler is not None else sampling.get("thermostat", "andersen"))
    thermostat_spec = getattr(sampler, "thermostat_spec", None) if sampler is not None else None
    if thermostat == "pile-l" and thermostat_spec is not None:
        return False
    if thermostat not in ("andersen", "pile-l"):
        return False
    if thermostat == "pile-l" and runtime.configurations is not None:
        return False

    state = runtime.state
    force_bias = active_bias(runtime.elapsed, update.bias) if active_bias else update.bias
    try:
        if thermostat == "andersen":
            native = getattr(getattr(dynamics.integrator, "_native", None), "MOMENTUM_REFRESH_API", 0)
            if native < 1 or runtime.collision_clock is None:
                return False
            _native_plan(dynamics, force_bias, cv, None, (), 1e-10, False, state.time)
        else:
            _sampling_native_eligibility(dynamics, force_bias, cv)
    except (NotNative, RuntimeError, ValueError, TypeError):
        return False

    remaining = total - runtime.elapsed
    if remaining <= 0:
        return False
    count = min(remaining, 4096,
                checkpoint_steps - runtime.elapsed % checkpoint_steps)
    if runtime.elapsed < neq:
        count = min(count, neq - runtime.elapsed)
    freeze = getattr(update, "options", {}).get("freeze")
    if freeze is not None:
        production = runtime.elapsed - neq
        if production < freeze:
            count = min(count, freeze - production)
    if runtime.elapsed >= neq:
        production = runtime.elapsed - neq
        next_due = ((production // update.options["pace"]) + 1) * update.options["pace"]
        if freeze is None or next_due <= freeze:
            count = min(count, next_due - production)
    if count <= 0:
        return False

    absolute_steps = state.step + np.arange(1, count + 1, dtype=np.int64)
    production = absolute_steps - neq
    observe = ((production > 0) & (production % interval == 0))
    due = np.array([production[index] > 0 and update.due(int(production[index]))
                    for index in range(count)], dtype=bool)
    observe |= due

    plan = None
    actual = count
    if thermostat == "andersen":
        plan = plan_refresh(dynamics, runtime.collision_clock, state.step, count)
        actual = int(plan.steps)
        if actual <= 0:
            return False
        observe = observe[:actual]
        due = due[:actual]

    before_state = state.copy()
    before_elapsed = runtime.elapsed
    before_rng = _copy_rng_state(dynamics.rng)
    before_stats = _copy_propagation_stats(dynamics.propagation_stats)
    before_deadline = (None if runtime.collision_clock is None else
                       runtime.collision_clock.next_collision_step)
    before_count = update.bias.hill_count
    value_rows = []
    try:
        if thermostat == "andersen":
            block = dynamics.propagate_block(
                state, actual, bias=force_bias, cv=cv, observe=observe,
                record_energy=False, record_states=True, backend="native",
                raise_on_error=False, refresh=plan)
        else:
            block = propagate_sampling_block(
                dynamics, state, actual, thermostat="pile-l",
                method=(sampler.integrator if sampler is not None else sampling.get("integrator")),
                gamma_centroid=(sampler.gamma_centroid if sampler is not None else
                                parse_quantity(sampling.get("gamma_centroid", "0.01 fs^-1"), "frequency")),
                bias=force_bias, cv=cv, observe=observe,
                record_energy=True, raise_on_error=False)

        observed_index = 0
        for step in block.steps:
            step = int(step)
            prod = step - neq
            value = np.asarray(block.values[observed_index], dtype=float).copy()
            if value.shape != (cv.dimension,) or not np.isfinite(value).all():
                raise ValueError("CV returned invalid observation")
            row_due = bool(update.due(prod)) if prod > 0 else False
            row_record = prod > 0 and prod % interval == 0
            frame_state = None
            if thermostat == "andersen":
                frame_state = State(block.q[observed_index], block.p[observed_index],
                                    step, float(block.times[observed_index]))
            if row_record:
                observed = float(update.bias.physical_energy(value))
                if thermostat == "andersen":
                    energy = float(dynamics.energy(
                        frame_state, energy_bias(update.bias) if energy_bias else update.bias))
                else:
                    energy = float(block.energies[observed_index])
                if not np.isfinite([observed, energy]).all():
                    raise ValueError("biased sampling observables must be finite")
                value_rows.append((value, step, float(block.times[observed_index]), observed, energy,
                                   frame_state))
            elif row_due:
                value_rows.append((value, step, float(block.times[observed_index]), None, None,
                                   frame_state))
            observed_index += 1

        runtime.elapsed += int(block.completed)
        for value, step, _time, observed, energy, frame_state in value_rows:
            if observed is not None:
                runtime.values.append(value)
                runtime.clocks.append(step)
                runtime.biases.append(observed)
                runtime.energies.append(energy)
            if block.error is None and update.due(step - neq):
                deposit_state = frame_state if frame_state is not None else runtime.state
                update.apply(value, deposit_state)
        if runtime.configurations is not None and thermostat == "andersen":
            for _value, _step, _time, _observed, _energy, frame_state in value_rows:
                if _observed is not None:
                    runtime.configurations.append(frame_state.q.copy())
        if block.error is not None:
            raise PropagationError(block)
    except BaseException:
        if "block" in locals() and block.error is not None:
            raise
        runtime.state.q[:], runtime.state.p[:] = before_state.q, before_state.p
        runtime.state.step, runtime.state.time = before_state.step, before_state.time
        runtime.elapsed = before_elapsed
        dynamics.rng.bit_generator.state = before_rng
        dynamics.propagation_stats = before_stats
        if runtime.collision_clock is not None and before_deadline is not None:
            runtime.collision_clock.next_collision_step = before_deadline
        update.restore(before_count)
        saved = sum(v[3] is not None for v in value_rows)
        if saved:
            del runtime.values[-saved:]
            del runtime.clocks[-saved:]
            del runtime.biases[-saved:]
            del runtime.energies[-saved:]
            if runtime.configurations is not None:
                del runtime.configurations[-saved:]
        raise
    return True


def run_biased_sampling(runtime, dynamics, cv, bias=None, *, neq, nprod, interval,
                        checkpoint_steps, sampling, save=None, update=None,
                        sampler=None, active_bias=None, energy_bias=None,
                        fallback_reason=None, initial_save=True, final_save=True,
                        stop=None, failure=None, pair_distance_log=None):
    """Run or resume one stream up to a checkpoint/synchronization boundary.

    ``update`` has ``bias``, ``due``, ``snapshot``, ``apply`` and ``restore``;
    a fixed bias instead supplies the existing checked ``sampler``.  ``save``
    receives the current runtime and must atomically commit its state/history.
    ``stop`` is an absolute clock used by the multiple-walker block scheduler.
    ``failure(runtime, error)`` records a structured failure artifact after the
    last committed state was saved; it never replaces the original error.
    """
    total = neq + nprod if stop is None else min(stop, neq + nprod)
    if update is None and runtime.collision_clock is None:
        runtime.collision_clock = AndersenSchedule(sampling.get("andersen_interval", 10))
    composed = getattr(dynamics, "plan", None) is not None and dynamics.plan.active
    fused = (update is None and sampler.thermostat == "andersen"
             and dynamics.can_fuse(bias=bias, observe=cv))
    python_block = (
        not fused
        and update is None
        and sampler.thermostat == "andersen"
        and getattr(sampler, "thermostat_spec", None) is None
        and dynamics.loop_backend != "python"
        and _fast_python_step_supported(dynamics, bias, None, (), composed)
    )
    pile_block = (
        not fused
        and not python_block
        and update is None
        and _pile_block_eligible(runtime, dynamics, sampler, composed)
    )
    force_cache = {} if python_block else None
    pile_gamma = None
    if update is not None:
        thermostat = (getattr(sampler, "thermostat", None)
                      if sampler is not None else sampling.get("thermostat", "andersen"))
        if thermostat == "pile-l":
            pile_gamma = (sampler.gamma_centroid if sampler is not None else
                          parse_quantity(sampling.get("gamma_centroid", "0.01 fs^-1"), "frequency"))
    history_fsal = (
        _make_history_fsal(runtime, dynamics, sampling, sampler, composed, pile_gamma)
        if update is not None else None
    )
    try:
        for component in getattr(cv, "cvs", (cv,)):
            if getattr(component, "regular_branch_only", False):
                component.value(runtime.state.q)
    except Exception as error:
        if failure is not None:
            failure(runtime, error)
        raise
    if initial_save and save is not None:
        save(runtime)
    if pair_distance_log is not None:
        _record_pair_distance(pair_distance_log, runtime, runtime.elapsed)
    while runtime.elapsed < total:
        start = runtime.elapsed
        block_end = min(total, start + 1) if pair_distance_log is not None else total
        try:
            if update is None:
                _fixed_step(runtime, dynamics, cv, bias, neq=neq, total=block_end,
                            interval=interval, checkpoint_steps=checkpoint_steps,
                            sampling=sampling, sampler=sampler, fused=fused,
                            python_block=python_block, force_cache=force_cache,
                            pile_block=pile_block)
            else:
                handled = False
                if runtime.native_path_contract == 1:
                    handled = _history_block(
                        runtime, dynamics, cv, update, neq=neq, total=block_end,
                        interval=interval, checkpoint_steps=checkpoint_steps,
                        sampling=sampling, sampler=sampler,
                        active_bias=active_bias, energy_bias=energy_bias)
                    if handled and history_fsal is not None:
                        history_fsal.invalidate()
                if not handled:
                    if history_fsal is not None:
                        history_fsal.step(
                            runtime, cv, update, neq=neq, interval=interval,
                            active_bias=active_bias, energy_bias=energy_bias,
                            fallback_reason=fallback_reason,
                        )
                    else:
                        _history_step(runtime, dynamics, cv, update, neq=neq,
                                      interval=interval, sampling=sampling, sampler=sampler,
                                      active_bias=active_bias, energy_bias=energy_bias,
                                      fallback_reason=fallback_reason, pile_gamma=pile_gamma)
        except BaseException as error:
            if force_cache is not None:
                force_cache.clear()
            if history_fsal is not None:
                history_fsal.invalidate()
            # Fixed-bias propagation historically rolls back ordinary
            # Exceptions, while an asynchronous interrupt may land inside an
            # uncommitted Python/native map. Preserve the last durable prefix
            # in that case. History-dependent steps explicitly roll back all
            # BaseExceptions and can safely commit their restored state.
            if save is not None and (update is not None or isinstance(error, Exception)):
                save(runtime)
            if failure is not None and isinstance(error, Exception):
                try:
                    failure(runtime, error)
                except Exception as report_error:  # keep the original failure
                    error.add_note(f"failure artifact not written: {report_error}")
            raise
        if pair_distance_log is not None:
            _record_pair_distance(pair_distance_log, runtime, start)
        if save is not None and runtime.elapsed % checkpoint_steps == 0:
            save(runtime)
    if final_save and save is not None:
        save(runtime)
    return runtime
