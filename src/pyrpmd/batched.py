"""Independent real-mass ring polymers sharing one physical PES batch.

Only the PES frame axis is flattened.  The free-ring map retains ``P`` beads:
the existing native/NumPy kernel sees ``[P, K*N, 3]`` with repeated atom masses,
so no spring ever connects different trajectories.  All units are atomic.

NVE retains its vectorized ring kernel. Optional thermostats and force splitting
use the canonical :class:`pyrpmd.dynamics.Dynamics` operators independently in
each lane, sharing only independent physical PES frames.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
import copy
import numbers

import numpy as np

from .dynamics import CayleyIntegrator, Dynamics, State
from .potentials.base import PotentialError, evaluate_checked, validate_result
from .validation import integer_count as _integer


def validate_batch_potential(potential):
    """Require independent, history-independent physical PES frames.

    The built-in analytic providers and stateless C ABI providers have known
    frame semantics.  An arbitrary Python/ML provider must explicitly declare
    ``metadata['trajectory_batch_safe'] = True``.  That promises that changing
    frame order/count does not change any frame's result and that forces do not
    depend on earlier calls.  Explicit contradictory declarations always fail.
    RPC and other ring-coupled wrappers cannot flatten multiple rings.
    """
    metadata = getattr(potential, "metadata", {}) or {}
    if not isinstance(metadata, dict):
        raise ValueError("batched PES metadata must be a mapping")
    capabilities = metadata.get("capabilities", {}) or {}
    if not isinstance(capabilities, dict):
        raise ValueError("batched PES capabilities must be a mapping")
    if (metadata.get("trajectory_batch_safe") is False
            or metadata.get("batch_independent") is False
            or metadata.get("ring_polymer_coupled") is True
            or metadata.get("coupled_frames") is True
            or metadata.get("stateful") is True
            or capabilities.get("stateful") is True):
        raise ValueError("cross-trajectory batching requires independent, stateless PES frames")

    # Recurse through adapters before accepting an outer declaration: a Python
    # wrapper must not hide a ring-coupled or explicitly stateful inner object.
    from .potentials.python import _PYTHON_EVALUATE, PythonPotential
    transparent, seen = potential, set()
    while (type(transparent) is PythonPotential
           and "evaluate" not in transparent.__dict__
           and PythonPotential.evaluate is _PYTHON_EVALUATE):
        if id(transparent) in seen:
            raise ValueError("cyclic Python PES adapter cannot declare independent frames")
        seen.add(id(transparent))
        transparent = transparent.obj
        inner = getattr(transparent, "metadata", {}) or {}
        if isinstance(inner, dict) and any(
            inner.get(key) is value for key, value in (
                ("trajectory_batch_safe", False), ("batch_independent", False),
                ("ring_polymer_coupled", True), ("coupled_frames", True), ("stateful", True),
            )
        ):
            raise ValueError("Python PES wraps a coupled/stateful provider")
        inner_capabilities = inner.get("capabilities", {}) if isinstance(inner, dict) else {}
        if isinstance(inner_capabilities, dict) and inner_capabilities.get("stateful") is True:
            raise ValueError("Python PES wraps a coupled/stateful provider")
    # An outer ASE adapter declaration must not hide a calculator's veto,
    # including a capability changed after construction.
    from .potentials.optional import ASEPotential
    if isinstance(transparent, ASEPotential):
        transparent._check_trajectory_batch_contract()
    if (metadata.get("trajectory_batch_safe") is True
            or metadata.get("batch_independent") is True):
        return

    from .potentials.builtin import (
        _BUILTIN_EVALUATE,
        DoubleWellPotential,
        FreePotential,
        HarmonicPotential,
        MorsePairPotential,
        PeriodicCosinePotential,
    )
    known = (FreePotential, HarmonicPotential, MorsePairPotential,
             DoubleWellPotential, PeriodicCosinePotential)
    if (type(potential) in known and "evaluate" not in potential.__dict__
            and type(potential).evaluate is _BUILTIN_EVALUATE[type(potential)]):
        if type(potential) is HarmonicPotential and (
            potential.k.ndim > 2 or potential.center.ndim > 2
        ):
            raise ValueError("batched harmonic parameters cannot depend on the frame axis")
        return
    from .potentials.cabi import _CABI_EVALUATE, CABIPotential
    if (type(potential) is CABIPotential
            and "evaluate" not in potential.__dict__
            and CABIPotential.evaluate is _CABI_EVALUATE
            and capabilities.get("stateful") is False):
        return
    if (type(potential) is PythonPotential
            and "evaluate" not in potential.__dict__
            and PythonPotential.evaluate is _PYTHON_EVALUATE):
        # Unit conversion and force/gradient sign conversion are frame-local.
        validate_batch_potential(potential.obj)
        return
    raise ValueError(
        "custom PES must declare metadata['trajectory_batch_safe']=True "
        "before cross-trajectory batching"
    )


@dataclass
class BatchedState:
    """Owned ``q,p[K,P,N,3]`` arrays with one step/time clock per trajectory."""

    q: np.ndarray
    p: np.ndarray
    step: object = 0
    time: object = 0.0

    def __post_init__(self):
        if any(np.asarray(value).dtype.kind not in "fiu" for value in (self.q, self.p)):
            raise ValueError("batched q,p must be real numerical arrays")
        self.q = np.array(self.q, dtype=np.float64, order="C", copy=True)
        self.p = np.array(self.p, dtype=np.float64, order="C", copy=True)
        if (self.q.ndim != 4 or self.q.shape[-1] != 3 or min(self.q.shape) < 1
                or self.p.shape != self.q.shape):
            raise ValueError("batched q,p must have equal nonempty [K,P,N,3] shapes")
        if not np.isfinite(self.q).all() or not np.isfinite(self.p).all():
            raise ValueError("batched q,p must be finite")
        count = len(self.q)
        raw_step = np.asarray(self.step)
        if (raw_step.dtype.kind not in "iu" or raw_step.shape not in ((), (count,))
                or np.any(raw_step < 0)
                or np.any(raw_step > np.iinfo(np.int64).max)):
            raise ValueError("batched step must be a nonnegative integer or integer[K]")
        raw_time = np.asarray(self.time)
        if (raw_time.dtype.kind not in "fiu" or raw_time.shape not in ((), (count,))
                or not np.isfinite(raw_time).all()):
            raise ValueError("batched time must be finite scalar or time[K]")
        self.step = np.broadcast_to(raw_step, (count,)).astype(np.int64, copy=True)
        self.time = np.broadcast_to(raw_time, (count,)).astype(np.float64, copy=True)

    @classmethod
    def from_states(cls, states):
        states = tuple(states)
        if not states or any(not isinstance(state, State) for state in states):
            raise ValueError("from_states requires a nonempty sequence of State objects")
        return cls(np.stack([s.q for s in states]), np.stack([s.p for s in states]),
                   [s.step for s in states], [s.time for s in states])

    def copy(self):
        return BatchedState(self.q, self.p, self.step, self.time)

    def to_states(self):
        """Return independent scalar states in the original trajectory order."""
        return [State(q, p, int(step), float(time))
                for q, p, step, time in zip(self.q, self.p, self.step, self.time)]


@dataclass
class BatchedBlockResult:
    """Sampled observations and completion/error status in original lane order.

    Rows contain only trajectories that completed that observation step;
    ``valid`` identifies them and unavailable numerical samples are NaN.
    A stopping step is always recorded, even when it is between stride points.
    Failed trajectories retain their last completely committed state.
    """

    requested: int
    completed: np.ndarray
    selected: np.ndarray
    stopped: np.ndarray
    failed: np.ndarray
    errors: tuple
    offsets: np.ndarray
    valid: np.ndarray
    steps: np.ndarray
    times: np.ndarray
    energies: np.ndarray
    initial_energy: np.ndarray
    centroids: np.ndarray | None
    centroid_momenta: np.ndarray | None
    values: np.ndarray | None
    pes_calls: int
    pes_frames: int
    backend: str

    @property
    def success(self):
        return not self.failed.any() and bool(np.all(
            ~self.selected | self.stopped | (self.completed == self.requested)
        ))


class BatchedPropagationError(PotentialError):
    def __init__(self, result):
        self.result = result
        messages = [f"trajectory {i}: {error}" for i, error in enumerate(result.errors) if error]
        super().__init__("; ".join(messages[:8]))


class BatchedDynamics:
    """Batch trajectories using the shared scalar propagation operators.

    ``thermostat`` and ``force_splitting`` accept the canonical Dynamics options.
    These composed trajectories use one RNG and bath state per original lane,
    seeded with ``SeedSequence([seed, lane_index])``. Checkpoint their operator
    state with ``operator_state_dict()`` alongside the physical BatchedState.

    ``stop(index, state)`` is an optional per-trajectory callback returning a
    boolean after a trial full step.  The supplied State is an independent
    snapshot.  A failing callback rolls back that trajectory's trial step.
    ``observe`` uses the existing CV ``value(q)`` / ``dimension`` interface.
    ``bias`` may be one common bias or a sequence with one bias per trajectory;
    each is evaluated on exactly one ring.  Biases must be time independent.

    Potentials remain owned by the caller and are not closed by this object.
    """

    def __init__(self, potential, masses, beta, nbeads, dt, *, native=True,
                 threads=1, integrator="cayley-bcb", fixed_atoms=(), fixed_positions=None,
                 thermostat=None, force_splitting=None, seed=0):
        from .potentials import as_potential
        from .trajectory_batch import validate_trajectory_potential
        if potential is not None:
            potential = as_potential(potential)
        self._composed = thermostat is not None or force_splitting is not None
        from .engine import PropagationPlan
        plan = PropagationPlan(integrator, thermostat, force_splitting=force_splitting)
        self._thermostat = plan.thermostat_spec
        self._thermostat_mode = self._thermostat["mode"]
        self._force_splitting = plan.force_splitting
        self._seed = _integer(seed, "seed")
        self._lane_operator_states = {}
        self._lane_engines = {}
        if self._composed:
            validate_trajectory_potential(potential)
        else:
            validate_batch_potential(potential)
        self._prototype = Dynamics(
            potential, masses, beta, nbeads, dt, native=native, threads=threads,
            integrator=integrator, loop_backend="python", fixed_atoms=fixed_atoms,
            fixed_positions=fixed_positions, force_splitting=self._force_splitting,
        )
        self.potential = potential
        self.integrator = self._prototype.integrator
        self.masses = self.integrator.masses
        self.beta = self.integrator.beta
        self.nbeads = self.integrator.nbeads
        # State clocks count outer steps; the spring map uses dt / inner_steps.
        # Validate that inner map when checking VV stability, just as Dynamics
        # does. An otherwise valid MTS plan need not have a stable outer VV map.
        self.dt = self._prototype.dt
        self.integrator_name = self.integrator.scheme
        self.native = self.integrator.native
        self._native_requested = native
        self._plans = OrderedDict([(1, self.integrator)])
        self._lock = threading.Lock()
        self.pes_calls = 0
        self.pes_frames = 0

    def _lane_dynamics(self, index, provider):
        """A scalar engine with an independent, reproducible operator state."""
        return Dynamics(
            provider, self.masses, self.beta, self.nbeads, self.dt,
            native=self._native_requested, threads=self.integrator.threads,
            integrator=self.integrator_name, loop_backend="python",
            fixed_atoms=self._prototype.fixed_atoms,
            fixed_positions=self._prototype.fixed_positions,
            thermostat=self._thermostat, force_splitting=self._force_splitting,
            seed=np.random.SeedSequence([self._seed, int(index)]),
        )

    def _get_lane_engine(self, index):
        index = int(index)
        engine = self._lane_engines.get(index)
        if engine is None:
            engine = self._lane_dynamics(index, self.potential)
            if index in self._lane_operator_states:
                engine.load_operator_state_dict(self._lane_operator_states[index])
            self._lane_engines[index] = engine
        return engine

    def _capture_lane_rollback(self, index, duration):
        """Capture a lightweight rollback token for one lane's bath/RNG state."""
        index = int(index)
        was_new = index not in self._lane_engines and index not in self._lane_operator_states
        engine = self._get_lane_engine(index)
        comp = engine._composition
        if duration is not None:
            key = float(duration).hex()
            helper = comp.baths.get(key)
            if helper is not None and comp.native_engine is None:
                from .native_ensemble import NativeEnsemble
                if isinstance(helper, NativeEnsemble):
                    return (index, was_new, "native_bath", helper, helper._rollback_token())
        return (index, was_new, "full", engine, engine._operator_rollback_token())

    def _restore_lane_rollback(self, token):
        index, was_new, kind, target, saved = token
        if was_new:
            self._lane_engines.pop(index, None)
            return
        if kind == "native_bath":
            target._restore_rollback_token(saved)
        else:
            target._restore_operator_rollback_token(saved)

    def operator_state_dict(self):
        """Checkpoint per-lane thermostat/RNG state alongside BatchedState."""
        with self._lock:
            lanes = {}
            for index in sorted(set(self._lane_operator_states) | set(self._lane_engines)):
                if index in self._lane_engines:
                    lanes[str(index)] = self._lane_engines[index].operator_state_dict()
                else:
                    lanes[str(index)] = copy.deepcopy(self._lane_operator_states[index])
            return {"version": 1, "seed": self._seed, "lanes": lanes}

    def load_operator_state_dict(self, value):
        if (not isinstance(value, dict) or set(value) != {"version", "seed", "lanes"}
                or value["version"] != 1 or value["seed"] != self._seed
                or not isinstance(value["lanes"], dict)):
            raise ValueError("batched operator checkpoint parameters differ")
        with self._lock:
            loaded_engines = {}
            loaded_states = {}
            for key, snapshot in value["lanes"].items():
                if not isinstance(key, str) or not key.isdecimal() or str(int(key)) != key:
                    raise ValueError("batched operator checkpoint has invalid lane identities")
                idx = int(key)
                dynamics = self._lane_dynamics(idx, self.potential)
                dynamics.load_operator_state_dict(snapshot)
                loaded_engines[idx] = dynamics
                loaded_states[idx] = copy.deepcopy(snapshot)
            self._lane_engines = loaded_engines
            self._lane_operator_states = loaded_states

    def _check(self, state):
        if not isinstance(state, BatchedState):
            raise TypeError("state must be a BatchedState")
        if (self.beta != self.integrator.beta or self.dt != self._prototype.dt
                or self.dt / self._prototype.inner_steps != self.integrator.dt
                or self.nbeads != self.integrator.nbeads
                or self.integrator_name != self.integrator.scheme):
            raise ValueError("BatchedDynamics integration parameters are immutable")
        if (state.q.shape[1:] != self.integrator.shape or state.p.shape != state.q.shape
                or state.step.shape != (len(state.q),) or state.time.shape != (len(state.q),)
                or state.step.dtype != np.int64 or state.time.dtype != np.float64
                or np.any(state.step < 0) or not np.isfinite(state.time).all()):
            raise ValueError("batched state shape/clock differs from the integrator")
        if np.shares_memory(state.q, state.p):
            raise ValueError("batched q and p must not share memory")
        if not state.step.flags.writeable or not state.time.flags.writeable:
            raise ValueError("batched clocks must be writable")
        for q, p in zip(state.q, state.p):
            self.integrator._check(q, p)
            self._prototype._check_fixed(q, p)

    def _plan(self, count):
        plan = self._plans.pop(count, None)
        if plan is None:
            plan = CayleyIntegrator(
                np.tile(self.masses, count), self.beta, self.nbeads, self.integrator.dt,
                threads=self.integrator.threads, native=self._native_requested,
                scheme=self.integrator_name,
            )
        self._plans[count] = plan
        # Stop masks can produce many active counts; bound prepared-plan memory.
        while len(self._plans) > 4:
            self._plans.popitem(last=False)
        return plan

    def _fourier_step_batch(self, q, p, half=False):
        integrator = self.integrator
        key = (integrator.dt, integrator.scheme)
        if integrator._cached_fourier_coefficients[0] != key:
            integrator._cached_fourier_coefficients = (key, {})
        coefficients = integrator._cached_fourier_coefficients[1]
        if half not in coefficients:
            z = 0.5 * integrator.dt * integrator._omega
            if integrator.scheme == "normal-mode-bab":
                h = 0.5 * integrator.dt if half else integrator.dt
                theta = h * integrator._omega
                a = np.cos(theta)
                b = h * np.sinc(theta / np.pi)
                c = integrator._omega * np.sin(theta)
            elif half:
                den = np.sqrt(1 + z * z)
                a = 1 / den
                b = (0.5 * integrator.dt) / den
                c = 0.5 * integrator.dt * integrator._omega**2 / den
            else:
                den = 1 + z * z
                a = (1 - z * z) / den
                b = integrator.dt / den
                c = integrator.dt * integrator._omega**2 / den
            coefficients[half] = tuple(value[:, None, None] for value in (a, b, c))
            for value in coefficients[half]:
                value.flags.writeable = False
        a, b, c = coefficients[half]
        a4, b4, c4 = a[None], b[None], c[None]
        m4 = self.masses[None, None, :, None]
        qk = np.fft.rfft(q, axis=1, norm="ortho")
        pk = np.fft.rfft(p, axis=1, norm="ortho")
        q[:] = np.fft.irfft(a4 * qk + b4 * pk / m4, n=self.nbeads, axis=1, norm="ortho")
        p[:] = np.fft.irfft(a4 * pk - c4 * m4 * qk, n=self.nbeads, axis=1, norm="ortho")

    def _spring_force_batch(self, q):
        c = -(self.nbeads / self.beta) ** 2 * self.masses[None, None, :, None]
        if self.nbeads == 1:
            return np.zeros_like(q)
        sf = 2.0 * q
        sf[:, 1:] -= q[:, :-1]
        sf[:, 0] -= q[:, -1]
        sf[:, :-1] -= q[:, 1:]
        sf[:, -1] -= q[:, 0]
        sf *= c
        return sf

    def _free_step(self, q, p):
        if (self.native and hasattr(self.integrator._native, "free_step_batch")
                and q.flags.c_contiguous and p.flags.c_contiguous):
            with self.integrator._lock:
                self.integrator._native.free_step_batch(self.integrator._context, q, p)
            return
        if self.integrator_name == "velocity-verlet":
            h = self.integrator.dt
            p += 0.5 * h * self._spring_force_batch(q)
            q += h * p / self.masses[None, None, :, None]
            p += 0.5 * h * self._spring_force_batch(q)
        else:
            self._fourier_step_batch(q, p, half=False)

    def _half_step(self, q, p):
        if self.integrator_name == "velocity-verlet":
            raise ValueError("velocity-verlet has no BCOCB/BAOAB half map; use Andersen sampling")
        self._fourier_step_batch(q, p, half=True)

    def _project_fixed(self, q, p):
        fixed = self._prototype._fixed_indices
        if len(fixed):
            q[:, :, fixed, :] = self._prototype.fixed_positions[fixed]
            p[:, :, fixed, :] = 0.0

    def _batch_eval_provider(self, provider, q):
        """Evaluate an independent-frame PES or RPC/difference tree across lanes."""
        from .potentials.contraction import DifferencePotential, SplitPotential

        if type(provider) is DifferencePotential:
            e_hi, f_hi, err_hi = self._batch_eval_provider(provider.target, q)
            e_lo, f_lo, err_lo = self._batch_eval_provider(provider.reference, q)
            errors = [a or b for a, b in zip(err_hi, err_lo)]
            return e_hi - e_lo, f_hi - f_lo, errors
        if type(provider) is SplitPotential:
            e_fast, f_fast, err_fast = self._batch_eval_split_fast(provider, q)
            e_slow, f_slow, err_slow = self._batch_eval_split_slow(provider, q)
            errors = [a or b for a, b in zip(err_fast, err_slow)]
            return e_fast + e_slow, f_fast + f_slow, errors

        count, beads, atoms, _ = q.shape
        flat = np.ascontiguousarray(q).reshape(count * beads, atoms, 3)
        self.pes_calls += 1
        self.pes_frames += len(flat)
        result = evaluate_checked(provider, flat, require_success=False)
        # Some PESs reuse a writable output buffer. Never retain its view.
        force = result.forces.copy().reshape(q.shape)
        energy = result.energy.copy().reshape(count, beads).sum(axis=1)
        status = result.status.reshape(count, beads)
        errors = [None] * count
        if status.any():
            for j in range(count):
                bad = np.flatnonzero(status[j])
                if len(bad):
                    errors[j] = "PES frames failed: " + ", ".join(
                        f"bead {bead} (status={status[j, bead]}: {result.messages[j*beads+bead]})"
                        for bead in bad[:8]
                    )
        return energy, force, errors

    def _batch_eval_split_fast(self, split_pot, q):
        from .potentials.contraction import SplitPotential

        if type(split_pot) is SplitPotential:
            return self._batch_eval_provider(split_pot.fast, q)
        count = len(q)
        energies = np.full(count, np.nan)
        forces = np.zeros_like(q)
        errors = [None] * count
        for j in range(count):
            try:
                self.pes_calls += 1
                self.pes_frames += len(q[j])
                eval_fast = getattr(split_pot, "evaluate_fast", None)
                if callable(eval_fast):
                    res = validate_result(eval_fast(q[j].copy()), q[j].shape)
                else:
                    res = evaluate_checked(split_pot, q[j].copy())
                energies[j] = float(res.energy.sum())
                forces[j] = res.forces
            except Exception as exc:
                errors[j] = f"{type(exc).__name__}: {exc}"
        return energies, forces, errors

    def _batch_eval_split_slow(self, split_pot, q):
        from .potentials.contraction import SplitPotential

        if type(split_pot) is SplitPotential:
            contraction = split_pot.contraction
            if contraction.nbeads == contraction.contracted_beads:
                qc = q
            else:
                qc = np.ascontiguousarray(np.einsum("cj,kjna->kcna", contraction._matrix, q))
            e_c, f_c, errors = self._batch_eval_provider(split_pot.slow, qc)
            if contraction.nbeads == contraction.contracted_beads:
                return e_c, f_c, errors
            scale = contraction.nbeads / contraction.contracted_beads
            f_lifted = np.ascontiguousarray(scale * np.einsum("cj,kcna->kjna", contraction._matrix, f_c))
            # Match SplitPotential.evaluate_slow: uniform P copies of mean(e_c).
            e_lifted = contraction.nbeads * (e_c / contraction.contracted_beads)
            return e_lifted, f_lifted, errors
        count = len(q)
        energies = np.full(count, np.nan)
        forces = np.zeros_like(q)
        errors = [None] * count
        for j in range(count):
            try:
                self.pes_calls += 1
                self.pes_frames += len(q[j])
                eval_slow = getattr(split_pot, "evaluate_slow", None)
                if callable(eval_slow):
                    res = validate_result(eval_slow(q[j].copy()), q[j].shape)
                else:
                    res = evaluate_checked(split_pot, q[j].copy())
                energies[j] = float(res.energy.sum())
                forces[j] = res.forces
            except Exception as exc:
                errors[j] = f"{type(exc).__name__}: {exc}"
        return energies, forces, errors

    def _apply_biases(self, q, indices, biases, energy, force, errors):
        for j, index in enumerate(indices):
            if errors[j] is not None:
                continue
            bias = biases[index]
            if bias is not None:
                try:
                    extra_energy, extra_force = bias.energy_force(q[j])
                    extra_force = np.asarray(extra_force)
                    if (np.ndim(extra_energy) != 0 or not np.isfinite(extra_energy)
                            or extra_force.shape != q[j].shape
                            or not np.isfinite(extra_force).all()):
                        raise ValueError("bias returned invalid energy/forces")
                    energy[j] += float(extra_energy)
                    force[j] += extra_force
                except Exception as exc:
                    errors[j] = f"{type(exc).__name__}: {exc}"
        if len(self._prototype._fixed_indices):
            force[:, :, self._prototype._fixed_indices, :] = 0.0

    def _evaluate(self, q, indices, biases):
        energy, force, errors = self._batch_eval_provider(self.potential, q)
        self._apply_biases(q, indices, biases, energy, force, errors)
        return energy, force, errors

    def _hamiltonian(self, q, p, energy):
        m4 = self.masses[None, None, :, None]
        kin = np.sum((p * p) / (2.0 * m4), axis=(1, 2, 3))
        if self.nbeads > 1:
            dq = np.empty_like(q)
            np.subtract(q[:, :-1], q[:, 1:], out=dq[:, :-1])
            np.subtract(q[:, -1], q[:, 0], out=dq[:, -1])
            spring = 0.5 * (self.nbeads / self.beta) ** 2 * np.sum(m4 * dq * dq, axis=(1, 2, 3))
            return energy + kin + spring
        return energy + kin

    def energy(self, state, *, active=None, bias=None):
        """Return ``H_P[K]``; unselected trajectories have NaN energy."""
        self._check(state)
        selected = self._mask(active, len(state.q))
        indices = np.flatnonzero(selected)
        out = np.full(len(state.q), np.nan)
        if len(indices):
            with self._lock:
                energy, _, errors = self._evaluate(state.q[indices], indices,
                                                   self._biases(bias, len(state.q)))
                if any(errors):
                    raise PotentialError("; ".join(f"trajectory {i}: {error}" for i, error in zip(indices, errors) if error))
                out[indices] = self._hamiltonian(state.q[indices], state.p[indices], energy)
        return out

    @staticmethod
    def _mask(active, count):
        if active is None:
            return np.ones(count, dtype=bool)
        active = np.asarray(active)
        if active.dtype != np.bool_ or active.shape != (count,):
            raise ValueError("active must be a boolean[K] mask")
        return active.copy()

    @staticmethod
    def _biases(bias, count):
        if bias is None or callable(getattr(bias, "energy_force", None)):
            biases = (bias,) * count
        else:
            biases = tuple(bias)
            if len(biases) != count:
                raise ValueError("bias sequence must have one entry per trajectory")
        for item in biases:
            if item is not None and not callable(getattr(item, "energy_force", None)):
                raise ValueError("bias must provide energy_force(q)")
            # Depositing hills between force evaluations invalidates cached forces.
            if item is not None and callable(getattr(item, "deposit", None)):
                raise ValueError("time-dependent/depositing biases require a dedicated sampling workflow")
        return biases

    def step(self, state, *, active=None, bias=None, raise_on_error=True):
        """Advance one full step; return the per-trajectory completion result."""
        return self.propagate_block(state, 1, active=active, bias=bias,
                                    record_centroids=False, raise_on_error=raise_on_error)

    def propagate(self, state, steps, *, active=None, bias=None, observe=None,
                  sample_interval=1, stop=None, record_centroids=True,
                  raise_on_error=True):
        """Convenience alias for :meth:`propagate_block`."""
        return self.propagate_block(
            state, steps, active=active, bias=bias, observe=observe,
            sample_interval=sample_interval, stop=stop,
            record_centroids=record_centroids, raise_on_error=raise_on_error,
        )

    def propagate_block(self, state, steps, *, active=None, bias=None, observe=None,
                        sample_interval=1, stop=None, record_centroids=True,
                        raise_on_error=True):
        """Advance selected trajectories, retaining every valid completed prefix.

        NVE makes one physical PES call at block entry and one per subsequent
        integration step. Composed operators use the canonical scalar force
        schedule, with each physical component batched across active lanes.
        Force errors are
        never retried with a different backend.  Frame-level PES errors affect
        only their trajectory; exceptions/malformed whole-batch results affect
        every trajectory in that attempted call.  With ``raise_on_error=True``
        the first failing iteration returns through :class:`BatchedPropagationError`
        after committing its successful lanes.  With False, healthy trajectories
        continue to the requested duration.  Stopped/inactive lanes are omitted
        from all later potential calls.
        """
        steps = _integer(steps, "steps")
        stride = _integer(sample_interval, "sample_interval", 1)
        self._check(state)
        count = len(state.q)
        selected = self._mask(active, count)
        biases = self._biases(bias, count)
        if stop is not None and not callable(stop):
            raise TypeError("stop must be callable")
        dimension = 0 if observe is None else _integer(observe.dimension, "CV dimension", 1)
        if observe is not None and not callable(getattr(observe, "value", None)):
            raise TypeError("observe must provide value(q) and dimension")
        if not isinstance(raise_on_error, (bool, np.bool_)):
            raise ValueError("raise_on_error must be boolean")
        with self._lock:
            return self._propagate_block(state, steps, selected, biases, observe, dimension,
                                         stride, stop, bool(record_centroids), bool(raise_on_error))

    def _propagate_block(self, state, steps, selected, biases, observe, dimension,
                         stride, stop, record_centroids, raise_on_error):
        count, _, atoms, _ = state.q.shape
        active = selected.copy()
        completed = np.zeros(count, dtype=np.int64)
        stopped = np.zeros(count, dtype=bool)
        failed = np.zeros(count, dtype=bool)
        errors = [None] * count
        initial_energy = np.full(count, np.nan)
        split = self._force_splitting is not None
        force = None if split else np.zeros_like(state.q)
        fast_force = np.zeros_like(state.q) if split else None
        slow_force = np.zeros_like(state.q) if split else None
        rows = []
        calls, frames = self.pes_calls, self.pes_frames

        mode = self._thermostat_mode
        no_bath = (not self._composed) or (mode == "none") or (
            mode == "trpmd" and (self.nbeads == 1 or self._thermostat.get("pile_scale", 1) == 0)
        )
        andersen_outer = (
            not no_bath and mode == "andersen"
            and (split or self.integrator_name == "velocity-verlet")
        )
        outer_half_bath = (
            not no_bath and not andersen_outer
            and (mode == "nhc" or split or self.integrator_name == "velocity-verlet")
        )
        middle_bath = not no_bath and not andersen_outer and not outer_half_bath
        andersen_interval = self._thermostat.get("interval", 10)
        fixed_indices = self._prototype._fixed_indices

        def fail(indices, reasons):
            for index, reason in zip(indices, reasons):
                if reason is not None:
                    failed[index] = True
                    active[index] = False
                    errors[index] = reason

        def evaluate(q, indices):
            try:
                return self._evaluate(q, indices, biases)
            except Exception as exc:
                return None, None, [f"{type(exc).__name__}: {exc}"] * len(indices)

        from .engine import deterministic_step
        int64_max = np.iinfo(np.int64).max
        has_fixed = bool(len(fixed_indices))

        def eval_fast(q, n_lanes):
            try:
                e_f, f_f, err_f = self._batch_eval_split_fast(self.potential, q)
                if has_fixed:
                    f_f[:, :, fixed_indices, :] = 0.0
                return e_f, f_f, err_f
            except Exception as exc:
                return None, None, [f"{type(exc).__name__}: {exc}"] * n_lanes

        def eval_slow_biased(q, indices):
            try:
                e_s, f_s, err_s = self._batch_eval_split_slow(self.potential, q)
                self._apply_biases(q, indices, biases, e_s, f_s, err_s)
                return e_s, f_s, err_s
            except Exception as exc:
                return None, None, [f"{type(exc).__name__}: {exc}"] * len(indices)

        if steps and active.any():
            indices = np.flatnonzero(active)
            if self._composed:
                if mode != "none" and self.dt <= 0:
                    fail(indices, ["ValueError: thermostatted sampling requires positive dt"] * len(indices))
                elif ((getattr(self.potential, "metadata", {}) or {}).get("action") == "suzuki_chin"
                      and mode == "piglet"):
                    fail(indices, [
                        "ValueError: primitive PIGLET parameters cannot thermostat a Suzuki-Chin action; use canonical PILE-L"
                    ] * len(indices))
            if active.any():
                indices = np.flatnonzero(active)
                if split:
                    e_f, f_f, err_f = eval_fast(state.q[indices], len(indices))
                    if f_f is None:
                        fail(indices, err_f)
                    else:
                        e_s, f_s, err_s = eval_slow_biased(state.q[indices], indices)
                        if f_s is None:
                            fail(indices, err_s)
                        else:
                            reasons = [a or b for a, b in zip(err_f, err_s)]
                            fail(indices, reasons)
                            good = np.array([reason is None for reason in reasons])
                            ids = indices[good]
                            fast_force[ids] = f_f[good]
                            slow_force[ids] = f_s[good]
                            initial_energy[ids] = self._hamiltonian(
                                state.q[ids], state.p[ids], e_f[good] + e_s[good])
                else:
                    energy, forces, reasons = evaluate(state.q[indices], indices)
                    fail(indices, reasons)
                    if forces is not None:
                        good = np.array([reason is None for reason in reasons])
                        ids = indices[good]
                        force[ids] = forces[good]
                        initial_energy[ids] = self._hamiltonian(state.q[ids], state.p[ids], energy[good])

        for offset in range(1, steps + 1):
            if not active.any() or (raise_on_error and failed.any()):
                break
            all_active = bool(active.all())
            indices = np.arange(count, dtype=np.intp) if all_active else np.flatnonzero(active)
            q = state.q.copy() if all_active else state.q[indices].copy()
            p = state.p.copy() if all_active else state.p[indices].copy()
            rollback_tokens = {}

            def rollback_lanes(lane_ids=None):
                targets = list(rollback_tokens) if lane_ids is None else [int(i) for i in lane_ids if int(i) in rollback_tokens]
                for idx in targets:
                    tok = rollback_tokens.pop(idx, None)
                    if tok is not None:
                        self._restore_lane_rollback(tok)

            def apply_baths(duration, *, check_andersen_clock=False):
                if check_andersen_clock:
                    due = (~failed[indices]) & ((state.step[indices] % andersen_interval) == 0)
                    if not due.any():
                        return
                    positions = np.flatnonzero(due)
                else:
                    positions = range(len(indices))
                for j in positions:
                    index = indices[j]
                    if failed[index]:
                        continue
                    step_val = int(state.step[index])
                    idx = int(index)
                    if idx not in rollback_tokens:
                        rollback_tokens[idx] = self._capture_lane_rollback(idx, duration)
                    try:
                        self._lane_engines[idx]._composition._bath(q[j], p[j], duration, step_val)
                    except Exception as exc:
                        fail([index], [f"{type(exc).__name__}: {exc}"])
                        rollback_lanes([idx])
                if has_fixed:
                    self._project_fixed(q, p)

            def run_free(fn):
                ok = ~failed[indices]
                if ok.all():
                    fn(q, p)
                elif ok.any():
                    ok_pos = np.flatnonzero(ok)
                    q_sub, p_sub = q[ok_pos].copy(), p[ok_pos].copy()
                    fn(q_sub, p_sub)
                    q[ok_pos], p[ok_pos] = q_sub, p_sub
                if has_fixed:
                    self._project_fixed(q, p)

            energy = None
            new_forces = None
            new_fast_f = None
            new_slow_f = None
            step_aborted = False

            try:
                if not self._composed:
                    # Work arrays isolate every attempted step from the live state.
                    # Scalar Dynamics and this vectorized adapter share the same split
                    # ordering. Only PES evaluation and lane-local commit differ.
                    first_kick = True

                    def kick(q, p):
                        nonlocal first_kick, energy, new_forces
                        if first_kick:
                            p += 0.5 * self.dt * (force if all_active else force[indices])
                            first_kick = False
                        else:
                            energy, new_forces, reasons = evaluate(q, indices)
                            if any(r is not None for r in reasons):
                                fail(indices, reasons)
                                if new_forces is not None:
                                    good = np.array([reason is None for reason in reasons])
                                    p[good] += 0.5 * self.dt * new_forces[good]
                            elif new_forces is not None:
                                p += 0.5 * self.dt * new_forces

                    deterministic_step(q, p, kick=kick, free=self._free_step,
                                       project=self._project_fixed)
                elif not split:
                    if andersen_outer:
                        apply_baths(self.dt, check_andersen_clock=True)
                    elif outer_half_bath:
                        apply_baths(0.5 * self.dt)
                    p += 0.5 * self.dt * force[indices]
                    self._project_fixed(q, p)
                    if middle_bath:
                        run_free(self._half_step)
                        apply_baths(self.dt)
                        run_free(self._half_step)
                    else:
                        run_free(self._free_step)
                    still_ok = ~failed[indices]
                    if still_ok.any():
                        ok_pos = np.flatnonzero(still_ok)
                        ok_indices = indices[ok_pos]
                        ok_energy, ok_forces, reasons = evaluate(q[ok_pos], ok_indices)
                        fail(ok_indices, reasons)
                        if ok_forces is None:
                            rollback_lanes()
                            step_aborted = True
                        else:
                            bad_ids = [ok_indices[k] for k, r in enumerate(reasons) if r is not None]
                            if bad_ids:
                                rollback_lanes(bad_ids)
                            energy = np.full(len(indices), np.nan)
                            new_forces = np.zeros_like(q)
                            good = np.array([reason is None for reason in reasons])
                            good_pos = ok_pos[good]
                            energy[good_pos] = ok_energy[good]
                            new_forces[good_pos] = ok_forces[good]
                            p[good_pos] += 0.5 * self.dt * ok_forces[good]
                            self._project_fixed(q, p)
                            if outer_half_bath:
                                apply_baths(0.5 * self.dt)
                else:
                    if andersen_outer:
                        apply_baths(self.dt, check_andersen_clock=True)
                    elif outer_half_bath:
                        apply_baths(0.5 * self.dt)
                    p += 0.5 * self.dt * slow_force[indices]
                    self._project_fixed(q, p)
                    h = self.integrator.dt
                    cur_fast_f = fast_force[indices].copy()
                    cur_fast_e = np.full(len(indices), np.nan)
                    for _ in range(self._force_splitting.inner_steps):
                        still_ok = ~failed[indices]
                        if not still_ok.any():
                            break
                        p[still_ok] += 0.5 * h * cur_fast_f[still_ok]
                        self._project_fixed(q, p)
                        run_free(self._free_step)
                        still_ok = ~failed[indices]
                        if not still_ok.any():
                            break
                        ok_pos = np.flatnonzero(still_ok)
                        ok_indices = indices[ok_pos]
                        ok_fe, ok_ff, reasons = eval_fast(q[ok_pos], len(ok_pos))
                        fail(ok_indices, reasons)
                        if ok_ff is None:
                            rollback_lanes()
                            step_aborted = True
                            break
                        bad_ids = [ok_indices[k] for k, r in enumerate(reasons) if r is not None]
                        if bad_ids:
                            rollback_lanes(bad_ids)
                        good = np.array([reason is None for reason in reasons])
                        good_pos = ok_pos[good]
                        cur_fast_e[good_pos] = ok_fe[good]
                        cur_fast_f[good_pos] = ok_ff[good]
                        p[good_pos] += 0.5 * h * ok_ff[good]
                        self._project_fixed(q, p)
                    if not step_aborted:
                        still_ok = ~failed[indices]
                        if still_ok.any():
                            ok_pos = np.flatnonzero(still_ok)
                            ok_indices = indices[ok_pos]
                            ok_se, ok_sf, reasons = eval_slow_biased(q[ok_pos], ok_indices)
                            fail(ok_indices, reasons)
                            if ok_sf is None:
                                rollback_lanes()
                                step_aborted = True
                            else:
                                bad_ids = [ok_indices[k] for k, r in enumerate(reasons) if r is not None]
                                if bad_ids:
                                    rollback_lanes(bad_ids)
                                energy = np.full(len(indices), np.nan)
                                new_fast_f = cur_fast_f
                                new_slow_f = np.zeros_like(q)
                                good = np.array([reason is None for reason in reasons])
                                good_pos = ok_pos[good]
                                energy[good_pos] = cur_fast_e[good_pos] + ok_se[good]
                                new_slow_f[good_pos] = ok_sf[good]
                                p[good_pos] += 0.5 * self.dt * ok_sf[good]
                                self._project_fixed(q, p)
                                if outer_half_bath:
                                    apply_baths(0.5 * self.dt)
            except Exception as exc:
                fail(indices, [f"{type(exc).__name__}: {exc}"] * len(indices))
                rollback_lanes()
                break

            if step_aborted:
                rollback_lanes()
                break

            committed = np.zeros(count, dtype=bool)
            trial_stopped = np.zeros(count, dtype=bool)
            row_energy = np.full(count, np.nan)
            row_values = np.full((count, dimension), np.nan) if observe is not None else None
            has_results = (new_slow_f is not None) if split else (new_forces is not None)
            if has_results:
                healthy_local = ~failed[indices]
                hamiltonians = np.full(len(indices), np.nan)
                if healthy_local.any():
                    if healthy_local.all():
                        hamiltonians[:] = self._hamiltonian(q, p, energy)
                    else:
                        hpos = np.flatnonzero(healthy_local)
                        hamiltonians[hpos] = self._hamiltonian(q[hpos], p[hpos], energy[hpos])
                fast_commit = (
                    healthy_local.all()
                    and observe is None
                    and stop is None
                    and not self._composed
                    and np.isfinite(q).all()
                    and np.isfinite(p).all()
                    and np.isfinite(hamiltonians).all()
                    and np.all(state.step[indices] < int64_max)
                )
                if fast_commit:
                    next_times = state.time[indices] + self.dt
                    fast_commit = bool(np.isfinite(next_times).all())
                if fast_commit:
                    if all_active:
                        np.copyto(state.q, q)
                        np.copyto(state.p, p)
                        state.step += 1
                        np.copyto(state.time, next_times)
                        np.copyto(force, new_forces)
                        completed += 1
                        committed[:] = True
                        np.copyto(row_energy, hamiltonians)
                    else:
                        state.q[indices] = q
                        state.p[indices] = p
                        state.step[indices] += 1
                        state.time[indices] = next_times
                        force[indices] = new_forces
                        completed[indices] += 1
                        committed[indices] = True
                        row_energy[indices] = hamiltonians
                else:
                    for j, index in enumerate(indices):
                        if failed[index]:
                            continue
                        try:
                            if not np.isfinite(q[j]).all() or not np.isfinite(p[j]).all():
                                raise FloatingPointError("nonfinite integration state")
                            if state.step[index] == int64_max:
                                raise OverflowError("trajectory step counter overflow")
                            next_step = int(state.step[index]) + 1
                            next_time = float(state.time[index]) + self.dt
                            if not np.isfinite(next_time):
                                raise FloatingPointError("trajectory time overflow")
                            value = None
                            if observe is not None:
                                value = np.asarray(observe.value(q[j]), dtype=float)
                                if value.shape != (dimension,) or not np.isfinite(value).all():
                                    raise ValueError("CV returned invalid values")
                            should_stop = False if stop is None else stop(
                                int(index), State(q[j], p[j], next_step, next_time))
                            if not isinstance(should_stop, (bool, np.bool_)):
                                raise ValueError("stop callback must return one boolean")
                            hamiltonian = float(hamiltonians[j])
                            if not np.isfinite(hamiltonian):
                                raise FloatingPointError("nonfinite trajectory energy")
                        except Exception as exc:
                            fail([index], [f"{type(exc).__name__}: {exc}"])
                            rollback_lanes([int(index)])
                            continue
                        state.q[index], state.p[index] = q[j], p[j]
                        state.step[index], state.time[index] = next_step, next_time
                        if split:
                            fast_force[index] = new_fast_f[j]
                            slow_force[index] = new_slow_f[j]
                        else:
                            force[index] = new_forces[j]
                        if self._composed:
                            idx = int(index)
                            if idx not in self._lane_engines:
                                self._get_lane_engine(idx)
                            self._lane_operator_states.pop(idx, None)
                            rollback_tokens.pop(idx, None)
                        completed[index] += 1
                        committed[index] = True
                        row_energy[index] = hamiltonian
                        if row_values is not None:
                            row_values[index] = value
                        if should_stop:
                            stopped[index] = trial_stopped[index] = True
                            active[index] = False
            rollback_lanes()
            if committed.any() and (offset % stride == 0 or offset == steps
                                    or trial_stopped.any() or (raise_on_error and failed.any())):
                row_steps = np.full(count, -1, dtype=np.int64)
                row_times = np.full(count, np.nan)
                row_steps[committed] = state.step[committed]
                row_times[committed] = state.time[committed]
                centroids = momenta = None
                if record_centroids:
                    centroids = np.full((count, atoms, 3), np.nan)
                    momenta = np.full((count, atoms, 3), np.nan)
                    centroids[committed] = state.q[committed].mean(axis=1)
                    momenta[committed] = state.p[committed].mean(axis=1)
                rows.append((offset, committed, row_steps, row_times, row_energy,
                             centroids, momenta, row_values))

        def stack(position, shape, dtype=float):
            return np.stack([row[position] for row in rows]) if rows else np.empty((0, *shape), dtype=dtype)

        result = BatchedBlockResult(
            requested=steps, completed=completed, selected=selected, stopped=stopped,
            failed=failed, errors=tuple(errors), offsets=np.array([row[0] for row in rows], dtype=np.int64),
            valid=stack(1, (count,), bool), steps=stack(2, (count,), np.int64),
            times=stack(3, (count,)), energies=stack(4, (count,)), initial_energy=initial_energy,
            centroids=stack(5, (count, atoms, 3)) if record_centroids else None,
            centroid_momenta=stack(6, (count, atoms, 3)) if record_centroids else None,
            values=stack(7, (count, dimension)) if observe is not None else None,
            pes_calls=self.pes_calls-calls, pes_frames=self.pes_frames-frames,
            backend=(("native-ring" if self.native else "numpy-ring")
                     + ("/composed-batched-pes" if self._composed else "/batched-pes")),
        )
        if raise_on_error and failed.any():
            raise BatchedPropagationError(result)
        return result
