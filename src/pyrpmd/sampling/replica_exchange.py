"""Canonical temperature/Hamiltonian replica exchange for real-mass rings.

The configurational reduced potential includes the temperature-dependent
spring action. Using only a classical potential-energy difference would give
the wrong acceptance probability for P>1 temperature exchange.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from ..engine.dynamics import Dynamics, State
from ..cv.bias import CompositeBias
from ..potentials.cache import StepEvaluationCache
from ..potentials.contraction import DifferencePotential, SplitPotential
from ..potentials.lifecycle import CommitteePotential, DeltaLearningPotential
from ..potentials.python import PythonPotential


def _integer(value, name, minimum=0):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            or value < minimum):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _static(obj, _ancestors=frozenset()):
    if id(obj) in _ancestors:
        raise ValueError("replica exchange requires an acyclic static composition")
    # Composite providers advertise their own execution contract. Inspect the
    # borrowed components too: a member may be replaced or marked dynamic after
    # construction, and four energy evaluations no longer define a static
    # Metropolis ratio in that case. Do this before any provider is called.
    if isinstance(obj, CompositeBias):
        children = obj.biases
    elif isinstance(obj, CommitteePotential):
        children = obj.members
    elif isinstance(obj, DeltaLearningPotential):
        children = (obj.reference, obj.correction)
    elif isinstance(obj, DifferencePotential):
        children = (obj.target, obj.reference)
    elif isinstance(obj, SplitPotential):
        children = (obj.fast, obj.slow)
    elif isinstance(obj, PythonPotential):
        children = (obj.obj,)
    elif isinstance(obj, StepEvaluationCache):
        children = (obj._provider,)
    else:
        children = ()
    # A cache forwards attribute access. Traverse known composition edges first
    # so a cache cycle cannot recurse through metadata before cycle detection.
    for child in children:
        _static(child, _ancestors | {id(obj)})
    metadata = getattr(obj, "metadata", {})
    capabilities = metadata.get("capabilities", {}) if isinstance(metadata, dict) else {}
    capabilities = capabilities if isinstance(capabilities, dict) else {}
    markers = ("history_dependent", "time_dependent", "stateful")
    if any(getattr(obj, key, False)
           or isinstance(metadata, dict) and metadata.get(key, False)
           or capabilities.get(key, False) for key in markers):
        raise ValueError("replica exchange requires time-independent Hamiltonians and biases")


def reduced_configurational_energy(dynamics, q, bias=None):
    """Return beta/P times U_P(q), including each target's spring constant."""
    dynamics._check_parameters()
    _static(dynamics.potential)
    if bias is not None:
        _static(bias)
    state = State(q, np.zeros_like(q))
    result = dynamics.beta / dynamics.nbeads * dynamics.energy(state, bias)
    if not np.isfinite(result):
        raise ValueError("replica reduced energy must be finite")
    return float(result)


@dataclass(frozen=True)
class ReplicaExchangeMove:
    pair: tuple[int, int]
    accepted: bool
    log_acceptance_ratio: float


class ReplicaExchange:
    """Exchange configurations and temperature-scaled momenta between slots.

    Slot Hamiltonians, temperatures, RNGs and clocks remain at their slot.
    All replicas need the same bead count, masses and fixed-atom constraints.
    States are owned copies. Calls to ``advance`` thermostat each slot with
    PILE-L, then perform one random-parity nearest-neighbor exchange sweep.
    This serial reference engine does not claim asynchronous/MPI execution.
    """

    def __init__(self, dynamics, states, *, biases=None, seed=0):
        self.dynamics = tuple(dynamics)
        if len(self.dynamics) < 2 or any(type(d) is not Dynamics for d in self.dynamics):
            raise TypeError("replica exchange needs at least two built-in Dynamics instances")
        first = self.dynamics[0]
        for dyn in self.dynamics:
            dyn._check_parameters()
            if (dyn.nbeads != first.nbeads or not np.array_equal(dyn.masses, first.masses)
                    or dyn.fixed_atoms != first.fixed_atoms or dyn.dt != first.dt
                    or (first.fixed_atoms and not np.array_equal(dyn.fixed_positions, first.fixed_positions))):
                raise ValueError("replicas must share beads, masses, timestep and fixed coordinates")
            _static(dyn.potential)
        if len(states) != len(self.dynamics) or any(not isinstance(s, State) for s in states):
            raise ValueError("provide one State per replica")
        self.states = [state.copy() for state in states]
        if len({(s.step, s.time) for s in self.states}) != 1:
            raise ValueError("replica clocks must be synchronized")
        for dyn, state in zip(self.dynamics, self.states):
            dyn.integrator._check(state.q, state.p)
            dyn._check_fixed(state.q, state.p)
        self.biases = tuple([None] * len(states) if biases is None else biases)
        if len(self.biases) != len(states):
            raise ValueError("provide one bias or None per replica")
        for bias in self.biases:
            if bias is not None:
                _static(bias)
        self.rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        self.labels = np.arange(len(states))
        self.attempts = np.zeros((len(states), len(states)), dtype=np.int64)
        self.accepts = self.attempts.copy()
        # Per-slot cached physical PES energy: (q_copy, potential_ref, eval_fn, pot_energy).
        # Verified by exact coordinate & provider identity on every lookup.
        self._potential_cache = [None] * len(states)

    def _pair(self, i, j):
        i, j = _integer(i, "replica index"), _integer(j, "replica index")
        if i == j or max(i, j) >= len(self.states):
            raise ValueError("replica pair needs two distinct in-range slots")
        return i, j

    @staticmethod
    def _validate_configuration(dyn, q, bias):
        dyn._check_parameters()
        _static(dyn.potential)
        if bias is not None:
            _static(bias)
        if (not isinstance(q, np.ndarray) or q.dtype != np.float64
                or q.shape != dyn.integrator.shape or not q.flags.c_contiguous
                or not q.flags.writeable or not np.isfinite(q).all()):
            raise ValueError(f"expected writable C-contiguous float64 {dyn.integrator.shape}")
        if dyn.fixed_atoms or dyn.bond_constraints:
            zeros = np.zeros_like(q)
            if dyn.fixed_atoms:
                dyn._check_fixed(q, zeros)
            if dyn.bond_constraints:
                dyn.constraints.check(q, zeros)

    def _store_potential_cache(self, slot, q, potential, pot_energy):
        self._potential_cache[slot] = (
            q.copy(),
            potential,
            getattr(potential, "evaluate", None),
            float(pot_energy),
        )

    def _slot_potential_energy(self, slot, dyn, q):
        entry = self._potential_cache[slot]
        eval_fn = getattr(dyn.potential, "evaluate", None)
        if (entry is not None
                and entry[1] is dyn.potential
                and entry[2] == eval_fn
                and np.array_equal(entry[0], q)):
            return entry[3]
        from ..potentials.base import evaluate_checked
        pot_energy = float(np.sum(evaluate_checked(dyn.potential, q).energy))
        self._store_potential_cache(slot, q, dyn.potential, pot_energy)
        return pot_energy

    @staticmethod
    def _reduced_from_parts(dyn, pot_energy, spring_sq, bias_energy):
        energy = float(pot_energy)
        energy += float(0.5 * (dyn.nbeads / dyn.beta) ** 2 * spring_sq)
        if bias_energy is not None:
            energy += float(bias_energy)
        value = float(dyn.beta / dyn.nbeads * energy)
        if not np.isfinite(value):
            raise ValueError("replica reduced energy must be finite")
        return value

    def _pair_energies(self, i, j):
        di, dj = self.dynamics[i], self.dynamics[j]
        qi, qj = self.states[i].q, self.states[j].q
        bi, bj = self.biases[i], self.biases[j]
        # Validate both slots and static contracts before any cache hit or PES call.
        self._validate_configuration(di, qi, bi)
        self._validate_configuration(dj, qj, bj)
        default_energy = (
            "energy" not in di.__dict__
            and "energy" not in dj.__dict__
            and getattr(type(di), "energy", None) is Dynamics.energy
            and getattr(type(dj), "energy", None) is Dynamics.energy
        )
        if not default_energy:
            energy = np.asarray([
                reduced_configurational_energy(di, qi, bi),
                reduced_configurational_energy(dj, qj, bj),
                reduced_configurational_energy(di, qj, bi),
                reduced_configurational_energy(dj, qi, bj),
            ], dtype=np.longdouble)
            result = float(energy[0] + energy[1] - energy[2] - energy[3])
            if np.isnan(result):
                raise ValueError("indeterminate replica exchange probability")
            return result, None, None

        pot_ii = self._slot_potential_energy(i, di, qi)
        pot_jj = self._slot_potential_energy(j, dj, qj)
        if di.potential is dj.potential:
            pot_ij = pot_jj
            pot_ji = pot_ii
        else:
            from ..potentials.base import evaluate_checked
            pot_ij = float(np.sum(evaluate_checked(di.potential, qj).energy))
            pot_ji = float(np.sum(evaluate_checked(dj.potential, qi).energy))

        if di.nbeads == 1:
            sq_i = sq_j = 0.0
        else:
            masses = di.masses[None, :, None]
            dq_i = qi - np.roll(qi, -1, axis=0)
            sq_i = float(np.sum(masses * dq_i * dq_i))
            dq_j = qj - np.roll(qj, -1, axis=0)
            sq_j = float(np.sum(masses * dq_j * dq_j))

        b_ii = None if bi is None else float(bi.energy_force(qi)[0])
        b_jj = None if bj is None else float(bj.energy_force(qj)[0])
        if bi is bj:
            b_ij, b_ji = b_jj, b_ii
        else:
            b_ij = None if bi is None else float(bi.energy_force(qj)[0])
            b_ji = None if bj is None else float(bj.energy_force(qi)[0])

        energy = np.asarray([
            self._reduced_from_parts(di, pot_ii, sq_i, b_ii),
            self._reduced_from_parts(dj, pot_jj, sq_j, b_jj),
            self._reduced_from_parts(di, pot_ij, sq_j, b_ij),
            self._reduced_from_parts(dj, pot_ji, sq_i, b_ji),
        ], dtype=np.longdouble)
        result = float(energy[0] + energy[1] - energy[2] - energy[3])
        if np.isnan(result):
            raise ValueError("indeterminate replica exchange probability")
        return result, pot_ij, pot_ji

    def log_acceptance_ratio(self, i, j):
        i, j = self._pair(i, j)
        return self._pair_energies(i, j)[0]

    def attempt(self, i, j):
        i, j = self._pair(i, j)
        if (getattr(type(self), "log_acceptance_ratio", None) is _ORIGINAL_LOG_ACCEPTANCE_RATIO
                and "log_acceptance_ratio" not in self.__dict__):
            log_ratio, pot_ij, pot_ji = self._pair_energies(i, j)
        else:
            log_ratio = self.log_acceptance_ratio(i, j)
            pot_ij = pot_ji = None
        bi, bj = self.dynamics[i].beta, self.dynamics[j].beta
        scale = np.sqrt(bj / bi)
        qi, qj = self.states[j].q.copy(), self.states[i].q.copy()
        pi, pj = self.states[j].p * scale, self.states[i].p / scale
        if not np.isfinite(pi).all() or not np.isfinite(pj).all():
            raise ValueError("temperature momentum rescaling is not representable")
        uniform = self.rng.random()
        accepted = bool((-np.inf if uniform == 0 else np.log(uniform)) < min(0.0, log_ratio))
        self.attempts[i, j] += 1
        if accepted:
            self.states[i].q[:], self.states[j].q[:] = qi, qj
            self.states[i].p[:], self.states[j].p[:] = pi, pj
            self.labels[[i, j]] = self.labels[[j, i]]
            self.accepts[i, j] += 1
            if pot_ij is not None:
                self._store_potential_cache(i, self.states[i].q, self.dynamics[i].potential, pot_ij)
            else:
                self._potential_cache[i] = None
            if pot_ji is not None:
                self._store_potential_cache(j, self.states[j].q, self.dynamics[j].potential, pot_ji)
            else:
                self._potential_cache[j] = None
        return ReplicaExchangeMove((i, j), accepted, log_ratio)

    def exchange(self):
        """One symmetric, nonoverlapping random-parity neighboring sweep."""
        parity = int(self.rng.integers(0, 2)) if len(self.states) > 2 else 0
        return tuple(self.attempt(i, i + 1) for i in range(parity, len(self.states) - 1, 2))

    def _advance_slot(self, slot, dyn, state, steps, *, bias, gamma_centroid):
        from ..engine.block_propagation import PropagationError
        from ..engine.sampling_block import MAX_SAMPLING_STEPS, propagate_sampling_block

        can_block = (
            dyn.integrator_name in ("cayley-bcb", "normal-mode-bab")
            and not getattr(dyn, "bond_constraints", ())
            and not (getattr(dyn, "plan", None) is not None and dyn.plan.active)
            and not getattr(dyn, "_sampling_compositions", None)
        )
        if not can_block:
            for _ in range(steps):
                dyn.sample_step(state, bias, gamma_centroid=gamma_centroid)
            self._potential_cache[slot] = None
            return
        remaining = steps
        ep = {}
        while remaining > 0:
            chunk = min(remaining, MAX_SAMPLING_STEPS)
            ep.clear()
            try:
                propagate_sampling_block(
                    dyn, state, chunk, thermostat="pile-l",
                    gamma_centroid=gamma_centroid, bias=bias,
                    observe=np.zeros(chunk, dtype=np.uint8),
                    record_energy=False, raise_on_error=True,
                    _endpoint_potential=ep,
                )
            except PropagationError as exc:
                if "exception" in ep:
                    raise ep["exception"] from exc
                raise
            remaining -= chunk
        if "potential" in ep:
            self._store_potential_cache(slot, state.q, dyn.potential, ep["potential"])
        else:
            self._potential_cache[slot] = None

    def advance(self, steps, *, gamma_centroid=1.0):
        """Thermostat all slots, then exchange; roll back the full event on error."""
        steps = _integer(steps, "steps", 1)
        # Reject a changed Hamiltonian across every slot before the first MD
        # call: restoring q/p and RNG cannot undo a provider's external history.
        for dyn, bias in zip(self.dynamics, self.biases):
            _static(dyn.potential)
            if bias is not None:
                _static(bias)
        saved_states = [state.copy() for state in self.states]
        saved_rngs = [copy.deepcopy(dyn.rng.bit_generator.state) for dyn in self.dynamics]
        saved_stats = [copy.deepcopy(dyn.propagation_stats) for dyn in self.dynamics]
        saved_cache = list(self._potential_cache)
        own_rng = copy.deepcopy(self.rng.bit_generator.state)
        labels, attempts, accepts = self.labels.copy(), self.attempts.copy(), self.accepts.copy()
        try:
            for slot, (dyn, state, bias) in enumerate(zip(self.dynamics, self.states, self.biases)):
                self._advance_slot(slot, dyn, state, steps, bias=bias, gamma_centroid=gamma_centroid)
            return self.exchange()
        except Exception:
            for dyn, state, saved, rng, stats in zip(self.dynamics, self.states, saved_states, saved_rngs, saved_stats):
                state.q[:], state.p[:] = saved.q, saved.p
                state.step, state.time = saved.step, saved.time
                dyn.rng.bit_generator.state = rng
                dyn.propagation_stats = stats
            self._potential_cache[:] = saved_cache
            self.rng.bit_generator.state = own_rng
            self.labels[:], self.attempts[:], self.accepts[:] = labels, attempts, accepts
            raise


_ORIGINAL_LOG_ACCEPTANCE_RATIO = ReplicaExchange.log_acceptance_ratio


def exchange_pairs(nstates, scheme="odd_even", sweep=0):
    """Return deterministic neighboring pairs for one workflow sweep.

    ``odd_even`` alternates disjoint even/odd edges. ``adjacent`` performs a
    left-to-right nearest-neighbor sweep, so a walker may cross more than one
    edge in one sweep. The pure ordering is shared by serial and MPI runners.
    """
    nstates = _integer(nstates, "number of replica states", 2)
    sweep = _integer(sweep, "exchange sweep")
    if scheme == "odd_even":
        parity = 0 if nstates == 2 else sweep % 2
        return tuple((i, i + 1) for i in range(parity, nstates - 1, 2))
    if scheme == "adjacent":
        return tuple((i, i + 1) for i in range(nstates - 1))
    raise ValueError("exchange pairing must be odd_even or adjacent")


def metropolis_accept(log_acceptance_ratio, rng):
    """Draw one logarithmic Metropolis decision without exponent overflow."""
    ratio = float(log_acceptance_ratio)
    if np.isnan(ratio):
        raise ValueError("indeterminate replica exchange probability")
    if not callable(getattr(rng, "random", None)):
        raise TypeError("replica exchange RNG must implement random()")
    uniform = float(rng.random())
    if not 0.0 <= uniform < 1.0:
        raise ValueError("replica exchange RNG returned a value outside [0,1)")
    return bool((-np.inf if uniform == 0.0 else np.log(uniform)) < min(0.0, ratio))


def temperature_momentum_scale(beta_from, beta_to):
    """Scale momenta when one walker moves between canonical temperatures."""
    beta_from, beta_to = float(beta_from), float(beta_to)
    if (not np.isfinite(beta_from) or not np.isfinite(beta_to)
            or beta_from <= 0.0 or beta_to <= 0.0):
        raise ValueError("replica inverse temperatures must be positive and finite")
    scale = float(np.sqrt(beta_from / beta_to))
    if not np.isfinite(scale):
        raise ValueError("temperature momentum rescaling is not representable")
    return scale


def _assignment_history(assignments, steps):
    history = np.asarray(assignments)
    clocks = np.asarray(steps)
    if (history.ndim != 2 or history.shape[0] < 1 or history.shape[1] < 2
            or history.dtype.kind not in "iu"
            or clocks.shape != (history.shape[0],) or clocks.dtype.kind not in "iu"
            or clocks[0] != 0 or np.any(np.diff(clocks) <= 0)):
        raise ValueError(
            "replica history must be integer assignments[E,R] with steps[0]=0 and increasing clocks"
        )
    expected = np.arange(history.shape[1])
    if any(not np.array_equal(np.sort(row), expected) for row in history):
        raise ValueError("replica assignments must be permutations")
    return history.astype(np.int64, copy=False), clocks.astype(np.int64, copy=False)


def round_trip_statistics(assignments, steps):
    """Count endpoint-to-endpoint-to-endpoint walks for each walker label."""
    history, clocks = _assignment_history(assignments, steps)
    nstates = history.shape[1]
    counts, durations = [], []
    for walker in range(nstates):
        anchor = None
        reached_other = False
        started = None
        values = []
        for clock, slot in zip(clocks, history[:, walker]):
            if slot not in (0, nstates - 1):
                continue
            endpoint = int(slot == nstates - 1)
            if anchor is None:
                anchor, started = endpoint, int(clock)
            elif endpoint != anchor:
                reached_other = True
            elif reached_other:
                values.append(int(clock) - started)
                started = int(clock)
                reached_other = False
        counts.append(len(values))
        durations.append(values)
    pooled = [value for values in durations for value in values]
    return {
        "completed_per_walker": counts,
        "durations_steps_per_walker": durations,
        "completed_total": int(sum(counts)),
        "mean_duration_steps": None if not pooled else float(np.mean(pooled)),
    }


def state_space_diffusion(assignments, steps, max_lag=20):
    """Return mean-squared thermodynamic-slot displacement versus event lag."""
    history, clocks = _assignment_history(assignments, steps)
    max_lag = _integer(max_lag, "maximum state-space diffusion lag", 1)
    if len(history) < 2:
        return {
            "event_lags": [],
            "mean_step_lags": [],
            "mean_squared_slot_displacement": [],
        }
    limit = min(max_lag, len(history) - 1)
    event_lags, step_lags, msd = [], [], []
    for lag in range(1, limit + 1):
        delta = history[lag:] - history[:-lag]
        event_lags.append(lag)
        step_lags.append(float(np.mean(clocks[lag:] - clocks[:-lag])))
        msd.append(float(np.mean(delta.astype(float) ** 2)))
    return {
        "event_lags": event_lags,
        "mean_step_lags": step_lags,
        "mean_squared_slot_displacement": msd,
    }

static_replicas = _static
