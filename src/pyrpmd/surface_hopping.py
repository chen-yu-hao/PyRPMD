"""Centroid-approximation ring-polymer fewest-switches surface hopping.

All beads occupy one adiabatic surface. Electronic amplitudes evolve at the
centroid; they are stored in a fixed diabatic basis to avoid eigenvector-phase
bookkeeping. Nuclear masses, gradients, time and energies are in atomic units.
This experimental API supports real diabatic matrices with nondegenerate
adiabatic states. Complex-SOC surface hopping requires additional physics and
is deliberately rejected; complex matrices are supported by NRPMD instead.
"""
from dataclasses import dataclass
import copy

import numpy as np

from .dynamics import CayleyIntegrator, State
from .nonadiabatic import _is_self_validating_diabatic, _is_stateless_diabatic, _positive_integer, validate_diabatic_result
from .potentials.base import PotentialError


def _copy_rng_state(value):
    if isinstance(value, dict):
        return {k: _copy_rng_state(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, list):
        return [_copy_rng_state(v) for v in value]
    return value


def _surface(value, nstates):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not 0 <= value < nstates:
        raise ValueError("active_surface must be an integer in [0,nstates)")
    return int(value)


@dataclass
class RPSHState(State):
    """Nuclear ring plus normalized amplitudes in the fixed diabatic basis."""
    coefficients: np.ndarray | None = None
    active_surface: int = 0

    def __post_init__(self):
        super().__post_init__()
        raw = np.asarray(self.coefficients)
        if raw.ndim != 1 or not raw.size or raw.dtype.kind not in "fciu":
            raise ValueError("coefficients must be a numerical vector [S]")
        if not np.isfinite(raw).all() or not np.isclose(np.vdot(raw, raw).real, 1., rtol=0., atol=1e-10):
            raise ValueError("coefficients must be finite and normalized")
        self.coefficients = np.array(raw, dtype=complex, order="C", copy=True)
        self.active_surface = _surface(self.active_surface, raw.size)

    def copy(self):
        return RPSHState(self.q, self.p, self.step, self.time, self.coefficients, self.active_surface)

    def to_dict(self):
        """Detached JSON-compatible state; save the dynamics RNG state as well."""
        return {"q": self.q.tolist(), "p": self.p.tolist(), "step": int(self.step),
                "time": float(self.time), "coefficients_real": self.coefficients.real.tolist(),
                "coefficients_imag": self.coefficients.imag.tolist(),
                "active_surface": int(self.active_surface)}

    @classmethod
    def from_dict(cls, value):
        return cls(value["q"], value["p"], value["step"], value["time"],
                   np.asarray(value["coefficients_real"])+1j*np.asarray(value["coefficients_imag"]),
                   value["active_surface"])


@dataclass(frozen=True)
class HopResult:
    source: int
    target: int
    accepted: bool
    frustrated: bool
    rescaling: str
    ring_energy_change: float


class RPSHDynamics:
    """Centroid RPSH with beadwise adiabatic forces and explicit hop policy.

    ``rescaling='ring'`` conserves the full ring Hamiltonian at a hop by using
    the mean bead gap; the default ``'centroid'`` conserves centroid kinetic energy
    plus the centroid electronic energy. Both shift every bead momentum by the
    same vector parallel to the centroid derivative coupling, leaving internal
    momenta unchanged. Frustrated hops either keep or reverse that component.

    The propagation is an experimental real-symmetric, nonperiodic Python API.
    Optional ``decoherence='edc'`` applies the Granucci--Persico energy-based
    correction after propagation and hopping, using centroid energy gaps and
    centroid kinetic energy. The default ``'none'`` retains coherent amplitudes.
    This does not add a detailed-balance correction or prepare a thermal
    electronic ensemble. Nuclear and electronic timesteps require
    convergence. The outgoing fewest-switches probabilities are never silently
    renormalized when their sum exceeds one: such a step fails transactionally.
    """
    def __init__(self, potential, masses, beta, nbeads, dt, nstates, *, seed=0,
                 native=True, threads=1, integrator="cayley-bcb", electronic_substeps=8,
                 rescaling="centroid", frustrated_hops="keep", gap_tolerance=1e-10,
                 decoherence="none", decoherence_constant=0.1):
        self.potential = potential
        self.nstates = _positive_integer(nstates, "nstates")
        self.integrator = CayleyIntegrator(masses, beta, nbeads, dt, threads=threads,
                                          native=native, scheme=integrator)
        self.dt, self.beta, self.nbeads = float(dt), float(beta), int(nbeads)
        if self.dt <= 0:
            raise ValueError("RPSH dt must be positive")
        self.masses = self.integrator.masses
        self.integrator_name, self.native = self.integrator.scheme, self.integrator.native
        self.electronic_substeps = _positive_integer(electronic_substeps, "electronic_substeps")
        if rescaling not in ("ring", "centroid"):
            raise ValueError("rescaling must be ring or centroid")
        if frustrated_hops not in ("keep", "reverse"):
            raise ValueError("frustrated_hops must be keep or reverse")
        self.rescaling, self.frustrated_hops = rescaling, frustrated_hops
        if isinstance(gap_tolerance, (bool, np.bool_)) or not np.isfinite(gap_tolerance) or gap_tolerance <= 0:
            raise ValueError("gap_tolerance must be positive and finite")
        self.gap_tolerance = float(gap_tolerance)
        if not isinstance(decoherence, str) or decoherence not in ("none", "edc"):
            raise ValueError("decoherence must be none or edc")
        self.decoherence = decoherence
        self.decoherence_constant = None
        if decoherence == "edc":
            constant = np.asarray(decoherence_constant)
            if (constant.ndim != 0 or constant.dtype.kind not in "fiu"
                    or not np.isfinite(constant) or constant <= 0):
                raise ValueError("decoherence_constant must be positive and finite in hartree")
            self.decoherence_constant = float(constant)
            if not np.isfinite(self.decoherence_constant) or self.decoherence_constant <= 0.:
                raise ValueError("decoherence_constant must be representable as a positive finite float")
        self.rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        self.last_hop = None
        self.last_probabilities = tuple(0. for _ in range(self.nstates))
        self._parameters = (self.dt, self.beta, self.nbeads, self.nstates, self.integrator_name,
                            self.electronic_substeps, self.rescaling, self.frustrated_hops, self.gap_tolerance,
                            self.decoherence, self.decoherence_constant)
        self._fsal_cache = None
        self._step_centroid_cache = None
        self._can_fsal = _is_stateless_diabatic(self.potential)
        self._batch_ok = getattr(self.potential, "metadata", {}).get("batch_independent") is not False

    def _check_parameters(self):
        current = (self.dt, self.beta, self.nbeads, self.nstates, self.integrator_name,
                   self.electronic_substeps, self.rescaling, self.frustrated_hops, self.gap_tolerance,
                   self.decoherence, self.decoherence_constant)
        if (current != self._parameters or self.dt != self.integrator.dt or self.beta != self.integrator.beta
                or self.nbeads != self.integrator.nbeads or self.integrator_name != self.integrator.scheme):
            raise ValueError("RPSHDynamics parameters are immutable")

    def _check(self, state):
        self._check_parameters()
        if not isinstance(state, RPSHState):
            raise ValueError("RPSHDynamics requires RPSHState")
        self.integrator._check(state.q, state.p)
        z = state.coefficients
        if (not isinstance(z, np.ndarray) or z.shape != (self.nstates,) or z.dtype != np.complex128
                or not z.flags.c_contiguous or not z.flags.writeable or not np.isfinite(z).all()
                or not np.isclose(np.vdot(z, z).real, 1., rtol=0., atol=1e-10)):
            raise ValueError("invalid normalized RPSH coefficients")
        _surface(state.active_surface, self.nstates)
        if (isinstance(state.step, (bool, np.bool_)) or not isinstance(state.step, (int, np.integer))
                or state.step < 0 or not np.isfinite(state.time)):
            raise ValueError("invalid state clock")
        if np.shares_memory(z, state.q) or np.shares_memory(z, state.p):
            raise ValueError("electronic and nuclear state arrays must not share memory")

    def _adiabatic(self, q, couplings=False):
        if _is_self_validating_diabatic(self.potential, self.nstates):
            r = self.potential.evaluate(q)
        else:
            r = validate_diabatic_result(self.potential.evaluate(q), q.shape, self.nstates)
        if (np.iscomplexobj(r.matrix) and np.any(r.matrix.imag != 0)
                or np.iscomplexobj(r.gradients) and np.any(r.gradients.imag != 0)):
            raise PotentialError("centroid RPSH requires real symmetric matrices; use NRPMD for complex SOC")
        v_real = r.matrix.real if np.iscomplexobj(r.matrix) else r.matrix
        g_real = r.gradients.real if np.iscomplexobj(r.gradients) else r.gradients
        energies, vectors = np.linalg.eigh(v_real)
        gaps = energies[:, None, :] - energies[:, :, None]
        if self.nstates > 1 and np.any(np.abs(gaps[:, ~np.eye(self.nstates, dtype=bool)]) <= self.gap_tolerance):
            raise PotentialError("RPSH adiabatic states are degenerate or below gap_tolerance")
        b_size = len(q)
        s = self.nstates
        atoms = q.shape[1]
        d_len = 3 * atoms
        # u^T @ G: [B, S, S] @ [B, S, S*d] -> [B, S, S, d]
        ut = vectors.swapaxes(1, 2)
        ug = np.matmul(ut, g_real.reshape(b_size, s, s * d_len)).reshape(b_size, s, s, d_len)
        if not couplings:
            gradients = np.sum(ug * ut[..., None], axis=2).reshape(b_size, s, atoms, 3)
            return energies, vectors, gradients
        transformed = np.matmul(
            ug.transpose(0, 1, 3, 2), vectors[:, None, :, :]
        ).transpose(0, 1, 3, 2).reshape(b_size, s, s, atoms, 3)
        index = np.arange(s)
        gradients = transformed[:, index, index].copy()
        gaps[:, index, index] = 1.
        transformed /= gaps[..., None, None]
        transformed[:, index, index] = 0.
        return energies, vectors, gradients, transformed

    def initialize(self, nuclear, active_surface=0, *, adiabatic_coefficients=None):
        """Construct an RPSH state at the nuclear centroid in the requested basis."""
        self._check_parameters()
        self.integrator._check(nuclear.q, nuclear.p)
        active = _surface(active_surface, self.nstates)
        _, u, _ = self._adiabatic(nuclear.q.mean(axis=0, keepdims=True))
        c = np.eye(self.nstates, dtype=complex)[active] if adiabatic_coefficients is None else np.asarray(adiabatic_coefficients)
        if c.shape != (self.nstates,):
            raise ValueError("adiabatic_coefficients must have shape [S]")
        state = RPSHState(nuclear.q, nuclear.p, nuclear.step, nuclear.time, u[0]@c, active)
        self._check(state)
        return state

    def populations(self, state):
        """Centroid adiabatic amplitude populations; separate from active-surface counts."""
        self._check(state)
        _, u, _ = self._adiabatic(state.q.mean(axis=0, keepdims=True))
        return np.abs(u[0].T@state.coefficients)**2

    def energy(self, state):
        """Full active-surface sum-bead propagation Hamiltonian."""
        self._check(state)
        energies, _, _ = self._adiabatic(state.q)
        kinetic = np.sum(state.p**2/(2*self.masses[None, :, None]))
        dq = state.q-np.roll(state.q, -1, axis=0)
        spring = .5*(self.nbeads/self.beta)**2*np.sum(self.masses[None, :, None]*dq*dq)
        return float(energies[:, state.active_surface].sum()+kinetic+spring)

    def _electronic_step(self, coefficients, old_q, new_q, active, *, u0=None, mid_data=None):
        q0, q1 = old_q.mean(axis=0, keepdims=True), new_q.mean(axis=0, keepdims=True)
        velocity = (q1[0] - q0[0]) / self.dt
        if u0 is None:
            _, u0_arr, _ = self._adiabatic(q0)
            u0 = u0_arr[0]
        population = abs((u0.T @ coefficients)[active]) ** 2
        # A zero-weight active surface cannot define conditional FSSH rates.
        if population <= np.finfo(float).eps:
            raise ValueError("active surface has zero electronic population; FSSH probability is undefined")
        z = coefficients.copy()
        transfer = np.zeros(self.nstates)
        m_sub = self.electronic_substeps
        h = self.dt / m_sub
        if mid_data is not None:
            e_mid, u_mid, d_mid = mid_data
        elif (self._can_fsal and _is_stateless_diabatic(self.potential)
              and self._batch_ok and m_sub > 1
              and type(self)._adiabatic is RPSHDynamics._adiabatic
              and "_adiabatic" not in self.__dict__):
            fracs = (np.arange(m_sub, dtype=float) + 0.5) / m_sub
            q_mids = q0 + (q1 - q0) * fracs[:, None, None]
            e_mid, u_mid, _, d_mid = self._adiabatic(q_mids, couplings=True)
        else:
            e_mid = u_mid = d_mid = None
        if e_mid is not None:
            for k in range(m_sub):
                uk = u_mid[k]
                c = uk.T @ z
                phase = np.exp(-0.5j * h * e_mid[k])
                midpoint = c * phase
                vd_active = np.einsum("ac,jac->j", velocity, d_mid[k, active])
                transfer += 2.0 * h * np.real(midpoint[active].conj() * midpoint * vd_active)
                z = uk @ (midpoint * phase)
        else:
            for k in range(m_sub):
                q = q0 + (q1 - q0) * ((k + 0.5) / m_sub)
                e, u, _, d = self._adiabatic(q, couplings=True)
                c = u[0].T @ z
                phase = np.exp(-0.5j * h * e[0])
                midpoint = c * phase
                vd_active = np.einsum("ac,jac->j", velocity, d[0, active])
                # Outgoing probability current -d|c_active|²/dt into each target.
                transfer += 2.0 * h * np.real(midpoint[active].conj() * midpoint * vd_active)
                z = u[0] @ (midpoint * phase)
        probability = np.maximum(transfer / population, 0.)
        probability[active] = 0.
        total = float(probability.sum())
        if not np.isfinite(probability).all() or total > 1. + 1e-12:
            raise ValueError("FSSH probabilities exceed one; reduce the nuclear timestep")
        if total > 1.:
            probability /= total  # Roundoff only; finite timestep excess fails above.
        return z, probability

    def _hop(self, state, target, bead_energies=None):
        source = state.active_surface
        target = _surface(target, self.nstates)
        if source == target:
            return HopResult(source, target, False, False, self.rescaling, 0.)
        q_c = state.q.mean(axis=0, keepdims=True)
        c_cache = self._step_centroid_cache
        if c_cache is not None and np.array_equal(q_c, c_cache[0]):
            e, nac = c_cache[1], c_cache[3]
        else:
            e, _, _, nac = self._adiabatic(q_c, couplings=True)
        if bead_energies is None:
            bead_energies, _, _ = self._adiabatic(state.q)
        ring_gap = float(np.sum(bead_energies[:, target]-bead_energies[:, source]))
        gap = ring_gap/self.nbeads if self.rescaling == "ring" else float(e[0, target]-e[0, source])
        direction = nac[0, source, target].copy()
        norm = float(np.linalg.norm(direction))
        if norm == 0.:
            return HopResult(source, target, False, True, self.rescaling, 0.)
        direction /= norm
        # Eigenvector signs can flip the real NAC. Fix the otherwise ambiguous
        # downhill root at zero projected momentum in a basis-independent way.
        if direction.flat[np.argmax(np.abs(direction))] < 0.:
            direction *= -1.
        pc = state.p.mean(axis=0)
        a = .5*float(np.sum(direction**2/self.masses[:, None]))
        b = float(np.sum(pc*direction/self.masses[:, None]))
        discriminant = b*b-4*a*gap
        if discriminant < 0.:
            if self.frustrated_hops == "reverse":
                state.p -= (b/a)*direction[None]
            return HopResult(source, target, False, True, self.rescaling, 0.)
        root = np.sqrt(discriminant)
        # Rationalized smaller-magnitude root avoids catastrophic cancellation.
        denominator = b+np.copysign(root, b)
        shift = -2*gap/denominator if denominator != 0. else 0.
        if b == 0. and root != 0.:
            shift = root/(2*a)
        old_kinetic = float(np.sum(state.p**2/(2*self.masses[None, :, None])))
        state.p += shift*direction[None]
        state.active_surface = target
        new_kinetic = float(np.sum(state.p**2/(2*self.masses[None, :, None])))
        return HopResult(source, target, True, False, self.rescaling, new_kinetic-old_kinetic+ring_gap)

    def attempt_hop(self, state, target):
        """Attempt one deterministic rescaling; useful for restartable custom drivers."""
        self._check(state)
        trial = state.copy()
        result = self._hop(trial, target)
        self._check(trial)
        state.p[:] = trial.p
        state.active_surface = trial.active_surface
        self.last_hop = result
        return result

    def _apply_decoherence(self, state):
        """Apply centroid EDC to the trial amplitudes after the hop decision.

        Granucci and Persico, J. Chem. Phys. 126, 134114 (2007), Eq. (17),
        damps amplitudes (not populations) on inactive surfaces. Applying that
        prescription to centroid gaps and kinetic energy is an explicit RPSH-CA
        choice. A stationary centroid gives infinite decoherence times and no
        damping, even when the internal ring modes carry kinetic energy.
        """
        if self.decoherence == "none":
            return
        pc = state.p.mean(axis=0)
        kinetic = float(np.sum(pc**2/(2*self.masses[:, None])))
        if not np.isfinite(kinetic):
            raise ValueError("centroid kinetic energy must be finite for EDC")
        if kinetic == 0.:
            return
        q_c = state.q.mean(axis=0, keepdims=True)
        c_cache = self._step_centroid_cache
        if c_cache is not None and np.array_equal(q_c, c_cache[0]):
            energies, vectors = c_cache[1], c_cache[2]
        else:
            energies, vectors, _ = self._adiabatic(q_c)
        c = vectors[0].T@state.coefficients
        active = state.active_surface
        inactive = np.arange(self.nstates) != active
        # This form of 1/tau remains finite as kinetic energy tends to zero.
        # Avoid an overflowing sum kinetic + C for large finite input values.
        with np.errstate(over="ignore"):
            factor = 1./(1.+self.decoherence_constant/kinetic)
        if factor == 0.:
            return
        with np.errstate(over="ignore"):
            damping = np.exp(-self.dt*(np.abs(energies[0]-energies[0, active])*factor))
        damped = c.copy()
        damped[inactive] *= damping[inactive]
        if np.array_equal(damped, c):
            return
        active_magnitude = abs(c[active])
        if active_magnitude == 0.:
            raise ValueError("EDC cannot restore a zero active-state amplitude without a phase")
        inactive_population = float(np.vdot(damped[inactive], damped[inactive]).real)
        active_population = 1.-inactive_population
        if active_population < -1e-10:
            raise ValueError("invalid electronic norm in EDC")
        # Using the phase avoids overflowing a complex division when an
        # otherwise valid active amplitude is subnormal after a hop.
        damped[active] = np.exp(1j*np.angle(c[active]))*np.sqrt(max(active_population, 0.))
        state.coefficients[:] = vectors[0]@damped

    def step(self, state):
        self._check(state)
        trial = state.copy()
        saved_rng = _copy_rng_state(self.rng.bit_generator.state)
        can_cache = (
            self._can_fsal
            and _is_stateless_diabatic(self.potential)
            and type(self)._adiabatic is RPSHDynamics._adiabatic
            and "_adiabatic" not in self.__dict__
        )
        can_batch = (
            can_cache
            and self._batch_ok
            and type(self)._electronic_step is RPSHDynamics._electronic_step
            and "_electronic_step" not in self.__dict__
        )
        try:
            cache = self._fsal_cache if can_cache else None
            u0 = None
            if (cache is not None and cache[0] == id(self.potential)
                    and cache[1].shape == trial.q.shape and np.array_equal(trial.q, cache[1])):
                gradient0 = cache[2]
                u0 = cache[3]
            else:
                if can_batch:
                    q0_c = trial.q.mean(axis=0, keepdims=True)
                    _, u_b0, grad_b0 = self._adiabatic(np.concatenate((trial.q, q0_c), axis=0))
                    gradient0 = grad_b0[:self.nbeads]
                    u0 = u_b0[self.nbeads]
                else:
                    _, _, gradient0 = self._adiabatic(trial.q)
            trial.p -= 0.5 * self.dt * gradient0[:, trial.active_surface]
            self.integrator.free_step(trial.q, trial.p)
            q1_c = trial.q.mean(axis=0, keepdims=True)
            if can_batch:
                q0_c = state.q.mean(axis=0, keepdims=True)
                m_sub = self.electronic_substeps
                fracs = (np.arange(m_sub, dtype=float) + 0.5) / m_sub
                q_mids = q0_c + (q1_c - q0_c) * fracs[:, None, None]
                stacked = np.concatenate((trial.q, q1_c, q_mids), axis=0)
                e_all, u_all, g_all, d_all = self._adiabatic(stacked, couplings=True)
                p_n = self.nbeads
                energies = e_all[:p_n]
                gradient = g_all[:p_n]
                self._step_centroid_cache = (
                    q1_c, e_all[p_n:p_n + 1], u_all[p_n:p_n + 1], d_all[p_n:p_n + 1]
                )
                u1_c = u_all[p_n]
                mid_data = (e_all[p_n + 1:], u_all[p_n + 1:], d_all[p_n + 1:])
            else:
                energies, _, gradient = self._adiabatic(trial.q)
                u1_c = None
                mid_data = None
            trial.p -= 0.5 * self.dt * gradient[:, trial.active_surface]
            if mid_data is not None:
                z, probabilities = self._electronic_step(
                    state.coefficients, state.q, trial.q, trial.active_surface,
                    u0=u0, mid_data=mid_data,
                )
            else:
                z, probabilities = self._electronic_step(
                    state.coefficients, state.q, trial.q, trial.active_surface
                )
            trial.coefficients[:] = z
            hop = None
            if probabilities.sum() > 0.:
                target = int(np.searchsorted(np.cumsum(probabilities), self.rng.random(), side="right"))
                if target < self.nstates:
                    hop = self._hop(trial, target, energies)
            self._apply_decoherence(trial)
            trial.step = int(trial.step) + 1
            trial.time += self.dt
            self._check(trial)
        except BaseException:
            self._fsal_cache = None
            self.rng.bit_generator.state = saved_rng
            raise
        finally:
            self._step_centroid_cache = None
        state.q[:], state.p[:], state.coefficients[:] = trial.q, trial.p, trial.coefficients
        state.active_surface = trial.active_surface
        state.step, state.time = trial.step, trial.time
        self.last_hop = hop
        self.last_probabilities = tuple(float(x) for x in probabilities)
        if can_cache and u1_c is not None:
            self._fsal_cache = (id(self.potential), trial.q.copy(), gradient, u1_c)
        return state
