"""Two-state centroid-approximation RP-MASH with resolved equator events.

Equations 36, 44--50 of Cao, Suarez and Kretchmer,
doi:10.26434/chemrxiv-2025-xps2g (2025 preprint).  This is CA-RP-MASH,
not the bead-average variant, FSSH, or a multistate extension.  Real symmetric
diabatic matrices with nonzero adiabatic gaps are required.  Atomic units.
"""
from dataclasses import dataclass
import copy
import numbers

import numpy as np
from scipy.integrate import solve_ivp

from .dynamics import CayleyIntegrator, State, _state_clock
from .nonadiabatic import _is_self_validating_diabatic, _is_stateless_diabatic, _positive_integer, validate_diabatic_result
from .potentials.base import PotentialError
from .spin_mapping import _pauli_components, _spin_kernel, _two_state_index, _unit_vectors


_YOSHIDA_W1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
_YOSHIDA_W0 = 1.0 - 2.0 * _YOSHIDA_W1
_YOSHIDA_C1 = 0.5 * _YOSHIDA_W1
_YOSHIDA_C2 = 0.5 * (_YOSHIDA_W1 + _YOSHIDA_W0)


def _rodrigues_rotate(spin, omega, duration):
    """Exact unit-norm rotation of Bloch vector ``spin`` under ``dS/dt = omega x S``."""
    vx = duration * omega[0]
    vy = duration * omega[1]
    vz = duration * omega[2]
    theta = float(np.sqrt(vx * vx + vy * vy + vz * vz))
    if theta == 0.0:
        return spin.copy()
    inv = 1.0 / theta
    kx, ky, kz = vx * inv, vy * inv, vz * inv
    c = float(np.cos(theta))
    s = float(np.sin(theta))
    sx, sy, sz = float(spin[0]), float(spin[1]), float(spin[2])
    dot = (kx * sx + ky * sy + kz * sz) * (1.0 - c)
    cx = ky * sz - kz * sy
    cy = kz * sx - kx * sz
    cz = kx * sy - ky * sx
    return np.array([sx * c + cx * s + kx * dot,
                     sy * c + cy * s + ky * dot,
                     sz * c + cz * s + kz * dot], dtype=np.float64)


def _positive_scalar(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be positive and finite")
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be positive and finite") from error
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return value


@dataclass
class RPMASHState(State):
    """One fixed-diabatic unit Bloch vector and a common active ring surface.

    ``active_surface`` is 0 (lower) or 1 (upper).  ``sampling`` records the
    electronic preparation, not an electronic thermal distribution.
    """
    spin: np.ndarray | None = None
    active_surface: int = 0
    sampling: str = "custom"

    def __post_init__(self):
        super().__post_init__()
        self.spin = _unit_vectors(self.spin, (3,))
        self.active_surface = _two_state_index(self.active_surface, "active_surface")
        if self.sampling not in ("custom", "population", "uniform-sphere"):
            raise ValueError("sampling must be custom, population or uniform-sphere")

    def copy(self):
        return RPMASHState(self.q, self.p, self.step, self.time, self.spin, self.active_surface, self.sampling)

    def populations(self):
        """Unweighted active-surface indicator in the centroid adiabatic basis.

        Its average is a population estimate only for the corresponding
        population importance sampling.  Uniform-sphere samples instead need
        the operator-pair weights in ``RPMASHDynamics.correlation``.
        """
        return np.eye(2)[self.active_surface]

    def spin_density_matrix(self):
        """Electronic propagation diagnostic, NOT the MASH density estimator."""
        return _spin_kernel(self.spin, 0.5)


@dataclass(frozen=True)
class MASHHop:
    time: float
    source: int
    target: int
    accepted: bool
    frustrated: bool
    ring_energy_gap: float
    energy_error: float


class RPMASHDynamics:
    """Deterministic CA-RP-MASH using adaptive DOP853 plus equator root finding.

    Every bead feels its own active adiabatic force; the electronic spin
    evolves with V at the centroid.  Equator events rescale all momenta along
    the centroid derivative coupling using the full ring energy gap.  An
    energetically forbidden upward hop reflects the mass-weighted NAC
    momentum component, leaving the active surface unchanged.

    ``dt`` is the output/advance interval.  ``rtol``, ``atol`` and ``max_step``
    control internal integration and event resolution.  This CPU reference
    driver does not use a Cayley splitting or claim a symplectic MASH map.
    """
    _method_label = "CA-RP-MASH"

    def __init__(self, potential, masses, beta, nbeads, dt, nstates=2, *, seed=0,
                 rtol=1e-9, atol=1e-11, max_step=None, max_events=64,
                 gap_tolerance=1e-10, native=False, threads=1,
                 integrator="adaptive-dop853"):
        if _positive_integer(nstates, "nstates") != 2:
            raise ValueError("RPMASHDynamics implements exactly two electronic states")
        if native is not False:
            raise ValueError(f"{self._method_label} currently uses the CPU adaptive reference solver; native must be False")
        if integrator not in ("adaptive-dop853", "symplectic"):
            raise ValueError("integrator must be 'adaptive-dop853' or 'symplectic'")
        self._validator = CayleyIntegrator(masses, beta, nbeads, dt, native=False, threads=threads)
        self._free_plan = CayleyIntegrator(masses, beta, nbeads, dt, native=False, threads=1,
                                           scheme="normal-mode-bab")
        self.masses = self._validator.masses
        self.beta, self.dt, self.nbeads, self.nstates = float(beta), float(dt), int(nbeads), 2
        self.dt = _positive_scalar(self.dt, "dt")
        self.rtol, self.atol = _positive_scalar(rtol, "rtol"), _positive_scalar(atol, "atol")
        self.max_step = self.dt / 4.0 if max_step is None else _positive_scalar(max_step, "max_step")
        self.max_events = _positive_integer(max_events, "max_events")
        self.gap_tolerance = _positive_scalar(gap_tolerance, "gap_tolerance")
        self.potential = potential
        self.rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        self.integrator_name, self.native = integrator, False
        self.last_hops, self.last_hop = (), None
        self._parameters = (self.beta, self.dt, self.nbeads, self.nstates, self.rtol, self.atol,
                            self.max_step, self.max_events, self.gap_tolerance, self.integrator_name, self.native)
        self._fsal_cache = None
        self._step_eval_cache = None
        self._can_fsal = _is_stateless_diabatic(self.potential)
        self._batch_ok = getattr(self.potential, "metadata", {}).get("batch_independent") is not False
        self._yoshida_plans = None
        self._prefer_yoshida = False

    def _check_parameters(self):
        if ((self.beta, self.dt, self.nbeads, self.nstates, self.rtol, self.atol, self.max_step,
             self.max_events, self.gap_tolerance, self.integrator_name, self.native) != self._parameters
                or self.beta != self._validator.beta or self.dt != self._validator.dt
                or self.nbeads != self._validator.nbeads):
            raise ValueError("RPMASHDynamics parameters are immutable")

    def _evaluate(self, q):
        if _is_self_validating_diabatic(self.potential, 2):
            value = self.potential.evaluate(q)
        else:
            value = validate_diabatic_result(self.potential.evaluate(q), q.shape, 2)
        if (np.iscomplexobj(value.matrix) and np.any(np.abs(value.matrix.imag) > 1e-12)
                or np.iscomplexobj(value.gradients) and np.any(np.abs(value.gradients.imag) > 1e-12)):
            raise PotentialError(f"{self._method_label} requires real symmetric matrices; complex SOC is not implemented")
        # Treat accepted imaginary roundoff as zero consistently: the real
        # adiabatic frame below must not contain a residual y-field.
        if np.iscomplexobj(value.matrix):
            value.matrix = np.ascontiguousarray(value.matrix.real)
        if np.iscomplexobj(value.gradients):
            value.gradients = np.ascontiguousarray(value.gradients.real)
        return value

    def _electronic(self, q):
        value = self._evaluate(q)
        scalar, field, dscalar, dfield = _pauli_components(value.matrix, value.gradients)
        magnitude = np.sqrt(field[:, 0]**2 + field[:, 1]**2 + field[:, 2]**2)
        if np.any(2.0 * magnitude <= self.gap_tolerance):
            raise PotentialError(f"{self._method_label} requires a nondegenerate adiabatic gap")
        axis = field / magnitude[:, None]
        dmag = np.sum(axis[:, :, None, None] * dfield, axis=1)
        return scalar, field, magnitude, axis, dscalar, dfield, dmag

    def _electronic_pair(self, q):
        """Return ``(bead_vals, centroid_vals)`` in one stacked PES call when possible."""
        sc = self._step_eval_cache
        if sc is not None and sc[0].shape == q.shape and np.array_equal(q, sc[0]):
            return sc[1], sc[2]
        if self.nbeads == 1:
            vals = self._electronic(q)
            result = (vals, vals)
        elif self._batch_ok and type(self)._electronic is RPMASHDynamics._electronic:
            q_c = q.mean(axis=0, keepdims=True)
            stacked = np.concatenate((q, q_c), axis=0)
            all_vals = self._electronic(stacked)
            p_n = self.nbeads
            b_vals = tuple(arr[:p_n] for arr in all_vals)
            c_vals = tuple(arr[p_n:p_n + 1] for arr in all_vals)
            result = (b_vals, c_vals)
        else:
            b_vals = self._electronic(q)
            c_vals = self._electronic(q.mean(axis=0, keepdims=True))
            result = (b_vals, c_vals)
        if self._step_eval_cache is not None or getattr(self, "_in_step", False):
            self._step_eval_cache = (q.copy(), result[0], result[1])
        return result

    def _frame(self, q):
        """Right-handed adiabatic Pauli axes; no eigenvector phase choices."""
        sc = self._step_eval_cache
        if sc is not None and len(q) == 1 and np.array_equal(q, sc[0].mean(axis=0, keepdims=True)):
            values = sc[2]
        else:
            values = self._electronic(q)
        axis = values[3]
        xaxis = np.stack((axis[:, 2], np.zeros(len(axis)), -axis[:, 0]), axis=1)
        yaxis = np.broadcast_to([0.0, 1.0, 0.0], axis.shape)
        return np.stack((xaxis, yaxis, axis), axis=-1), values

    def _check(self, state):
        self._check_parameters()
        if not isinstance(state, RPMASHState):
            raise ValueError("RPMASHDynamics requires RPMASHState")
        self._validator._check(state.q, state.p)
        _state_clock(state.step, state.time)
        value = state.spin
        if (not isinstance(value, np.ndarray) or value.shape != (3,) or value.dtype != np.float64
                or not value.flags.writeable or not value.flags.c_contiguous or not np.isfinite(value).all()
                or not np.isclose(value @ value, 1.0, rtol=0.0, atol=1e-8)):
            raise ValueError("invalid unit spin vector")
        _two_state_index(state.active_surface, "active_surface")
        if state.sampling not in ("custom", "population", "uniform-sphere"):
            raise ValueError("invalid sampling mode")
        arrays = (state.q, state.p, state.spin)
        if any(np.shares_memory(a, b) for i, a in enumerate(arrays) for b in arrays[i+1:]):
            raise ValueError("state arrays must not share memory")
        _, values = self._frame(state.q.mean(axis=0, keepdims=True))
        if (2 * state.active_surface - 1) * float(state.spin @ values[3][0]) < -1e-8:
            raise ValueError("active surface is inconsistent with the centroid spin hemisphere")

    def initialize(self, nuclear, active_surface=None, *, sampling="population", rng=None):
        """Prepare an electronic ensemble while copying the nuclear parent.

        ``population`` draws Sz = +/-sqrt(U), phi uniformly, for a specified
        initial adiabatic state (default lower).  ``uniform-sphere`` draws
        Sz uniformly on [-1,1] and requires operator-pair correlation weights.
        No focused pole approximation or stochastic hopping is used.
        """
        self._check_parameters()
        if not isinstance(nuclear, State):
            raise ValueError("initialize requires a nuclear State")
        self._validator._check(nuclear.q, nuclear.p)
        if sampling not in ("population", "uniform-sphere"):
            raise ValueError("sampling must be population or uniform-sphere")
        if sampling == "uniform-sphere" and active_surface is not None:
            raise ValueError("uniform-sphere sampling determines the initial active surface")
        active = 0 if active_surface is None else _two_state_index(active_surface, "active_surface")
        frame, _ = self._frame(nuclear.q.mean(axis=0, keepdims=True))
        generator = self.rng if rng is None else (rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng))
        snapshot = copy.deepcopy(generator.bit_generator.state)
        try:
            if sampling == "population":
                # Avoid the measure-zero equator endpoint without rejection or
                # a finite-width cutoff in the target distribution.
                sz = (2 * active - 1) * np.sqrt(1.0 - generator.random())
            else:
                sz = generator.uniform(-1.0, 1.0)
                active = int(sz > 0.0)
            phi = generator.uniform(0.0, 2.0 * np.pi)
            transverse = np.sqrt(max(0.0, 1.0 - sz * sz))
            spin = frame[0] @ np.array([transverse * np.cos(phi), transverse * np.sin(phi), sz])
            state = RPMASHState(nuclear.q, nuclear.p, nuclear.step, nuclear.time, spin, active, sampling)
            self._check(state)
        except Exception:
            generator.bit_generator.state = snapshot
            raise
        return state

    def populations(self, state):
        self._check(state)
        return state.populations()

    def spin_density_matrix(self, state):
        """Pure electronic spin diagnostic; not a MASH observable estimator."""
        self._check(state)
        return state.spin_density_matrix()

    def electronic_norm(self, state):
        self._check(state)
        return float(state.spin @ state.spin)

    def _unpack(self, y):
        size = int(np.prod(self._validator.shape))
        return y[:size].reshape(self._validator.shape), y[size:2*size].reshape(self._validator.shape), y[-3:]

    def _rhs(self, t, y, active):
        q, p, spin = self._unpack(y)
        b_vals, c_vals = self._electronic_pair(q)
        dscalar, dmag = b_vals[4], b_vals[6]
        field = c_vals[1][0]
        spring = (self.nbeads / self.beta) ** 2 * self.masses[None, :, None] * (2*q - np.roll(q, 1, axis=0) - np.roll(q, -1, axis=0))
        force = -dscalar - (2 * active - 1) * dmag - spring
        fx, fy, fz = float(field[0]), float(field[1]), float(field[2])
        sx, sy, sz = float(spin[0]), float(spin[1]), float(spin[2])
        ds = np.array([2.0 * (fy * sz - fz * sy),
                       2.0 * (fz * sx - fx * sz),
                       2.0 * (fx * sy - fy * sx)], dtype=np.float64)
        return np.concatenate(((p / self.masses[None, :, None]).ravel(), force.ravel(), ds))

    def _event_value(self, y, active):
        q, p, spin = self._unpack(y)
        sc = self._step_eval_cache
        if sc is not None and sc[0].shape == q.shape and np.array_equal(q, sc[0]):
            _, _, magnitude, axis, _, dfield, dmag = sc[2]
        else:
            _, _, magnitude, axis, _, dfield, dmag = self._electronic(q.mean(axis=0, keepdims=True))
        sign = 2 * active - 1
        value = sign * float(axis[0] @ spin)
        # A constant or outgoing equatorial spin must not be re-detected as an
        # incoming hop at time zero.  Only a roundoff-width region is affected.
        if abs(value) <= 64.0 * np.finfo(float).eps:
            daxis = (dfield[0] - axis[0, :, None, None] * dmag[0]) / magnitude[0]
            rate = sign * np.einsum("i,iac,ac->", spin, daxis, (p / self.masses[None, :, None]).mean(axis=0))
            if rate >= 0.0:
                return 64.0 * np.finfo(float).eps
        return value

    def _impulse(self, q, p, source, event_time):
        """Solve energy conservation along the centroid NAC, for any masses."""
        b_vals, c_vals = self._electronic_pair(q)
        _, field, magnitude, _, _, dfield, _ = c_vals
        direction = (field[0, 0] * dfield[0, 2] - field[0, 2] * dfield[0, 0]) / (2.0 * magnitude[0] ** 2)
        scale = np.linalg.norm(direction)
        if not np.isfinite(scale) or scale == 0.0:
            raise ValueError("equator crossing has no finite nonzero centroid derivative coupling")
        direction = np.broadcast_to(direction / scale, p.shape)
        a = 0.5 * float(np.sum(direction ** 2 / self.masses[None, :, None]))
        b = float(np.sum(p * direction / self.masses[None, :, None]))
        if b == 0.0:
            raise ValueError("grazing equator crossing has zero velocity along the derivative coupling")
        target = 1 - source
        gap = float(2.0 * (2 * target - 1) * np.sum(b_vals[2]))
        discriminant = b*b - 4.0*a*gap
        tolerance = 64.0 * np.finfo(float).eps * max(b*b, abs(4.0*a*gap), np.finfo(float).tiny)
        accepted = discriminant >= -tolerance
        if accepted:
            root = np.sqrt(max(0.0, discriminant))
            # This algebraically equivalent form avoids subtracting nearly
            # equal momenta for a small electronic energy change.
            denominator = b + np.copysign(root, b)
            change = -2.0 * gap / denominator
        else:
            change = -b / a
        updated = p + change * direction
        kinetic_change = float(np.sum((updated**2 - p**2) / (2.0 * self.masses[None, :, None])))
        error = kinetic_change + (gap if accepted else 0.0)
        if not np.isfinite(updated).all() or not np.isfinite(error):
            raise ValueError("momentum rescaling overflow")
        return updated, MASHHop(event_time, source, target, bool(accepted), not accepted, gap, error)

    def _ring_energy(self, q, p, active, b_vals):
        potential = np.sum(b_vals[0] + (2 * active - 1) * b_vals[2])
        kinetic = np.sum(p**2 / (2.0 * self.masses[None, :, None]))
        dq = q - np.roll(q, -1, axis=0)
        spring = 0.5 * (self.nbeads / self.beta)**2 * np.sum(self.masses[None, :, None] * dq * dq)
        return float(potential + kinetic + spring)

    def _get_yoshida_plans(self):
        if self._yoshida_plans is None:
            p1 = CayleyIntegrator(self.masses, self.beta, self.nbeads, _YOSHIDA_W1 * self.dt,
                                  native=False, threads=1, scheme="normal-mode-bab")
            p2 = CayleyIntegrator(self.masses, self.beta, self.nbeads, abs(_YOSHIDA_W0) * self.dt,
                                  native=False, threads=1, scheme="normal-mode-bab")
            self._yoshida_plans = (p1, p2)
        return self._yoshida_plans

    def _try_yoshida_step(self, trial, b0, c0, f0, h0, e0, sz0):
        active = trial.active_surface
        sign = 2 * active - 1
        s0 = trial.spin
        dt = self.dt
        p_d1, p_d2 = self._get_yoshida_plans()

        q = trial.q.copy()
        p = trial.p + (_YOSHIDA_C1 * dt) * f0
        s = _rodrigues_rotate(s0, 2.0 * h0, _YOSHIDA_C1 * dt)
        p_d1.free_step(q, p)
        ba, ca = self._electronic_pair(q)
        fa = -ba[4] - sign * ba[6]
        ha = ca[1][0]
        sza = sign * float(ca[3][0] @ s)
        if sza <= 1e-4:
            return None

        p += (_YOSHIDA_C2 * dt) * fa
        s = _rodrigues_rotate(s, 2.0 * ha, _YOSHIDA_C2 * dt)
        p *= -1.0
        p_d2.free_step(q, p)
        p *= -1.0
        bb, cb = self._electronic_pair(q)
        fb = -bb[4] - sign * bb[6]
        hb = cb[1][0]
        szb = sign * float(cb[3][0] @ s)
        if szb <= 1e-4:
            return None

        p += (_YOSHIDA_C2 * dt) * fb
        s = _rodrigues_rotate(s, 2.0 * hb, _YOSHIDA_C2 * dt)
        p_d1.free_step(q, p)
        b1, c1 = self._electronic_pair(q)
        f1 = -b1[4] - sign * b1[6]
        h1 = c1[1][0]
        p += (_YOSHIDA_C1 * dt) * f1
        s = _rodrigues_rotate(s, 2.0 * h1, _YOSHIDA_C1 * dt)
        if not (np.isfinite(q).all() and np.isfinite(p).all() and np.isfinite(s).all()):
            return None

        sz1 = sign * float(c1[3][0] @ s)
        max_mag = max(float(c0[2][0]), float(ca[2][0]), float(cb[2][0]), float(c1[2][0]))
        max_rot = max(
            float(np.arccos(np.clip(float(c0[3][0] @ ca[3][0]), -1.0, 1.0))),
            float(np.arccos(np.clip(float(ca[3][0] @ cb[3][0]), -1.0, 1.0))),
            float(np.arccos(np.clip(float(cb[3][0] @ c1[3][0]), -1.0, 1.0))),
        )
        dtheta = 2.0 * _YOSHIDA_W1 * dt * max_mag + max_rot
        if dtheta > 0.35 or min(sz0, sza, szb, sz1) <= max(1e-4, 1.5 * dtheta):
            return None

        e1 = self._ring_energy(q, p, active, b1)
        tol_e = self.atol + self.rtol * max(1.0, abs(e0))
        if not np.isfinite(e1) or abs(e1 - e0) > tol_e:
            return None
        s_strang2 = _rodrigues_rotate(_rodrigues_rotate(s0, 2.0 * h0, 0.5 * dt), 2.0 * h1, 0.5 * dt)
        diff_s = float(np.linalg.norm(s - s_strang2))
        tol_s = 0.25 * (self.atol + self.rtol)
        if diff_s > 1e-3 or diff_s * max(dtheta * dtheta, diff_s ** (2.0 / 3.0)) > 0.1 * tol_s:
            return None
        df_max = max(
            float(np.max(np.abs(fa - f0))),
            float(np.max(np.abs(fb - fa))),
            float(np.max(np.abs(f1 - fb))),
            float(np.max(np.abs(f1 - f0))),
        )
        f_scale = max(float(np.max(np.abs(f0))), float(np.max(np.abs(f1))), 1e-30)
        rel2 = min(1.0, (df_max / f_scale) ** 2 + dtheta * dtheta)
        tol_p = self.atol + self.rtol * max(float(np.max(np.abs(trial.p))), float(np.max(np.abs(p))))
        tol_q = self.atol + self.rtol * max(float(np.max(np.abs(trial.q))), float(np.max(np.abs(q))))
        if (dt / 6.0) * df_max * rel2 > 0.1 * tol_p:
            return None
        if (dt * dt / 12.0) * (df_max / float(np.min(self.masses))) * rel2 > 0.1 * tol_q:
            return None
        return q, p, s, (b1, c1), (active, f0, h0)

    def _try_symplectic_step(self, trial, prev_derivs):
        if self.integrator_name != "symplectic" and self.dt > 4.0 * self.max_step + 1e-15:
            return None
        active = trial.active_surface
        sign = 2 * active - 1
        b0, c0 = self._electronic_pair(trial.q)
        s0 = trial.spin
        sz0 = sign * float(c0[3][0] @ s0)
        if sz0 <= 1e-4:
            return None
        f0 = -b0[4] - sign * b0[6]
        h0 = c0[1][0]
        e0 = self._ring_energy(trial.q, trial.p, active, b0)

        if self._prefer_yoshida and self.integrator_name != "symplectic":
            y4 = self._try_yoshida_step(trial, b0, c0, f0, h0, e0, sz0)
            if y4 is not None:
                return y4
            self._prefer_yoshida = False
            return None

        q1 = trial.q.copy()
        p1 = trial.p + 0.5 * self.dt * f0
        self._free_plan.free_step(q1, p1)
        b1, c1 = self._electronic_pair(q1)
        f1 = -b1[4] - sign * b1[6]
        h1 = c1[1][0]
        p1 += 0.5 * self.dt * f1

        s_mid = _rodrigues_rotate(s0, 2.0 * h0, 0.5 * self.dt)
        s1 = _rodrigues_rotate(s_mid, 2.0 * h1, 0.5 * self.dt)
        s_trap = _rodrigues_rotate(s0, h0 + h1, self.dt)
        if not (np.isfinite(q1).all() and np.isfinite(p1).all() and np.isfinite(s1).all()):
            return None

        sz1 = sign * float(c1[3][0] @ s1)
        axis_mid = 0.5 * (c0[3][0] + c1[3][0])
        sz_mid = sign * float(axis_mid @ s_mid)
        axis_dot = float(np.clip(float(c0[3][0] @ c1[3][0]), -1.0, 1.0))
        dtheta = 2.0 * self.dt * max(float(c0[2][0]), float(c1[2][0])) + float(np.arccos(axis_dot))
        if sz1 <= 0.0 or sz_mid <= 0.0 or min(sz0, sz1, sz_mid) <= max(1e-4, dtheta):
            return None

        if self.integrator_name != "symplectic":
            e1 = self._ring_energy(q1, p1, active, b1)
            de = abs(e1 - e0)
            tol_e = self.atol + self.rtol * max(1.0, abs(e0))
            df = f1 - f0
            err_q = (self.dt * self.dt / 12.0) * float(np.max(np.abs(df / self.masses[None, :, None])))
            tol_q = self.atol + self.rtol * max(float(np.max(np.abs(trial.q))), float(np.max(np.abs(q1))))
            err_s_comm = float(np.linalg.norm(s1 - s_trap))
            tol_s = 0.25 * (self.atol + self.rtol)
            if prev_derivs is not None and prev_derivs[0] == active:
                f_prev, h_prev = prev_derivs[1], prev_derivs[2]
                err_p = (self.dt / 12.0) * float(np.max(np.abs(f1 - 2.0 * f0 + f_prev)))
                err_h = (self.dt / 6.0) * float(np.linalg.norm(h1 - 2.0 * h0 + h_prev))
            else:
                err_p = (self.dt / 6.0) * float(np.max(np.abs(df)))
                dh = self.dt * float(np.linalg.norm(h1 - h0))
                err_h = dh * dh
            tol_p = self.atol + self.rtol * max(float(np.max(np.abs(trial.p))), float(np.max(np.abs(p1))))
            if de > tol_e or err_q > tol_q or err_s_comm > tol_s or err_p > tol_p or err_h > tol_s:
                if dtheta <= 0.25 and min(sz0, sz1, sz_mid) > max(1e-4, 2.0 * dtheta):
                    y4 = self._try_yoshida_step(trial, b0, c0, f0, h0, e0, sz0)
                    if y4 is not None:
                        self._prefer_yoshida = True
                        return y4
                return None
        return q1, p1, s1, (b1, c1), (active, f0, h0)

    def _can_cache_electronic(self):
        return (
            self._can_fsal
            and _is_stateless_diabatic(self.potential)
            and type(self)._electronic is RPMASHDynamics._electronic
            and "_electronic" not in self.__dict__
        )

    def step(self, state):
        can_cache = self._can_cache_electronic()
        self._in_step = True
        self._step_eval_cache = None
        prev_derivs = None
        try:
            cache = self._fsal_cache if can_cache else None
            if (cache is not None and cache[0] == id(self.potential)
                    and isinstance(state, State) and isinstance(state.q, np.ndarray)
                    and cache[1].shape == state.q.shape and np.array_equal(state.q, cache[1])):
                self._step_eval_cache = (cache[1], cache[2], cache[3])
                prev_derivs = cache[4]
            self._check(state)
            trial = state.copy()
            try:
                symp = self._try_symplectic_step(trial, prev_derivs)
            except PotentialError:
                if self.integrator_name == "symplectic":
                    raise
                self._prefer_yoshida = False
                symp = None
            if symp is not None:
                q, p, spin, end_vals, next_derivs = symp
                events = []
                self._step_eval_cache = (q.copy(), end_vals[0], end_vals[1])
            else:
                y = np.concatenate((trial.q.ravel(), trial.p.ravel(), trial.spin))
                elapsed, events = 0.0, []
                while elapsed < self.dt:
                    active = trial.active_surface
                    def event(t, value):
                        return self._event_value(value, active)
                    event.terminal, event.direction = True, -1.0
                    solution = solve_ivp(lambda t, value: self._rhs(t, value, active), (elapsed, self.dt), y,
                                         method="DOP853", rtol=self.rtol, atol=self.atol,
                                         max_step=self.max_step, events=event)
                    if not solution.success or not np.isfinite(solution.y[:, -1]).all():
                        raise ValueError(self._method_label + " integration failed: " + solution.message)
                    y = solution.y[:, -1].copy()
                    elapsed = float(solution.t[-1])
                    if not solution.t_events[0].size:
                        break
                    if len(events) >= self.max_events:
                        raise ValueError(f"too many {self._method_label} equator events; reduce dt or inspect a grazing crossing")
                    q, p, spin = self._unpack(y)
                    updated, hop = self._impulse(q, p, active, state.time + elapsed)
                    p[:] = updated
                    if hop.accepted:
                        trial.active_surface = hop.target
                    events.append(hop)
                q, p, spin = self._unpack(y)
                next_derivs = None
            trial.q[:], trial.p[:], trial.spin[:] = q, p, spin
            trial.step += 1
            trial.time += self.dt
            self._check(trial)
            end_cache = self._step_eval_cache
        except BaseException:
            self._fsal_cache = None
            raise
        finally:
            self._in_step = False
            self._step_eval_cache = None
        for key in ("q", "p", "spin"):
            getattr(state, key)[:] = getattr(trial, key)
        state.step, state.time, state.active_surface = trial.step, trial.time, trial.active_surface
        self.last_hops = tuple(events)
        self.last_hop = events[-1] if events else None
        if (can_cache and end_cache is not None
                and end_cache[0].shape == state.q.shape and np.array_equal(state.q, end_cache[0])):
            self._fsal_cache = (id(self.potential), state.q.copy(), end_cache[1], end_cache[2], next_derivs)
        else:
            self._fsal_cache = None
        return state

    def energy(self, state):
        """Full ring active-surface energy, conserved across accepted hops."""
        self._check(state)
        scalar, _, magnitude, _, _, _, _ = self._electronic(state.q)
        potential = np.sum(scalar + (2 * state.active_surface - 1) * magnitude)
        kinetic = np.sum(state.p**2 / (2.0 * self.masses[None, :, None]))
        dq = state.q - np.roll(state.q, -1, axis=0)
        spring = 0.5 * (self.nbeads / self.beta)**2 * np.sum(self.masses[None, :, None] * dq**2)
        return float(potential + kinetic + spring)

    def correlation(self, initial, final, initial_operator, final_operator, *, basis="diabatic"):
        """One uniform-full-sphere contribution to Tr[A B(t)], paper Eq. 29.

        A and B are Hermitian 2x2 matrices.  ``basis='adiabatic'`` uses the
        order (upper, lower), matching sigma_z = diag(+1,-1); ``diabatic``
        uses the provider's fixed basis.  Average contributions over complete
        independent initial trajectories; do not divide by sampled weights.
        Nuclear initial-distribution factors are the caller's responsibility.
        """
        self._check(initial)
        self._check(final)
        if initial.sampling != "uniform-sphere":
            raise ValueError("correlation requires uniform-sphere initial sampling")
        if basis not in ("diabatic", "adiabatic"):
            raise ValueError("basis must be diabatic or adiabatic")
        pieces = []
        initial_sz = None
        for state, operator in ((initial, initial_operator), (final, final_operator)):
            raw = np.asarray(operator)
            if (raw.shape != (2, 2) or raw.dtype.kind not in "fciu" or not np.isfinite(raw).all()
                    or not np.allclose(raw, raw.conj().T, rtol=0.0, atol=1e-12)):
                raise ValueError("correlation operators must be finite Hermitian 2x2 matrices")
            frame, _ = self._frame(state.q.mean(axis=0, keepdims=True))
            spin = frame[0].T @ state.spin
            if initial_sz is None:
                initial_sz = spin[2]
            a0 = 0.5 * float(np.trace(raw).real)
            vector = np.array([raw[0, 1].real, -raw[0, 1].imag, 0.5 * (raw[0, 0].real - raw[1, 1].real)])
            if basis == "diabatic":
                vector = frame[0].T @ vector
            population = a0 + vector[2] * (2 * state.active_surface - 1)
            coherence = float(vector[:2] @ spin[:2])
            pieces.append((population, coherence))
        p0, c0 = pieces[0]
        p1, c1 = pieces[1]
        # The paper's dS integrates to 2; uniform probability on the sphere
        # integrates to 1.  The leading factor 2 supplies that normalization.
        return float(2.0 * (2.0 * abs(initial_sz) * p0 * p1 + 2.0 * (p0*c1 + c0*p1) + 3.0 * c0*c1))
