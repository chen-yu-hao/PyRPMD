"""Isotropic centroid Bussi--Zykova--Parrinello pressure control.

Equations (4)--(7) of Ceriotti, More and Manolopoulos, Comput. Phys.
Commun. 185, 1019 (2014), doi:10.1016/j.cpc.2013.10.027, use the same
sum-beads Hamiltonian and beta/P convention as :mod:`pyrpmd.dynamics`.
Only centroid coordinates and momenta couple to the isotropic cell piston.
This module composes their BZP generator with the existing fixed-cell
integrators using a symmetric split; it does not copy an external integrator.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from functools import partial

import numpy as np

from ..core.geometry import validate_cell_pbc
from ..potentials.base import PotentialError, evaluate_checked
from ..core.validation import finite_real

_real = partial(finite_real, message='{name} must be a finite real{bound}')


def validate_bzp_snapshot(snapshot, reference_cell):
    """Validate piston state without constructing or contacting a potential.

    Completed-run reanalysis and storage migration use this same validation
    as live restart. Return a normalized independent JSON-compatible value.
    """
    if (not isinstance(snapshot, Mapping)
            or set(snapshot) != {"method", "cell", "momentum"}
            or snapshot["method"] != "bzp"):
        raise ValueError("invalid BZP checkpoint state")
    cell, _ = validate_cell_pbc(snapshot["cell"], [True, True, True])
    reference, _ = validate_cell_pbc(reference_cell, [True, True, True])
    scale = float(np.sum(cell * reference) / np.sum(reference**2))
    if (not np.isfinite(scale) or scale <= 0
            or not np.allclose(cell, scale * reference, rtol=1e-11, atol=1e-12)):
        raise ValueError("BZP checkpoint cell is not a positive isotropic scaling of the reference cell")
    volume = abs(np.linalg.det(cell))
    if not np.isfinite(volume) or volume <= 0:
        raise ValueError("BZP checkpoint volume must be positive and finite")
    momentum = _real(snapshot["momentum"], "piston momentum")
    return {"method": "bzp", "cell": cell.tolist(), "momentum": momentum}


def _copy_rng_state(rng):
    state = rng.bit_generator.state
    out = {}
    for k, v in state.items():
        if isinstance(v, dict):
            out[k] = {ik: (iv.copy() if isinstance(iv, np.ndarray) else iv) for ik, iv in v.items()}
        elif isinstance(v, np.ndarray):
            out[k] = v.copy()
        else:
            out[k] = v
    return out


def _copy_stats(stats):
    return {
        "native_steps": stats["native_steps"],
        "python_steps": stats["python_steps"],
        "fallback_reasons": dict(stats["fallback_reasons"]),
    }


def _is_stateless_potential(potential):
    seen = set()
    stack = [potential]
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        meta = getattr(cur, "metadata", None)
        if isinstance(meta, Mapping):
            caps = meta.get("capabilities", {})
            caps = caps if isinstance(caps, Mapping) else {}
            if any(src.get(key) is True for src in (meta, caps)
                   for key in ("stateful", "history_dependent", "time_dependent")):
                return False
        for attr in ("potential", "base_potential", "_potential", "fast"):
            child = getattr(cur, attr, None)
            if child is not None:
                stack.append(child)
        slow = getattr(cur, "slow", None)
        if isinstance(slow, (list, tuple)):
            for term in slow:
                stack.append(getattr(term, "potential", term))
    return True


class BZPBarostat:
    """Isotropic NPT PIMD with a Langevin cell piston, in atomic units.

    ``potential`` must support ``set_cell(cell_bohr)`` and return a
    per-bead configurational virial ``W = -V * stress``. The virial includes
    explicit cell derivatives and excludes kinetic and ring-spring terms.
    A missing virial is an error; Cartesian ``q dot F`` is not substituted.
    An SC or RPC sampling Hamiltonian must provide its own consistent force
    and strain virial. Its effective energy is not a physical energy
    estimator; use the method-specific estimator when reporting observables.

    The system has a fully periodic, constant-shape 3D cell and all atoms are
    mobile. Cell vectors are rows. The input System remains the immutable run
    reference; the evolving cell lives here and in the provider. No COM
    position or momentum constraint is imposed.

    ``tau_au`` sets piston mass ``3*N*tau_au**2/beta``; by default its friction
    is ``1/tau_au``. Particle thermostatting remains explicit in :meth:`step`.
    ``friction_au=0`` and ``thermostat=None`` expose the deterministic map for
    numerical checks, not an NPT sampling recommendation.
    """

    def __init__(self, potential, system, beta, nbeads, pressure_au, tau_au,
                 friction_au=None, *, splitting="palindrome"):
        if splitting not in ("palindrome", "coupled"):
            raise ValueError("BZP splitting must be 'palindrome' or 'coupled'")
        self.splitting = splitting
        self.beta = _real(beta, "beta", positive=True)
        if (isinstance(nbeads, (bool, np.bool_))
                or not isinstance(nbeads, (int, np.integer)) or nbeads < 1):
            raise ValueError("nbeads must be a positive integer")
        self.nbeads = int(nbeads)
        self.pressure_au = _real(pressure_au, "pressure_au")
        self.tau_au = _real(tau_au, "tau_au", positive=True)
        self.friction_au = _real(1.0 / self.tau_au if friction_au is None else friction_au,
                                 "friction_au", nonnegative=True)
        get = system.get if isinstance(system, Mapping) else lambda k, d=None: getattr(system, k, d)
        if get("bond_constraints", ()):
            raise ValueError("BZP does not implement bond-constraint virials; use a fixed cell")
        self._cell, pbc = validate_cell_pbc(get("cell"), get("pbc"))
        if self._cell is None or not pbc.all():
            raise ValueError("BZP requires a fully periodic 3D cell")
        if get("fixed_atoms", ()):
            raise ValueError("BZP requires all atoms mobile; fixed atoms need fixed-cell sampling")
        masses = np.asarray(get("masses"))
        if (masses.ndim != 1 or not len(masses) or masses.dtype.kind not in "iuf"
                or not np.isfinite(masses).all() or np.any(masses <= 0)):
            raise ValueError("BZP requires positive finite atomic masses")
        self.masses = np.array(masses, dtype=float, copy=True)
        self.masses.flags.writeable = False
        self._inv_masses = 1.0 / self.masses[:, None]
        self._sqrt_theta_mass = np.sqrt(self.masses[:, None] * (self.nbeads / self.beta))
        self.mass = _real(3.0 * len(masses) * self.tau_au**2 / self.beta,
                          "piston mass", positive=True)
        self._reference_cell = self._cell.copy()
        self.potential = potential
        if not callable(getattr(potential, "set_cell", None)):
            raise PotentialError("BZP requires a PES with explicit set_cell(cell_bohr) support")
        self._stateless_potential = _is_stateless_potential(potential)
        self._eval_cache = None
        self._coupled_coeff_cache = {}
        self.momentum = 0.0
        self._set_cell(self._cell)

    @property
    def cell(self):
        """An independent snapshot of the current row-vector cell in bohr."""
        return self._cell.copy()

    @property
    def volume(self):
        return float(abs(np.linalg.det(self._cell)))

    def _set_cell(self, cell):
        cell, _ = validate_cell_pbc(cell, [True, True, True])
        volume = abs(np.linalg.det(cell))
        if not np.isfinite(volume) or volume <= 0:
            raise FloatingPointError("BZP cell has a nonpositive or nonfinite volume")
        self._eval_cache = None
        self.potential.set_cell(cell.copy())
        self._cell = cell

    def _evaluate(self, q):
        eval_fn = getattr(self.potential, "evaluate", None)
        pot_cell = getattr(self.potential, "cell", self._cell)
        cache = self._eval_cache
        if (cache is not None and cache[2] == eval_fn
                and np.array_equal(self._cell, cache[1])
                and (pot_cell is None or np.array_equal(pot_cell, cache[1]))
                and np.array_equal(q, cache[0])):
            return cache[3]
        result = evaluate_checked(self.potential, q)
        if result.virial is None:
            raise PotentialError("BZP requires per-bead physical configurational virials from the PES")
        if self._stateless_potential:
            self._eval_cache = (q.copy(), self._cell.copy(), eval_fn, result)
        return result

    def _check_state(self, state):
        shape = (self.nbeads, len(self.masses), 3)
        if (state.q.shape != shape or state.p.shape != shape
                or not np.isfinite(state.q).all() or not np.isfinite(state.p).all()):
            raise ValueError("BZP state shape/finiteness disagrees with the system")
        _real(self.momentum, "piston momentum")

    def _pressure_numerator(self, state, result=None):
        self._check_state(state)
        if result is None:
            result = self._evaluate(state.q)
        centroid_p = state.p.mean(axis=0)
        offsets = state.q - state.q.mean(axis=0, keepdims=True)
        # p_0 = sqrt(P)*p_centroid for orthonormal normal modes. Thus this
        # equals 2*K_0 + Tr(sum_j W_j) - sum_ij (q_ij-qbar_i)*F_ij.
        twice_kinetic = self.nbeads * np.sum(centroid_p * centroid_p * self._inv_masses)
        virial = np.trace(result.virial, axis1=1, axis2=2).sum()
        correction = np.sum(offsets * result.forces)
        numerator = float(twice_kinetic + virial - correction)
        if not np.isfinite(numerator):
            raise FloatingPointError("nonfinite BZP centroid-virial pressure")
        return numerator

    def pressure(self, state):
        """Instantaneous centroid-virial pressure, hartree/bohr**3."""
        return self._pressure_numerator(state) / (3.0 * self.nbeads * self.volume)

    def snapshot(self):
        """JSON-compatible cell/piston state; particle RNG belongs to Dynamics."""
        return {"method": "bzp", "cell": self._cell.tolist(), "momentum": float(self.momentum)}

    def restore(self, snapshot):
        """Restore a checkpoint after validating fixed-shape isotropic scaling."""
        saved = validate_bzp_snapshot(snapshot, self._reference_cell)
        self._set_cell(saved["cell"])
        self.momentum = saved["momentum"]

    def _piston_kick(self, state, dt):
        # The +3*P/beta correction corresponds to unconstrained COM and to
        # dV measure. Omitting it yields the wrong NPT volume distribution.
        force = (self._pressure_numerator(state)
                 - 3.0 * self.nbeads * self.pressure_au * self.volume
                 + 3.0 * self.nbeads / self.beta)
        self.momentum += dt * force
        if not np.isfinite(self.momentum):
            raise FloatingPointError("nonfinite BZP piston momentum")

    def _dilate(self, state, dt):
        exponent = dt * self.momentum / self.mass
        # Bounds keep both Cartesian state and determinant representable.
        # Reject the step; never clip pressure or the accepted cell change.
        if not np.isfinite(exponent) or abs(exponent) > 100.0:
            raise FloatingPointError("BZP cell change overflow; reduce timestep or increase time_constant")
        if exponent == 0.0:
            return
        scale = math.exp(exponent)
        centroid_q, centroid_p = state.q.mean(axis=0), state.p.mean(axis=0)
        self._set_cell(self._cell * scale)
        state.q += centroid_q[None] * math.expm1(exponent)
        state.p += centroid_p[None] * math.expm1(-exponent)

    def _thermostat(self, rng, dt):
        if self.friction_au == 0.0:
            return
        decay = math.exp(-self.friction_au * dt)
        amplitude = math.sqrt(self.nbeads * self.mass / self.beta
                              * (-math.expm1(-2.0 * self.friction_au * dt)))
        self.momentum = decay * self.momentum + amplitude * float(rng.normal())

    def _coupled_coeffs(self, dt, cayley, gamma_centroid):
        key = (dt, cayley, float(gamma_centroid))
        cached = self._coupled_coeff_cache.get(key)
        if cached is not None:
            return cached
        P = self.nbeads
        k = np.arange(P // 2 + 1, dtype=np.float64)
        omega = 2.0 * (P / self.beta) * np.sin(np.pi * k / P)
        if cayley:
            t = 0.5 * dt * omega
            den = 1.0 + t * t
            a = ((1.0 - t * t) / den)[1:, None, None]
            b = (dt / den)[1:, None, None]
            c = (dt * omega * omega / den)[1:, None, None]
        else:
            wt = dt * omega
            a = np.cos(wt)[1:, None, None]
            nz = omega[1:]
            b = (np.sin(wt[1:]) / nz)[:, None, None]
            c = (nz * np.sin(wt[1:]))[:, None, None]
        rates = 2.0 * omega
        rates[0] = float(gamma_centroid)
        dec_h = np.exp(-0.5 * rates * dt)[:, None, None]
        amp_h = np.sqrt(-np.expm1(-rates * dt))
        nyquist = P // 2 if P % 2 == 0 else -1
        for idx in range(1, len(amp_h)):
            if idx != nyquist:
                amp_h[idx] *= math.sqrt(0.5)
        amp_h = amp_h[:, None, None]
        coeffs = (a, b, c, dec_h, amp_h, nyquist)
        self._coupled_coeff_cache[key] = coeffs
        return coeffs

    def _pile_half_step(self, p, rng, dec_h, amp_h, nyquist):
        P = self.nbeads
        if P == 1:
            z = rng.normal(size=p.shape)
            p *= dec_h[0]
            p += (amp_h[0] * self._sqrt_theta_mass[None]) * z
            return
        pm = np.fft.rfft(p, axis=0, norm="ortho")
        zr = rng.normal(size=pm.shape)
        zi = rng.normal(size=pm.shape)
        zi[0] = 0.0
        if nyquist > 0:
            zi[nyquist] = 0.0
        pm = dec_h * pm + (amp_h * self._sqrt_theta_mass[None]) * (zr + 1j * zi)
        p[:] = np.fft.irfft(pm, n=P, axis=0, norm="ortho")

    def _coupled_kick(self, state, result, h):
        P = self.nbeads
        centroid_q = state.q.mean(axis=0)
        centroid_p = state.p.mean(axis=0)
        centroid_f = result.forces.mean(axis=0)
        twice_kinetic = P * np.sum(centroid_p * centroid_p * self._inv_masses)
        virial = np.trace(result.virial, axis1=1, axis2=2).sum()
        correction = np.sum((state.q - centroid_q[None]) * result.forces)
        force_eps = (float(twice_kinetic + virial - correction)
                     - 3.0 * P * self.pressure_au * self.volume
                     + 3.0 * P / self.beta)
        a0 = float(np.sum(centroid_p * centroid_f * self._inv_masses))
        a1 = float(np.sum(centroid_f * centroid_f * self._inv_masses))
        self.momentum += h * force_eps + P * h * h * (a0 + h * a1 / 3.0)
        if not np.isfinite(self.momentum):
            raise FloatingPointError("nonfinite BZP piston momentum")
        state.p += h * result.forces

    def _coupled_drift(self, state, dt, a, b, c):
        x = dt * self.momentum / self.mass
        if not np.isfinite(x) or abs(x) > 100.0:
            raise FloatingPointError("BZP cell change overflow; reduce timestep or increase time_constant")
        ep = math.exp(x)
        em = math.exp(-x)
        sinhc = 1.0 + x * x / 6.0 + x * x * x * x / 120.0 if abs(x) < 1e-5 else math.sinh(x) / x
        sh = dt * sinhc
        P = self.nbeads
        if P == 1:
            q0 = state.q[0].copy()
            p0 = state.p[0].copy()
            state.q[0] = ep * q0 + sh * p0 * self._inv_masses
            state.p[0] = em * p0
        else:
            qm = np.fft.rfft(state.q, axis=0, norm="ortho")
            pm = np.fft.rfft(state.p, axis=0, norm="ortho")
            q0 = qm[0].copy()
            p0 = pm[0].copy()
            qm[0] = ep * q0 + sh * p0 * self._inv_masses
            pm[0] = em * p0
            qk = qm[1:].copy()
            pk = pm[1:].copy()
            qm[1:] = a * qk + (b * self._inv_masses[None]) * pk
            pm[1:] = a * pk - (c * self.masses[None, :, None]) * qk
            state.q[:] = np.fft.irfft(qm, n=P, axis=0, norm="ortho")
            state.p[:] = np.fft.irfft(pm, n=P, axis=0, norm="ortho")
        self._set_cell(self._cell * ep)

    def step(self, state, dynamics, *, thermostat="pile-l", gamma_centroid=1.0,
             andersen_interval=10, method=None, splitting=None):
        """Advance one pressure-controlled step, restoring every state on error.

        ``splitting="palindrome"`` executes the symmetric middle-BZP palindrome
        (O_V B_V A_V [fixed-volume step] A_V B_V O_V) with FSAL caching across
        steps (3 PES/step). ``splitting="coupled"`` executes the exact
        Ceriotti--More--Manolopoulos coupled-kick BZP map with FSAL (1 PES/step).
        No biased/constraint dynamics or COM projection is accepted by this API.
        """
        if (dynamics.potential is not self.potential or dynamics.beta != self.beta
                or dynamics.nbeads != self.nbeads
                or not np.array_equal(dynamics.masses, self.masses)):
            raise ValueError("BZP and Dynamics must share the potential, masses, beta and bead count")
        if dynamics.fixed_atoms:
            raise ValueError("BZP requires all atoms mobile")
        pressure_plan = dynamics.plan.barostat_spec
        if not isinstance(pressure_plan, dict) or pressure_plan.get("mode", "none") != "none":
            raise ValueError("use the configured pressure plan through Dynamics.step; do not attach a second piston")
        if dynamics.loop_backend == "native":
            raise ValueError("BZP requires loop_backend='auto' or 'python'")
        if thermostat not in ("pile-l", "andersen", None):
            raise ValueError("BZP particle thermostat must be pile-l or andersen")
        if (isinstance(andersen_interval, (bool, np.bool_))
                or not isinstance(andersen_interval, (int, np.integer)) or andersen_interval < 1):
            raise ValueError("andersen_interval must be a positive integer")
        active_splitting = self.splitting if splitting is None else splitting
        if active_splitting not in ("palindrome", "coupled"):
            raise ValueError("BZP splitting must be 'palindrome' or 'coupled'")
        if method is not None:
            if thermostat != "pile-l":
                raise ValueError("an explicit middle method requires PILE-L")
            dynamics._sampling_kernel(method)  # Reject before moving the cell or drawing noise.
        dt = _real(dynamics.dt, "BZP timestep", positive=True)
        self._check_state(state)
        use_coupled = (
            active_splitting == "coupled"
            and (self.nbeads == 1 or dynamics.integrator_name in ("cayley-bcb", "normal-mode-bab"))
        )
        saved_state = state.copy()
        saved_piston = self.snapshot()
        saved_rng = _copy_rng_state(dynamics.rng)
        has_operators = bool(dynamics.plan.active or getattr(dynamics, "_sampling_compositions", None))
        saved_operators = dynamics.operator_state_dict() if has_operators else None
        saved_stats = _copy_stats(dynamics.propagation_stats)
        try:
            if use_coupled:
                gamma_val = (
                    _real(gamma_centroid, "BZP PILE-L centroid friction", positive=True)
                    if thermostat == "pile-l" else 0.0
                )
                cayley = (
                    str(method).lower() == "bcocb"
                    if method is not None
                    else dynamics.integrator_name == "cayley-bcb"
                )
                a, b, c, dec_h, amp_h, nyquist = self._coupled_coeffs(dt, cayley, gamma_val)
                if thermostat == "pile-l":
                    self._pile_half_step(state.p, dynamics.rng, dec_h, amp_h, nyquist)
                elif thermostat == "andersen" and state.step % andersen_interval == 0:
                    state.p[:] = dynamics.sample_momenta()
                self._thermostat(dynamics.rng, 0.5 * dt)
                res0 = self._evaluate(state.q)
                self._coupled_kick(state, res0, 0.5 * dt)
                self._coupled_drift(state, dt, a, b, c)
                res1 = self._evaluate(state.q)
                self._coupled_kick(state, res1, 0.5 * dt)
                self._thermostat(dynamics.rng, 0.5 * dt)
                if thermostat == "pile-l":
                    self._pile_half_step(state.p, dynamics.rng, dec_h, amp_h, nyquist)
                state.step += 1
                state.time += dt
            else:
                self._thermostat(dynamics.rng, dt / 2)
                self._piston_kick(state, dt / 2)
                self._dilate(state, dt / 2)
                if thermostat == "pile-l":
                    dynamics.sample_step(state, gamma_centroid=gamma_centroid, method=method)
                else:
                    if thermostat == "andersen" and state.step % andersen_interval == 0:
                        state.p[:] = dynamics.sample_momenta()
                    dynamics.step(state)
                self._dilate(state, dt / 2)
                self._piston_kick(state, dt / 2)
                self._thermostat(dynamics.rng, dt / 2)
            self._check_state(state)
            dynamics._record_python_steps(1)
            if dynamics.loop_backend != "python":
                reasons = dynamics.propagation_stats["fallback_reasons"]
                reason = "BZP pressure control uses the Python propagation loop"
                reasons[reason] = reasons.get(reason, 0) + 1
        except BaseException:
            state.q[:], state.p[:] = saved_state.q, saved_state.p
            state.step, state.time = saved_state.step, saved_state.time
            dynamics.rng.bit_generator.state = saved_rng
            dynamics.propagation_stats = saved_stats
            if has_operators:
                dynamics.load_operator_state_dict(saved_operators)
            # Fixed-cell operator restore may reset the shared provider to
            # Dynamics' reference cell. This standalone piston owns its
            # evolving cell, so restore that physical cell last.
            self.restore(saved_piston)
            raise
        return state

    def extended_energy(self, state, dynamics):
        """Deterministic extended invariant (thermostat heat is not included)."""
        return float(dynamics.energy(state) + self.nbeads * self.pressure_au * self.volume
                     + self.momentum**2 / (2.0 * self.mass)
                     - self.nbeads / self.beta * math.log(self.volume))

copy_rng_state = _copy_rng_state
copy_barostat_stats = _copy_stats
is_stateless_potential = _is_stateless_potential
