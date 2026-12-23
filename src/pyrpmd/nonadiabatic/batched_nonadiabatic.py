"""Joint trajectory/bead NRPMD batches with exact electronic impulses.

PES evaluation and electronic propagation each see all selected trajectories in
one call. A full batch step commits only after every lane succeeds. The driver
borrows its potential and does not close it. Stochastic hopping is not batched
by this deterministic mapping API.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from ..engine.batched import BatchedState
from ..engine.dynamics import CayleyIntegrator
from .nonadiabatic import (
    NRPMDDynamics,
    NRPMDState,
    _is_self_validating_diabatic,
    _is_stateless_diabatic,
    validate_diabatic_result,
)
from .electronic_backends import (
    _electronic_mapping_flow_prepared,
    _torch_mapping_flow_core,
)


@dataclass
class BatchedNRPMDState(BatchedState):
    mapping_q: np.ndarray | None = None
    mapping_p: np.ndarray | None = None

    def __post_init__(self):
        super().__post_init__()
        for name in ("mapping_q", "mapping_p"):
            a = np.asarray(getattr(self, name))
            if (a.dtype.kind not in "fiu" or a.ndim != 3 or min(a.shape) < 1
                    or a.shape[:2] != self.q.shape[:2] or not np.isfinite(a).all()):
                raise ValueError("batched mapping variables must be finite real [K,P,S]")
            setattr(self, name, np.array(a, dtype=np.float64, order="C", copy=True))
        if self.mapping_q.shape != self.mapping_p.shape:
            raise ValueError("mapping shapes disagree")

    @classmethod
    def from_states(cls, states):
        states = tuple(states)
        if not states or any(not isinstance(s, NRPMDState) for s in states):
            raise ValueError("a nonempty sequence of NRPMDState objects is required")
        return cls(np.stack([s.q for s in states]), np.stack([s.p for s in states]),
                   [s.step for s in states], [s.time for s in states],
                   np.stack([s.mapping_q for s in states]), np.stack([s.mapping_p for s in states]))

    def copy(self):
        return BatchedNRPMDState(self.q, self.p, self.step, self.time, self.mapping_q, self.mapping_p)

    def to_states(self):
        return tuple(NRPMDState(q, p, int(step), float(time), x, y) for q, p, step, time, x, y in
                     zip(self.q, self.p, self.step, self.time, self.mapping_q, self.mapping_p))


class _TorchFreeRingPlan:
    """Device-resident exact free-ring propagator matching CayleyIntegrator."""

    def __init__(self, masses, beta, nbeads, dt, scheme, device):
        import torch

        self.nbeads = int(nbeads)
        self.beta = float(beta)
        self.dt = float(dt)
        self.scheme = scheme
        self.device = torch.device(device)
        m = torch.tensor(masses, dtype=torch.float64, device=self.device)  # [N]
        self.masses = m.view(1, 1, -1, 1)
        self.inv_masses = (1.0 / m).view(1, 1, -1, 1)
        self.dt_inv_m = (self.dt / m).view(1, 1, -1, 1)
        self.spring_coeff = -(self.nbeads / self.beta) ** 2 * self.masses
        if self.nbeads > 1 and self.scheme != "velocity-verlet":
            k = np.arange(self.nbeads // 2 + 1)
            omega = 2.0 * self.nbeads / self.beta * np.sin(np.pi * k / self.nbeads)
            if self.scheme == "normal-mode-bab":
                theta = self.dt * omega
                a = np.cos(theta)
                b = self.dt * np.sinc(theta / np.pi)
                c = omega * np.sin(theta)
            else:
                z = 0.5 * self.dt * omega
                den = 1.0 + z * z
                a = (1.0 - z * z) / den
                b = self.dt / den
                c = self.dt * omega**2 / den
            a_t = torch.tensor(a, dtype=torch.float64, device=self.device).view(1, -1, 1, 1)
            b_t = torch.tensor(b, dtype=torch.float64, device=self.device).view(1, -1, 1, 1)
            c_t = torch.tensor(c, dtype=torch.float64, device=self.device).view(1, -1, 1, 1)
            self.a = a_t
            self.b_inv_m = b_t * self.inv_masses
            self.c_m = c_t * self.masses

    def free_step(self, q, p):
        import torch

        if self.nbeads == 1:
            return q + self.dt_inv_m * p, p
        if self.scheme == "velocity-verlet":
            sf0 = self.spring_coeff * (2.0 * q - torch.roll(q, 1, dims=1) - torch.roll(q, -1, dims=1))
            p = p + (0.5 * self.dt) * sf0
            q = q + self.dt_inv_m * p
            sf1 = self.spring_coeff * (2.0 * q - torch.roll(q, 1, dims=1) - torch.roll(q, -1, dims=1))
            p = p + (0.5 * self.dt) * sf1
            return q, p
        qk = torch.fft.rfft(q, dim=1, norm="ortho")
        pk = torch.fft.rfft(p, dim=1, norm="ortho")
        q_new = torch.fft.irfft(self.a * qk + self.b_inv_m * pk, n=self.nbeads, dim=1, norm="ortho")
        p_new = torch.fft.irfft(self.a * pk - self.c_m * qk, n=self.nbeads, dim=1, norm="ortho")
        return q_new, p_new


class BatchedNRPMDDynamics:
    """One PES/eigensystem batch across trajectories and beads, double precision."""

    def __init__(self, potential, masses, beta, nbeads, dt, nstates, *, native=True,
                 threads=1, integrator="cayley-bcb", electronic_backend="numpy",
                 electronic_device="cpu", fsal=False, trajectory_batch_safe=False):
        from ..potentials.diabatic import as_diabatic_potential

        if trajectory_batch_safe:
            potential = as_diabatic_potential(potential, trajectory_batch_safe=True)
        elif not hasattr(potential, "evaluate") and callable(potential):
            potential = as_diabatic_potential(potential)
        if getattr(potential, "metadata", {}).get("trajectory_batch_safe") is not True:
            raise ValueError("cross-trajectory PES requires metadata['trajectory_batch_safe']=True")
        self._prototype = NRPMDDynamics(
            potential, masses, beta, nbeads, dt, nstates, native=native, threads=threads,
            integrator=integrator, electronic_backend=electronic_backend,
            electronic_device=electronic_device)
        self.potential, self.masses = potential, self._prototype.masses
        self._mass_snapshot = np.array(self.masses, copy=True)
        self.nbeads, self.dt, self.beta, self.nstates = nbeads, dt, beta, nstates
        self.electronic_backend, self.electronic_device = electronic_backend, electronic_device
        self.integrator_name, self.threads = self._prototype.integrator_name, threads
        self._native_requested, self._plan_count, self._plan = native, None, None
        self._q_buf = self._p_buf = None
        self._torch_plan = None
        self._stateless = _is_stateless_diabatic(self.potential)
        self.fsal = bool(fsal) and self._stateless
        self._fsal_cache = None
        self._parameters = (self.nbeads, self.dt, self.beta, self.nstates,
                            self.electronic_backend, self.electronic_device,
                            self.integrator_name, self.threads)
        self.pes_calls = self.pes_frames = 0

    def _can_torch_device_pes(self):
        if self.electronic_backend != "torch":
            return False
        fn = getattr(self.potential, "evaluate_torch", None)
        if not callable(fn):
            return False
        inst_dict = getattr(self.potential, "__dict__", {})
        if "evaluate" in inst_dict or "evaluate_torch" in inst_dict:
            return False
        pot_states = getattr(self.potential, "nstates", None)
        if pot_states is not None and pot_states != self.nstates:
            return False
        pot_atoms = getattr(self.potential, "natoms", None)
        if pot_atoms is not None and pot_atoms != len(self.masses):
            return False
        return True

    def _get_torch_plan(self):
        if self._torch_plan is None:
            self._torch_plan = _TorchFreeRingPlan(
                self.masses, self.beta, self.nbeads, self.dt,
                self.integrator_name, self.electronic_device,
            )
        return self._torch_plan

    def _check(self, state):
        current = (self.nbeads, self.dt, self.beta, self.nstates,
                   self.electronic_backend, self.electronic_device,
                   self.integrator_name, self.threads)
        if current != self._parameters:
            raise ValueError("batched dynamics parameters are immutable")
        if not np.array_equal(self.masses, self._mass_snapshot):
            raise ValueError("batched dynamics masses are immutable")
        if not isinstance(state, BatchedNRPMDState):
            raise TypeError("BatchedNRPMDState is required")
        if (state.q.ndim != 4 or state.q.shape[1:] != (self.nbeads, len(self.masses), 3)
                or state.p.shape != state.q.shape
                or state.mapping_q.shape != (len(state.q), self.nbeads, self.nstates)
                or state.mapping_p.shape != state.mapping_q.shape):
            raise ValueError("batched state shape mismatch")
        arrays = (state.q, state.p, state.mapping_q, state.mapping_p)
        if any(a.dtype != np.float64 or not a.flags.c_contiguous or not a.flags.writeable
               or not np.isfinite(a).all() for a in arrays):
            raise ValueError("batched state must have finite writable contiguous float64 arrays")
        if (state.step.shape != (len(state.q),) or state.step.dtype != np.int64
                or np.any(state.step < 0) or state.time.shape != (len(state.q),)
                or state.time.dtype != np.float64 or not np.isfinite(state.time).all()
                or not state.step.flags.writeable or not state.time.flags.writeable
                or not state.step.flags.c_contiguous or not state.time.flags.c_contiguous):
            raise ValueError("invalid batched clocks")
        arrays += (state.step, state.time)
        if any(np.shares_memory(a, b) for i, a in enumerate(arrays) for b in arrays[i + 1:]):
            raise ValueError("batched state arrays and clocks must not alias")

    def _evaluate(self, q):
        flat = q.reshape(-1, len(self.masses), 3)
        self.pes_calls += 1
        self.pes_frames += len(flat)
        if _is_self_validating_diabatic(self.potential, self.nstates):
            return self.potential.evaluate(flat)
        return validate_diabatic_result(self.potential.evaluate(flat), flat.shape, self.nstates)

    def _mapping_step_with_result(self, state, result, eigensystem=None, return_eigensystem=False):
        count = len(state.q)
        atoms = len(self.masses)
        cache_eigs = return_eigensystem and self.electronic_backend != "torch"
        out = _electronic_mapping_flow_prepared(
            state.mapping_q + 1j * state.mapping_p,
            result.matrix.reshape(count, self.nbeads, self.nstates, self.nstates),
            result.gradients.reshape(count, self.nbeads, self.nstates, self.nstates, atoms, 3),
            0.5 * self.dt, backend=self.electronic_backend, device=self.electronic_device,
            threads=self.threads, validate=False,
            eigensystem=eigensystem if self.electronic_backend != "torch" else None,
            return_eigensystem=cache_eigs,
        )
        if cache_eigs:
            z, delta, eigs = out
        else:
            z, delta = out
            eigs = None
        state.p += delta
        state.mapping_q[:], state.mapping_p[:] = z.real, z.imag
        return eigs

    def _mapping_step(self, state):
        result = self._evaluate(state.q)
        self._mapping_step_with_result(state, result)

    def _free_step(self, state):
        count, beads, atoms, _ = state.q.shape
        if self._plan_count != count:
            self._plan = CayleyIntegrator(
                np.tile(self.masses, count), self.beta, self.nbeads, self.dt,
                native=self._native_requested, threads=self.threads,
                scheme=self.integrator_name,
            )
            self._plan_count = count
            self._q_buf = np.empty((beads, count * atoms, 3), dtype=np.float64)
            self._p_buf = np.empty((beads, count * atoms, 3), dtype=np.float64)
        q_view = self._q_buf.reshape(beads, count, atoms, 3)
        p_view = self._p_buf.reshape(beads, count, atoms, 3)
        np.copyto(q_view, state.q.transpose(1, 0, 2, 3))
        np.copyto(p_view, state.p.transpose(1, 0, 2, 3))
        self._plan.free_step(self._q_buf, self._p_buf)
        np.copyto(state.q, q_view.transpose(1, 0, 2, 3))
        np.copyto(state.p, p_view.transpose(1, 0, 2, 3))

    def _eval_torch_batch(self, q_t, count, atoms):
        v, g = self.potential.evaluate_torch(q_t.reshape(count * self.nbeads, atoms, 3))
        v = v.reshape(count, self.nbeads, self.nstates, self.nstates)
        g = g.reshape(count, self.nbeads, self.nstates, self.nstates, atoms, 3)
        return v, g

    def _step_torch_resident(self, state):
        import torch

        count, beads, atoms, _ = state.q.shape
        if np.any(state.step == np.iinfo(np.int64).max):
            raise OverflowError("batched step clock overflow")
        next_time = state.time + self.dt
        if not np.isfinite(next_time).all():
            raise ValueError("batched step produced nonfinite time")
        plan = self._get_torch_plan()
        device = plan.device
        stateless = self._stateless and _is_stateless_diabatic(self.potential)
        use_fsal = self.fsal and stateless
        with torch.no_grad():
            q_t = torch.tensor(state.q, dtype=torch.float64, device=device)
            p_t = torch.tensor(state.p, dtype=torch.float64, device=device)
            z_t = torch.complex(
                torch.tensor(state.mapping_q, dtype=torch.float64, device=device),
                torch.tensor(state.mapping_p, dtype=torch.float64, device=device),
            )
            cache = self._fsal_cache if use_fsal else None
            used_cache = False
            if (cache is not None and cache[0] == "torch" and cache[1] == id(self.potential)
                    and cache[2].shape == state.q.shape and np.array_equal(state.q, cache[2])):
                v0, g0, eigs0 = cache[3], cache[4], cache[5]
                used_cache = True
            else:
                v0, g0 = self._eval_torch_batch(q_t, count, atoms)
                eigs0 = None
            z_t, dp0, _ = _torch_mapping_flow_core(
                z_t, v0, g0, 0.5 * self.dt, validate=False, eigensystem=eigs0,
            )
            p_t = p_t + dp0
            q_t, p_t = plan.free_step(q_t, p_t)
            v1, g1 = self._eval_torch_batch(q_t, count, atoms)
            z_t, dp1, eigs1 = _torch_mapping_flow_core(
                z_t, v1, g1, 0.5 * self.dt, validate=False, return_eigensystem=use_fsal,
            )
            p_t = p_t + dp1
            ok = bool((torch.isfinite(q_t).all() & torch.isfinite(p_t).all()
                       & torch.isfinite(z_t).all()).item())
            if not ok:
                self._fsal_cache = None
                raise FloatingPointError("electronic mapping flow produced nonfinite output")
            q_out = q_t.cpu().numpy()
            p_out = p_t.cpu().numpy()
            mq_out = z_t.real.contiguous().cpu().numpy()
            mp_out = z_t.imag.contiguous().cpu().numpy()
        evals = 1 if used_cache else 2
        self.pes_calls += evals
        self.pes_frames += evals * count * beads
        state.q[:] = q_out
        state.p[:] = p_out
        state.mapping_q[:] = mq_out
        state.mapping_p[:] = mp_out
        state.step += 1
        state.time[:] = next_time
        if use_fsal:
            self._fsal_cache = ("torch", id(self.potential), q_out.copy(), v1, g1, eigs1)
        else:
            self._fsal_cache = None
        return state

    def step(self, state):
        self._check(state)
        if self._can_torch_device_pes():
            return self._step_torch_resident(state)
        stateless = self._stateless and _is_stateless_diabatic(self.potential)
        use_fsal = self.fsal and stateless
        trial = state.copy()
        try:
            cache = self._fsal_cache if use_fsal else None
            if (cache is not None and cache[0] == "cpu" and cache[1] == id(self.potential)
                    and cache[2].shape == trial.q.shape and np.array_equal(trial.q, cache[2])):
                result0, eigs0 = cache[3], cache[4]
            else:
                result0, eigs0 = self._evaluate(trial.q), None
            self._mapping_step_with_result(trial, result0, eigensystem=eigs0)
            self._free_step(trial)
            result1 = self._evaluate(trial.q)
            eigs1 = self._mapping_step_with_result(trial, result1, return_eigensystem=use_fsal)
            if np.any(trial.step == np.iinfo(np.int64).max):
                raise OverflowError("batched step clock overflow")
            trial.step += 1
            trial.time += self.dt
            self._check(trial)
        except BaseException:
            self._fsal_cache = None
            raise
        for name in ("q", "p", "mapping_q", "mapping_p", "step", "time"):
            getattr(state, name)[:] = getattr(trial, name)
        if use_fsal:
            self._fsal_cache = ("cpu", id(self.potential), trial.q.copy(), result1, eigs1)
        else:
            self._fsal_cache = None
        return state

    def propagate(self, state, steps, *, sample_interval=None, callback=None):
        """Advance ``steps`` steps using FSAL and device-resident GPU execution when available."""
        self._check(state)
        if isinstance(steps, (bool, np.bool_)) or not isinstance(steps, (int, np.integer)) or steps < 0:
            raise ValueError("steps must be a nonnegative integer")
        steps = int(steps)
        if steps == 0:
            return state
        if sample_interval is not None:
            if (isinstance(sample_interval, (bool, np.bool_))
                    or not isinstance(sample_interval, (int, np.integer)) or sample_interval < 1):
                raise ValueError("sample_interval must be a positive integer")
            sample_interval = int(sample_interval)
        if np.any(state.step > np.iinfo(np.int64).max - steps):
            raise OverflowError("batched step clock overflow")

        if self._can_torch_device_pes():
            return self._propagate_torch_resident(state, steps, sample_interval, callback)

        stateless = self._stateless and _is_stateless_diabatic(self.potential)
        use_fsal = self.fsal and stateless
        trial = state.copy()
        try:
            if stateless:
                cache = self._fsal_cache if use_fsal else None
                if (cache is not None and cache[0] == "cpu" and cache[1] == id(self.potential)
                        and cache[2].shape == trial.q.shape and np.array_equal(trial.q, cache[2])):
                    result, eigs = cache[3], cache[4]
                else:
                    result, eigs = self._evaluate(trial.q), None
            else:
                result = eigs = None
            for idx in range(1, steps + 1):
                if not stateless:
                    result, eigs = self._evaluate(trial.q), None
                self._mapping_step_with_result(trial, result, eigensystem=eigs)
                self._free_step(trial)
                result = self._evaluate(trial.q)
                eigs = self._mapping_step_with_result(trial, result, return_eigensystem=stateless)
                trial.step += 1
                trial.time += self.dt
                if callback is not None and (
                    sample_interval is None or idx % sample_interval == 0 or idx == steps
                ):
                    callback(trial.copy())
            self._check(trial)
        except BaseException:
            self._fsal_cache = None
            raise
        for name in ("q", "p", "mapping_q", "mapping_p", "step", "time"):
            getattr(state, name)[:] = getattr(trial, name)
        if use_fsal:
            self._fsal_cache = ("cpu", id(self.potential), trial.q.copy(), result, eigs)
        else:
            self._fsal_cache = None
        return state

    def _propagate_torch_resident(self, state, steps, sample_interval, callback):
        import torch

        count, beads, atoms, _ = state.q.shape
        plan = self._get_torch_plan()
        device = plan.device
        stateless = self._stateless and _is_stateless_diabatic(self.potential)
        use_fsal = self.fsal and stateless
        trial_step = state.step.copy()
        trial_time = state.time.copy()
        evals = 0
        try:
            with torch.no_grad():
                q_t = torch.tensor(state.q, dtype=torch.float64, device=device)
                p_t = torch.tensor(state.p, dtype=torch.float64, device=device)
                z_t = torch.complex(
                    torch.tensor(state.mapping_q, dtype=torch.float64, device=device),
                    torch.tensor(state.mapping_p, dtype=torch.float64, device=device),
                )
                if stateless:
                    cache = self._fsal_cache if use_fsal else None
                    if (cache is not None and cache[0] == "torch" and cache[1] == id(self.potential)
                            and cache[2].shape == state.q.shape and np.array_equal(state.q, cache[2])):
                        v, g, eigs = cache[3], cache[4], cache[5]
                    else:
                        v, g = self._eval_torch_batch(q_t, count, atoms)
                        eigs = torch.linalg.eigh(v)
                        evals += 1
                else:
                    v = g = eigs = None
                snap = None
                for idx in range(1, steps + 1):
                    if not stateless:
                        v, g = self._eval_torch_batch(q_t, count, atoms)
                        eigs = torch.linalg.eigh(v)
                        evals += 1
                    z_t, dp0, _ = _torch_mapping_flow_core(
                        z_t, v, g, 0.5 * self.dt, validate=False, eigensystem=eigs,
                    )
                    p_t = p_t + dp0
                    q_t, p_t = plan.free_step(q_t, p_t)
                    v, g = self._eval_torch_batch(q_t, count, atoms)
                    eigs = torch.linalg.eigh(v)
                    evals += 1
                    z_t, dp1, _ = _torch_mapping_flow_core(
                        z_t, v, g, 0.5 * self.dt, validate=False, eigensystem=eigs,
                    )
                    p_t = p_t + dp1
                    trial_step += 1
                    trial_time += self.dt
                    if callback is not None and (
                        sample_interval is None or idx % sample_interval == 0 or idx == steps
                    ):
                        ok = bool((torch.isfinite(q_t).all() & torch.isfinite(p_t).all()
                                   & torch.isfinite(z_t).all()).item())
                        if not ok:
                            raise FloatingPointError("electronic mapping flow produced nonfinite output")
                        if snap is None:
                            snap = state.copy()
                        snap.q[:] = q_t.cpu().numpy()
                        snap.p[:] = p_t.cpu().numpy()
                        snap.mapping_q[:] = z_t.real.contiguous().cpu().numpy()
                        snap.mapping_p[:] = z_t.imag.contiguous().cpu().numpy()
                        snap.step[:] = trial_step
                        snap.time[:] = trial_time
                        callback(snap)
                ok = bool((torch.isfinite(q_t).all() & torch.isfinite(p_t).all()
                           & torch.isfinite(z_t).all()).item())
                if not ok or not np.isfinite(trial_time).all():
                    raise FloatingPointError("electronic mapping flow produced nonfinite output")
                q_out = q_t.cpu().numpy()
                p_out = p_t.cpu().numpy()
                mq_out = z_t.real.contiguous().cpu().numpy()
                mp_out = z_t.imag.contiguous().cpu().numpy()
        except BaseException:
            self._fsal_cache = None
            raise
        self.pes_calls += evals
        self.pes_frames += evals * count * beads
        state.q[:] = q_out
        state.p[:] = p_out
        state.mapping_q[:] = mq_out
        state.mapping_p[:] = mp_out
        state.step[:] = trial_step
        state.time[:] = trial_time
        if use_fsal:
            self._fsal_cache = ("torch", id(self.potential), q_out.copy(), v, g, eigs)
        else:
            self._fsal_cache = None
        return state

    def _energy_from_matrix(self, state, v):
        z = state.mapping_q + 1j * state.mapping_p
        electronic = 0.5 * (np.einsum("kbi,kbij,kbj->k", z.conj(), v, z)
                            - np.trace(v, axis1=-2, axis2=-1).sum(axis=1)).real
        kinetic = np.sum(state.p**2 / (2 * self.masses[None, None, :, None]), axis=(1, 2, 3))
        dq = state.q - np.roll(state.q, -1, axis=1)
        spring = 0.5 * (self.nbeads / self.beta)**2 * np.sum(
            self.masses[None, None, :, None] * dq**2, axis=(1, 2, 3)
        )
        return electronic + kinetic + spring

    def _energy_cached(self, state):
        self._check(state)
        cache = self._fsal_cache
        if (cache is not None and cache[1] == id(self.potential)
                and cache[2].shape == state.q.shape and np.array_equal(state.q, cache[2])):
            if cache[0] == "cpu":
                v = cache[3].matrix.reshape(len(state.q), self.nbeads, self.nstates, self.nstates)
            else:
                v = cache[3].cpu().numpy()
            return self._energy_from_matrix(state, v)
        return self.energy(state)

    def energy(self, state):
        self._check(state)
        v = self._evaluate(state.q).matrix.reshape(len(state.q), self.nbeads, self.nstates, self.nstates)
        return self._energy_from_matrix(state, v)

    def populations(self, state):
        self._check(state)
        return 0.5 * np.mean(state.mapping_q**2 + state.mapping_p**2 - 1.0, axis=1)

    def density_matrix(self, state):
        self._check(state)
        z = state.mapping_q + 1j * state.mapping_p
        return np.einsum("kbi,kbj->kij", z, z.conj()) / (2 * self.nbeads) - 0.5 * np.eye(self.nstates)
