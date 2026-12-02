"""Regression and parity tests for P0 GPU rate, Torch materials PES reuse, and MACE batched NL."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pyrpmd.bias import CompositeBias, FluxMetricBias, UmbrellaBias
from pyrpmd.cv import CVStack, Cartesian, Distance, RPMDrateCoordinate
from pyrpmd.potentials.optional import TorchPotential
from pyrpmd.system import System
from pyrpmd.torch_backend import TensorPESResult, TorchDynamics, TorchPES, TorchState
from pyrpmd.torch_rate import (
    TorchBiasStack,
    TorchCVStack,
    TorchCartesianCV,
    TorchDistanceCV,
    TorchFluxMetricBias,
    TorchRPMDrateCV,
    TorchRateSurface,
    TorchUmbrellaBias,
    torch_cv_from_cpu,
)
from pyrpmd.workflows import gpu_rate, torch_materials as tm
from pyrpmd.workflows.materials import run_materials


class _CountingHarmonic(torch.nn.Module):
    metadata = {"batch_independent": True}

    def __init__(self, k=0.05):
        super().__init__()
        self.k = float(k)
        self.calls = 0

    def forward(self, q):
        self.calls += 1
        energy = 0.5 * self.k * q.square().sum(dim=(1, 2))
        return energy, -self.k * q


def _h_ch4_system_and_cv(regular_branch_only=True):
    """6-atom H + CH4 geometry with 4 equivalent H-abstraction paths."""
    symbols = ("C", "H", "H", "H", "H", "H")
    masses = np.array([12.0, 1.0, 1.0, 1.0, 1.0, 1.0]) * 1822.888486
    ts = np.array([
        [0.0, 0.0, 0.0],
        [2.4, 0.0, 0.0],
        [-0.7, 1.8, 0.0],
        [-0.7, -0.9, 1.6],
        [-0.7, -0.9, -1.6],
        [4.5, 0.1, -0.05],
    ], dtype=np.float64)
    perms = [
        [0, 2, 1, 3, 4, 5],
        [0, 3, 2, 1, 4, 5],
        [0, 4, 2, 3, 1, 5],
    ]
    coord = RPMDrateCoordinate(
        fragments=[[0, 1, 2, 3, 4], [5]],
        masses=masses,
        reference=ts,
        forming_bonds=[[1, 5]],
        breaking_bonds=[[0, 1]],
        rinf=12.0,
        equivalent_paths=perms,
        regular_branch_only=regular_branch_only,
    )
    sys = System(symbols, masses, ts)
    return sys, coord


def _h3_rate_config(provider_spec, *, neq=16, nprod=64, interval=1, andersen_interval=10,
                    andersen_schedule=None, checkpoint_steps=1000, device="cpu"):
    sampling = {
        "engine": "torch",
        "device": device,
        "thermostat": "andersen",
        "equilibration_steps": neq,
        "production_steps": nprod,
        "sample_interval": interval,
        "andersen_interval": andersen_interval,
    }
    if andersen_schedule is not None:
        sampling["andersen_schedule"] = andersen_schedule
    return {
        "task": "rate",
        "beta": 5.0,
        "beads": 4,
        "dt_au": 0.004,
        "seed": 23,
        "potential": provider_spec,
        "dynamics": {"integrator": "cayley-bcb"},
        "sampling": sampling,
        "reaction": {
            "fragments": [[0], [1, 2]],
            "forming_bonds": [[0, 1]],
            "breaking_bonds": [[1, 2]],
            "rinf": 6.0,
        },
        "cvs": [{
            "name": "xi",
            "kind": "rpmdrate_xi",
            "estimator": "centroid",
            "fragments": [[0], [1, 2]],
            "forming_bonds": [[0, 1]],
            "breaking_bonds": [[1, 2]],
            "rinf": 6.0,
        }],
        "analysis": {"measure": "rate_flux"},
        "umbrella": {"centers": [0.2, 0.5, 0.8, 1.0], "kappa": 8.0},
        "output": {"checkpoint_steps": checkpoint_steps},
        "recrossing": {
            "dividing_surface": 0.9,
            "parent_replicas": 1,
            "parent_samples": 6,
            "equilibration_steps": 12,
            "parent_interval_steps": 6,
            "child_pairs": 4,
            "child_batch_pairs": 4,
            "child_steps": 48,
            "constraint_tolerance": 1e-10,
        },
    }


def _h3_system():
    return System(
        ("H", "H", "H"),
        np.array([2.0, 2.0, 2.0]),
        np.array([[-1.6, 0.0, 0.0], [0.0, 0.0, 0.0], [1.6, 0.0, 0.0]]),
    )


# ---------------------------------------------------------------------------
# Deliverable 1: torch_rate zero-sync & exact CPU parity + domain error guards
# ---------------------------------------------------------------------------

def test_torch_rate_zero_item_and_zero_host_transfers(monkeypatch):
    sys, coord = _h_ch4_system_and_cv(regular_branch_only=True)
    rng = np.random.default_rng(101)
    q_np = sys.geometry[None, None] + rng.normal(scale=0.05, size=(6, 4, 6, 3))
    q = torch.tensor(q_np, dtype=torch.float64)
    centroid = q.mean(dim=1)

    t_coord = TorchRPMDrateCV(coord)
    t_surface = TorchRateSurface(coord.dividing_surface(0.95))
    t_dist = TorchDistanceCV((0, 1))
    t_cart = TorchCartesianCV(5, 0)
    t_stack = TorchCVStack([t_coord])
    u_single = TorchUmbrellaBias(t_stack, [0.85], [[5.0]], (None,))
    u_batch = TorchUmbrellaBias(t_stack, np.linspace(0.7, 1.0, 6)[:, None], np.full((6, 1, 1), 5.0), (None,))
    f_bias = TorchFluxMetricBias(t_coord, sys.masses, 10.0)
    fused_stack = TorchBiasStack([u_single, f_bias])

    class _AutogradFallbackCV(TorchDistanceCV):
        _evaluate_centroid_metric_hvp_with_valid = None

    f_autograd = TorchFluxMetricBias(_AutogradFallbackCV((0, 1)), sys.masses, 10.0)

    def forbidden(*args, **kwargs):
        raise AssertionError("forbidden host sync / transfer inside torch_rate")

    monkeypatch.setattr(torch.Tensor, "item", forbidden)
    monkeypatch.setattr(torch.Tensor, "cpu", forbidden)
    monkeypatch.setattr(torch.Tensor, "numpy", forbidden)
    monkeypatch.setattr(torch.Tensor, "tolist", forbidden)

    # Warm device caches & verify zero syncs on both cold and warm evaluations.
    for _ in range(2):
        t_coord.evaluate_centroid(centroid)
        t_coord.evaluate_value_centroid(centroid)
        t_surface.evaluate_centroid(centroid)
        t_surface.evaluate_value_centroid(centroid)
        t_dist.evaluate_centroid(centroid)
        t_cart.evaluate_centroid(centroid)
        t_stack.evaluate_tensor(q)
        u_single.evaluate_tensor(q)
        u_batch.evaluate_tensor(q)
        f_bias.evaluate_tensor(q)
        fused_stack.evaluate_tensor(q)
        f_autograd.evaluate_tensor(q)


def test_torch_rate_exact_parity_against_cpu_reference():
    sys, coord = _h_ch4_system_and_cv(regular_branch_only=True)
    beta = 10.0
    center = np.array([0.85])
    stiffness = np.array([[6.5]])
    rng = np.random.default_rng(202)
    q_np = sys.geometry[None, None] + rng.normal(scale=0.08, size=(5, 4, 6, 3))
    q = torch.tensor(q_np, dtype=torch.float64)

    cpu_stack = CVStack([coord])
    cpu_umb = UmbrellaBias(cpu_stack, center, stiffness)
    cpu_flux = FluxMetricBias(coord, sys.masses, beta)
    cpu_comp = CompositeBias(cpu_umb, cpu_flux)
    cpu_surf = coord.dividing_surface(0.95)

    t_coord = torch_cv_from_cpu(coord)
    t_stack = TorchCVStack([t_coord])
    t_surf = torch_cv_from_cpu(cpu_surf)
    t_umb = TorchUmbrellaBias(t_stack, center, stiffness, cpu_stack.periods)
    t_flux = TorchFluxMetricBias(t_coord, sys.masses, beta)
    t_fused = TorchBiasStack([t_umb, t_flux])

    # Verify analytic HVP also matches autograd fallback to machine precision.
    class _AutogradRPMDrate(TorchRPMDrateCV):
        _evaluate_centroid_metric_hvp_with_valid = None

    t_flux_ag = TorchFluxMetricBias(_AutogradRPMDrate(coord), sys.masses, beta)

    t_val, t_grad = t_coord.evaluate_centroid(q.mean(dim=1))
    t_sval, t_sgrad = t_surf.evaluate_centroid(q.mean(dim=1))
    u_res = t_umb.evaluate_tensor(q)
    f_res = t_flux.evaluate_tensor(q)
    f_ag_res = t_flux_ag.evaluate_tensor(q)
    c_res = t_fused.evaluate_tensor(q)

    # Also verify batched multi-window TorchUmbrellaBias matches per-window CPU UmbrellaBias.
    centers_b = np.linspace(0.6, 1.1, 5)[:, None]
    stiffs_b = np.linspace(4.0, 9.0, 5)[:, None, None]
    t_umb_b = TorchUmbrellaBias(t_stack, centers_b, stiffs_b, cpu_stack.periods)
    ub_res = t_umb_b.evaluate_tensor(q)

    for b in range(len(q_np)):
        c_val, c_grad = coord.centroid_value_gradient(q_np[b].mean(axis=0))
        np.testing.assert_allclose(t_val[b].item(), c_val, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(t_grad[b].numpy(), c_grad, rtol=1e-13, atol=1e-13)

        cs_val, cs_grad = cpu_surf.centroid_value_gradient(q_np[b].mean(axis=0))
        np.testing.assert_allclose(t_sval[b].item(), cs_val, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(t_sgrad[b].numpy(), cs_grad, rtol=1e-13, atol=1e-13)

        ue, uf = cpu_umb.energy_force(q_np[b])
        np.testing.assert_allclose(u_res.energy[b].sum().item(), ue, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(u_res.forces[b].numpy(), uf, rtol=1e-13, atol=1e-13)

        fe, ff = cpu_flux.energy_force(q_np[b])
        np.testing.assert_allclose(f_res.energy[b].sum().item(), fe, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(f_res.forces[b].numpy(), ff, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(f_ag_res.energy[b].sum().item(), fe, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(f_ag_res.forces[b].numpy(), ff, rtol=1e-13, atol=1e-13)

        ce, cf = cpu_comp.energy_force(q_np[b])
        np.testing.assert_allclose(c_res.energy[b].sum().item(), ce, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(c_res.forces[b].numpy(), cf, rtol=1e-13, atol=1e-13)

        ube, ubf = UmbrellaBias(cpu_stack, centers_b[b], stiffs_b[b]).energy_force(q_np[b])
        np.testing.assert_allclose(ub_res.energy[b].sum().item(), ube, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(ub_res.forces[b].numpy(), ubf, rtol=1e-13, atol=1e-13)


def test_torch_rate_bias_propagation_has_one_block_sync_and_rolls_back_domain_errors(monkeypatch):
    sys, coord = _h_ch4_system_and_cv(regular_branch_only=True)
    t_coord = TorchRPMDrateCV(coord)
    bias = TorchBiasStack([
        TorchUmbrellaBias(TorchCVStack([t_coord]), [0.9], [[5.0]], (None,)),
        TorchFluxMetricBias(t_coord, sys.masses, 10.0),
    ])
    model = _CountingHarmonic(0.01)
    dyn = TorchDynamics(
        TorchPES(model), sys.masses, beta=10.0, nbeads=4, dt=0.05,
        integrator="cayley-bcb", bias=bias, reuse_endpoint_forces=True,
    )
    rng = np.random.default_rng(303)
    q0 = torch.tensor(sys.geometry[None, None] + rng.normal(scale=0.02, size=(2, 4, 6, 3)), dtype=torch.float64)
    p0 = dyn.sample_momenta(2)
    state = TorchState(q0, p0)
    e0 = dyn.energy(state).clone()

    orig_item = torch.Tensor.item
    item_calls = []

    def counted_item(self, *args, **kwargs):
        item_calls.append(self.numel())
        return orig_item(self, *args, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError("forbidden host copy in TorchDynamics.propagate with TorchBiasStack")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "item", counted_item)
        patch.setattr(torch.Tensor, "cpu", forbidden)
        patch.setattr(torch.Tensor, "numpy", forbidden)
        patch.setattr(torch.Tensor, "tolist", forbidden)
        dyn.propagate(state, 32)

    assert item_calls == [1], f"expected 1 block-boundary sync, got {len(item_calls)}"
    # Energy conservation proves umbrella + flux forces are exact negative gradients.
    e1 = dyn.energy(state)
    rel_drift = torch.max(torch.abs((e1 - e0) / torch.clamp(e0.abs(), min=1.0))).item()
    assert rel_drift < 1e-4

    # Domain violation: coincident atoms must produce NaN and atomically roll back.
    bad_q = q0.clone()
    bad_q[0, :, 0] = bad_q[0, :, 1]
    bad_state = TorchState(bad_q, p0.clone(), step=3, time=0.15)
    before_q, before_p = bad_state.q.clone(), bad_state.p.clone()
    with pytest.raises(FloatingPointError):
        dyn.propagate(bad_state, 4)
    assert torch.equal(bad_state.q, before_q) and torch.equal(bad_state.p, before_p)
    assert bad_state.step == 3 and bad_state.time == 0.15

    # Domain violation: far product branch (s0 - s1 <= 0) must roll back when regular_branch_only=True.
    far_q = q0.clone()
    far_q[0, :, 1, 0] = 40.0
    far_q[0, :, 5, 0] = 41.5
    assert coord.branch(far_q[0].numpy())["regular"] is False
    far_state = TorchState(far_q, p0.clone())
    with pytest.raises(FloatingPointError):
        dyn.propagate(far_state, 2)
    assert far_state.step == 0

    # RateSurface remains finite even where s0 == s1 (child trajectories crossing past TS).
    t_surf = TorchRateSurface(coord.dividing_surface(0.95))
    s_val, s_grad = t_surf.evaluate_centroid(far_q.mean(dim=1))
    assert torch.isfinite(s_val).all() and torch.isfinite(s_grad).all()


# ---------------------------------------------------------------------------
# Deliverable 1b/c: gpu_rate PES efficiency, parity, and multi-window batching
# ---------------------------------------------------------------------------

def test_gpu_rate_sample_window_batch_and_child_pes_efficiency(tmp_path, monkeypatch):
    sys = _h3_system()
    models = []

    def make_counted_provider(_spec, _system):
        mod = _CountingHarmonic(0.02)
        models.append(mod)
        return TorchPotential(mod, device="cpu", virial="none")

    monkeypatch.setattr(gpu_rate, "make_potential", make_counted_provider)

    cfg = _h3_rate_config({"provider": "harmonic", "params": {"k": 0.02}}, neq=16, nprod=64, interval=1)
    from pyrpmd.workflows.fes import resolve_window_plan
    _, specs, _ = resolve_window_plan(cfg, sys)

    # 1. Single window: PES calls <= 1.05x/step even at sample_interval=1!
    task0 = {
        "config": cfg, "system": sys, "specs": specs,
        "window": 0, "replica": 0, "center": [0.5], "stiffness": [[8.0]],
        "output": str(tmp_path / "single"),
    }
    res0 = gpu_rate.sample_window(task0)
    total_steps = 16 + 64
    assert len(res0["samples"]) == 64 and len(res0["energies"]) == 64
    assert models[-1].calls / total_steps <= 1.05, f"sample_window PES/step={models[-1].calls / total_steps:.3f}"

    # 2. Multi-window batching: exact parity vs sequential sample_window for fixed & geometric Andersen!
    for sched in ("fixed", "geometric"):
        cfg_s = _h3_rate_config(
            {"provider": "harmonic", "params": {"k": 0.02}},
            neq=10, nprod=30, interval=2, andersen_interval=7,
            andersen_schedule=sched if sched == "geometric" else None,
        )
        seq_tasks = [
            {"config": cfg_s, "system": sys, "specs": specs,
             "window": w, "replica": 0, "center": [0.3 + 0.2 * w], "stiffness": [[8.0 + w]],
             "output": str(tmp_path / f"seq_{sched}")}
            for w in range(4)
        ]
        bat_tasks = [
            {**t, "output": str(tmp_path / f"bat_{sched}")} for t in seq_tasks
        ]
        seq_res = [gpu_rate.sample_window(t) for t in seq_tasks]
        models.clear()
        bat_res = gpu_rate.sample_window_batch(bat_tasks)
        assert len(models) == 1
        assert models[0].calls / (10 + 30) <= 1.05
        for expected, actual in zip(seq_res, bat_res):
            np.testing.assert_allclose(actual["samples"], expected["samples"], rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(actual["energies"], expected["energies"], rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(actual["last_q"], expected["last_q"], rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(actual["last_p"], expected["last_p"], rtol=1e-13, atol=1e-13)

    # 3. Parent constrained chain: PES calls <= 1.05x/step and exact dividing-surface constraint.
    models.clear()
    from pyrpmd.workflows.rate_constraints import project_positions, rate_coordinate
    surface = rate_coordinate(cfg, sys).dividing_surface(0.9)
    q_proj = project_positions(np.repeat(sys.geometry[None], 4, axis=0), surface, sys.masses)
    parent_res = gpu_rate.parent_task({
        "config": cfg, "system": sys, "chain": 0, "xi_star": 0.9,
        "options": cfg["recrossing"], "initial_q": q_proj,
        "output": str(tmp_path / "parent"),
    })
    parent_steps = cfg["recrossing"]["equilibration_steps"] + (
        cfg["recrossing"]["parent_samples"] * cfg["recrossing"]["parent_interval_steps"]
    )
    assert len(parent_res["snapshots"]) == cfg["recrossing"]["parent_samples"]
    assert models[-1].calls / parent_steps <= 1.05, f"parent PES/step={models[-1].calls / parent_steps:.3f}"
    for snap in parent_res["snapshots"]:
        val, _ = surface.centroid_value_gradient(snap.mean(axis=0))
        assert abs(val) < 1e-10

    # 4. Child recrossing batch: PES calls <= 1.05x/step and exact match to step-by-step reference.
    models.clear()
    child_tasks = [
        {"config": cfg, "system": sys, "chain": 0, "parent": p_idx, "pair": pair,
         "q": parent_res["snapshots"][p_idx], "xi_star": 0.9, "child_steps": 48,
         "output": str(tmp_path / "children")}
        for p_idx in range(2) for pair in range(2)
    ]
    child_res = gpu_rate._child_batch(child_tasks)
    assert len(child_res) == 4
    assert models[-1].calls / 48 <= 1.05, f"child_batch PES/step={models[-1].calls / 48:.3f}"
    for res in child_res:
        assert len(res["numerator"]) == 48 and np.isfinite(res["numerator"]).all()
        assert res["energy_drift"] < 1e-4


def test_constrained_block_and_step_atomic_rollback_on_nan():
    from pyrpmd.workflows.rate_constraints import project_positions, rate_coordinate

    sys = _h3_system()
    cfg = _h3_rate_config({"provider": "harmonic", "params": {"k": 0.02}})
    surface = rate_coordinate(cfg, sys).dividing_surface(0.9)
    t_surface = TorchRateSurface(surface)
    q_proj = project_positions(np.repeat(sys.geometry[None], 4, axis=0), surface, sys.masses)

    class _NaNOnCallPES(torch.nn.Module):
        metadata = {"batch_independent": True}

        def __init__(self, fail_call):
            super().__init__()
            self.fail_call = fail_call
            self.calls = 0

        def forward(self, q):
            self.calls += 1
            e = 0.01 * q.square().sum(dim=(1, 2))
            f = -0.02 * q
            if self.calls == self.fail_call:
                return e * float("nan"), f * float("nan")
            return e, f

    # 1. Mid-block NaN in _constrained_block raises FloatingPointError (not RATTLE RuntimeError)
    #    and leaves state completely untouched.
    nan_mod = _NaNOnCallPES(fail_call=3)
    dyn = TorchDynamics(TorchPES(nan_mod), sys.masses, beta=5.0, nbeads=4, dt=0.004, integrator="cayley-bcb")
    q0 = torch.tensor(q_proj[None], dtype=torch.float64)
    p0 = dyn.sample_momenta(1)
    _, g0 = t_surface.evaluate_centroid(q0.mean(dim=1))
    mass = dyn._masses[None, :, None]
    z0 = (g0.square() / mass).sum(dim=(1, 2))
    v0 = (g0 * p0.mean(dim=1) / mass).sum(dim=(1, 2))
    p0 = p0 - (v0 / z0)[:, None, None, None] * g0[:, None]
    state = TorchState(q0, p0, step=7, time=0.028)
    orig_q, orig_p = state.q.clone(), state.p.clone()
    with pytest.raises(FloatingPointError):
        gpu_rate._constrained_block(state, dyn, t_surface, 4)
    assert torch.equal(state.q, orig_q) and torch.equal(state.p, orig_p)
    assert state.step == 7 and state.time == 0.028

    # 2. Post-RATTLE PES NaN on the final step of _constrained_step raises FloatingPointError
    #    and never silently mutates state.
    nan_step_mod = _NaNOnCallPES(fail_call=2)
    dyn2 = TorchDynamics(TorchPES(nan_step_mod), sys.masses, beta=5.0, nbeads=4, dt=0.004, integrator="cayley-bcb")
    state2 = TorchState(q0, p0, step=2, time=0.008)
    orig_q2, orig_p2 = state2.q.clone(), state2.p.clone()
    with pytest.raises(FloatingPointError):
        gpu_rate._constrained_step(state2, dyn2, t_surface)
    assert torch.equal(state2.q, orig_q2) and torch.equal(state2.p, orig_p2)
    assert state2.step == 2 and state2.time == 0.008

    # 3. Non-convergent RATTLE inside _constrained_block's scalar retry path rolls back
    #    earlier steps atomically.
    class _StuckSurface:
        def __init__(self, inner, fail_after_calls):
            self.inner = inner
            self.fail_after = fail_after_calls
            self.calls = 0

        def _evaluate_centroid_with_valid(self, centroid):
            val, grad, ok = self.inner._evaluate_centroid_with_valid(centroid)
            return torch.full_like(val, 1e-6), grad, ok  # Constant 1e-6 residual (>1e-10) forces ok_conv=False with ok_valid=True

        def evaluate_centroid(self, centroid):
            self.calls += 1
            val, grad = self.inner.evaluate_centroid(centroid)
            if self.calls > self.fail_after:
                return torch.full_like(val, 1e-6), grad  # Constant 1e-6 residual stalls Newton on step 2 without blowing up q
            return val, grad

    good_dyn = TorchDynamics(TorchPES(_CountingHarmonic(0.02)), sys.masses, beta=5.0, nbeads=4, dt=0.004, integrator="cayley-bcb")
    state3 = TorchState(q0, p0, step=5, time=0.02)
    orig_q3, orig_p3 = state3.q.clone(), state3.p.clone()
    # Allow step 1 to converge (~5 calls), then stall RATTLE on step 2.
    stuck = _StuckSurface(t_surface, fail_after_calls=8)
    with pytest.raises(RuntimeError, match="RATTLE failed to converge"):
        gpu_rate._constrained_block(state3, good_dyn, stuck, 3)
    assert torch.equal(state3.q, orig_q3) and torch.equal(state3.p, orig_p3)
    assert state3.step == 5 and state3.time == 0.02


def test_can_batch_windows_rejects_heterogeneous_configs_and_systems(tmp_path, monkeypatch):
    sys = _h3_system()
    cfg = _h3_rate_config({"provider": "harmonic", "params": {"k": 0.02}}, neq=4, nprod=12, interval=2)
    from pyrpmd.workflows.fes import resolve_window_plan
    _, specs, _ = resolve_window_plan(cfg, sys)

    base = {
        "config": cfg, "system": sys, "specs": specs,
        "window": 0, "replica": 0, "center": [0.5], "stiffness": [[8.0]],
        "output": str(tmp_path / "base"),
    }
    peer = {**base, "window": 1, "center": [0.7]}
    assert gpu_rate._can_batch_windows([base, peer]) is True

    # Each differing scientific/initialization/system field must disable batching.
    variants = [
        {**peer, "config": {**cfg, "seed": 999}},
        {**peer, "config": {**cfg, "analysis": {"measure": "cv_density"}}},
        {**peer, "config": {**cfg, "analysis": {**cfg["analysis"], "flux_axis": 0}}},
        {**peer, "config": {**cfg, "warm_start": {"source": "prev"}}},
        {**peer, "system": System(sys.symbols, sys.masses, sys.geometry, cell=np.eye(3) * 10.0, pbc=[False] * 3)},
        {**peer, "system": System(sys.symbols, sys.masses, sys.geometry, cell=np.eye(3) * 10.0, pbc=[True] * 3)},
        {**peer, "system": System(sys.symbols, sys.masses, sys.geometry + 0.1)},
    ]
    for variant in variants:
        assert gpu_rate._can_batch_windows([base, variant]) is False

    # Confirm sample_window_batch falls back safely for different seeds and matches sample_window.
    monkeypatch.setattr(gpu_rate, "make_potential", lambda _s, _sys: TorchPotential(_CountingHarmonic(0.02), device="cpu"))
    t0 = {**base, "output": str(tmp_path / "het_batch")}
    t1 = {**peer, "config": {**cfg, "seed": 999}, "output": str(tmp_path / "het_batch")}
    bat = gpu_rate.sample_window_batch([t0, t1])
    seq = [gpu_rate.sample_window({**t0, "output": str(tmp_path / "het_seq")}),
           gpu_rate.sample_window({**t1, "output": str(tmp_path / "het_seq")})]
    for expected, actual in zip(seq, bat):
        np.testing.assert_allclose(actual["samples"], expected["samples"], rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(actual["energies"], expected["energies"], rtol=1e-14, atol=1e-14)


# ---------------------------------------------------------------------------
# Deliverable 2: torch_materials PES reuse & TorchState cache invalidation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("task", ["pimd", "diffusion"])
@pytest.mark.parametrize("interval", [1, 8])
def test_torch_materials_pes_reuse_at_small_sample_interval(tmp_path, monkeypatch, task, interval):
    import pyrpmd.potentials as potentials

    sys = System(("H", "He"), np.array([2.0, 5.0]),
                 np.array([[0.1, 0.2, -0.1], [0.3, -0.1, 0.2]]))
    cfg = {
        "task": task, "beta": 2.0, "beads": 4, "dt_au": 0.04, "seed": 41,
        "potential": {"provider": "harmonic", "params": {"k": 0.7}},
        "sampling": {"engine": "torch", "device": "cpu", "normal_mode_layout": "rfft",
                     "integrator": "bcocb", "thermostat": "pile-l", "gamma_centroid": 0.7,
                     "equilibration_steps": 8, "production_steps": 64,
                     "sample_interval": interval, "replicas": 3},
        "dynamics": {"integrator": "cayley-bcb", "block_steps": 32},
        "diffusion": {"atom_indices": [0], "bootstrap": 0},
        "output": {"checkpoint_steps": 64, "chunk_frames": 32},
    }
    model = _CountingHarmonic(0.7)
    monkeypatch.setattr(potentials, "make_potential", lambda _spec, _sys: TorchPotential(model, device="cpu"))
    result = run_materials(cfg, sys, tmp_path / f"{task}_{interval}", return_data=True)
    total_steps = 8 + 64
    pes_per_step = model.calls / total_steps
    assert pes_per_step <= 1.05, f"torch_materials ({task}, int={interval}) PES/step={pes_per_step:.3f}"
    expected_frames = 64 // interval + 1
    for stream in result["streams"]:
        assert len(stream["sample_steps"]) == expected_frames


def test_torch_state_pes_cache_invalidation_on_mutation_and_close():
    model = _CountingHarmonic(0.4)
    pes = TorchPES(model)
    dyn = TorchDynamics(pes, [1.0, 2.0], beta=5.0, nbeads=4, dt=0.02,
                        integrator="cayley-bcb", reuse_endpoint_forces=True)
    rng = np.random.default_rng(77)
    q = torch.tensor(rng.normal(size=(2, 4, 2, 3)), dtype=torch.float64)
    p = torch.tensor(rng.normal(size=(2, 4, 2, 3)), dtype=torch.float64)
    state = TorchState(q, p)

    # Propagate 5 steps -> 6 calls; next 5 steps reuses endpoint -> only +5 calls!
    dyn.propagate(state, 5)
    assert model.calls == 6
    tm.tensor_observables(state, dyn)
    assert model.calls == 6  # Reused cached physical PES!
    dyn.energy(state)
    assert model.calls == 6  # Reused cached energy!
    # Momentum-only edit keeps coordinate PES cache valid.
    state.p.copy_(dyn.sample_momenta(2))
    dyn.propagate(state, 5)
    assert model.calls == 11

    # External in-place coordinate edit MUST invalidate cache and match uncached reference!
    state.q.add_(0.25)
    ref = TorchState(state.q, state.p, state.step, state.time)
    ref_dyn = TorchDynamics(TorchPES(_CountingHarmonic(0.4)), [1.0, 2.0], beta=5.0, nbeads=4, dt=0.02,
                            integrator="cayley-bcb", reuse_endpoint_forces=False)
    ref_dyn.step(ref)
    calls_before = model.calls
    dyn.step(state)
    assert model.calls == calls_before + 2  # Cache miss -> fresh start + end eval.
    torch.testing.assert_close(state.q, ref.q, atol=1e-14, rtol=1e-14)
    torch.testing.assert_close(state.p, ref.p, atol=1e-14, rtol=1e-14)

    # Periodic cell mutation invalidates cache!
    class _PeriodicMod(torch.nn.Module):
        metadata = {"batch_independent": True}

        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, pos, cell, pbc):
            self.calls += 1
            return 0.1 * (pos.square().sum(dim=(1, 2)) + cell.square().sum(dim=(1, 2)))

    pmod = _PeriodicMod()
    ppes = TorchPES(pmod, periodic=True, cell=np.eye(3) * 5.0, pbc=[True] * 3, virial="autograd")
    pdyn = TorchDynamics(ppes, [1.0, 2.0], beta=5.0, nbeads=4, dt=0.02, reuse_endpoint_forces=True)
    pstate = TorchState(q, p)
    pdyn.propagate(pstate, 2)
    c_before = pmod.calls
    ppes.cell.mul_(1.1)
    obs_after = tm.tensor_observables(pstate, pdyn)
    assert pmod.calls == c_before + 1
    assert torch.isfinite(obs_after["observables"]).all()


# ---------------------------------------------------------------------------
# Deliverable 3: MACE batched GPU/tensor neighbor-list parity vs vesin_torch
# ---------------------------------------------------------------------------

def _edge_multiset(graph):
    edge_index = graph["edge_index"].detach().cpu().numpy()
    unit_shifts = np.rint(graph["unit_shifts"].detach().cpu().numpy()).astype(np.int64)
    return sorted(
        (int(edge_index[0, e]), int(edge_index[1, e]),
         int(unit_shifts[e, 0]), int(unit_shifts[e, 1]), int(unit_shifts[e, 2]))
        for e in range(edge_index.shape[1])
    )


@pytest.mark.parametrize("pbc", [
    [False, False, False],
    [True, True, True],
    [True, False, True],
])
@pytest.mark.parametrize("cell_kind", ["ortho_large", "triclinic_large", "triclinic_small"])
def test_mace_batched_nl_exact_parity_with_vesin(pbc, cell_kind):
    pytest.importorskip("mace.modules")
    pytest.importorskip("vesin_torch")
    from examples.potentials._random_mace import make_random_mace
    from pyrpmd.potentials.batched_ml import MACEBatchedPotential
    from pyrpmd.potentials.python import BOHR_ANGSTROM

    model = make_random_mace(dtype="float64")
    rng = np.random.default_rng(404)
    if cell_kind == "ortho_large":
        cell_ang = np.diag([14.0, 15.0, 16.0])
    elif cell_kind == "triclinic_large":
        cell_ang = np.array([[14.0, 1.2, 0.5], [0.0, 13.5, 0.8], [0.0, 0.3, 15.0]])
    else:
        # Small triclinic cell < 2*r_max (2.8 A): forces multi-image search (K=27) + self-images!
        cell_ang = np.array([[3.4, 0.2, 0.1], [0.0, 3.8, 0.15], [0.0, 0.1, 4.2]])

    base = np.array([
        [-0.2, 0.1, 0.2], [0.8, 0.2, 0.0],
        [2.8, 1.7, -0.1], [1.9, 2.1, 0.3],
    ])
    q_ang = base[None] + rng.normal(scale=0.15, size=(4, 4, 3))
    # Deliberately unwrap atoms across multiple periodic images on periodic axes!
    if any(pbc):
        for axis in range(3):
            if pbc[axis]:
                q_ang[1, ::2] += 3.0 * cell_ang[axis]
                q_ang[2, 1::2] -= 2.0 * cell_ang[axis]
    # Also include an isolated 0-edge frame in non-PBC / large cells.
    if cell_kind != "triclinic_small":
        q_ang[3] = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]])

    q_bohr = q_ang / BOHR_ANGSTROM
    cell_bohr = cell_ang / BOHR_ANGSTROM
    symbols = ["D", "T", "H", "O"]

    with MACEBatchedPotential(symbols, deepcopy(model), dtype="float64",
                              cell=cell_bohr, pbc=pbc, virial=True) as ref, \
         MACEBatchedPotential(symbols, deepcopy(model), dtype="float64",
                              cell=cell_bohr, pbc=pbc, virial=True) as fast:
        ref._force_neighbor_backend = "vesin"
        fast._force_neighbor_backend = "batched"

        q_t = torch.as_tensor(q_bohr, dtype=torch.float64)
        g_ref = ref._graph(q_t)
        g_fast = fast._graph(q_t)
        assert g_fast["edge_index"].is_contiguous()
        assert _edge_multiset(g_fast) == _edge_multiset(g_ref)

        r_ref = ref.evaluate_tensor(q_t)
        r_fast = fast.evaluate_tensor(q_t)
        assert torch.max(torch.abs(r_fast.energy - r_ref.energy)).item() <= 1e-14
        assert torch.max(torch.abs(r_fast.forces - r_ref.forces)).item() <= 1e-14
        assert torch.max(torch.abs(r_fast.virial - r_ref.virial)).item() <= 1e-14

        # Verify PR #98 Hessian & HVP exact parity!
        h_ref = ref.hessian(q_bohr[:2])
        h_fast = fast.hessian(q_bohr[:2])
        assert np.max(np.abs(h_fast - h_ref)) <= 1e-14
        v = rng.normal(size=q_bohr[:2].shape)
        hv_ref = ref.hessian_vector_product(q_bohr[:2], v)
        hv_fast = fast.hessian_vector_product(q_bohr[:2], v)
        assert np.max(np.abs(hv_fast - hv_ref)) <= 1e-14


def test_mace_batched_nl_single_atom_self_images_set_cell_and_fallback():
    pytest.importorskip("mace.modules")
    pytest.importorskip("vesin_torch")
    from examples.potentials._random_mace import make_random_mace
    from pyrpmd.potentials.batched_ml import MACEBatchedPotential
    from pyrpmd.potentials.python import BOHR_ANGSTROM

    model = make_random_mace(dtype="float64")
    # Single atom in a 2.4 A box (smaller than r_max=2.8 A): has periodic self-images!
    small_cell = np.eye(3) * (2.4 / BOHR_ANGSTROM)
    large_cell = np.eye(3) * (12.0 / BOHR_ANGSTROM)
    tiny_cell = np.eye(3) * (1.0 / BOHR_ANGSTROM)  # K > 27 -> must fall back to vesin!
    q = np.array([[[0.5, 0.6, 0.7]], [[3.0, -2.0, 1.0]]], dtype=np.float64)

    with MACEBatchedPotential(["H"], deepcopy(model), dtype="float64",
                              cell=small_cell, pbc=[True, True, True], virial=True) as ref, \
         MACEBatchedPotential(["H"], deepcopy(model), dtype="float64",
                              cell=small_cell, pbc=[True, True, True], virial=True) as fast:
        ref._force_neighbor_backend = "vesin"
        fast._force_neighbor_backend = "batched"

        q_t = torch.as_tensor(q, dtype=torch.float64)
        g_ref = ref._graph(q_t)
        g_fast = fast._graph(q_t)
        assert g_ref["edge_index"].shape[1] > 0
        assert _edge_multiset(g_fast) == _edge_multiset(g_ref)
        r_ref = ref.evaluate_tensor(q_t)
        r_fast = fast.evaluate_tensor(q_t)
        assert torch.max(torch.abs(r_fast.energy - r_ref.energy)).item() <= 1e-14
        assert torch.max(torch.abs(r_fast.forces - r_ref.forces)).item() <= 1e-14
        assert torch.max(torch.abs(r_fast.virial - r_ref.virial)).item() <= 1e-14

        # set_cell updates cached NL plan (K=27 -> K=1 -> fallback K>27).
        ref.set_cell(large_cell)
        fast.set_cell(large_cell)
        assert fast._resolve_batched_nl(fast._cell_tensor(), fast._pbc_tensor())["mode"] == "pbc_mic"
        assert _edge_multiset(fast._graph(q_t)) == _edge_multiset(ref._graph(q_t))

        ref.set_cell(tiny_cell)
        fast.set_cell(tiny_cell)
        assert fast._resolve_batched_nl(fast._cell_tensor(), fast._pbc_tensor())["eligible"] is False
        assert _edge_multiset(fast._graph(q_t)) == _edge_multiset(ref._graph(q_t))


@pytest.mark.parametrize("triclinic", [False, True])
def test_mace_batched_nl_large_n_fp32_screened_exact_fp64_parity(triclinic):
    """Exercise the N>=128 FP32-screened + exact FP64 edge-refinement path."""
    pytest.importorskip("mace.modules")
    pytest.importorskip("vesin_torch")
    from examples.potentials._random_mace import make_random_mace
    from pyrpmd.potentials.batched_ml import MACEBatchedPotential
    from pyrpmd.potentials.python import BOHR_ANGSTROM

    model = make_random_mace(dtype="float64")
    rng = np.random.default_rng(606)
    n_atoms = 160
    cell_ang = (
        np.array([[18.0, 1.5, 0.4], [0.0, 17.5, 0.9], [0.0, 0.2, 18.5]])
        if triclinic else np.diag([18.0, 18.0, 18.0])
    )
    q_ang = rng.uniform(-10.0, 28.0, size=(2, n_atoms, 3))
    q_bohr = q_ang / BOHR_ANGSTROM
    cell_bohr = cell_ang / BOHR_ANGSTROM
    symbols = ["H", "O"] * (n_atoms // 2)

    with MACEBatchedPotential(symbols, deepcopy(model), dtype="float64",
                              cell=cell_bohr, pbc=[True, True, True], virial=True) as ref, \
         MACEBatchedPotential(symbols, deepcopy(model), dtype="float64",
                              cell=cell_bohr, pbc=[True, True, True], virial=True) as fast:
        ref._force_neighbor_backend = "vesin"
        fast._force_neighbor_backend = "batched"
        q_t = torch.as_tensor(q_bohr, dtype=torch.float64)
        assert _edge_multiset(fast._graph(q_t)) == _edge_multiset(ref._graph(q_t))
        r_ref = ref.evaluate_tensor(q_t)
        r_fast = fast.evaluate_tensor(q_t)
        assert torch.max(torch.abs(r_fast.energy - r_ref.energy)).item() <= 1e-13
        assert torch.max(torch.abs(r_fast.forces - r_ref.forces)).item() <= 1e-14
        assert torch.max(torch.abs(r_fast.virial - r_ref.virial)).item() <= 1e-13


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("pbc", [[False, False, False], [True, True, True], [True, False, True]])
def test_mace_batched_nl_cuda_default_and_deterministic_parity(pbc):
    pytest.importorskip("mace.modules")
    pytest.importorskip("vesin_torch")
    from examples.potentials._random_mace import make_random_mace
    from pyrpmd.potentials.batched_ml import MACEBatchedPotential
    from pyrpmd.potentials.python import BOHR_ANGSTROM

    model = make_random_mace(dtype="float64")
    rng = np.random.default_rng(505)
    n_atoms = 64
    cell_ang = np.diag([14.0, 14.0, 14.0])
    q_ang = rng.uniform(0.0, 14.0, size=(8, n_atoms, 3))
    q_bohr = q_ang / BOHR_ANGSTROM
    cell_bohr = cell_ang / BOHR_ANGSTROM
    symbols = ["H", "O"] * (n_atoms // 2)

    with MACEBatchedPotential(symbols, deepcopy(model), device="cuda:0", dtype="float64",
                              cell=cell_bohr, pbc=pbc, virial=True) as ref, \
         MACEBatchedPotential(symbols, deepcopy(model), device="cuda:0", dtype="float64",
                              cell=cell_bohr, pbc=pbc, virial=True) as fast:
        ref._force_neighbor_backend = "vesin"
        assert fast._force_neighbor_backend == "auto"
        assert fast._should_use_batched_nl(fast._resolve_batched_nl(fast._cell_tensor(), fast._pbc_tensor()))

        q_cuda = torch.as_tensor(q_bohr, dtype=torch.float64, device="cuda:0")
        old_det = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            r_fast = fast.evaluate_tensor(q_cuda)
        finally:
            torch.use_deterministic_algorithms(old_det)
        r_ref = ref.evaluate_tensor(q_cuda)
        assert torch.max(torch.abs(r_fast.energy - r_ref.energy)).item() <= 1e-13
        assert torch.max(torch.abs(r_fast.forces - r_ref.forces)).item() <= 1e-13
        assert torch.max(torch.abs(r_fast.virial - r_ref.virial)).item() <= 1e-13
