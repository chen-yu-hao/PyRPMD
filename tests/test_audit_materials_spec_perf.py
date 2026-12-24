"""Regression, parity, and efficiency tests for Domain C optimizations & fixes."""
from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from pyrpmd.barostat import BZPBarostat
from pyrpmd.bond_constraints import BondConstraints
from pyrpmd.cmd import PACMDDynamics
from pyrpmd.dynamics import Dynamics, State
from pyrpmd.exchange_winding import GaussianWindingKernel
from pyrpmd.geometry import FixedCellGeometry
from pyrpmd.gle_parameters import generate_optimal_gle
from pyrpmd._gle_fitting import fit_optimal_gle
from pyrpmd.pimd_methods import SuzukiChinPotential
from pyrpmd.potentials import (
    HarmonicPotential,
    PESResult,
    PeriodicCosinePotential,
    PythonPotential,
)
from pyrpmd._qcmd_geometry import QuasiCentroidConstraint, TriatomicQuasiCentroid
from pyrpmd._qcmd_sampling import ConstrainedQuasiCentroidSampler
from pyrpmd.system import System
from pyrpmd.workflows.native_pimd import resolve_native_pimd, run_native_pimd
from pyrpmd.workflows.materials import resolve_materials, run_materials
from pyrpmd.workflows.torch_materials import (
    check_torch_materials,
    resolve_torch_materials,
    run_torch_materials,
)
from pyrpmd.workflows.spectroscopy import resolve_spectroscopy, run_spectroscopy
from pyrpmd.workflows.path_integral import run_path_integral


# ---------------------------------------------------------------------------
# P0-1: native_pimd preflight bypass, broadened builtins, allow_python,
#       unified barostat schema, torch_materials live device & FP32 dtype
# ---------------------------------------------------------------------------

def _base_native_config(potential, *, cell=None, pbc=None, barostat=None, allow_python=False):
    geom = [[0.0, 0.0, 0.0], [1.4, 0.1, -0.05]]
    sys_kwargs = {}
    if cell is not None:
        sys_kwargs["cell"] = cell
        sys_kwargs["pbc"] = [True, True, True] if pbc is None else pbc
    system = System(("H", "H"), np.array([1.0, 2.0]), np.array(geom), **sys_kwargs)
    cfg = {
        "task": "pimd",
        "beta": 3.0,
        "beads": 4,
        "dt_au": 0.01,
        "seed": 17,
        "potential": potential,
        "dynamics": {"loop_backend": "native"},
        "sampling": {
            "engine": "native",
            "thermostat": "pile-l",
            "equilibration_steps": 4,
            "production_steps": 12,
            "sample_interval": 2,
            "replicas": 1,
            **({"allow_python": True} if allow_python else {}),
        },
        "output": {"checkpoint_steps": 6},
    }
    if barostat is not None:
        cfg["barostat"] = barostat
    return cfg, system


def test_native_pimd_preflight_rejects_python_potential_before_creating_output(tmp_path):
    """P0: PythonPotential.native_binding exists and raises; preflight must probe it."""
    live = PythonPotential(lambda q: PESResult(np.zeros(len(q)), np.zeros_like(q)))
    cfg, system = _base_native_config(live)
    out = tmp_path / "should_not_exist"
    with pytest.raises(ValueError, match="callback-free native binding"):
        resolve_native_pimd(cfg, system)
    with pytest.raises(ValueError, match="callback-free native binding"):
        run_native_pimd(cfg, system, out)
    assert not out.exists()


@pytest.mark.parametrize("pot_spec,cell,pbc", [
    ({"provider": "builtin", "name": "harmonic", "params": {"k": 0.2, "center": [0.5, -0.2, 0.1]}}, None, None),
    ({"provider": "builtin", "name": "morse_pair", "params": {"atoms": [0, 1], "depth": 0.1, "alpha": 1.0, "equilibrium": 1.4}}, None, None),
    ({"provider": "builtin", "name": "double_well", "params": {"height": 0.02, "width": 1.0, "atom": 0, "axis": 0, "confinement": 0.05}}, None, None),
    ({"provider": "builtin", "name": "periodic_cosine", "params": {"height": [0.05, 0.04, 0.0], "repeats": [2, 1, 1], "confinement": 0.02}}, np.diag([4.0, 4.0, 6.0]), [True, True, False]),
])
def test_native_pimd_supports_broadened_builtins_callback_free(tmp_path, pot_spec, cell, pbc):
    pytest.importorskip("pyrpmd._thermal")
    cfg, system = _base_native_config(pot_spec, cell=cell, pbc=pbc)
    summary = run_native_pimd(cfg, system, tmp_path / "run")
    assert summary["status"] == "complete"
    assert summary["backend"] == "native-cxx17"
    assert summary["python_step_callbacks"] == 0


def test_native_pimd_extended_periodic_cosine_matches_python_forces():
    pytest.importorskip("pyrpmd._thermal")
    from pyrpmd.native_ensemble import NativeEnsemble

    cell = np.diag([4.0, 5.0, 6.0])
    pbc = [True, True, False]
    py_pot = PeriodicCosinePotential(cell, pbc=pbc, height=[0.07, 0.03, 0.0], repeats=(2, 3, 1), confinement=0.15)
    rng = np.random.default_rng(123)
    q = rng.normal(scale=0.8, size=(4, 3, 3))
    expected = py_pot.evaluate(q)
    eng = NativeEnsemble(
        q, [1.0, 2.0, 3.0], beta=3.0, dt=0.01, cell=cell, pbc=pbc,
        potential={
            "kind": "periodic_cosine",
            "heights": py_pot.height.tolist(),
            "repeats": py_pot.repeats.tolist(),
            "confinement": py_pot.confinement,
            "perpendicular": py_pot.perpendicular.tolist(),
        },
    )
    st = eng.state()
    np.testing.assert_allclose(st["energy"], expected.energy, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(st["force"], expected.forces, rtol=1e-13, atol=1e-13)


def test_native_pimd_allow_python_explicit_opt_in(tmp_path):
    pytest.importorskip("pyrpmd._thermal")
    live = PythonPotential(lambda q: PESResult(0.1 * np.sum(q * q, axis=(1, 2)), -0.2 * q))
    cfg, system = _base_native_config(live, allow_python=True)
    summary = run_native_pimd(cfg, system, tmp_path / "py_opt_in")
    assert summary["status"] == "complete"
    assert summary["backend"] == "native-operators-python-pes"
    assert summary["python_step_callbacks"] > 0


def test_unified_barostat_schema_native_and_legacy(tmp_path):
    pytest.importorskip("pyrpmd._thermal")
    cell = np.eye(3) * 4.0
    # Native accepts legacy aliases (method/time_constant/friction)
    cfg_nat, system = _base_native_config(
        {"provider": "free"}, cell=cell,
        barostat={"method": "bzp", "pressure": "1 bar", "time_constant": "10 fs", "friction": "0.01 fs^-1"},
    )
    res_nat = run_native_pimd(cfg_nat, system, tmp_path / "native")
    assert res_nat["barostat"] == "bzp"

    # Legacy accepts native aliases (mode/tau/gamma)
    cfg_leg = copy.deepcopy(cfg_nat)
    cfg_leg["sampling"]["engine"] = "legacy"
    cfg_leg["dynamics"]["loop_backend"] = "python"
    cfg_leg["barostat"] = {"mode": "bzp", "pressure": "1 bar", "tau": "10 fs", "gamma": "0.01 fs^-1"}
    res_leg = run_materials(cfg_leg, system, tmp_path / "legacy")
    assert res_leg["ensemble"] == "npt"
    assert res_leg["barostat"]["method"] == "bzp"

    # Conflicting duplicates rejected in both
    for bad in (
        {"mode": "bzp", "method": "bzp", "pressure": "1 bar"},
        {"mode": "bzp", "pressure": "1 bar", "tau": "10 fs", "time_constant": "10 fs"},
        {"mode": "bzp", "pressure": "1 bar", "gamma": "0.01 fs^-1", "friction": "0.01 fs^-1"},
    ):
        c1 = copy.deepcopy(cfg_nat)
        c1["barostat"] = bad
        with pytest.raises(ValueError, match="barostat"):
            resolve_native_pimd(c1, system)
        c2 = copy.deepcopy(cfg_leg)
        c2["barostat"] = bad
        with pytest.raises(ValueError, match="barostat"):
            resolve_materials(c2, system)


def test_torch_materials_inspects_live_potential_device_and_supports_fp32(tmp_path):
    from pyrpmd.potentials import _LivePotentialSpec

    system = System(("H", "H"), np.array([1.0, 2.0]), np.array([[0.0, 0.0, 0.0], [0.5, 0.1, -0.2]]))

    class _FakeCudaPotential:
        metadata = {"provider": "torch", "batch_independent": True}
        device = "cuda:0"

        def evaluate(self, q):
            return PESResult(np.zeros(len(q)), np.zeros_like(q))

    live_spec = _LivePotentialSpec(_FakeCudaPotential())
    cfg = {
        "task": "pimd",
        "beta": 3.0,
        "beads": 4,
        "dt_au": 0.01,
        "seed": 11,
        "potential": live_spec,
        "dynamics": {"loop_backend": "auto", "integrator": "cayley-bcb"},
        "sampling": {
            "engine": "torch",
            "thermostat": "pile-l",
            "equilibration_steps": 4,
            "production_steps": 10,
            "sample_interval": 2,
            "replicas": 2,
            "dtype": "float32",
        },
        "output": {"checkpoint_steps": 6, "trajectory_storage": "stream"},
    }
    opts = resolve_torch_materials(cfg, system)
    assert opts["device"] == "cuda:0"
    assert opts["dtype"] == "float32"

    # End-to-end CPU FP32 PIMD + resume + preflight check
    pytest.importorskip("torch")
    cfg_fp32 = copy.deepcopy(cfg)
    cfg_fp32["potential"] = {"provider": "builtin", "name": "harmonic", "params": {"k": 0.3}}
    cfg_fp32["sampling"]["device"] = "cpu"
    preflight = check_torch_materials(cfg_fp32, system, HarmonicPotential(k=0.3))
    assert preflight["dtype"] == "float32"
    out = tmp_path / "torch_fp32"
    summary = run_torch_materials(cfg_fp32, system, out)
    assert summary["tensor_runtime"]["dtype"] == "float32"
    replay = run_torch_materials(cfg_fp32, system, out)
    assert replay["estimators"] == summary["estimators"]


# ---------------------------------------------------------------------------
# P0-2: Unconditional .close() guards in spectroscopy & path_integral
# ---------------------------------------------------------------------------

def test_spectroscopy_and_path_integral_tolerate_potential_without_close(tmp_path):
    class NoCloseHarmonic:
        metadata = {"provider": "custom_no_close", "thread_safety": "reentrant"}

        def evaluate(self, q):
            q = np.asarray(q, dtype=np.float64)
            return PESResult(0.15 * np.sum(q * q, axis=(1, 2)), -0.3 * q)

    assert not hasattr(NoCloseHarmonic(), "close")

    # 1. Spectroscopy
    prop_mod = tmp_path / "prop_noclose.py"
    prop_mod.write_text("import numpy as np\ndef build():\n    return lambda q: {'dipole': q.sum(axis=1)}\n")
    sys1 = System(("H",), np.array([2.0]), np.array([[0.2, -0.1, 0.3]]))
    spec_cfg = {
        "task": "spectroscopy",
        "beta": 3.0,
        "beads": 4,
        "dt_au": 0.01,
        "seed": 5,
        "potential": NoCloseHarmonic(),
        "properties": {"provider": "python", "factory": f"{prop_mod}:build"},
        "spectroscopy": {"method": "rpmd", "spectra": ["ir"]},
        "sampling": {"equilibration_steps": 2, "production_steps": 8, "sample_interval": 2, "replicas": 1},
        "output": {"checkpoint_steps": 4},
    }
    res_spec = run_spectroscopy(spec_cfg, sys1, tmp_path / "spec_noclose")
    assert res_spec["status"] == "complete"

    # 2. Path integral (Suzuki-Chin)
    pi_cfg = {
        "task": "pimd",
        "beta": 3.0,
        "temperature_K": 100.0,
        "beads": 4,
        "dt_au": 0.01,
        "seed": 5,
        "native": False,
        "potential": NoCloseHarmonic(),
        "dynamics": {"loop_backend": "python", "integrator": "normal-mode-bab"},
        "sampling": {"equilibration_steps": 2, "production_steps": 6, "sample_interval": 2, "replicas": 1, "thermostat": "pile-l"},
        "path_integral": {"method": "suzuki_chin"},
        "output": {"checkpoint_steps": 4},
    }
    res_pi = run_path_integral(pi_cfg, sys1, tmp_path / "pi_noclose")
    assert res_pi["status"] == "complete"


# ---------------------------------------------------------------------------
# P0-3: BZPBarostat FSAL/coupled 1.0 PES/st & materials periodic fused blocks
# ---------------------------------------------------------------------------

class _CountingPeriodicWell:
    metadata = {"periodic": True}

    def __init__(self, height=0.1, cell_energy=0.25):
        self.height = height
        self.cell_energy = cell_energy
        self.calls = 0

    def evaluate(self, q, *, cell, pbc):
        self.calls += 1
        vol = abs(np.linalg.det(cell))
        inv = np.linalg.inv(cell)
        phase = 2 * np.pi * (q @ inv)
        e = self.height * np.sum(1 - np.cos(phase), axis=(1, 2)) + self.cell_energy / vol
        f = -2 * np.pi * self.height * np.sin(phase) @ inv.T
        v = np.repeat((np.eye(3) * self.cell_energy / vol)[None], len(q), axis=0)
        return PESResult(e, f, virial=v)


def test_bzp_coupled_achieves_one_pes_per_step_reversible_and_second_order():
    cell = np.diag([4.0, 4.0, 4.0])
    system = System(("H", "H"), np.array([2.0, 3.0]), np.array([[0.2, 0.3, -0.1], [1.1, -0.4, 0.5]]), cell=cell)
    model = _CountingPeriodicWell()
    provider = PythonPotential(model, cell=cell)
    dyn = Dynamics(provider, system.masses, 4.0, 8, 0.01, native=False, loop_backend="python", seed=41)
    piston = BZPBarostat(provider, system, 4.0, 8, pressure_au=0.02, tau_au=2.0, friction_au=0.5, splitting="coupled")
    rng = np.random.default_rng(7)
    q = np.repeat(system.geometry[None], 8, axis=0) + rng.normal(0, 0.05, (8, 2, 3))
    state = State(q, dyn.sample_momenta())

    nsteps = 40
    for _ in range(nsteps):
        piston.step(state, dyn, thermostat="pile-l")
        _ = piston.pressure(state)  # Must hit FSAL cache (0 extra calls)
    assert model.calls == nsteps + 1

    # Deterministic reversibility & O(dt^2) extended energy conservation
    errors = []
    for dt in (0.02, 0.01, 0.005):
        m2 = _CountingPeriodicWell()
        p2 = PythonPotential(m2, cell=cell)
        d2 = Dynamics(p2, system.masses, 4.0, 4, dt, native=False, loop_backend="python", integrator="normal-mode-bab", seed=9)
        b2 = BZPBarostat(p2, system, 4.0, 4, 0.02, 2.0, friction_au=0.0, splitting="coupled")
        b2.momentum = 0.25
        s2 = State(q[:4].copy(), d2.sample_momenta())
        init_e = b2.extended_energy(s2, d2)
        excursion = 0.0
        for _ in range(round(1.0 / dt)):
            b2.step(s2, d2, thermostat=None)
            excursion = max(excursion, abs(b2.extended_energy(s2, d2) - init_e))
        errors.append(excursion)
    assert 3.5 < errors[0] / errors[1] < 4.5
    assert 3.5 < errors[1] / errors[2] < 4.5

    # Time-reversibility check
    m3 = _CountingPeriodicWell()
    p3 = PythonPotential(m3, cell=cell)
    d3 = Dynamics(p3, system.masses, 4.0, 4, 0.005, native=False, loop_backend="python", integrator="normal-mode-bab", seed=9)
    b3 = BZPBarostat(p3, system, 4.0, 4, 0.02, 2.0, friction_au=0.0, splitting="coupled")
    b3.momentum = 0.25
    s3 = State(q[:4].copy(), d3.sample_momenta())
    start_s, start_b = s3.copy(), b3.snapshot()
    for _ in range(50):
        b3.step(s3, d3, thermostat=None)
    s3.p *= -1
    b3.momentum *= -1
    for _ in range(50):
        b3.step(s3, d3, thermostat=None)
    np.testing.assert_allclose(s3.q, start_s.q, atol=2e-12, rtol=1e-12)
    np.testing.assert_allclose(s3.p, -start_s.p, atol=2e-12, rtol=1e-12)
    np.testing.assert_allclose(b3.cell, start_b["cell"], atol=2e-12, rtol=1e-12)
    assert b3.momentum == pytest.approx(-start_b["momentum"], abs=2e-12)


def test_materials_periodic_andersen_preserves_fused_native_blocks(tmp_path):
    pytest.importorskip("pyrpmd._native")
    cell = np.diag([5.0, 5.0, 5.0])
    system = System(("H", "H"), np.array([1.0, 1.0]), np.array([[0.2, 0.3, 0.4], [2.1, 1.4, 3.0]]), cell=cell)
    cfg = {
        "task": "pimd",
        "beta": 3.0,
        "beads": 4,
        "dt_au": 0.01,
        "seed": 19,
        "potential": {"provider": "builtin", "name": "periodic_cosine", "params": {"height": 0.05}},
        "dynamics": {"loop_backend": "auto", "integrator": "cayley-bcb"},
        "sampling": {
            "engine": "legacy",
            "thermostat": "andersen",
            "andersen_interval": 10,
            "equilibration_steps": 20,
            "production_steps": 40,
            "sample_interval": 10,
            "replicas": 1,
        },
        "output": {"checkpoint_steps": 20},
    }
    res = run_materials(cfg, system, tmp_path / "periodic_andersen")
    prop = res["propagation"][0]["sampling"]
    assert prop["native_steps"] == 60
    assert prop["python_steps"] == 0
    assert prop["fallback_reasons"] == {}


# ---------------------------------------------------------------------------
# P0-4: Spectroscopy block FSAL/native, PACMD FFT+FSAL, QCMD LRU, BondConstraints
# ---------------------------------------------------------------------------

def test_spectroscopy_rpmd_trpmd_fsal_and_native_allowed(tmp_path):
    prop_mod = tmp_path / "prop_spec.py"
    prop_mod.write_text("import numpy as np\ndef build():\n    return lambda q: {'dipole': q.sum(axis=1)}\n")
    sys1 = System(("H",), np.array([2.0]), np.array([[0.2, -0.1, 0.3]]))

    calls = [0]

    class CountingHarmonic:
        metadata = {"provider": "counting_harmonic", "thread_safety": "reentrant"}

        def evaluate(self, q):
            calls[0] += 1
            q = np.asarray(q, dtype=np.float64)
            return PESResult(0.15 * np.sum(q * q, axis=(1, 2)), -0.3 * q)

    for method in ("rpmd", "trpmd"):
        calls[0] = 0
        cfg = {
            "task": "spectroscopy",
            "beta": 3.1,
            "beads": 8,
            "dt_au": 0.01,
            "seed": 23,
            "potential": CountingHarmonic(),
            "properties": {"provider": "python", "factory": f"{prop_mod}:build"},
            "spectroscopy": {"method": method, "spectra": ["ir"]},
            "sampling": {"equilibration_steps": 20, "production_steps": 60, "sample_interval": 2, "replicas": 1},
            "output": {"checkpoint_steps": 40},
        }
        res = run_spectroscopy(cfg, sys1, tmp_path / f"spec_{method}")
        assert res["status"] == "complete"
        # 80 total steps should need <= 82 PES evals (FSAL across blocks even at sample_interval=2!)
        assert calls[0] <= 83

        # Built-in with loop_backend='native' must be accepted for rpmd & trpmd
        cfg_nat = copy.deepcopy(cfg)
        cfg_nat["potential"] = {"provider": "harmonic", "params": {"k": 0.3}}
        cfg_nat["dynamics"] = {"loop_backend": "native", "integrator": "normal-mode-bab"}
        resolve_spectroscopy(cfg_nat, sys1)
        res_nat = run_spectroscopy(cfg_nat, sys1, tmp_path / f"spec_{method}_native")
        assert res_nat["status"] == "complete"


@pytest.mark.parametrize("beads", [1, 3, 4, 8, 15, 32, 64])
def test_pacmd_fft_modes_and_fsal_parity(beads):
    calls = [0]

    class CountingHarmonic(HarmonicPotential):
        def evaluate(self, q):
            calls[0] += 1
            return super().evaluate(q)

    rng = np.random.default_rng(77)
    x = rng.normal(size=(beads, 5, 3))
    cmd = PACMDDynamics(CountingHarmonic(0.4), np.linspace(1.0, 2.0, 5), 3.0, beads, 0.005, target_frequency=15.0, seed=11)
    # Exact parity against dense transform matrix
    expected_modes = np.einsum("kb,bac->kac", cmd.transform, x)
    actual_modes = cmd._modes(x)
    np.testing.assert_allclose(actual_modes, expected_modes, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(cmd._beads(actual_modes), x, rtol=1e-13, atol=1e-13)

    # FSAL: N steps -> N+1 PES calls
    state = State(x.copy(), cmd.sample_momenta())
    calls[0] = 0
    for _ in range(25):
        cmd.step(state)
    assert calls[0] == 26


def test_qcmd_sampler_pes_cache_and_blas_geometry_parity():
    masses = np.array([16.0, 1.0, 1.0, 16.0, 1.0, 1.0])
    geom = TriatomicQuasiCentroid(((0, 1, 2), (3, 4, 5)), masses)
    q0 = np.array([
        [0.0, 0.0, 0.0], [1.8, 0.0, 0.0], [-0.45, 1.74, 0.0],
        [4.0, 0.0, 0.0], [5.8, 0.0, 0.0], [3.55, 1.74, 0.0],
    ])
    rng = np.random.default_rng(13)
    q_ring = np.repeat(q0[None], 4, axis=0) + rng.normal(scale=0.02, size=(4, 6, 3))
    target = geom.mean_coordinates(q_ring)
    constraint = QuasiCentroidConstraint(geom, target)

    # Compare BLAS metric against explicit einsum
    jac = constraint.local_jacobian(q_ring)
    expected_metric = np.einsum("mibac,ma,mjbac->mij", jac, 1.0 / geom.local_masses, jac)
    np.testing.assert_allclose(constraint.metric(q_ring), expected_metric, rtol=1e-13, atol=1e-13)

    calls = [0]

    class CountingHarmonic(HarmonicPotential):
        def evaluate(self, q):
            calls[0] += 1
            return super().evaluate(q)

    sampler = ConstrainedQuasiCentroidSampler(
        CountingHarmonic(0.05), geom, target, beta=3.0, nbeads=4, dt=0.004, trajectory_steps=2, seed=21,
    )
    state = State(q_ring.copy(), sampler.sample_momenta(q_ring))
    # First proposal establishes cache; subsequent proposals should use exactly 2*L = 4 PES calls!
    sampler.step(state)
    before = calls[0]
    for _ in range(10):
        sampler.step(state)
    assert calls[0] - before == 40


def test_bond_constraints_vectorized_triangles_and_large_chain():
    # 1. 4 rigid H2O molecules, P=8 beads (batched K=3 matrix-SHAKE/RATTLE)
    masses = np.array([16.0, 1.0, 1.0] * 4)
    bonds = []
    q0 = []
    for m in range(4):
        o, h1, h2 = 3 * m, 3 * m + 1, 3 * m + 2
        ox = 6.0 * m
        q0.extend([[ox, 0.0, 0.0], [ox + 1.8, 0.0, 0.0], [ox - 0.45, 1.74, 0.0]])
        d_oh = 1.8
        d_hh = float(np.linalg.norm(np.array([1.8, 0.0, 0.0]) - np.array([-0.45, 1.74, 0.0])))
        bonds.extend([(o, h1, d_oh), (o, h2, float(np.linalg.norm([-0.45, 1.74, 0.0]))), (h1, h2, d_hh)])
    q0 = np.asarray(q0, dtype=np.float64)
    dyn = Dynamics(HarmonicPotential(0.02), masses, 3.0, 8, 0.003, integrator="velocity-verlet", native=False, bond_constraints=bonds, seed=5)
    q = np.repeat(q0[None], 8, axis=0)
    state = State(q, dyn.sample_momenta(q))
    init_e = dyn.energy(state)
    for _ in range(40):
        dyn.step(state)
    pos_res, vel_res = dyn.constraints.residuals(state.q, state.p)
    assert pos_res < 1e-12
    assert vel_res < 1e-12
    assert abs(dyn.energy(state) - init_e) / max(1.0, abs(init_e)) < 1e-4

    # 2. Large connected component (K=9 chain -> exercises edge-colored solver)
    n_chain = 10
    m_chain = np.linspace(1.0, 2.0, n_chain)
    chain_bonds = [(i, i + 1, 1.5) for i in range(n_chain - 1)]
    q_chain = np.zeros((4, n_chain, 3))
    for i in range(n_chain):
        q_chain[:, i, 0] = 1.5 * i
        q_chain[:, i, 1] = 0.05 * (i % 2)
    bc = BondConstraints(m_chain, chain_bonds)
    bc.project_positions(q_chain)
    p_chain = np.random.default_rng(11).normal(size=q_chain.shape)
    bc.project_momenta(q_chain, p_chain)
    assert max(bc.residuals(q_chain, p_chain)) < 1e-12


# ---------------------------------------------------------------------------
# P1-5: Suzuki-Chin FSAL/batched, exchange_winding parity, thermal.hpp fused NPT,
#       GLE optimal naux=2 convergence, active_learning_mace options
# ---------------------------------------------------------------------------

def test_suzuki_chin_fsal_and_batched_displaced_evals():
    calls = [0]

    class CountingAnh(HarmonicPotential):
        def evaluate(self, q):
            calls[0] += 1
            q = np.asarray(q, dtype=np.float64)
            e = 0.2 * np.sum(q * q, axis=(1, 2)) + 0.05 * np.sum(q ** 4, axis=(1, 2))
            f = -0.4 * q - 0.2 * q ** 3
            return PESResult(e, f)

    phys = CountingAnh()
    sc = SuzukiChinPotential(phys, [1.5, 2.0], beta=3.0, nbeads=8, alpha=0.0)
    dyn = Dynamics(sc, [1.5, 2.0], 3.0, 8, 0.01, integrator="normal-mode-bab", native=False, seed=19)
    q = np.random.default_rng(3).normal(scale=0.3, size=(8, 2, 3))
    state = State(q, dyn.sample_momenta())

    # Exact parity against unbatched evaluation
    sc_ref = SuzukiChinPotential(CountingAnh(), [1.5, 2.0], beta=3.0, nbeads=8, alpha=0.0)
    sc_ref._batch_independent_physical = False
    r_opt = sc.evaluate(q)
    r_ref = sc_ref.evaluate(q)
    np.testing.assert_allclose(r_opt.energy, r_ref.energy, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(r_opt.forces, r_ref.forces, rtol=1e-13, atol=1e-13)

    # FSAL + batched displaced frames: 20 steps -> 2*20 + 2 = 42 physical calls (<= 2.1 PES/st vs 6.0 before!)
    calls[0] = 0
    for _ in range(20):
        dyn.sample_step(state)
    assert calls[0] <= 42


@pytest.mark.parametrize("cell,pbc,alpha", [
    (np.diag([4.0, 5.0, 6.0]), [True, True, True], 0.3),    # ortho direct/reciprocal mixed
    (np.diag([2.5, 2.5, 2.5]), [True, True, True], 0.08),   # ortho reciprocal
    (np.diag([4.0, 5.0, 6.0]), [True, True, False], 0.4),   # ortho partial PBC
    (np.array([[4.0, 0.0, 0.0], [0.8, 4.2, 0.0], [0.3, -0.5, 4.5]]), [True, True, True], 0.5),   # skew direct
    (np.array([[2.2, 0.0, 0.0], [0.4, 2.3, 0.0], [0.2, -0.3, 2.4]]), [True, True, True], 0.09),  # skew reciprocal
])
def test_exchange_winding_fast_paths_match_brute_force(cell, pbc, alpha):
    geom = FixedCellGeometry(cell, pbc)
    kernel = GaussianWindingKernel(geom, alpha)
    rng = np.random.default_rng(31)
    disp = rng.normal(scale=2.5, size=(12, 3))
    actual = kernel.evaluate(disp)

    # Brute-force reference directly from definition on the retained lattice images
    # (independent of our half-space / 1D-separable / DGEMM optimizations)
    if kernel.separable:
        basis = geom.basis
        cutoff = max(max(p.cutoff for p in kernel.plans) + 3, 8)
        k = len(basis)
        grid = np.array(np.meshgrid(*[np.arange(-cutoff, cutoff + 1)] * k, indexing="ij")).reshape(k, -1).T
        shifts = grid @ basis
    else:
        plan = kernel.plans[0]
        basis = geom.basis
        cutoff = plan.cutoff + 3 if plan.representation == "direct" else 8
        k = len(basis)
        grid = np.array(np.meshgrid(*[np.arange(-cutoff, cutoff + 1)] * k, indexing="ij")).reshape(k, -1).T
        shifts = grid @ basis
    ref_lk = np.empty(len(disp))
    ref_mean = np.empty_like(disp)
    ref_sec = np.empty((len(disp), 3, 3))
    for i, d in enumerate(disp):
        # Reduce into primary cell first to ensure symmetric brute-force window covers minimum image
        d_red = geom.minimum_image(d[None])[0]
        vecs = d_red[None, :] + shifts
        exps = alpha * np.sum(vecs * vecs, axis=1)
        m0 = exps.min()
        w = np.exp(-(exps - m0))
        tot = w.sum()
        w /= tot
        ref_lk[i] = -m0 + math.log(tot)
        ref_mean[i] = w @ vecs
        ref_sec[i] = np.einsum("t,ti,tj->ij", w, vecs, vecs)
    np.testing.assert_allclose(actual.log_kernel, ref_lk, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(actual.mean_displacement, ref_mean, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(actual.second_moment, ref_sec, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("baro_mode", ["bzp", "mttk"])
@pytest.mark.parametrize("rng_kind", ["mt19937_64", "philox-v1"])
def test_native_thermal_fused_npt_parity_and_thread_determinism(baro_mode, rng_kind):
    _thermal = pytest.importorskip("pyrpmd._thermal")
    from pyrpmd.native_ensemble import NativeEnsemble

    rng = np.random.default_rng(55)
    q = rng.normal(scale=0.3, size=(16, 32, 3))
    masses = np.linspace(1.0, 2.0, 32)
    cell = np.diag([5.0, 5.2, 5.4])
    common = dict(
        q=q, masses=masses, beta=3.0, dt=0.01, cell=cell,
        thermostat={"mode": "pile-l", "rng": rng_kind},
        barostat={"mode": baro_mode, "pressure": 0.05, "tau": 2.0, "gamma": 0.5},
        potential={"kind": "periodic_cosine", "heights": [0.1, 0.15, 0.2]},
        seed=42,
    )
    fused = NativeEnsemble(**common, fuse_modes=True, threads=1)
    unfused = NativeEnsemble(**common, fuse_modes=False, threads=1)
    s_fused = fused.run(25)
    s_unfused = unfused.run(25)
    np.testing.assert_allclose(s_fused["samples"], s_unfused["samples"], rtol=1e-11, atol=1e-11)
    for key in ("q", "p", "cell", "cell_p"):
        np.testing.assert_allclose(fused.state()[key], unfused.state()[key], rtol=1e-10, atol=1e-11)

    if _thermal.has_openmp():
        mt = NativeEnsemble(**common, fuse_modes=True, threads=4)
        mt.run(25)
        for key in ("q", "p", "cell", "cell_p"):
            np.testing.assert_array_equal(fused.state()[key], mt.state()[key])


def test_optimal_gle_naux2_converges_reliably():
    for band in ([0.2, 5.0], [0.1, 10.0], [0.05, 20.0]):
        spec = generate_optimal_gle(band, naux=2)
        assert spec["parameter_metadata"]["fit_converged"] is True
        assert spec["parameter_metadata"]["solver"]["success"] is True
        assert spec["parameter_metadata"]["minimum_efficiency"] > 0.35
    with pytest.raises(ValueError, match="did not converge"):
        fit_optimal_gle([0.2, 5.0], naux=2, max_nfev=1)


def test_active_learning_mace_configurable_options_and_no_per_eval_check(monkeypatch):
    from pyrpmd.active_learning_mace import MACETrainer

    t_fp32 = MACETrainer(["H", "H"], dtype="float32", device="cpu", epochs=1)
    assert t_fp32._config["dtype"] == "float32"
    assert t_fp32._config["device"] == "cpu"
    t_cuda = MACETrainer(["H", "H"], dtype="float32", device="cuda:0", epochs=1)
    assert t_cuda._config["device"] == "cuda:0"
    for bad in ({"device": "mps"}, {"device": "cpu:1"}, {"dtype": "float16"}):
        with pytest.raises(ValueError):
            MACETrainer(["H", "H"], **bad)


# ---------------------------------------------------------------------------
# Verifier-2 (#63) regression tests
# ---------------------------------------------------------------------------

def test_fp32_torch_workflow_bridge_detach_safety_and_rollback():
    torch = pytest.importorskip("torch")
    from pyrpmd.engine.torch_backend import TensorPESResult, TorchDynamics, TorchPES, TorchState
    from pyrpmd.potentials import TorchPotential, _LivePotentialSpec
    from pyrpmd.potentials.torch_workflow import make_workflow_torch_pes

    # 1. Zero-arg as_torch_pes() bridge works cleanly in float32 via unified workflow PES
    class _ZeroArgBridgePES(TorchPES):
        def __init__(self):
            self.device = torch.device("cpu")
            self.dtype = torch.float32
            self.metadata = {"provider": "mock-bridge", "batch_independent": True, "execution_device": "cpu"}

        def evaluate_tensor(self, q):
            e = 0.25 * (q * q).sum(dim=(1, 2))
            f = -0.5 * q
            return TensorPESResult(e, f)

    class _BridgeProvider:
        device = "cpu"
        closed = False
        dtype = "float32"
        metadata = {"provider": "mock-bridge", "batch_independent": True, "execution_device": "cpu", "dtype": "float32"}

        def as_torch_pes(self):
            return _ZeroArgBridgePES()

    fp32_bridge = make_workflow_torch_pes(_BridgeProvider(), device="cpu", dtype=torch.float32)
    q0 = torch.tensor([[[[0.2, -0.1, 0.3], [-0.2, 0.1, 0.0]]]], dtype=torch.float32)
    out_b = fp32_bridge.evaluate_tensor(q0.reshape(1, 2, 3))
    assert out_b.energy.dtype == torch.float32 and not out_b.energy.requires_grad
    assert out_b.forces.dtype == torch.float32 and not out_b.forces.requires_grad

    # 2. Safety rejections: closed, non-batch-independent, overridden evaluate, no silent float64->float32 fallback
    closed_bridge = _BridgeProvider()
    closed_bridge.closed = True
    with pytest.raises(ValueError, match="closed"):
        make_workflow_torch_pes(closed_bridge, device="cpu", dtype=torch.float32)

    class _HarmonicNet(torch.nn.Module):
        def __init__(self, *, dtype=torch.float32):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(0.3, dtype=dtype))

        def forward(self, q):
            return 0.5 * self.scale * (q * q).sum(dim=(1, 2))

    unmarked = TorchPotential(_HarmonicNet(dtype=torch.float64), device="cpu")
    with pytest.raises(ValueError, match="batch-independent"):
        make_workflow_torch_pes(unmarked, device="cpu", dtype=torch.float64)

    good_tp = TorchPotential(_HarmonicNet(dtype=torch.float64), device="cpu", batch_independent=True)
    good_tp.evaluate = lambda q: PESResult(np.zeros(len(q)), np.zeros_like(q))
    with pytest.raises(ValueError, match="overridden Torch evaluator"):
        make_workflow_torch_pes(good_tp, device="cpu", dtype=torch.float64)

    fp64_tp = TorchPotential(_HarmonicNet(dtype=torch.float64), device="cpu", batch_independent=True)
    with pytest.raises(ValueError, match="float32"):
        make_workflow_torch_pes(_LivePotentialSpec(fp64_tp), device="cpu", dtype=torch.float32)

    # 3. Unified TorchPES / TorchDynamics(dtype=torch.float32) & DoubleWellPotential.as_torch_module
    fp32_tp = TorchPES(_HarmonicNet(dtype=torch.float32), device="cpu", dtype=torch.float32, batch_independent=True)
    res_tp = fp32_tp.evaluate_tensor(q0.reshape(1, 2, 3))
    assert res_tp.energy.dtype == torch.float32 and not res_tp.energy.requires_grad
    assert res_tp.forces.dtype == torch.float32 and not res_tp.forces.requires_grad

    from pyrpmd.potentials.builtin import DoubleWellPotential

    dw_mod = DoubleWellPotential(height=0.02, width=1.0, confinement=0.25).as_torch_module(
        dtype=torch.float32, device="cpu"
    )
    dw_pes = TorchPES(dw_mod, device="cpu", dtype=torch.float32, batch_independent=True)
    dw_res = dw_pes.evaluate_tensor(q0.reshape(1, 2, 3))
    assert dw_res.energy.dtype == torch.float32 and dw_res.forces.dtype == torch.float32

    dyn = TorchDynamics(
        fp32_tp, np.array([1.0, 2.0]), 3.0, 1, 0.01,
        integrator="cayley-bcocb", thermostat="pile-l", gamma_centroid=0.5, seed=7,
        dtype=torch.float32,
    )
    st = TorchState(q0.clone(), dyn.sample_momenta(1))
    assert not st.p.requires_grad
    dyn.propagate(st, 5)
    assert st.step == 5 and torch.isfinite(st.q).all() and not st.q.requires_grad

    # 4. Intermediate-step nonfinite energy rolls back state AND RNG generator
    class _FailOnStep2PES(TorchPES):
        device = torch.device("cpu")
        dtype = torch.float32
        slow = ()

        def __init__(self):
            self.calls = 0

        def evaluate_tensor(self, q):
            self.calls += 1
            e = 0.1 * (q * q).sum(dim=(1, 2))
            f = -0.2 * q
            if self.calls == 2:
                e = e.clone()
                e[0] = float("nan")
            return TensorPESResult(e, f)

    bad_pes = _FailOnStep2PES()
    dyn_bad = TorchDynamics(
        bad_pes, np.array([1.0, 2.0]), 3.0, 1, 0.01,
        integrator="cayley-bcocb", thermostat="pile-l", gamma_centroid=0.5, seed=9,
        dtype=torch.float32,
    )
    st_bad = TorchState(q0.clone(), dyn_bad.sample_momenta(1))
    q_before = st_bad.q.clone()
    p_before = st_bad.p.clone()
    rng_before = dyn_bad.generator.get_state().clone()
    with pytest.raises(FloatingPointError):
        dyn_bad.propagate(st_bad, 3)
    assert st_bad.step == 0
    assert torch.equal(st_bad.q, q_before)
    assert torch.equal(st_bad.p, p_before)
    assert torch.equal(dyn_bad.generator.get_state(), rng_before)


def test_spectroscopy_block_cap_over_4096_and_stateful_no_force_reuse(tmp_path):
    from pyrpmd.barostat import _is_stateless_potential

    prop_mod = tmp_path / "prop_cap.py"
    prop_mod.write_text("import numpy as np\ndef build():\n    return lambda q: {'dipole': q.sum(axis=1)}\n")
    sys1 = System(("H",), np.array([2.0]), np.array([[0.2, -0.1, 0.3]]))

    # 1. equilibration_steps > 4096 with checkpoint_steps > 4096 must chunk cleanly
    cfg_big = {
        "task": "spectroscopy",
        "beta": 3.0,
        "beads": 1,
        "dt_au": 0.01,
        "seed": 5,
        "potential": {"provider": "harmonic", "params": {"k": 0.2}},
        "properties": {"provider": "python", "factory": f"{prop_mod}:build"},
        "spectroscopy": {"method": "rpmd", "spectra": ["ir"]},
        "sampling": {"equilibration_steps": 4100, "production_steps": 10, "sample_interval": 2, "replicas": 1},
        "output": {"checkpoint_steps": 5000},
    }
    res_big = run_spectroscopy(cfg_big, sys1, tmp_path / "spec_big")
    assert res_big["status"] == "complete"
    assert res_big["equilibration_steps"] == 4100

    # 2. Stateful / history_dependent / time_dependent potentials must never reuse forces
    for flag in ("stateful", "history_dependent", "time_dependent"):
        calls = [0]

        class _StatefulPot:
            metadata = {"provider": "custom_stateful", flag: True}

            def evaluate(self, q, _calls=calls):
                _calls[0] += 1
                q = np.asarray(q, dtype=np.float64)
                return PESResult(0.1 * np.sum(q * q, axis=(1, 2)), -0.2 * q)

        pot = _StatefulPot()
        assert not _is_stateless_potential(pot)
        cfg_st = {
            "task": "spectroscopy",
            "beta": 3.0,
            "beads": 4,
            "dt_au": 0.01,
            "seed": 7,
            "potential": pot,
            "properties": {"provider": "python", "factory": f"{prop_mod}:build"},
            "spectroscopy": {"method": "rpmd", "spectra": ["ir"]},
            "sampling": {"equilibration_steps": 6, "production_steps": 10, "sample_interval": 5, "replicas": 1},
            "output": {"checkpoint_steps": 16},
        }
        res_st = run_spectroscopy(cfg_st, sys1, tmp_path / f"spec_{flag}")
        assert res_st["status"] == "complete"
        # 16 steps without force reuse requires >= 2 * 16 = 32 evaluations
        assert calls[0] >= 32


def test_materials_pile_fsal_block_on_python_pes_and_mixed_integrator_handoff(tmp_path):
    from pyrpmd.potentials import _LivePotentialSpec

    sys1 = System(("H",), np.array([2.0]), np.array([[0.2, -0.1, 0.3]]))
    calls = [0]

    class _CountingPythonHarmonic:
        metadata = {"provider": "custom_py", "thread_safety": "reentrant"}

        def evaluate(self, q):
            calls[0] += 1
            q = np.asarray(q, dtype=np.float64)
            return PESResult(0.15 * np.sum(q * q, axis=(1, 2)), -0.3 * q)

    # 1. Python PES with loop_backend='auto' and thermostat='pile-l' actually executes FSAL blocks (~1 PES/st)
    cfg_py = {
        "task": "pimd",
        "beta": 3.0,
        "beads": 4,
        "dt_au": 0.01,
        "seed": 19,
        "potential": _LivePotentialSpec(_CountingPythonHarmonic()),
        "dynamics": {"loop_backend": "auto", "integrator": "cayley-bcb"},
        "sampling": {
            "engine": "legacy",
            "thermostat": "pile-l",
            "gamma_centroid": 0.5,
            "equilibration_steps": 20,
            "production_steps": 40,
            "sample_interval": 10,
            "replicas": 1,
        },
        "output": {"checkpoint_steps": 60, "trajectory_storage": "memory"},
    }
    res_py = run_materials(cfg_py, sys1, tmp_path / "mat_fsal_py")
    assert res_py["status"] == "complete"
    # 60 total steps -> FSAL blocks use ~60-66 PES evals (without FSAL it would be >= 120!)
    assert calls[0] < 80

    # 2. Mixed sampling.integrator='baoab' with dynamics.integrator='cayley-bcb' on diffusion must not crash
    cfg_mixed = {
        "task": "diffusion",
        "beta": 3.0,
        "beads": 4,
        "dt_au": 0.01,
        "seed": 21,
        "potential": {"provider": "harmonic", "params": {"k": 0.2}},
        "dynamics": {"loop_backend": "auto", "integrator": "cayley-bcb"},
        "sampling": {
            "engine": "legacy",
            "thermostat": "pile-l",
            "integrator": "baoab",
            "gamma_centroid": 0.5,
            "equilibration_steps": 6,
            "production_steps": 12,
            "sample_interval": 2,
            "replicas": 1,
        },
        "output": {"checkpoint_steps": 18, "trajectory_storage": "memory"},
    }
    res_mixed = run_materials(cfg_mixed, sys1, tmp_path / "mat_mixed_diff")
    assert res_mixed["status"] == "complete"


def test_bond_constraints_nan_solve_never_silently_converges(monkeypatch):
    from pyrpmd.bond_constraints import ConstraintError

    masses = np.array([16.0, 1.0, 1.0]) * 1822.888
    geom = np.array([[0.0, 0.0, 0.0], [1.81, 0.0, 0.0], [-0.45, 1.75, 0.0]])
    r_hh = float(np.linalg.norm(geom[1] - geom[2]))
    bonds = [(0, 1, 1.81), (0, 2, 1.81), (1, 2, r_hh)]
    bc = BondConstraints(masses, bonds, tolerance=1e-10, max_iterations=200)

    rng = np.random.default_rng(12)
    q = np.repeat(geom[None], 4, axis=0) + rng.normal(scale=0.02, size=(4, 3, 3))
    p = rng.normal(scale=2.0, size=(4, 3, 3))

    # Force np.linalg.solve to return NaN without raising LinAlgError
    def _nan_solve(a, b):
        return np.full_like(b, np.nan)

    monkeypatch.setattr(np.linalg, "solve", _nan_solve)
    # Must fall back to Gauss-Seidel and converge to finite values (never return NaN as converged)
    bc.project_positions(q)
    assert np.isfinite(q).all()
    pos_res, _ = bc.residuals(q)
    assert pos_res <= 1e-10

    bc.project_momenta(q, p)
    assert np.isfinite(p).all()
    _, vel_res = bc.residuals(q, p)
    assert vel_res <= 1e-10

    # Degenerate zero-length bond must raise ConstraintError even under NaN solve
    q_deg = q.copy()
    q_deg[0, 1] = q_deg[0, 0]
    with pytest.raises(ConstraintError):
        bc.project_momenta(q_deg, p.copy())


def test_barostat_coupled_validation_and_mace_unavailable_cuda_error():
    from pyrpmd.active_learning_mace import MACETrainer
    from pyrpmd.potentials.base import BackendUnavailableError

    cell = np.eye(3) * 8.0
    geom = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    sys2 = System(("H", "H"), np.array([1.0, 2.0]), geom, cell=cell)
    prov = PythonPotential(_CountingPeriodicWell(), cell=cell)
    dyn = Dynamics(prov, sys2.masses, 3.0, 4, 0.01, native=False, loop_backend="python",
                   integrator="cayley-bcb", seed=5)
    baro = BZPBarostat(prov, sys2, 3.0, 4, pressure_au=0.01, tau_au=2.0, friction_au=0.5, splitting="coupled")
    st = State(np.repeat(geom[None], 4, axis=0), dyn.sample_momenta())

    with pytest.raises(ValueError):
        baro.step(st, dyn, thermostat="pile-l", gamma_centroid=-1.0)
    with pytest.raises(ValueError):
        baro.step(st, dyn, thermostat="pile-l", gamma_centroid=0.0)
    baro.step(st, dyn, thermostat="pile-l", gamma_centroid=0.5, method="bcocb")
    baro.step(st, dyn, thermostat="pile-l", gamma_centroid=0.5, method="baoab")
    assert st.step == 2

    # Unavailable CUDA device index raises BackendUnavailableError before entering fork_rng
    try:
        import mace  # noqa: F401
        has_mace = True
    except ImportError:
        has_mace = False
    if has_mace:
        trainer = MACETrainer(["H", "H"], device="cuda:99", epochs=1)
        with pytest.raises(BackendUnavailableError):
            trainer.initial_models()
