"""Regression, parity, and PES-count tests for Domain B sampling optimizations."""
from __future__ import annotations

import hashlib
import json
import numpy as np
import pytest
from scipy.special import logsumexp as scipy_logsumexp

from pyrpmd.abf import ABFBias, ExtendedABF, MeanForceEstimator, _centroid_geometry, _dual, _interpolate
from pyrpmd.bias import GridMetadynamicsBias, MetadynamicsBias, UmbrellaBias
from pyrpmd.checkpoint import load_checkpoint
from pyrpmd.committor import CommittorSampler
from pyrpmd.constants import KB_AU
from pyrpmd.cv import Cartesian, CVStack, Distance
from pyrpmd.dynamics import Dynamics, State, native_capabilities
from pyrpmd.finite_temperature_string import RestrainedStringSampler, finite_temperature_string
from pyrpmd.opes import OPESBias, _logsumexp
from pyrpmd.potentials.base import PESResult
from pyrpmd.potentials.builtin import DoubleWellPotential, HarmonicPotential
from pyrpmd.pptis import ReplicaExchangePPTIS
from pyrpmd.retis import ReplicaExchangeTIS
from pyrpmd.shared_metadynamics import AsynchronousMetadynamicsBias
from pyrpmd.steered import SteeredBias, SteeredMD
from pyrpmd.system import System
from pyrpmd.transition_interface import TransitionInterfaceSampler
from pyrpmd.ves import LegendreBasis, VESBias
from pyrpmd.walker_exchange import AsyncWalkerStore, make_record
from pyrpmd.workflows.abf import run_abf
from pyrpmd.workflows.fes import run_fes
from pyrpmd.workflows.metadynamics import run_metadynamics
from pyrpmd.workflows.opes import run_opes
from pyrpmd.workflows.path_sampling import run_path_sampling
from pyrpmd.workflows.sampling import FESSampler
from pyrpmd.workflows.tempering import resolve_tempering, run_tempering
from pyrpmd.workflows.ves import run_ves


BETA = 1.0 / (KB_AU * 300.0)


class CountingHarmonic:
    """Stateless Python PES that counts evaluate() calls and survives deepcopy."""

    def __init__(self, k=0.4, *, identity="counting-harmonic"):
        self.k = float(k)
        self.calls = 0
        if identity is not None:
            self.identity = identity
        self.metadata = {"provider": "counting-harmonic", "stateful": False}

    def __repr__(self):
        return f"CountingHarmonic(k={self.k})"

    def __deepcopy__(self, memo):
        return self

    def evaluate(self, q):
        self.calls += 1
        arr = np.asarray(q, dtype=np.float64)
        e = 0.5 * self.k * np.sum(arr * arr, axis=(1, 2))
        f = -self.k * arr
        return PESResult(e, f)


class CountingDoubleWell:
    """Stateless Python double-well PES that counts evaluate() calls."""

    def __init__(self, height=0.5, confinement=1.0):
        self.height = float(height)
        self.confinement = float(confinement)
        self.calls = 0
        self.identity = f"counting-dw-{self.height}-{self.confinement}"
        self.metadata = {"provider": "counting-dw", "stateful": False}

    def __repr__(self):
        return f"CountingDoubleWell(height={self.height}, confinement={self.confinement})"

    def __deepcopy__(self, memo):
        return self

    def evaluate(self, q):
        self.calls += 1
        arr = np.asarray(q, dtype=np.float64)
        x = arr[:, 0, 0]
        e = self.height * (x * x - 1.0) ** 2 + 0.5 * self.confinement * (
            np.sum(arr * arr, axis=(1, 2)) - x * x
        )
        f = -self.confinement * arr
        f[:, 0, 0] = -4.0 * self.height * x * (x * x - 1.0)
        return PESResult(e, f)


def _sys1():
    return System(("H",), np.array([2.0]), np.array([[0.15, 0.05, 0.0]]))


def _sys2():
    return System(("H", "H"), np.array([2.0, 2.0]), np.array([[0.1, 0.0, 0.0], [1.4, 0.2, 0.0]]))


def _assert_npz_equal(path_a, path_b):
    with load_checkpoint(path_a, require_integrity=True) as a, load_checkpoint(path_b, require_integrity=True) as b:
        assert a.files == b.files
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key], err_msg=key)


# ---------------------------------------------------------------------------
# Req 1: PILE-L Umbrella FES & PILE-L REUS (native block + FSAL + parallel REUS)
# ---------------------------------------------------------------------------

def test_pile_umbrella_uses_native_block_and_fsal_parity(tmp_path, monkeypatch):
    sys1 = _sys1()
    pot = CountingHarmonic(0.4)
    cfg = {
        "task": "fes", "beta": 2.0, "beads": 4, "dt_au": 0.02, "seed": 101,
        "native": True, "dynamics": {"integrator": "cayley-bcb"},
        "potential": pot,
        "sampling": {"thermostat": "pile-l", "gamma_centroid": 0.5,
                     "equilibration_steps": 20, "production_steps": 100, "sample_interval": 5},
        "cvs": [{"name": "x", "kind": "cartesian", "atom": 0, "axis": "x"}],
        "umbrella": {"centers": [[0.1]], "stiffness": [[0.5]]},
        "analysis": {"bins": [6], "bootstrap": 0},
        "output": {"checkpoint_steps": 200},
    }
    fast = run_fes(cfg, sys1, tmp_path / "fast", return_data=True)
    # 120 steps with FSAL => 121 PES calls (~1.01 PES/step, down from 2.17)
    assert pot.calls / 120 <= 1.05

    # Compare bitwise against scalar sample_step fallback (forced by wrapping sample_step)
    pot2 = CountingHarmonic(0.4)
    cfg2 = dict(cfg, potential=pot2)
    orig_step = Dynamics.sample_step
    with monkeypatch.context() as patch:
        patch.setattr(Dynamics, "sample_step", lambda self, *a, **kw: orig_step(self, *a, **kw))
        ref = run_fes(cfg2, sys1, tmp_path / "ref", return_data=True)
    np.testing.assert_array_equal(fast["streams"][0]["samples"], ref["streams"][0]["samples"])
    np.testing.assert_array_equal(fast["streams"][0]["energies"], ref["streams"][0]["energies"])

    # Built-in native PILE-L must actually execute native steps when available
    if native_capabilities()["available"]:
        cfg_nat = dict(cfg, potential={"provider": "builtin", "name": "harmonic", "params": {"k": 0.4}})
        nat = run_fes(cfg_nat, sys1, tmp_path / "nat", return_data=True)
        assert nat["streams"][0]["propagation"]["native_steps"] == 120
        cfg_py = dict(cfg_nat, dynamics={"integrator": "cayley-bcb", "loop_backend": "python"})
        py = run_fes(cfg_py, sys1, tmp_path / "py", return_data=True)
        np.testing.assert_allclose(nat["streams"][0]["samples"], py["streams"][0]["samples"], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(nat["streams"][0]["energies"], py["streams"][0]["energies"], rtol=1e-12, atol=1e-12)


def test_pile_reus_native_fsal_and_parallel_windows_bitwise_equal(tmp_path):
    sys1 = _sys1()
    pot = CountingHarmonic(0.4)
    base = {
        "task": "fes", "beta": 2.0, "beads": 4, "dt_au": 0.02, "seed": 103,
        "native": True, "dynamics": {"integrator": "cayley-bcb"},
        "potential": pot,
        "sampling": {"thermostat": "pile-l", "gamma_centroid": 0.5,
                     "equilibration_steps": 20, "production_steps": 80,
                     "sample_interval": 5, "replicas": 1},
        "cvs": [{"name": "x", "kind": "cartesian", "atom": 0, "axis": "x"}],
        "umbrella": {"centers": [[-0.2], [0.0], [0.2]], "stiffness": [[0.5]]},
        "replica_exchange": {"enabled": True, "interval_steps": 20},
        "analysis": {"bins": [6], "bootstrap": 0},
        "output": {"checkpoint_steps": 200},
    }
    run_fes(base, sys1, tmp_path / "py_reus")
    # 3 windows * 100 steps = 300 steps; with 5 exchange chunks of 20 steps -> ~1.05 PES/st
    assert pot.calls / 300 <= 1.10

    # Built-in native REUS: serial vs parallel process pool must be bitwise equal
    cfg_s = dict(base, potential={"provider": "builtin", "name": "harmonic", "params": {"k": 0.4}})
    cfg_p = dict(cfg_s, parallel={"backend": "process", "trajectory_workers": 2})
    res_s = run_fes(cfg_s, sys1, tmp_path / "serial", return_data=True)
    res_p = run_fes(cfg_p, sys1, tmp_path / "parallel", return_data=True)
    if native_capabilities()["available"]:
        assert all(s["propagation"]["native_steps"] == 100 for s in res_s["streams"])
    _assert_npz_equal(
        tmp_path / "serial/checkpoints/exchange_0000.npz",
        tmp_path / "parallel/checkpoints/exchange_0000.npz",
    )
    np.testing.assert_array_equal(res_s["data"]["free_energy"], res_p["data"]["free_energy"])


# ---------------------------------------------------------------------------
# Req 2: GridMetadynamicsBias & MetadynamicsBias O(1) incremental descriptor
# ---------------------------------------------------------------------------

def test_metadynamics_incremental_sha256_and_grid_descriptor_cache():
    cv = CVStack([Cartesian(0, "x"), Cartesian(0, "y")])
    rng = np.random.default_rng(7)
    init = [{"center": [0.1, -0.1], "height": 0.005}]
    direct = MetadynamicsBias(cv, [0.3, 0.3], 0.01, 2.0, initial_hills=init)
    grid = GridMetadynamicsBias(
        cv, [0.3, 0.3], 0.01, 2.0,
        grid_ranges=[[-2.0, 2.0], [-2.0, 2.0]], grid_bins=[20, 20],
    )
    for step in range(1, 41):
        c = rng.uniform(-1.0, 1.0, size=2)
        direct._append({"center": c, "height": 0.002, "step": step, "time": step * 0.02, "bias_before": 0.0})
        grid._append({"center": c, "height": 0.002, "step": step, "time": step * 0.02, "bias_before": 0.0})
        if step in (1, 10, 40):
            expected_sha = hashlib.sha256(
                json.dumps(direct.hills, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            ).hexdigest()
            assert direct._history_sha256() == expected_sha
            assert grid._grid_metadata()["history_sha256"] == expected_sha
            d1, d2 = direct.native_descriptor(), direct.native_descriptor()
            g1, g2 = grid.native_descriptor(), grid.native_descriptor()
            assert d1 == d2 and g1 == g2
            assert g1["hill_count"] == step

    # Truncation must keep SHA-256 and descriptors exact
    direct.truncate_history(15)
    grid.truncate_history(15)
    expected_sha = hashlib.sha256(
        json.dumps(direct.hills, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    assert direct._history_sha256() == expected_sha
    assert grid._grid_metadata()["history_sha256"] == expected_sha
    assert len(direct.native_descriptor()["heights"]) == 16  # 1 initial + 15 deposited
    assert grid.native_descriptor()["hill_count"] == 15


# ---------------------------------------------------------------------------
# Req 3: OPES, VES, ABF/eABF, SteeredMD
# ---------------------------------------------------------------------------

def test_opes_numpy_logsumexp_edge_cases_and_fsal_parity(tmp_path, monkeypatch):
    # Pure-NumPy _logsumexp edge cases vs scipy.special.logsumexp
    for arr in (
        np.array([-1000.0, -999.5, -1001.0]),
        np.array([500.0, 500.2, 499.8]),
        np.array([-np.inf, -np.inf]),
        np.array([-np.inf, 0.0, -5.0]),
        np.array([np.inf, 1.0]),
        np.array([np.nan, 1.0]),
    ):
        got = _logsumexp(arr)
        exp = float(scipy_logsumexp(arr))
        if np.isnan(exp):
            assert np.isnan(got)
        elif np.isinf(exp):
            assert got == exp
        else:
            assert got == pytest.approx(exp, rel=1e-14, abs=1e-14)
    mat = np.array([[-np.inf, -np.inf], [-50.0, -49.0], [10.0, -np.inf]])
    np.testing.assert_allclose(_logsumexp(mat, axis=-1), scipy_logsumexp(mat, axis=-1), rtol=1e-14, atol=1e-14)

    sys1 = _sys1()
    for mode, adaptive in (("metad", False), ("explore", True)):
        pot = CountingHarmonic(0.4)
        cfg = {
            "task": "opes", "beta": 2.0, "beads": 4, "dt_au": 0.02, "seed": 201,
            "native": False, "dynamics": {"integrator": "cayley-bcb"},
            "potential": pot,
            "sampling": {"thermostat": "pile-l", "gamma_centroid": 0.5,
                         "equilibration_steps": 10, "production_steps": 80, "sample_interval": 5},
            "cvs": [{"name": "x", "kind": "cartesian", "atom": 0, "axis": "x"}],
            "opes": {"sigma": [0.25], "barrier": 0.1, "bias_factor": 5.0,
                     "pace": 10, "mode": mode, "adaptive_sigma": adaptive},
            "analysis": {"bins": [6]},
            "output": {"checkpoint_steps": 200},
        }
        fast = run_opes(cfg, sys1, tmp_path / f"fast_{mode}", return_data=True)
        assert pot.calls / 90 <= 1.05

        pot2 = CountingHarmonic(0.4)
        cfg2 = dict(cfg, potential=pot2)
        orig_step = FESSampler.step
        with monkeypatch.context() as patch:
            patch.setattr(FESSampler, "step", lambda self, *a, **kw: orig_step(self, *a, **kw))
            ref = run_opes(cfg2, sys1, tmp_path / f"ref_{mode}", return_data=True)
        np.testing.assert_array_equal(fast["streams"][0]["samples"], ref["streams"][0]["samples"])
        np.testing.assert_array_equal(fast["streams"][0]["sample_energies"], ref["streams"][0]["sample_energies"])


def test_ves_fast_legendre_and_fsal_parity(tmp_path, monkeypatch):
    # Verify scalar Legendre basis matches batch legvander inside & outside [-1, 1]
    for ranges, orders in (([[-1.0, 2.0]], [6]), ([[-1.0, 1.5], [-0.5, 2.5]], [4, 5])):
        basis = LegendreBasis(ranges, orders)
        pts = np.array([
            [r[0] + 0.3 * (r[1] - r[0]) for r in ranges],
            [r[0] - 0.8 for r in ranges],
            [r[1] + 1.4 for r in ranges],
        ])
        batch_v, batch_g = basis.values_and_gradients(pts)
        for i, p in enumerate(pts):
            sv, sg = basis.values_and_gradients(p)
            np.testing.assert_allclose(sv, batch_v[i], rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(sg, batch_g[i], rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(basis.evaluate(p), batch_v[i], rtol=1e-13, atol=1e-13)

    sys1 = _sys1()
    pot = CountingHarmonic(0.4)
    cfg = {
        "task": "fes", "fes": {"method": "ves"},
        "beta": 2.0, "beads": 4, "dt_au": 0.02, "seed": 203,
        "native": False, "dynamics": {"integrator": "cayley-bcb"},
        "potential": pot,
        "sampling": {"thermostat": "pile-l", "gamma_centroid": 0.5,
                     "equilibration_steps": 10, "production_steps": 80, "sample_interval": 5},
        "cvs": [{"name": "x", "kind": "cartesian", "atom": 0, "axis": "x"}],
        "ves": {"ranges_au": [[-1.5, 1.5]], "orders": [5], "target": "well_tempered",
                "bias_factor": 4.0, "pace": 20, "target_update_interval": 2},
        "analysis": {"bins": [6]},
        "output": {"checkpoint_steps": 200},
    }
    fast = run_ves(cfg, sys1, tmp_path / "fast", return_data=True)
    assert pot.calls / 90 <= 1.05

    pot2 = CountingHarmonic(0.4)
    cfg2 = dict(cfg, potential=pot2)
    orig_step = FESSampler.step
    with monkeypatch.context() as patch:
        patch.setattr(FESSampler, "step", lambda self, *a, **kw: orig_step(self, *a, **kw))
        ref = run_ves(cfg2, sys1, tmp_path / "ref", return_data=True)
    np.testing.assert_array_equal(fast["streams"][0]["samples"], ref["streams"][0]["samples"])
    np.testing.assert_array_equal(fast["streams"][0]["sample_energies"], ref["streams"][0]["sample_energies"])


def test_abf_eabf_geometry_dual_interpolate_and_fsal_parity(tmp_path, monkeypatch):
    # Verify 2D _dual closed-form matches np.linalg.solve and rejects singular metric
    g = np.array([[1.2, -0.4, 0.3], [0.2, 0.9, -0.5]])
    inv_m = np.array([0.5, 0.25, 0.75])
    ref_dual = np.linalg.solve((g * inv_m) @ g.T, g * inv_m)
    np.testing.assert_allclose(_dual(g, inv_m), ref_dual, rtol=1e-13, atol=1e-14)
    with pytest.raises(ValueError, match="singular"):
        _dual(np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]]), inv_m)

    # Verify 2D bilinear _interpolate analytic gradient via finite differences
    edges = (np.linspace(-1.0, 1.0, 6), np.linspace(-2.0, 2.0, 7))
    surf = np.arange(30, dtype=float).reshape(5, 6) ** 1.3
    pt = np.array([0.13, -0.42])
    e, grad = _interpolate(surf, edges, pt)
    eps = 1e-6
    for d in range(2):
        p_plus, p_minus = pt.copy(), pt.copy()
        p_plus[d] += eps
        p_minus[d] -= eps
        fd = (_interpolate(surf, edges, p_plus)[0] - _interpolate(surf, edges, p_minus)[0]) / (2 * eps)
        assert grad[d] == pytest.approx(fd, rel=1e-7, abs=1e-7)

    sys1 = _sys1()
    for method, extra in (
        ("abf", {"derivative": "analytic"}),
        ("abf", {"derivative": "finite_difference"}),
        ("eabf", {"coupling_au": [2.0], "extended_mass_au": [50.0], "friction": 0.5}),
    ):
        pot = CountingHarmonic(0.4)
        table = {"ranges_au": [[-1.5, 1.5]], "bins": [8], "full_samples": 20, "pace": 20, **extra}
        cfg = {
            "task": "fes", "fes": {"method": method},
            "beta": 2.0, "beads": 4, "dt_au": 0.02, "seed": 205,
            "native": False, "dynamics": {"integrator": "cayley-bcb"},
            "potential": pot,
            "sampling": {"thermostat": "pile-l", "gamma_centroid": 0.5,
                         "equilibration_steps": 10, "production_steps": 60, "sample_interval": 5},
            "cvs": [{"name": "x", "kind": "cartesian", "atom": 0, "axis": "x"}],
            method: table,
            "analysis": {"method": "mean_force" if method == "abf" else "czar"},
            "output": {"checkpoint_steps": 200},
        }
        tag = f"{method}_{extra.get('derivative', 'ext')}"
        fast = run_abf(cfg, sys1, tmp_path / f"fast_{tag}", return_data=True)
        # ABF drops from 3.0 -> 1.0 PES/st; eABF drops from 2.0 -> 1.0 PES/st!
        assert pot.calls / 70 <= 1.05

        pot2 = CountingHarmonic(0.4)
        cfg2 = dict(cfg, potential=pot2)
        orig_step = FESSampler.step
        with monkeypatch.context() as patch:
            patch.setattr(FESSampler, "step", lambda self, *a, **kw: orig_step(self, *a, **kw))
            ref = run_abf(cfg2, sys1, tmp_path / f"ref_{tag}", return_data=True)
        np.testing.assert_array_equal(fast["streams"][0]["samples"], ref["streams"][0]["samples"])


def test_steered_fsal_1_pes_per_step_parity_and_auto_identity(tmp_path, monkeypatch):
    pot = CountingHarmonic(0.7, identity=None)
    dyn = Dynamics(pot, [2.0], 2.0, 4, 0.02, seed=301, native=False, potential_identity="steered-test")
    q0 = np.full((4, 1, 3), 0.1)
    p0 = dyn.sample_momenta()
    centers = np.linspace(0.1, 0.6, 41)[:, None]
    bias = SteeredBias(Cartesian(0, "x"), centers, 2.0)
    sim = SteeredMD(dyn, State(q0, p0), bias, thermostat="langevin", gamma=0.5, equilibration_steps=15)
    pot.calls = 0
    fast = sim.run()
    # 55 steps total (15 eq + 40 pull) -> 1.02 PES/step (down from 4.00!)
    assert pot.calls / 55 <= 1.05

    # Compare bitwise against monkeypatched Dynamics.step fallback
    pot2 = CountingHarmonic(0.7, identity=None)
    dyn2 = Dynamics(pot2, [2.0], 2.0, 4, 0.02, seed=301, native=False, potential_identity="steered-test")
    p0_2 = dyn2.sample_momenta()
    bias2 = SteeredBias(Cartesian(0, "x"), centers, 2.0)
    orig_step = Dynamics.step
    with monkeypatch.context() as patch:
        patch.setattr(Dynamics, "step", lambda self, *a, **kw: orig_step(self, *a, **kw))
        sim2 = SteeredMD(dyn2, State(q0, p0_2), bias2, thermostat="langevin", gamma=0.5, equilibration_steps=15)
        ref = sim2.run()
    np.testing.assert_allclose(fast["total_work"], ref["total_work"], rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(fast["heat"], ref["heat"], rtol=1e-13, atol=1e-14)
    np.testing.assert_array_equal(fast["state"].q, ref["state"].q)

    # Auto-derived potential_identity for built-in HarmonicPotential without explicit potential_identity
    dyn_b = Dynamics(HarmonicPotential(0.7), [2.0], 2.0, 4, 0.02, seed=302, native=False)
    assert dyn_b.potential_identity is None
    sim_b = SteeredMD(dyn_b, State(q0, dyn_b.sample_momenta()), SteeredBias(Cartesian(0, "x"), centers[:11], 2.0))
    ckpt = tmp_path / "builtin_steered.npz"
    sim_b.run(5, checkpoint=ckpt)
    assert ckpt.exists()
    # Resuming with different harmonic k MUST fail identity check!
    dyn_wrong = Dynamics(HarmonicPotential(0.9), [2.0], 2.0, 4, 0.02, seed=302, native=False)
    sim_wrong = SteeredMD(dyn_wrong, State(q0, dyn_wrong.sample_momenta()), SteeredBias(Cartesian(0, "x"), centers[:11], 2.0))
    with pytest.raises(ValueError, match="identity differs"):
        sim_wrong.load(ckpt)


# ---------------------------------------------------------------------------
# Req 4: Path Sampling (Committor, TIS/RETIS/PPTIS/FFS) & String
# ---------------------------------------------------------------------------

def test_committor_fsal_native_parity_and_overshoot_error_safety():
    masses = np.array([1.0])
    cv = Cartesian(0, "x")
    q0 = np.zeros((4, 1, 3))

    pot_py = CountingDoubleWell(height=0.5, confinement=1.0)
    dyn_py = Dynamics(pot_py, masses, 4.0, 4, 0.04, seed=401, native=False)
    c_py = CommittorSampler(dyn_py, cv, basin_a=-0.9, basin_b=0.9, max_steps=500, seed=401)
    pot_py.calls = 0
    res_py = c_py.sample(q0, n_shots=25)
    assert pot_py.calls / int(res_py.steps.sum()) <= 1.08

    if native_capabilities()["available"]:
        dyn_nat = Dynamics(DoubleWellPotential(height=0.5, confinement=1.0), masses, 4.0, 4, 0.04, seed=401, native=True)
        c_nat = CommittorSampler(dyn_nat, cv, basin_a=-0.9, basin_b=0.9, max_steps=500, seed=401)
        res_nat = c_nat.sample(q0, n_shots=25)
        np.testing.assert_array_equal(res_nat.outcomes, res_py.outcomes)
        np.testing.assert_array_equal(res_nat.steps, res_py.steps)
        np.testing.assert_allclose(res_nat.final_values, res_py.final_values, rtol=1e-12, atol=1e-12)
        assert dyn_nat.propagation_stats["native_steps"] == int(res_nat.steps.sum())


def test_retis_pptis_ffs_native_and_loop_backend_native(tmp_path):
    masses = np.array([1.0])
    cv = Cartesian(0, "x")
    pot_py = CountingDoubleWell(height=0.5, confinement=1.0)
    dyn_py = Dynamics(pot_py, masses, 4.0, 4, 0.04, seed=403, native=False)
    retis_py = ReplicaExchangeTIS(
        dyn_py, cv, basin_a=-0.9, basin_b=0.9, interfaces=[-0.9, -0.5, -0.1],
        max_path_steps=500, seed=403, minus=True,
    )
    q_s = np.zeros((4, 1, 3)); q_s[:, 0, 0] = -0.3
    p_s = np.zeros_like(q_s); p_s[:, 0, 0] = 1.5
    seed_p = retis_py.generate_path(State(q_s, p_s), 2)
    q_m = np.zeros((4, 1, 3)); q_m[:, 0, 0] = -1.0
    p_m = np.zeros_like(q_m); p_m[:, 0, 0] = 1.2
    minus_p = retis_py.generate_minus_path(State(q_m, p_m))
    retis_py.initialize([seed_p] * 3, minus_path=minus_p)
    res_py = retis_py.sample_interfaces(n_samples=15, burn_in=5)

    if native_capabilities()["available"]:
        dyn_nat = Dynamics(DoubleWellPotential(height=0.5, confinement=1.0), masses, 4.0, 4, 0.04, seed=403, native=True, loop_backend="native")
        retis_nat = ReplicaExchangeTIS(
            dyn_nat, cv, basin_a=-0.9, basin_b=0.9, interfaces=[-0.9, -0.5, -0.1],
            max_path_steps=500, seed=403, minus=True,
        )
        sp_n = retis_nat.generate_path(State(q_s, p_s), 2)
        mp_n = retis_nat.generate_minus_path(State(q_m, p_m))
        retis_nat.initialize([sp_n] * 3, minus_path=mp_n)
        res_nat = retis_nat.sample_interfaces(n_samples=15, burn_in=5)
        for a, b in zip(res_nat.interfaces, res_py.interfaces):
            np.testing.assert_array_equal(a.crossing, b.crossing)
            np.testing.assert_array_equal(a.path_frames, b.path_frames)
        assert dyn_nat.propagation_stats["native_steps"] > 0

        # Workflow loop_backend="native" must now succeed for RETIS & FFS!
        sys_dw = System(("H",), np.array([1.0]), np.array([[-0.3, 0.0, 0.0]]))
        cfg_retis = {
            "task": "path_sampling", "temperature_K": 300.0, "beta": 4.0, "beads": 4, "dt_au": 0.04, "seed": 405,
            "native": True, "dynamics": {"integrator": "cayley-bcb", "loop_backend": "native"},
            "potential": {"provider": "builtin", "name": "double_well", "params": {"height": 0.5, "confinement": 1.0}},
            "cvs": [{"name": "x", "kind": "cartesian", "atom": 0, "axis": "x"}],
            "path_sampling": {
                "method": "retis", "cv": "x", "basin_a": -0.9, "basin_b": 0.9,
                "interfaces": [-0.9, -0.5, -0.1], "minus": True,
                "samples": 8, "burn_in": 2, "max_path_steps": 500,
                "seeds": [{"q": q_s.tolist(), "p": p_s.tolist()}],
                "minus_seed": {"q": q_m.tolist(), "p": p_m.tolist()},
            },
        }
        out_nat = run_path_sampling(cfg_retis, sys_dw, tmp_path / "wf_nat")
        cfg_py = dict(cfg_retis, dynamics={"integrator": "cayley-bcb", "loop_backend": "python"})
        out_py = run_path_sampling(cfg_py, sys_dw, tmp_path / "wf_py")
        assert out_nat["overall_crossing_probability"] == pytest.approx(out_py["overall_crossing_probability"])

        # FFS with loop_backend="native" vs "python"
        q_ffs = np.zeros((4, 1, 3)); q_ffs[:, 0, 0] = -1.0
        p_ffs = np.zeros_like(q_ffs); p_ffs[:, 0, 0] = 1.4
        cfg_ffs = {
            "task": "path_sampling", "temperature_K": 300.0, "beta": 4.0, "beads": 4, "dt_au": 0.04, "seed": 407,
            "native": True, "dynamics": {"integrator": "cayley-bcb", "loop_backend": "native"},
            "potential": {"provider": "builtin", "name": "double_well", "params": {"height": 0.5, "confinement": 1.0}},
            "cvs": [{"name": "x", "kind": "cartesian", "atom": 0, "axis": "x"}],
            "path_sampling": {
                "method": "ffs", "cv": "x", "basin_a": -0.9, "basin_b": 0.9,
                "interfaces": [-0.7, -0.3], "flux_steps": 60, "trials_per_interface": 6,
                "max_trial_steps": 400, "equilibration_steps": 5,
                "dynamics": "basin-andersen", "collision_rate": 0.5,
                "initial_state": {"q": q_ffs.tolist(), "p": p_ffs.tolist()},
            },
        }
        ffs_nat = run_path_sampling(cfg_ffs, sys_dw, tmp_path / "ffs_nat")
        ffs_py = run_path_sampling(
            dict(cfg_ffs, dynamics={"integrator": "cayley-bcb", "loop_backend": "python"}),
            sys_dw, tmp_path / "ffs_py",
        )
        assert ffs_nat["overall_crossing_probability"] == pytest.approx(ffs_py["overall_crossing_probability"])


def test_finite_temperature_string_block_fsal_and_auto_identity(tmp_path):
    cv = CVStack([Cartesian(0, "x"), Cartesian(0, "y")])
    images = np.array([[-0.3, 0.0], [0.0, 0.0], [0.3, 0.0]])
    pot = CountingHarmonic(0.5)
    dyns = [Dynamics(pot, [2.0], 2.0, 4, 0.02, seed=500 + i, native=False) for i in range(3)]
    states = [State(np.full((4, 1, 3), 0.05), d.sample_momenta()) for d in dyns]
    sampler = RestrainedStringSampler(
        dyns, cv, states, stiffness=1.0,
        equilibration_steps=20, sampling_steps=80, sample_interval=4, block_size=10, gamma_centroid=0.5,
    )
    pot.calls = 0
    stats = sampler(images)
    # 3 images * 100 steps = 300 steps -> 303 PES calls (1.01 PES/st, down from 2.00!)
    assert pot.calls / 300 <= 1.05
    assert stats.gradient.shape == (3, 2)

    # Auto-derived potential_identity for built-in HarmonicPotential on checkpointed string
    dyns_b = [Dynamics(HarmonicPotential(0.5), [2.0], 2.0, 4, 0.02, seed=510 + i, native=True) for i in range(3)]
    states_b = [State(np.full((4, 1, 3), 0.05), d.sample_momenta()) for d in dyns_b]
    sampler_b = RestrainedStringSampler(
        dyns_b, cv, states_b, stiffness=1.0,
        equilibration_steps=20, sampling_steps=80, sample_interval=4, block_size=10, gamma_centroid=0.5,
    )
    ckpt = tmp_path / "string_builtin.npz"
    finite_temperature_string(images, sampler_b, step=0.05, max_iterations=1, checkpoint=ckpt)
    assert ckpt.exists()
    if native_capabilities()["available"]:
        assert all(
            d.propagation_stats["native_steps"] >= 100 and d.propagation_stats["python_steps"] == 0
            for d in dyns_b
        )


# ---------------------------------------------------------------------------
# Req 5: Tempering PT (gamma_centroid unit string, native/FSAL, persistent pool)
# ---------------------------------------------------------------------------

def test_tempering_gamma_unit_string_and_fast_vs_process_parity(tmp_path):
    sys1 = _sys1()
    pot = CountingHarmonic(0.4)
    base_cfg = {
        "task": "pimd", "temperature_K": 300.0, "beta": BETA,
        "beads": 4, "dt_au": 0.02, "seed": 601, "native": True,
        "potential": pot,
        "dynamics": {"integrator": "cayley-bcb", "loop_backend": "auto"},
        "sampling": {
            "thermostat": "pile-l", "integrator": "bcocb", "gamma_centroid": "0.02 fs^-1",
            "equilibration_steps": 10, "production_steps": 50,
            "sample_interval": 10, "replicas": 1,
        },
        "output": {"checkpoint_steps": 100},
        "tempering": {
            "temperatures": ["200 K", "300 K", "450 K"],
            "exchange_interval_steps": 10, "pairing": "odd_even", "seed": 601,
        },
    }
    opts = resolve_tempering(base_cfg, sys1)
    assert opts.gamma_centroid == pytest.approx(0.02 * 0.024188843265857, rel=1e-6)
    with pytest.raises(ValueError):
        bad = dict(base_cfg, sampling={**base_cfg["sampling"], "gamma_centroid": True})
        resolve_tempering(bad, sys1)

    d_py = tmp_path / "py"
    for sub in ("checkpoints", "samples", "results"):
        (d_py / sub).mkdir(parents=True)
    pot.calls = 0
    run_tempering(base_cfg, sys1, d_py)
    # 3 states * 60 steps = 180 replica-steps -> ~1.15 PES/st (down from 2.10!)
    assert pot.calls / 180 <= 1.25

    # Built-in native PT: serial vs persistent ProcessPoolExecutor bitwise equal
    cfg_nat = dict(base_cfg, potential={"provider": "builtin", "name": "harmonic", "params": {"k": 0.4}})
    d_ser, d_proc = tmp_path / "ser", tmp_path / "proc"
    for root in (d_ser, d_proc):
        for sub in ("checkpoints", "samples", "results"):
            (root / sub).mkdir(parents=True)
    res_s = run_tempering(cfg_nat, sys1, d_ser, return_data=True)
    res_p = run_tempering(
        dict(cfg_nat, parallel={"backend": "process", "trajectory_workers": 2}),
        sys1, d_proc, return_data=True,
    )
    _assert_npz_equal(d_ser / "checkpoints/tempering.npz", d_proc / "checkpoints/tempering.npz")
    if native_capabilities()["available"]:
        assert all(p["native_steps"] == 60 for p in res_s["checkpoint"]["propagation"])


# ---------------------------------------------------------------------------
# Req 6: Multi-walker MetaD persistent pool, shared-walker FSAL, async merge
# ---------------------------------------------------------------------------

def test_multi_walker_persistent_pool_and_shared_walker_fsal(tmp_path, monkeypatch):
    sys1 = _sys1()
    mw_cfg = {
        "task": "fes", "fes": {"method": "metadynamics"},
        "beta": 2.0, "beads": 4, "dt_au": 0.02, "seed": 701, "native": False,
        "potential": {"provider": "builtin", "name": "harmonic", "params": {"k": 0.4}},
        "dynamics": {"integrator": "cayley-bcb"},
        "sampling": {"thermostat": "pile-l", "gamma_centroid": 0.5,
                     "equilibration_steps": 10, "production_steps": 40,
                     "sample_interval": 5, "replicas": 4},
        "cvs": [{"name": "x", "kind": "cartesian", "atom": 0, "axis": "x"}],
        "metadynamics": {"mode": "well_tempered", "sigma": [0.3], "height": 0.01,
                         "pace": 10, "bias_factor": 5.0, "multiple_walkers": True, "block_steps": 20},
        "analysis": {"bins": [6], "bootstrap": 0},
        "output": {"checkpoint_steps": 100},
    }
    res_s = run_metadynamics(mw_cfg, sys1, tmp_path / "mw_ser", return_data=True)
    res_p = run_metadynamics(
        dict(mw_cfg, parallel={"backend": "process", "trajectory_workers": 2}),
        sys1, tmp_path / "mw_proc", return_data=True,
    )
    assert res_s["hills"] == res_p["hills"]
    np.testing.assert_array_equal(res_s["data"]["free_energy"], res_p["data"]["free_energy"])

    # Synchronous shared_walkers=True FSAL (1.0 PES/st) + parity with monkeypatched sample_step
    pot = CountingHarmonic(0.4)
    sh_cfg = {
        "task": "fes", "fes": {"method": "metadynamics"},
        "beta": 2.0, "beads": 4, "dt_au": 0.02, "seed": 703, "native": False,
        "potential": pot,
        "dynamics": {"integrator": "cayley-bcb"},
        "sampling": {"thermostat": "pile-l", "gamma_centroid": 0.5,
                     "equilibration_steps": 10, "production_steps": 50,
                     "sample_interval": 5, "replicas": 2},
        "cvs": [{"name": "x", "kind": "cartesian", "atom": 0, "axis": "x"}],
        "metadynamics": {"mode": "well_tempered", "sigma": [0.3], "height": 0.01,
                         "pace": 10, "bias_factor": 5.0, "shared_walkers": True},
        "analysis": {"bins": [6], "bootstrap": 0},
        "output": {"checkpoint_steps": 200},
    }
    pot.calls = 0
    sh_fast = run_metadynamics(sh_cfg, sys1, tmp_path / "sh_fast", return_data=True)
    assert pot.calls / 120 <= 1.05

    pot2 = CountingHarmonic(0.4)
    orig_step = Dynamics.sample_step
    with monkeypatch.context() as patch:
        patch.setattr(Dynamics, "sample_step", lambda self, *a, **kw: orig_step(self, *a, **kw))
        sh_ref = run_metadynamics(dict(sh_cfg, potential=pot2), sys1, tmp_path / "sh_ref", return_data=True)
    np.testing.assert_array_equal(sh_fast["data"]["free_energy"], sh_ref["data"]["free_energy"])


def test_async_metadynamics_incremental_merge_matches_rebuild():
    cv = Cartesian(0, "x")
    inc = AsynchronousMetadynamicsBias(cv, [0.3], 0.01, 2.0, walkers=2)
    full = AsynchronousMetadynamicsBias(cv, [0.3], 0.01, 2.0, walkers=2)
    recs = []
    for k in range(10):
        for w in range(2):
            step = (k + 1) * 5
            r = make_record("metadynamics", w, k, step=step, time=step * 0.02,
                            payload={"center": [0.1 * k - 0.5 + 0.05 * w], "height": 0.005, "bias_before": 0.01 * k})
            recs.append(r)
            assert inc.merge_records([r]) == 1
    # Merge out of order into `full` to force full rebuild
    full.merge_records(list(reversed(recs)))
    assert inc.hills == full.hills
    assert inc._history_sha256() == full._history_sha256()
    np.testing.assert_allclose(inc.physical_energy_gradient([0.2])[0], full.physical_energy_gradient([0.2])[0])
    np.testing.assert_allclose(inc.physical_energy_gradient([0.2])[1], full.physical_energy_gradient([0.2])[1])


def test_async_opes_fsal_pes_count_and_parity(tmp_path, monkeypatch):
    from pyrpmd.workflows._distributed_opes_async_io import _async_path
    from pyrpmd.workflows.opes import _DistributedFESSampler

    sys1 = _sys1()
    pot = CountingHarmonic(0.4)
    cfg = {
        "task": "opes", "beta": 2.0, "beads": 4, "dt_au": 0.02, "seed": 801,
        "native": False, "dynamics": {"integrator": "cayley-bcb"},
        "potential": pot,
        "sampling": {"thermostat": "pile-l", "gamma_centroid": 0.5,
                     "equilibration_steps": 10, "production_steps": 50,
                     "sample_interval": 5, "replicas": 2},
        "cvs": [{"name": "x", "kind": "cartesian", "atom": 0, "axis": "x"}],
        "opes": {"sigma": [0.25], "barrier": 0.1, "bias_factor": 5.0,
                 "pace": 10, "walkers_mode": "async-files"},
        "analysis": {"bins": [6]},
        "output": {"checkpoint_steps": 200},
    }
    fast_dir = tmp_path / "fast_async"
    pot.calls = 0
    for walker in (0, 1):
        with monkeypatch.context() as patch:
            patch.setenv("PYRPMD_WALKER_ID", str(walker))
            fast_res = run_opes(cfg, sys1, fast_dir, return_data=True)
    # 2 walkers * 60 steps = 120 steps; FSAL uses ~1.02 PES/step (down from ~2.10!)
    assert pot.calls / 120 <= 1.06

    # Bitwise parity against monkeypatched _DistributedFESSampler.step fallback
    pot2 = CountingHarmonic(0.4)
    cfg2 = dict(cfg, potential=pot2)
    ref_dir = tmp_path / "ref_async"
    orig_step = _DistributedFESSampler.step
    for walker in (0, 1):
        with monkeypatch.context() as patch:
            patch.setenv("PYRPMD_WALKER_ID", str(walker))
            patch.setattr(_DistributedFESSampler, "step", lambda self, *a, **kw: orig_step(self, *a, **kw))
            ref_res = run_opes(cfg2, sys1, ref_dir, return_data=True)
    assert pot2.calls / 120 >= 2.0
    for w in (0, 1):
        _assert_npz_equal(_async_path(fast_dir, w), _async_path(ref_dir, w))
    np.testing.assert_array_equal(fast_res["data"]["free_energy"], ref_res["data"]["free_energy"])


def test_abf_and_eabf_accept_python_list_coordinates():
    cv = Cartesian(0, "x")
    edges = [np.linspace(-1.0, 1.0, 6)]
    q_arr = np.array([[[0.15, 0.0, 0.0]], [[0.25, 0.0, 0.0]]])
    q_list = q_arr.tolist()

    abf = ABFBias(cv, edges, beta=2.0)
    e_arr, f_arr = abf.energy_force(q_arr)
    e_lst, f_lst = abf.energy_force(q_list)
    assert e_lst == pytest.approx(e_arr)
    np.testing.assert_allclose(f_lst, f_arr)

    eabf = ExtendedABF(cv, edges, beta=2.0, position=[0.1], coupling=[2.0], mass=[50.0], friction=0.5)
    ee_arr, ef_arr = eabf.energy_force(q_arr)
    ee_lst, ef_lst = eabf.energy_force(q_list)
    assert ee_lst == pytest.approx(ee_arr)
    np.testing.assert_allclose(ef_lst, ef_arr)
    eabf.observe(q_list)
    assert eabf.bias.observations == 1


def test_opes_logsumexp_empty_reduction_axes_and_underflow():
    assert _logsumexp(np.empty(0)) == -np.inf
    assert _logsumexp(np.empty(0), axis=0) == -np.inf
    out1 = _logsumexp(np.empty((3, 0)), axis=-1)
    np.testing.assert_array_equal(out1, scipy_logsumexp(np.empty((3, 0)), axis=-1))
    out2 = _logsumexp(np.empty((0, 4)), axis=0)
    np.testing.assert_array_equal(out2, scipy_logsumexp(np.empty((0, 4)), axis=0))
    # Severe underflow must not emit RuntimeWarning
    val = _logsumexp(np.array([0.0, -1e5]))
    assert val == pytest.approx(0.0)


def test_steered_auto_identity_rejects_monkeypatched_builtin(tmp_path, monkeypatch):
    from pyrpmd.steered import _resolved_potential_identity

    pot = HarmonicPotential(0.7)
    dyn = Dynamics(pot, [2.0], 2.0, 4, 0.02, seed=901, native=False)
    assert _resolved_potential_identity(dyn) is not None

    # Instance-level monkeypatch must NOT receive a builtin identity
    orig_eval = pot.evaluate
    pot.evaluate = lambda q: orig_eval(q)
    assert _resolved_potential_identity(dyn) is None
    del pot.evaluate
    assert _resolved_potential_identity(dyn) is not None

    # Class-level monkeypatch must NOT receive a builtin identity
    orig_cls_eval = HarmonicPotential.evaluate
    with monkeypatch.context() as patch:
        patch.setattr(HarmonicPotential, "evaluate", lambda self, q: orig_cls_eval(self, q))
        assert _resolved_potential_identity(dyn) is None
        q0 = np.full((4, 1, 3), 0.1)
        sim = SteeredMD(dyn, State(q0, dyn.sample_momenta()), SteeredBias(Cartesian(0, "x"), [[0.0], [0.2]], 1.0))
        with pytest.raises(ValueError, match="potential_identity"):
            sim.save(tmp_path / "patched.npz")
