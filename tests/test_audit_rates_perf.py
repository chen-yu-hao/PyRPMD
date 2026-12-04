"""Regression, parity, and call-count tests for Domain A & Core Engine optimizations."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from pyrpmd.advanced_cv import Dihedral
from pyrpmd.batched import BatchedDynamics, BatchedState
from pyrpmd.bias import FluxMetricBias, UmbrellaBias
from pyrpmd.constants import KB_AU
from pyrpmd.cv import (
    Angle,
    BondDifference,
    COMDistance,
    Cartesian,
    Distance,
    PeriodicDistance,
    SurfaceHeight,
    SurfaceLateral,
)
from pyrpmd.cv_periodic import PeriodicAngle, PeriodicBondDifference
from pyrpmd.dynamics import CayleyIntegrator, Dynamics, State
from pyrpmd.instanton import _physical_hessians, instanton_seed
from pyrpmd.low_temperature import HarmonicState
from pyrpmd.potentials import DoubleWellPotential, HarmonicPotential, MorsePairPotential
from pyrpmd.potentials.base import PESResult, Potential
from pyrpmd.sampling_block import (
    _draw_noise,
    _draw_noise_block,
    _exact_ring_energies,
    propagate_sampling_block,
)
from pyrpmd.system import System
from pyrpmd.vtst_core import evaluate_energy_gradient_hessian
from pyrpmd.vtst_path import MEPOptions, trace_mep
from pyrpmd.workflows import neb, prepare, rate_recrossing, saddle, site_rate, surface
from pyrpmd.workflows.instanton import run_instanton


class _CountingHarmonic(Potential):
    """Deterministic Python PES that counts evaluate() calls and frames."""

    metadata = {"trajectory_batch_safe": True}

    def __init__(self, k=0.05, center=None, *, with_hessian=False):
        self.k = float(k)
        self.center = None if center is None else np.asarray(center, dtype=np.float64)
        self.calls = 0
        self.frames = 0
        self.hessian_calls = 0
        if with_hessian:
            self.hessian = self._analytic_hessian

    def evaluate(self, q):
        q = np.asarray(q, dtype=np.float64)
        self.calls += 1
        self.frames += len(q)
        disp = q if self.center is None else (q - self.center[None])
        energy = 0.5 * self.k * np.sum(disp * disp, axis=(1, 2))
        forces = -self.k * disp
        return PESResult(energy, forces)

    def _analytic_hessian(self, q):
        q = np.asarray(q, dtype=np.float64)
        self.hessian_calls += 1
        n = q.shape[1]
        eye = np.eye(3 * n, dtype=np.float64) * self.k
        return np.broadcast_to(eye, (len(q), 3 * n, 3 * n)).copy()


class _CountingSaddlePES(Potential):
    """2D saddle + harmonic bath PES with optional analytic Hessian."""

    metadata = {"batch_independent": True}

    def __init__(self, *, with_hessian=False):
        self.calls = 0
        self.frames = 0
        self.hessian_calls = 0
        if with_hessian:
            self.hessian = self._analytic_hessian

    def evaluate(self, q):
        q = np.asarray(q, dtype=np.float64)
        self.calls += 1
        self.frames += len(q)
        x = q[:, 0, 0]
        y = q[:, 0, 1]
        z = q[:, 0, 2]
        # Double well in x with barrier at x=0 (E=0.01), minima at x=+-1 (E=0).
        energy = 0.01 * (x * x - 1.0) ** 2 + 0.05 * (y * y + z * z)
        forces = np.zeros_like(q)
        forces[:, 0, 0] = -0.04 * x * (x * x - 1.0)
        forces[:, 0, 1] = -0.10 * y
        forces[:, 0, 2] = -0.10 * z
        if q.shape[1] > 1:
            rest = q[:, 1:, :]
            energy = energy + 0.05 * np.sum(rest * rest, axis=(1, 2))
            forces[:, 1:, :] = -0.10 * rest
        return PESResult(energy, forces)

    def _analytic_hessian(self, q):
        q = np.asarray(q, dtype=np.float64)
        self.hessian_calls += 1
        b, n, _ = q.shape
        h = np.zeros((b, 3 * n, 3 * n), dtype=np.float64)
        h[:, 0, 0] = 0.04 * (3.0 * q[:, 0, 0] ** 2 - 1.0)
        h[:, 1, 1] = 0.10
        h[:, 2, 2] = 0.10
        for idx in range(3, 3 * n):
            h[:, idx, idx] = 0.10
        return h


# ---------------------------------------------------------------------------
# Req 1: OpenMP work-size guards, cache-line partitioning, free_step_batch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scheme", ["cayley-bcb", "normal-mode-bab", "velocity-verlet"])
@pytest.mark.parametrize("natoms,beads", [(3, 32), (80, 64)])
def test_openmp_parity_small_and_large_systems(scheme, natoms, beads):
    from pyrpmd import _native

    if not _native.has_openmp():
        pytest.skip("OpenMP not enabled in native extension")
    rng = np.random.default_rng(100 + natoms + beads)
    masses = np.linspace(1836.0, 2500.0, natoms)
    dt = 0.002 if scheme == "velocity-verlet" else 0.02
    q0 = rng.normal(scale=0.3, size=(beads, natoms, 3))
    p0 = rng.normal(scale=1.0, size=(beads, natoms, 3))
    c1 = CayleyIntegrator(masses, 10.0, beads, dt, threads=1, native=True, scheme=scheme)
    c4 = CayleyIntegrator(masses, 10.0, beads, dt, threads=4, native=True, scheme=scheme)
    q1, p1 = q0.copy(), p0.copy()
    q4, p4 = q0.copy(), p0.copy()
    for _ in range(5):
        c1.free_step(q1, p1)
        c4.free_step(q4, p4)
    np.testing.assert_allclose(q4, q1, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(p4, p1, rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize("scheme", ["cayley-bcb", "normal-mode-bab", "velocity-verlet"])
@pytest.mark.parametrize("threads", [1, 4])
def test_free_step_batch_exact_parity_with_scalar(scheme, threads):
    from pyrpmd import _native

    if threads > 1 and not _native.has_openmp():
        pytest.skip("OpenMP not enabled")
    rng = np.random.default_rng(42)
    masses = np.array([1836.0, 2000.0, 3672.0])
    beads = 16
    dt = 0.002 if scheme == "velocity-verlet" else 0.02
    integ = CayleyIntegrator(masses, 10.0, beads, dt, threads=threads, native=True, scheme=scheme)
    for k in (1, 7, 16):
        q0 = rng.normal(scale=0.4, size=(k, beads, 3, 3))
        p0 = rng.normal(scale=1.0, size=(k, beads, 3, 3))
        qb, pb = q0.copy(), p0.copy()
        _native.free_step_batch(integ._context, qb, pb)
        for lane in range(k):
            qs, ps = q0[lane].copy(), p0[lane].copy()
            integ.free_step(qs, ps)
            np.testing.assert_allclose(qb[lane], qs, rtol=1e-14, atol=1e-14)
            np.testing.assert_allclose(pb[lane], ps, rtol=1e-14, atol=1e-14)


def test_subspace_example_uses_single_thread_per_rank():
    import tomllib

    path = Path(__file__).resolve().parents[1] / "examples" / "rate" / "subspace.inp"
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    assert data["parallel"]["threads_per_rank"] == 1


# ---------------------------------------------------------------------------
# Req 3: Surface rate native lowering & 5 newly lowered native CVs
# ---------------------------------------------------------------------------


def _surface_system(fixed=True, periodic=False):
    geom = np.array([
        [0.0, 0.0, 2.2],   # adsorbate
        [0.0, 0.0, 0.0],   # slab atom 1
        [2.5, 0.0, 0.0],   # slab atom 2
    ])
    cell = np.diag([10.0, 10.0, 14.0]) if periodic else None
    return System(
        ("H", "Cu", "Cu"),
        np.array([2.0, 20.0, 20.0]),
        geom,
        cell=cell,
        pbc=(True, True, False) if periodic else (False, False, False),
        fixed_atoms=(1, 2) if fixed else (),
    )


@pytest.mark.parametrize("cv_kind,fixed", [
    ("surface_height", True),
    ("distance", True),
    ("periodic_distance", True),
    ("surface_height", False),
])
def test_surface_rate_runs_native_end_to_end(tmp_path, cv_kind, fixed):
    periodic = cv_kind == "periodic_distance"
    sys = _surface_system(fixed=fixed, periodic=periodic)
    if cv_kind == "surface_height":
        cv_spec = {"name": "z", "kind": "surface_height", "atoms": [0], "normal": [0, 0, 1], "origin": 0.0}
        centers = [1.8, 2.2, 2.6]
        basin = [1.8, 2.4]
        dividing = 2.4
    elif cv_kind == "distance":
        cv_spec = {"name": "r", "kind": "distance", "atoms": [0, 1]}
        centers = [1.8, 2.2, 2.6]
        basin = [1.8, 2.4]
        dividing = 2.4
    else:
        cv_spec = {"name": "pr", "kind": "periodic_distance", "atoms": [0, 1]}
        centers = [1.8, 2.2, 2.6]
        basin = [1.8, 2.4]
        dividing = 2.4

    pot_cfg = (
        {"provider": "periodic_cosine", "params": {"height": 0.02, "repeats": [1, 1, 1], "confinement": 0.05}}
        if periodic else {"provider": "harmonic", "params": {"k": 0.05}}
    )
    cfg = {
        "task": "surface_rate",
        "beta": 2.0,
        "beads": 4,
        "dt_au": 0.05,
        "seed": 19,
        "native": True,
        "potential": pot_cfg,
        "cvs": [cv_spec],
        "umbrella": {"centers": centers, "stiffness": 2.0},
        "sampling": {
            "equilibration_steps": 30,
            "production_steps": 200,
            "interval_steps": 4,
            "andersen_interval": 10,
            "replicas": 1,
        },
        "analysis": {"measure": "cv_density", "method": "mbar", "bins": 8, "ranges": [[1.5, 2.9]], "min_count": 1, "bootstrap": 0},
        "surface": {
            "reactant_basin": basin,
            "dividing_surface": dividing,
            "product_side": "higher",
        },
        "recrossing": {
            "parent_replicas": 1,
            "parent_samples": 2,
            "equilibration_steps": 6,
            "parent_interval_steps": 4,
            "child_pairs": 1,
            "child_steps": 16,
            "bootstrap": 0,
        },
        "parallel": {"backend": "serial"},
        "dynamics": {"loop_backend": "native"},
        "output": {"checkpoint_steps": 20},
    }
    res_native = surface.run_surface_rate(cfg, sys, tmp_path / "native")
    prop = res_native["propagation"]
    assert prop["native_steps"] > 0
    assert prop["python_steps"] == 0
    assert prop["pmf"]["native_steps"] > 0
    assert prop["pmf"]["python_steps"] == 0
    assert sum(p["native_steps"] for p in prop["parents"]) > 0
    assert sum(p["python_steps"] for p in prop["parents"]) == 0
    assert sum(c["native_steps"] for c in prop["children"]) > 0
    assert sum(c["python_steps"] for c in prop["children"]) == 0

    cfg_py = {**cfg, "dynamics": {"loop_backend": "python"}}
    res_py = surface.run_surface_rate(cfg_py, sys, tmp_path / "python")
    np.testing.assert_allclose(res_native["kappa"], res_py["kappa"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        res_native["rate_estimate_s_inv"], res_py["rate_estimate_s_inv"], rtol=1e-10, atol=1e-10
    )


def _skew_cell():
    return np.array([
        [9.0, 2.5, 0.0],
        [1.5, 8.5, 1.0],
        [0.0, 1.2, 10.0],
    ])


def _ortho_cell():
    return np.diag([10.0, 11.0, 12.0])


@pytest.mark.parametrize("case", [
    "angle",
    "angle_bead_avg",
    "periodic_distance_ortho",
    "periodic_distance_skew",
    "periodic_bond_diff_ortho",
    "periodic_bond_diff_skew",
    "periodic_angle_ortho",
    "periodic_angle_skew",
    "dihedral_centroid",
    "dihedral_bead_avg",
    "dihedral_periodic_skew",
    "surface_height",
    "surface_lateral",
])
def test_newly_lowered_native_cvs_exact_parity(case):
    masses = np.array([1836.0, 2200.0, 2500.0, 1900.0])
    rng = np.random.default_rng(77)
    base_q = np.array([
        [0.2, 0.4, 0.1],
        [1.6, 0.1, 0.2],
        [2.5, 1.5, 0.3],
        [3.7, 1.1, 1.6],
    ])
    q0 = base_q[None] + rng.normal(scale=0.05, size=(4, 4, 3))
    p0 = rng.normal(scale=0.4, size=(4, 4, 3))

    has_flux = True
    if case == "angle":
        cv = Angle([0, 1, 2])
        center = [1.5]
    elif case == "angle_bead_avg":
        cv = Angle([0, 1, 2], estimator="bead_average")
        center = [1.5]
        has_flux = False
    elif case == "periodic_distance_ortho":
        cv = PeriodicDistance([0, 2], cell=_ortho_cell(), pbc=(True, True, True))
        center = [2.0]
        q0[:, 2, 0] += 10.0  # cross periodic boundary
    elif case == "periodic_distance_skew":
        cv = PeriodicDistance([0, 2], cell=_skew_cell(), pbc=(True, True, True))
        center = [2.0]
        q0[:, 2] += _skew_cell()[0] - _skew_cell()[1]
    elif case == "periodic_bond_diff_ortho":
        cv = PeriodicBondDifference(bonds=[[0, 1], [1, 2]], cell=_ortho_cell(), pbc=(True, True, True))
        center = [0.0]
        q0[:, 2, 1] += 11.0
    elif case == "periodic_bond_diff_skew":
        cv = PeriodicBondDifference(bonds=[[0, 1], [1, 2]], cell=_skew_cell(), pbc=(True, True, True))
        center = [0.0]
        q0[:, 0] += _skew_cell()[2]
    elif case == "periodic_angle_ortho":
        cv = PeriodicAngle([0, 1, 2], cell=_ortho_cell(), pbc=(True, True, True))
        center = [1.5]
        q0[:, 0, 0] -= 10.0
    elif case == "periodic_angle_skew":
        cv = PeriodicAngle([0, 1, 2], cell=_skew_cell(), pbc=(True, True, True))
        center = [1.5]
        q0[:, 2] += _skew_cell()[1]
    elif case == "dihedral_centroid":
        cv = Dihedral([0, 1, 2, 3])
        center = [0.5]
        has_flux = False
    elif case == "dihedral_bead_avg":
        cv = Dihedral([0, 1, 2, 3], estimator="bead_average")
        center = [0.5]
        has_flux = False
    elif case == "dihedral_periodic_skew":
        cv = Dihedral([0, 1, 2, 3], cell=_skew_cell(), pbc=(True, True, True))
        center = [0.5]
        q0[:, 3] += _skew_cell()[0]
        has_flux = False
    elif case == "surface_height":
        cv = SurfaceHeight([0, 1], masses, normal=[0, 0, 1], origin=0.2, reference_atoms=[2, 3])
        center = [0.5]
    else:
        cv = SurfaceLateral([0], masses, direction=[1, 1, 0], origin=-0.1, reference_atoms=[2])
        center = [0.0]

    pot = HarmonicPotential(k=0.05)
    bias = UmbrellaBias(cv, center=center, stiffness=1.5)
    d_nat = Dynamics(pot, masses, beta=10.0, nbeads=4, dt=0.05, native=True, loop_backend="native")
    d_py = Dynamics(pot, masses, beta=10.0, nbeads=4, dt=0.05, native=True, loop_backend="python")
    s_nat, s_py = State(q0, p0), State(q0, p0)
    r_nat = d_nat.propagate_block(s_nat, 16, bias=bias, cv=cv, record_energy=True)
    r_py = d_py.propagate_block(s_py, 16, bias=bias, cv=cv, record_energy=True)
    assert r_nat.backend == "native" and r_nat.completed == 16
    assert r_py.backend == "python" and r_py.completed == 16
    np.testing.assert_allclose(s_nat.q, s_py.q, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(s_nat.p, s_py.p, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(r_nat.values, r_py.values, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(r_nat.energies, r_py.energies, rtol=1e-12, atol=1e-12)

    if has_flux:
        fbias = FluxMetricBias(cv, masses, beta=10.0)
        sf_nat, sf_py = State(q0, p0), State(q0, p0)
        rf_nat = d_nat.propagate_block(sf_nat, 10, bias=fbias, cv=cv, record_energy=True)
        rf_py = d_py.propagate_block(sf_py, 10, bias=fbias, cv=cv, record_energy=True)
        assert rf_nat.backend == "native"
        np.testing.assert_allclose(sf_nat.q, sf_py.q, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(sf_nat.p, sf_py.p, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(rf_nat.energies, rf_py.energies, rtol=1e-12, atol=1e-12)


def test_flux_metric_dihedral_rejected_from_native():
    from pyrpmd.block_propagation import NotNative, bias_descriptors

    masses = np.array([1836.0, 2200.0, 2500.0, 1900.0])
    cv = Dihedral([0, 1, 2, 3])
    with pytest.raises(ValueError, match="Hessian"):
        FluxMetricBias(cv, masses, beta=10.0)
    # Also verify block_propagation.bias_descriptors guards Dihedral explicitly.
    fake = object.__new__(FluxMetricBias)
    fake.cv = cv
    fake.masses = masses
    fake.beta = 10.0
    d_nat = Dynamics(HarmonicPotential(0.05), masses, beta=10.0, nbeads=4, dt=0.02, native=True, loop_backend="native")
    with pytest.raises(NotNative, match="Dihedral"):
        bias_descriptors(fake, d_nat)


# ---------------------------------------------------------------------------
# Req 4: site_rate native & FSAL optimizations
# ---------------------------------------------------------------------------


def _site_config(native=True, loop_backend="native", potential=None):
    return {
        "task": "site_rate",
        "beta": 5.0,
        "beads": 4,
        "dt_au": 0.01,
        "seed": 31,
        "native": native,
        "potential": potential or {"provider": "harmonic", "params": {"k": 0.1}},
        "cvs": [{"name": "x", "kind": "cartesian", "atom": 0, "axis": "x"}],
        "umbrella": {"centers": [-0.5, 0.0, 0.5], "kappa": 2.0},
        "site_rate": {"cv": "x", "basin": [-0.5, 0.5], "dividing_surface": 0.5, "direction": 1},
        "sampling": {"equilibration_steps": 6, "production_steps": 18, "sample_interval": 2, "andersen_interval": 5},
        "analysis": {"measure": "cv_density", "method": "mbar", "bins": 8, "bootstrap": 0},
        "recrossing": {
            "parent_replicas": 1, "parent_samples": 2, "equilibration_steps": 6,
            "parent_interval_steps": 4, "child_pairs": 1, "child_steps": 24,
        },
        "parallel": {"backend": "serial"},
        "dynamics": {"loop_backend": loop_backend},
        "output": {"checkpoint_steps": 50},
    }


def test_site_rate_native_and_python_parity(tmp_path):
    sys = System(("H",), np.array([1836.0]), np.array([[0.5, 0.0, 0.0]]))
    q0 = np.repeat(sys.geometry[None], 4, axis=0)

    cfg_nat = _site_config(native=True, loop_backend="native")
    cfg_py = _site_config(native=True, loop_backend="python")
    p_nat = site_rate._parent_task({"config": cfg_nat, "system": sys, "initial_q": q0, "chain": 0, "output": str(tmp_path / "nat")})
    p_py = site_rate._parent_task({"config": cfg_py, "system": sys, "initial_q": q0, "chain": 0, "output": str(tmp_path / "py")})
    assert p_nat["propagation"]["native_steps"] == 14
    assert p_nat["propagation"]["python_steps"] == 0
    np.testing.assert_allclose(p_nat["snapshots"], p_py["snapshots"], rtol=1e-12, atol=1e-12)

    c_nat = site_rate._child_task({"config": cfg_nat, "system": sys, "q": p_nat["snapshots"][0], "chain": 0, "parent": 0, "pair": 0, "output": str(tmp_path / "nat")})
    c_py = site_rate._child_task({"config": cfg_py, "system": sys, "q": p_py["snapshots"][0], "chain": 0, "parent": 0, "pair": 0, "output": str(tmp_path / "py")})
    assert c_nat["propagation"]["native_steps"] == 48
    assert c_nat["propagation"]["python_steps"] == 0
    np.testing.assert_allclose(c_nat["numerator"], c_py["numerator"], rtol=1e-12, atol=1e-12)


def test_site_rate_python_pes_fsal_halves_pes_calls(tmp_path):
    sys = System(("H",), np.array([1836.0]), np.array([[0.5, 0.0, 0.0]]))
    q0 = np.repeat(sys.geometry[None], 4, axis=0)
    pes = _CountingHarmonic(0.1)
    cfg = _site_config(native=True, loop_backend="auto", potential={"provider": "free"})
    # Run via custom live provider through task_provider override
    p_task = {"config": cfg, "system": sys, "initial_q": q0, "chain": 0, "output": str(tmp_path / "p"), "provider": pes}
    p_res = site_rate._parent_task(p_task)
    # 14 steps -> with FSAL should be ~15 calls (<= 1.15/step), not 28!
    assert pes.calls <= 18, f"site parent FSAL failed: {pes.calls} calls for 14 steps"
    pes.calls = 0
    c_task = {"config": cfg, "system": sys, "q": p_res["snapshots"][0], "chain": 0, "parent": 0, "pair": 0, "output": str(tmp_path / "c"), "provider": pes}
    site_rate._child_task(c_task)
    # 2 branches * 24 steps = 48 steps + 3 energy evals -> <= 56 calls (not ~100)
    assert pes.calls <= 56, f"site child FSAL failed: {pes.calls} calls for 48 steps"


def test_site_rate_native_false_rejects_loop_backend_native():
    sys = System(("H",), np.array([1836.0]), np.array([[0.0, 0.0, 0.0]]))
    cfg = _site_config(native=False, loop_backend="native")
    with pytest.raises(ValueError, match="native=True"):
        site_rate.validate_site_rate(cfg, sys)


# ---------------------------------------------------------------------------
# Req 5: rate_recrossing TRPMD native block, custom PES FSAL, parent plan_refresh
# ---------------------------------------------------------------------------


def _h3_rate_config(dynamics="rpmd", loop_backend="native", potential=None):
    rec = {
        "dynamics": dynamics,
        "parent_replicas": 1,
        "parent_samples": 2,
        "equilibration_steps": 10,
        "parent_interval_steps": 10,
        "child_pairs": 1,
        "child_steps": 32,
        "constraint_tolerance": 1e-10,
    }
    if dynamics == "trpmd":
        rec["friction_scale"] = 0.5
    return {
        "task": "rate",
        "beta": 10.0,
        "beads": 4,
        "dt_au": 0.01,
        "seed": 55,
        "native": True,
        "potential": potential or {"provider": "harmonic", "params": {"k": 0.05}},
        "reaction": {
            "fragments": [[0], [1, 2]],
            "forming_bonds": [[0, 1]],
            "breaking_bonds": [[1, 2]],
            "rinf": 6.0,
        },
        "sampling": {"andersen_interval": 5},
        "recrossing": rec,
        "dynamics": {"loop_backend": loop_backend},
        "parallel": {"backend": "serial"},
        "output": {"checkpoint_steps": 100},
    }


def _h3_system():
    return System(
        ("H", "H", "H"),
        np.array([1836.0, 1836.0, 1836.0]),
        np.array([[-1.5, 0.0, 0.0], [0.0, 0.0, 0.0], [1.5, 0.0, 0.0]]),
        ((0,), (1, 2)),
    )


def test_rate_recrossing_trpmd_children_native_and_parity(tmp_path):
    sys = _h3_system()
    q0 = np.repeat(sys.geometry[None], 4, axis=0)
    cfg_nat = _h3_rate_config(dynamics="trpmd", loop_backend="auto")
    cfg_py = _h3_rate_config(dynamics="trpmd", loop_backend="python")
    r_nat = rate_recrossing._child_task({
        "config": cfg_nat, "system": sys, "q": q0, "xi_star": 1.0,
        "chain": 0, "parent": 0, "pair": 0, "child_steps": 32, "output": str(tmp_path / "nat"),
    })
    r_py = rate_recrossing._child_task({
        "config": cfg_py, "system": sys, "q": q0, "xi_star": 1.0,
        "chain": 0, "parent": 0, "pair": 0, "child_steps": 32, "output": str(tmp_path / "py"),
    })
    assert r_nat["propagation"]["native_steps"] == 64
    assert r_nat["propagation"]["python_steps"] == 0
    np.testing.assert_allclose(r_nat["numerator"], r_py["numerator"], rtol=1e-12, atol=1e-12)
    assert r_nat["denominator"] == pytest.approx(r_py["denominator"], rel=1e-14)


def test_rate_recrossing_custom_pes_rpmd_fsal(tmp_path, monkeypatch):
    sys = _h3_system()
    q0 = np.repeat(sys.geometry[None], 4, axis=0)
    pes = _CountingHarmonic(0.05)
    from contextlib import contextmanager

    @contextmanager
    def _fake_pot(*_a, **_k):
        yield pes

    monkeypatch.setattr(rate_recrossing, "task_potential", _fake_pot)
    cfg = _h3_rate_config(dynamics="rpmd", loop_backend="auto")
    res = rate_recrossing._child_task({
        "config": cfg, "system": sys, "q": q0, "xi_star": 1.0,
        "chain": 0, "parent": 0, "pair": 0, "child_steps": 40, "output": str(tmp_path / "fsal"),
    })
    assert res["propagation"]["python_steps"] == 80
    # 2 branches * (40 steps + 1 initial force + 2 initial/final energy) = 86 max, not 164!
    assert pes.calls <= 90, f"expected FSAL ~1.05 PES/step, got {pes.calls} calls for 80 steps"


def test_rate_recrossing_parent_planned_refresh_parity(tmp_path):
    sys = _h3_system()
    q0 = np.repeat(sys.geometry[None], 4, axis=0)
    cfg_nat = _h3_rate_config(dynamics="rpmd", loop_backend="native")
    cfg_py = _h3_rate_config(dynamics="rpmd", loop_backend="python")
    opts = cfg_nat["recrossing"]
    p_nat = rate_recrossing._parent_task({
        "config": cfg_nat, "system": sys, "initial_q": q0, "xi_star": 1.0,
        "chain": 0, "options": opts, "output": str(tmp_path / "nat"),
    })
    p_py = rate_recrossing._parent_task({
        "config": cfg_py, "system": sys, "initial_q": q0, "xi_star": 1.0,
        "chain": 0, "options": opts, "output": str(tmp_path / "py"),
    })
    assert p_nat["propagation"]["native_steps"] == 30
    assert p_nat["propagation"]["python_steps"] == 0
    np.testing.assert_allclose(p_nat["snapshots"], p_py["snapshots"], rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# Req 6: sampling_block, BatchedDynamics, Dynamics.thermalize(pile-l)
# ---------------------------------------------------------------------------


def test_sampling_block_bulk_noise_and_energy_bitwise_parity():
    masses = np.array([1836.0, 2000.0, 3672.0])
    d1 = Dynamics(HarmonicPotential(0.05), masses, beta=8.0, nbeads=8, dt=0.02, seed=99)
    d2 = Dynamics(HarmonicPotential(0.05), masses, beta=8.0, nbeads=8, dt=0.02, seed=99)
    _, _, scale, _ = d1._pile_coefficients(d1.integrator, 1.0, 1.0)
    shape = (8, 3, 3)
    bulk = _draw_noise_block(d1, shape, scale, 17)
    loop = np.stack([_draw_noise(d2, shape, scale) for _ in range(17)])
    np.testing.assert_array_equal(bulk, loop)
    assert d1.rng.bit_generator.state == d2.rng.bit_generator.state

    # Verify _exact_ring_energies is bitwise identical to Dynamics.energy()
    rng = np.random.default_rng(123)
    q = rng.normal(scale=0.3, size=(12, 8, 3, 3))
    p = rng.normal(scale=0.5, size=(12, 8, 3, 3))
    states = np.stack([q, p], axis=1)
    pots = np.zeros((12, 9), dtype=np.float64)
    expected = np.empty(12, dtype=np.float64)
    for k in range(12):
        res = d1.potential.evaluate(q[k])
        pots[k, :8] = res.energy
        expected[k] = d1.energy(State(q[k], p[k]))
    actual = _exact_ring_energies(d1, states, pots, 12, has_bias=False)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("native", [True, False])
def test_batched_dynamics_bare_callable_batch_independent_and_propagate(native):
    def harmonic_fn(q):
        q = np.asarray(q, dtype=np.float64)
        return 0.025 * np.sum(q * q, axis=(1, 2)), -0.05 * q

    harmonic_fn.metadata = {"batch_independent": True}
    masses = np.array([1836.0, 2000.0])
    rng = np.random.default_rng(7)
    q0 = rng.normal(scale=0.4, size=(5, 8, 2, 3))
    p0 = rng.normal(scale=0.5, size=(5, 8, 2, 3))

    bd = BatchedDynamics(harmonic_fn, masses, beta=8.0, nbeads=8, dt=0.02, native=native)
    bstate = BatchedState(q0, p0)
    res = bd.propagate(bstate, 10)
    assert res.success

    # Compare every lane against independent scalar Dynamics
    for lane in range(5):
        sd = Dynamics(harmonic_fn, masses, beta=8.0, nbeads=8, dt=0.02, native=native)
        sstate = State(q0[lane], p0[lane])
        sd.propagate_block(sstate, 10)
        np.testing.assert_allclose(bstate.q[lane], sstate.q, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(bstate.p[lane], sstate.p, rtol=1e-12, atol=1e-12)


def test_dynamics_thermalize_pile_l_uses_sampling_block():
    masses = np.array([1836.0, 2000.0])
    rng = np.random.default_rng(11)
    q0 = rng.normal(scale=0.3, size=(4, 2, 3))
    p0 = rng.normal(scale=0.4, size=(4, 2, 3))

    d_nat = Dynamics(HarmonicPotential(0.05), masses, beta=8.0, nbeads=4, dt=0.02, seed=42, native=True, loop_backend="native")
    d_ref = Dynamics(HarmonicPotential(0.05), masses, beta=8.0, nbeads=4, dt=0.02, seed=42, native=True, loop_backend="python")
    s_nat, s_ref = State(q0, p0), State(q0, p0)
    d_nat.thermalize(s_nat, 20, thermostat="pile-l", gamma_centroid=0.8, resample=False)
    for _ in range(20):
        d_ref.sample_step(s_ref, gamma_centroid=0.8)
    assert d_nat.propagation_stats["native_steps"] == 20
    np.testing.assert_allclose(s_nat.q, s_ref.q, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(s_nat.p, s_ref.p, rtol=1e-12, atol=1e-12)

    # Custom Python PES should reuse forces (~1.05 PES/step, not 2.0)
    pes = _CountingHarmonic(0.05)
    d_py = Dynamics(pes, masses, beta=8.0, nbeads=4, dt=0.02, seed=42, native=True, loop_backend="auto")
    d_py.thermalize(State(q0, p0), 30, thermostat="pile-l", gamma_centroid=0.8, resample=False)
    assert pes.calls <= 32, f"expected FSAL in thermalize(pile-l), got {pes.calls} calls for 30 steps"


# ---------------------------------------------------------------------------
# Req 7: Batched TS/Prepare/NEB/Saddle/VTST/Instanton & Bare-Callable UX
# ---------------------------------------------------------------------------


def test_prepare_saddle_neb_vtst_instanton_batching_and_bare_callables():
    # 1. numerical_hessian batches 2*D into 1 call, and uses analytic hessian when callable.
    q = np.array([[0.15, -0.08, 0.04], [0.5, 0.2, -0.1]])
    fd_pes = _CountingSaddlePES(with_hessian=False)
    h_fd = prepare.numerical_hessian(fd_pes, q, step=1e-4)
    assert fd_pes.calls == 1 and fd_pes.frames == 12
    an_pes = _CountingSaddlePES(with_hessian=True)
    h_an = prepare.numerical_hessian(an_pes, q, step=1e-4)
    assert an_pes.calls == 0 and an_pes.hessian_calls == 1
    np.testing.assert_allclose(h_fd, h_an, rtol=1e-6, atol=1e-7)

    # 2. downhill_trace reuses accepted trial evals and accepts bare callable.
    def bare_saddle(coords):
        coords = np.asarray(coords, dtype=np.float64)
        x, y, z = coords[:, 0, 0], coords[:, 0, 1], coords[:, 0, 2]
        e = 0.01 * (x * x - 1.0) ** 2 + 0.05 * (y * y + z * z)
        f = np.zeros_like(coords)
        f[:, 0, 0] = -0.04 * x * (x * x - 1.0)
        f[:, 0, 1] = -0.10 * y
        f[:, 0, 2] = -0.10 * z
        return e, f

    trace_pes = _CountingSaddlePES(with_hessian=False)
    tr = prepare.downhill_trace(trace_pes, np.zeros((1, 3)), [1836.0], np.array([[1.0, 0.0, 0.0]]), max_steps=15)
    assert len(tr["energies"]) >= 5
    # With trial reuse, calls <= steps + 2 + rejected trials (vs 2*steps without reuse)
    assert trace_pes.calls < 2 * len(tr["energies"])
    tr_bare = prepare.downhill_trace(bare_saddle, np.zeros((1, 3)), [1836.0], np.array([[1.0, 0.0, 0.0]]), max_steps=10)
    np.testing.assert_allclose(tr_bare["energies"][:5], tr["energies"][:5], rtol=1e-13)

    # 3. CI-NEB batches interior images into 1 call/iter and accepts bare callable.
    neb_pes = _CountingSaddlePES(with_hessian=False)
    r_neb = neb.climbing_image_neb(
        neb_pes, np.array([[-1.0, 0.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]),
        images=7, max_steps=10, climb_after=2,
    )
    # 1 endpoint batch + <= 11 interior batches + <= 1 curvature batch <= 13 (vs 2 + 11*5 = 57!)
    assert neb_pes.calls <= 13, f"expected batched NEB, got {neb_pes.calls} calls"
    r_neb_bare = neb.climbing_image_neb(
        bare_saddle, np.array([[-1.0, 0.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]),
        images=7, max_steps=10, climb_after=2,
    )
    np.testing.assert_allclose(r_neb_bare["energies"], r_neb["energies"], rtol=1e-13)

    # 4. P-RFO saddle refinement reuses trial evals + batched FD Hessian + bare callable.
    sad_pes = _CountingSaddlePES(with_hessian=False)
    r_sad = saddle.refine_transition_state(
        sad_pes, np.array([[0.15, 0.1, -0.05]]), masses=[1836.0], max_steps=15,
    )
    assert r_sad["converged"]
    np.testing.assert_allclose(r_sad["geometry"], np.zeros((1, 3)), atol=1e-5)
    r_sad_bare = saddle.refine_transition_state(
        bare_saddle, np.array([[0.15, 0.1, -0.05]]), masses=[1836.0], max_steps=15,
    )
    assert r_sad_bare["converged"]

    # 5. VTST evaluate_energy_gradient_hessian batches 2*D into 1 call & trace_mep reuses trial evals.
    vtst_pes = _CountingSaddlePES(with_hessian=False)
    e_v, g_v, h_v = evaluate_energy_gradient_hessian(vtst_pes, np.array([[0.2, 0.1, 0.0]]))
    assert vtst_pes.calls == 2  # 1 value/grad + 1 batched 2*D Hessian (vs 1 + 6 = 7)
    assert h_v.shape == (3, 3)
    # Translationally/rotationally invariant 2-atom bond double-well for trace_mep
    class _BondSaddlePES(Potential):
        def __init__(self):
            self.calls = 0

        def evaluate(self, q):
            coords = np.asarray(q, dtype=np.float64)
            self.calls += 1
            d = coords[:, 1] - coords[:, 0]
            r = np.linalg.norm(d, axis=1)
            u = r - 2.0
            e = 0.02 * (u * u - 0.25) ** 2
            dv_dr = 0.08 * u * (u * u - 0.25)
            f = np.zeros_like(coords)
            unit = d / r[:, None]
            f[:, 1] = -dv_dr[:, None] * unit
            f[:, 0] = dv_dr[:, None] * unit
            return PESResult(e, f)

    mep_pes = _BondSaddlePES()
    mep = trace_mep(
        mep_pes, np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]), [1836.0, 1836.0],
        options=MEPOptions(max_steps_per_side=3, minimum_steps_per_side=1, step_bohr=0.05),
    )
    assert len(mep.s_bohr) >= 3
    # With batched FD Hessian (1 call/point) + trial reuse, total calls stay compact.
    assert mep_pes.calls < 4 * len(mep.s_bohr) + 10

    # 6. Instanton _physical_hessians batches 2*D*B into 1 call & run_instanton accepts bare callable + optional identity.
    inst_pes = _CountingSaddlePES(with_hessian=False)
    q_ring = np.zeros((8, 1, 3))
    q_ring[:, 0, 0] = np.linspace(-0.5, 0.5, 8)
    mask = np.array([[True, True, False]])
    h_inst = _physical_hessians(inst_pes, q_ring, mask, 1e-4)
    assert inst_pes.calls == 1 and inst_pes.frames == 8 * 4
    assert h_inst.shape == (8, 2, 2)

    mass = np.array([1822.0])
    reactant = HarmonicState([[-1.0, 0.0, 0.0]], mass, 0.0, [[0.08]], np.array([[True, False, False]]))
    ts = np.zeros((1, 3))
    temp = 0.55 * math.sqrt(0.04 / mass[0]) / (2 * math.pi * KB_AU)
    report = run_instanton(
        bare_saddle, mass, instanton_seed(ts, [[1.0, 0.0, 0.0]], 32, 0.95),
        bead_counts=[32, 64, 128],
        temperature_kelvin=temp,
        active_mask=np.array([[True, False, False]]),
        transition_state=ts,
        reactants=[reactant],
        optimizer_options={"method": "root"},
        convergence_relative_tolerance=0.05,
    )
    assert report["numerical_converged"] is True
    assert report["scientific_identity"]["potential"]["declared"]["auto_derived"] is True
    with pytest.raises(ValueError, match="identify the PES"):
        run_instanton(
            bare_saddle, mass, instanton_seed(ts, [[1.0, 0.0, 0.0]], 32, 0.95),
            bead_counts=[32, 64, 128],
            potential_identity={},
            temperature_kelvin=temp,
            active_mask=np.array([[True, False, False]]),
            transition_state=ts,
            reactants=[reactant],
        )


# ---------------------------------------------------------------------------
# Req 2: GPU Rate & Torch Rate CVs (runs on CPU torch and CUDA when available)
# ---------------------------------------------------------------------------


def test_torch_rate_new_cvs_parity_and_zero_sync(monkeypatch):
    torch = pytest.importorskip("torch")
    from pyrpmd.torch_rate import (
        TorchFluxMetricBias,
        TorchUmbrellaBias,
        torch_cv_from_cpu,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    masses = np.array([1836.0, 2200.0, 2500.0, 1900.0])
    rng = np.random.default_rng(314)
    q_np = np.array([
        [0.0, 0.0, 0.0],
        [1.5, 0.2, 0.1],
        [3.1, 0.0, -0.2],
        [0.5, 2.0, 1.3],
    ])[None, None] + rng.normal(scale=0.1, size=(4, 4, 4, 3))
    q = torch.tensor(q_np, dtype=torch.float64, device=device)
    centroid = q.mean(dim=1)

    cvs = [
        BondDifference(bonds=[[0, 1], [1, 2]]),
        COMDistance([[0, 1], [2, 3]], masses),
        SurfaceHeight([0, 1], masses, normal=[0, 0, 1], origin=0.3, reference_atoms=[2, 3]),
        SurfaceLateral([0], masses, direction=[1, 1, 0], origin=-0.2, reference_atoms=[2]),
    ]
    for cpu_cv in cvs:
        t_cv = torch_cv_from_cpu(cpu_cv)
        t_umb = TorchUmbrellaBias(t_cv, [0.5], [[3.0]])
        t_flux = TorchFluxMetricBias(t_cv, masses, 8.0)
        c_umb = UmbrellaBias(cpu_cv, center=[0.5], stiffness=3.0)
        c_flux = FluxMetricBias(cpu_cv, masses, 8.0)

        val, grad = t_cv.evaluate_centroid(centroid)
        u_res = t_umb.evaluate_tensor(q)
        f_res = t_flux.evaluate_tensor(q)
        for b in range(len(q_np)):
            cv_val, cv_grad = cpu_cv.centroid_value_gradient(q_np[b].mean(axis=0))
            np.testing.assert_allclose(val[b].cpu().item(), cv_val, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(grad[b].cpu().numpy(), cv_grad, rtol=1e-13, atol=1e-13)
            ue, uf = c_umb.energy_force(q_np[b])
            np.testing.assert_allclose(u_res.energy[b].sum().cpu().item(), ue, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(u_res.forces[b].cpu().numpy(), uf, rtol=1e-13, atol=1e-13)
            fe, ff = c_flux.energy_force(q_np[b])
            np.testing.assert_allclose(f_res.energy[b].sum().cpu().item(), fe, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(f_res.forces[b].cpu().numpy(), ff, rtol=1e-12, atol=1e-12)

    # Verify zero host syncs on all new CVs
    def forbidden(*_a, **_k):
        raise AssertionError("forbidden host sync inside torch_rate")

    t_cvs = [torch_cv_from_cpu(c) for c in cvs]
    t_fluxes = [TorchFluxMetricBias(tc, masses, 8.0) for tc in t_cvs]
    monkeypatch.setattr(torch.Tensor, "item", forbidden)
    monkeypatch.setattr(torch.Tensor, "cpu", forbidden)
    monkeypatch.setattr(torch.Tensor, "numpy", forbidden)
    monkeypatch.setattr(torch.Tensor, "tolist", forbidden)
    for tc, tf in zip(t_cvs, t_fluxes):
        for _ in range(2):
            tc.evaluate_centroid(centroid)
            tc.evaluate_value_centroid(centroid)
            tf.evaluate_tensor(q)


def test_gpu_rate_child_batch_default_and_parent_batch_parity(tmp_path):
    torch = pytest.importorskip("torch")
    from pyrpmd.workflows import gpu_rate
    from pyrpmd.workflows.rate_constraints import project_positions, rate_coordinate

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sys = _h3_system()
    cfg = {
        "task": "rate",
        "beta": 5.0,
        "beads": 4,
        "dt_au": 0.004,
        "seed": 88,
        "potential": {"provider": "harmonic", "params": {"k": 0.02}},
        "reaction": {
            "fragments": [[0], [1, 2]],
            "forming_bonds": [[0, 1]],
            "breaking_bonds": [[1, 2]],
            "rinf": 6.0,
        },
        "sampling": {"engine": "torch", "device": device, "andersen_interval": 4},
        "recrossing": {
            "parent_replicas": 3,
            "parent_samples": 2,
            "equilibration_steps": 6,
            "parent_interval_steps": 4,
            "child_pairs": 1,
            "child_steps": 12,
            "constraint_tolerance": 1e-10,
        },
    }

    # 1. Verify dispatch_children defaults to 16 when child_batch_pairs is unset,
    #    and respects explicit 1.
    seen_sizes = []

    def fake_dispatch(fn, groups):
        seen_sizes.extend(len(g) for g in groups)
        return [[None] * len(g) for g in groups]

    dummy = list(range(20))
    gpu_rate.dispatch_children(dummy, cfg, fake_dispatch)
    assert seen_sizes == [16, 4]
    seen_sizes.clear()
    cfg_pin1 = {**cfg, "recrossing": {**cfg["recrossing"], "child_batch_pairs": 1}}
    gpu_rate.dispatch_children(dummy[:3], cfg_pin1, fake_dispatch)
    assert seen_sizes == [1, 1, 1]

    # 2. Verify parent_task_batch exact parity against single-chain parent_task.
    surf = rate_coordinate(cfg, sys).dividing_surface(0.9)
    q_init = project_positions(np.repeat(sys.geometry[None], 4, axis=0), surf, sys.masses)
    seq_tasks = [
        {"config": cfg, "system": sys, "options": cfg["recrossing"], "chain": c,
         "xi_star": 0.9, "initial_q": q_init, "output": str(tmp_path / "seq")}
        for c in range(3)
    ]
    bat_tasks = [{**t, "output": str(tmp_path / "bat")} for t in seq_tasks]
    seq_res = [gpu_rate.parent_task(t) for t in seq_tasks]
    bat_res = gpu_rate.parent_task_batch(bat_tasks)
    assert len(bat_res) == 3
    for s, b in zip(seq_res, bat_res):
        np.testing.assert_allclose(b["snapshots"], s["snapshots"], rtol=1e-12, atol=1e-12)
    # Cached replay of parent_task_batch returns identical snapshots with 0 new steps.
    replay = gpu_rate.parent_task_batch(bat_tasks)
    for b, r in zip(bat_res, replay):
        assert r["propagation_this_call"]["torch_steps"] == 0
        np.testing.assert_array_equal(r["snapshots"], b["snapshots"])


# ---------------------------------------------------------------------------
# Review hardening regressions (verifier-2 #66 items 1–4)
# ---------------------------------------------------------------------------


def test_gpu_constrained_block_falls_back_when_fast_newton_drifts_to_invalid():
    """Review #66 item 1: >max_newton_iters drift sets ok_valid=False; 50-iter fallback must run."""
    torch = pytest.importorskip("torch")
    from pyrpmd.potentials import HarmonicPotential
    from pyrpmd.potentials.torch_workflow import make_workflow_torch_pes
    from pyrpmd.torch_backend import TorchDynamics, TorchState
    from pyrpmd.torch_rate import TorchCV, TorchDistanceCV
    from pyrpmd.workflows.gpu_rate import _constrained_block, _constrained_step

    class _NonlinearSphere(TorchCV):
        """Nonlinear surface f(r) = (r-1) + 10*(r-1)^2 with valid domain |r-1| <= band."""
        def __init__(self, band=0.055):
            self._dist = TorchDistanceCV((0, 1))
            self._band = band
            self.saw_out_of_band = False

        def _evaluate_centroid_with_valid(self, centroid):
            r, g_r, ok = self._dist._evaluate_centroid_with_valid(centroid)
            u = r - 1.0
            val = u + 10.0 * u * u
            g = g_r * (1.0 + 20.0 * u)[:, None, None]
            in_band = torch.abs(u) <= self._band
            if not bool(in_band.all()):
                self.saw_out_of_band = True
            return val, g, ok & in_band

        def evaluate_centroid(self, centroid):
            val, g, ok = self._evaluate_centroid_with_valid(centroid)
            return (torch.where(ok, val, float("nan")),
                    torch.where(ok[:, None, None], g, float("nan")))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pot = make_workflow_torch_pes(HarmonicPotential(k=0.0), device=device)
    masses = np.array([1.0, 1.0])
    # Tangential momentum on r=1 sphere: step 1 free drift is ~0.050 (inside band=0.055),
    # so 50-iter RATTLE converges cleanly to r=1 and stays strictly inside band=0.055 on
    # every step. With max_newton_iters=1, step 1 only reaches r=1.0125 (saw_finite_nonconv=True),
    # so step 2 free drift hits r=1.062 > 1.055 (ok_valid=False AND ok_conv=False);
    # saw_finite_nonconv must trigger the atomic 50-iter fallback instead of raising!
    engine = TorchDynamics(pot, masses, beta=2.0, nbeads=2, dt=0.08)
    surface = _NonlinearSphere(band=0.055)
    q0 = torch.tensor([[[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]], dtype=torch.float64, device=device)
    p0 = torch.tensor([[[[0.0, -2.0, 0.0], [0.0, 2.0, 0.0]],
                        [[0.0, -2.0, 0.0], [0.0, 2.0, 0.0]]]], dtype=torch.float64, device=device)

    st_block = TorchState(q0.clone(), p0.clone())
    obs_b, _, _ = _constrained_block(
        st_block, engine, surface, 6, observe_offsets={3, 6}, max_newton_iters=1,
    )
    assert surface.saw_out_of_band, "fast 1-iter pass should have drifted out-of-band (ok_valid=False)"
    surface_ref = _NonlinearSphere(band=0.055)
    st_ref = TorchState(q0.clone(), p0.clone())
    obs_r = []
    fc = gc = None
    for s in range(1, 7):
        _, fc, gc = _constrained_step(st_ref, engine, surface_ref, cached_force=fc, cached_grad=gc)
        if s in (3, 6):
            obs_r.append(st_ref.q[0].clone())
    assert not surface_ref.saw_out_of_band
    torch.testing.assert_close(st_block.q, st_ref.q, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(st_block.p, st_ref.p, rtol=1e-12, atol=1e-12)
    for ob, or_ in zip(obs_b, obs_r):
        torch.testing.assert_close(ob, or_, rtol=1e-12, atol=1e-12)

    # Genuine NaN still raises FloatingPointError and leaves state untouched!
    st_nan = TorchState(q0.clone(), p0.clone(), step=7, time=1.25)
    st_nan.q[0, 0, 0, 0] = float("nan")
    with pytest.raises(FloatingPointError):
        _constrained_block(st_nan, engine, surface, 3)
    assert st_nan.step == 7 and st_nan.time == 1.25
    assert torch.isnan(st_nan.q[0, 0, 0, 0])


def test_native_cv_core_dihedral_nan_overflow_and_skew_extreme_bounds():
    """Review #66 item 2: Dihedral NaN/overflow & skew-cell shift-overflow guards."""
    from pyrpmd.advanced_cv import Dihedral
    from pyrpmd.bias import UmbrellaBias
    from pyrpmd.block_propagation import PropagationError
    from pyrpmd.cv import PeriodicDistance
    from pyrpmd.dynamics import Dynamics, State
    from pyrpmd.potentials import HarmonicPotential
    from pyrpmd.system import System

    # 1. Dihedral with NaN coordinate in w-arm must raise (never silently output NaN).
    sys4 = System(("H", "H", "H", "H"), np.full(4, 1836.0),
                  np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 1.0]]))
    dih = Dihedral((0, 1, 2, 3), estimator="centroid")
    bias = UmbrellaBias(dih, [0.0], [1.0])
    dyn = Dynamics(HarmonicPotential(k=0.0), sys4.masses, beta=10.0, nbeads=2, dt=0.01,
                   native=True, loop_backend="native")
    q_nan = np.repeat(sys4.geometry[None], 2, axis=0)
    q_nan[:, 3, 2] = np.nan
    with pytest.raises((ValueError, FloatingPointError, PropagationError)):
        dyn.propagate_block(State(q_nan, np.zeros_like(q_nan)), 1, bias=bias, cv=dih)

    # 2. Dihedral with ~1e160 coordinates whose norm2 = cx^2+cy^2 overflows to +inf must raise.
    q_big = np.repeat(sys4.geometry[None], 2, axis=0) * 1e160
    with pytest.raises((ValueError, FloatingPointError, PropagationError, RuntimeError)):
        dyn.propagate_block(State(q_big, np.zeros_like(q_big)), 1, bias=bias, cv=dih)

    # 3. Skew PeriodicDistance with extreme 1e20 displacement must raise cleanly (no UB/crash).
    skew = np.array([[9.0, 2.5, 0.0], [1.5, 8.5, 1.0], [0.0, 1.2, 10.0]])
    sys2 = System(("H", "H"), np.full(2, 1836.0), np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]]),
                  cell=skew, pbc=(True, True, True))
    pdist = PeriodicDistance((0, 1), cell=skew, pbc=(True, True, True))
    dyn2 = Dynamics(HarmonicPotential(k=0.0), sys2.masses, beta=10.0, nbeads=2, dt=0.01,
                    native=True, loop_backend="native")
    q_huge = np.repeat(sys2.geometry[None], 2, axis=0)
    q_huge[:, 1, 0] = 1e22
    with pytest.raises((ValueError, RuntimeError, FloatingPointError, PropagationError)):
        dyn2.propagate_block(State(q_huge, np.zeros_like(q_huge)), 1, cv=pdist)


def test_gpu_rate_can_batch_parents_with_numpy_arrays_in_config():
    """Review #66 item 3: _can_batch_parents handles NumPy arrays in config/options safely."""
    pytest.importorskip("torch")
    from pyrpmd.workflows.gpu_rate import _can_batch_parents

    sys = _h3_system()
    cfg_a = {"potential": {"params": {"center": np.array([1.0, 2.0, 3.0])}}, "beta": 5.0}
    cfg_b = {"potential": {"params": {"center": np.array([1.0, 2.0, 3.0])}}, "beta": 5.0}
    cfg_c = {"potential": {"params": {"center": np.array([1.0, 2.0, 4.0])}}, "beta": 5.0}
    t1 = {"config": cfg_a, "system": sys, "options": {"arr": np.array([1, 2])}, "xi_star": 0.5}
    t2 = {"config": cfg_b, "system": sys, "options": {"arr": np.array([1, 2])}, "xi_star": 0.5}
    t3 = {"config": cfg_c, "system": sys, "options": {"arr": np.array([1, 2])}, "xi_star": 0.5}
    assert _can_batch_parents([t1, t2]) is True
    assert _can_batch_parents([t1, t3]) is False


def test_surface_value_override_and_instanton_auto_identity_parameter_distinction(monkeypatch):
    """Review #66 item 4: _AffineSurface/DistanceSurface .value patch & instanton parameter state."""
    from pyrpmd.block_propagation import NotNative, cv_descriptor
    from pyrpmd.cv import Distance
    from pyrpmd.potentials import HarmonicPotential
    from pyrpmd.system import System
    from pyrpmd.workflows.instanton import _provider_identity
    from pyrpmd.workflows.surface import DistanceSurface, _AffineSurface

    # 1. Class-level .value override on _AffineSurface and DistanceSurface must be rejected natively.
    surf_aff = _AffineSurface(np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]), offset=-1.0)
    sys2 = System(("H", "Cu"), np.array([2.0, 20.0]),
                  np.array([[0.0, 0.0, 2.0], [0.0, 0.0, 0.0]]), fixed_atoms=(1,))
    surf_dist = DistanceSurface(Distance((0, 1)), sys2, sign=1.0, dividing=2.0)
    assert cv_descriptor(surf_aff, 2)["kind"] == "linear"
    assert cv_descriptor(surf_dist, 2)["kind"] == "norm"

    orig_aff_val = _AffineSurface.value
    with monkeypatch.context() as mp:
        mp.setattr(_AffineSurface, "value", lambda self, q: orig_aff_val(self, q) + 1.0)
        with pytest.raises(NotNative):
            cv_descriptor(surf_aff, 2)
    orig_dist_val = DistanceSurface.value
    with monkeypatch.context() as mp:
        mp.setattr(DistanceSurface, "value", lambda self, q: orig_dist_val(self, q) + 1.0)
        with pytest.raises(NotNative):
            cv_descriptor(surf_dist, 2)

    # 2. Auto-derived instanton potential_identity must distinguish different parameters of same class.
    id_k1 = _provider_identity(HarmonicPotential(k=1.0), None)
    id_k2 = _provider_identity(HarmonicPotential(k=2.0), None)
    assert id_k1 != id_k2
    assert id_k1["declared"]["parameters"] != id_k2["declared"]["parameters"]

    # Also distinguishes bare-callable closures with different captured parameters!
    def make_fn(k):
        def f(q):
            return 0.5 * k * np.sum(q * q, axis=(1, 2)), -k * q
        return f

    from pyrpmd.potentials import as_potential
    fn1, fn2 = make_fn(1.0), make_fn(2.0)
    cid1 = _provider_identity(as_potential(fn1), None, raw_potential=fn1)
    cid2 = _provider_identity(as_potential(fn2), None, raw_potential=fn2)
    assert cid1 != cid2
    assert cid1["declared"]["closure"]["k"] == 1.0
    assert cid2["declared"]["closure"]["k"] == 2.0
