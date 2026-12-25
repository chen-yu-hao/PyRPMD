"""Quantitative scientific validity and regression tests for Pillar 1 audit."""

from __future__ import annotations

import importlib.util
import math

import numpy as np
import pytest

from pyrpmd.analysis.mbar import solve_mbar as analysis_solve_mbar
from pyrpmd.core import constants
from pyrpmd.core.mbar_core import (
    ReducedPotentials,
    solve as core_solve,
    solve_mbar as core_solve_mbar,
    umbrella_problem,
)
from pyrpmd.core.units import parse_quantity
from pyrpmd.cv.advanced_cv import Dihedral
from pyrpmd.cv.cv import (
    Cartesian,
    CollectiveVariable,
    CVResult,
    CVStack,
    Distance,
    PeriodicDistance,
    SurfaceHeight,
    SurfaceLateral,
)
from pyrpmd.cv.cv_periodic import (
    FractionalCoordinate,
    LinearProjection,
    PeriodicAngle,
    PeriodicBondDifference,
)
from pyrpmd.engine.dynamics import CayleyIntegrator, Dynamics, State
from pyrpmd.engine.path_integral import PathIntegralAction
from pyrpmd.nonadiabatic.electronic_backends import electronic_mapping_flow
from pyrpmd.nonadiabatic.kc_rpmd import (
    KCCalibration,
    KCRPMDDynamics,
    KCRPMDSampler,
    KCRPMDState,
)
from pyrpmd.nonadiabatic.mv_rpmd import MVRPMDDynamics, MVRPMDSampler, MVRPMDState
from pyrpmd.nonadiabatic.nonadiabatic import DiabaticResult, NRPMDDynamics, NRPMDState
from pyrpmd.nonadiabatic.spin_mapping import SMNRPMDDynamics, SMNRPMDState, W_RADIUS
from pyrpmd.potentials.base import PESResult, Potential
from pyrpmd.sampling.finite_temperature_string import _is_constant_metric_centroid_cv
from pyrpmd.sampling.steered import SteeredBias, SteeredMD
from pyrpmd.sampling.ves import (
    _is_trusted_centroid_cv,
    infer_cv_natoms,
    is_unmodified_builtin_cv,
)


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


class _HarmonicPotential(Potential):
    """Exact isotropic harmonic potential V(q) = 0.5 * m * omega^2 * |q|^2."""

    def __init__(self, masses, omega: float, *, stateful: bool = False):
        self.masses = np.asarray(masses, dtype=float)
        self.omega = float(omega)
        self.metadata = {"stateful": stateful}

    def evaluate(self, q):
        coords = np.asarray(q, dtype=float)
        k = self.masses[:, None] * (self.omega**2)
        energy = 0.5 * np.sum(k[None, :, :] * (coords**2), axis=(1, 2))
        forces = -k[None, :, :] * coords
        return PESResult(energy=energy, forces=forces)


class _TwoStateLinearCoupling:
    """Hermitian two-state diabatic model for exact mapping/KC/MV tests."""

    metadata = {"trajectory_batch_safe": True}

    def evaluate(self, q):
        coords = np.asarray(q, dtype=float)
        x = coords[:, 0, 0]
        b = len(x)
        v = np.zeros((b, 2, 2), dtype=float)
        g = np.zeros((b, 2, 2, coords.shape[1], 3), dtype=float)
        v[:, 0, 0] = 0.5 * (x + 0.4) ** 2
        v[:, 1, 1] = 0.5 * (x - 0.4) ** 2 + 0.05
        v[:, 0, 1] = v[:, 1, 0] = 0.08
        g[:, 0, 0, 0, 0] = x + 0.4
        g[:, 1, 1, 0, 0] = x - 0.4
        return DiabaticResult(v, g)


def test_mbar_newton_and_polish_iteration_diagnostics_and_gaussian_free_energy():
    """MBAR diagnostics accurately count Newton and fixed-point polish steps."""
    rng = np.random.default_rng(20261225)
    beta = 2.0
    stiff = np.array([4.0, 9.0, 16.0])
    centers = np.array([-0.6, 0.0, 0.7])
    counts = np.array([400, 400, 400])
    # Sample each window k from exp(-0.5 * beta * (k_0 + K_k*(x - c_k)^2)) with k_0 = 2.0
    k0 = 2.0
    samples = []
    for c_k, k_k, n_k in zip(centers, stiff, counts, strict=True):
        prec = beta * (k0 + k_k)
        mean = (k_k * c_k) / (k0 + k_k)
        samples.append(rng.normal(mean, 1.0 / math.sqrt(prec), size=(n_k, 1)))
    x = np.vstack(samples)
    prob = umbrella_problem(x, centers[:, None], stiff[:, None, None], beta)

    # Exact analytical reduced free energies relative to state 0:
    # Z_k = int dx exp(-0.5*beta*(k0*x^2 + K_k*(x - c_k)^2))
    #     = sqrt(2*pi / (beta*(k0 + K_k))) * exp(-0.5 * beta * k0 * K_k * c_k^2 / (k0 + K_k))
    # f_k = -ln(Z_k / Z_0)
    def exact_f(c_val, k_val):
        return 0.5 * math.log(k0 + k_val) + 0.5 * beta * (k0 * k_val * c_val**2) / (k0 + k_val)

    expected_f = np.array([exact_f(c_k, k_k) - exact_f(centers[0], stiff[0])
                           for c_k, k_k in zip(centers, stiff, strict=True)])

    mbar_backends = ("numpy", "native") if _has_module("pyrpmd._mbar") else ("numpy",)
    for backend in mbar_backends:
        res = core_solve_mbar(prob, counts, backend=backend, return_state_weights=False)
        assert res.converged
        assert res.diagnostics["method"] == "damped_newton"
        assert res.diagnostics["newton_iterations"] >= 1
        assert res.diagnostics["polish_iterations"] == 0
        np.testing.assert_allclose(res.free_energies, expected_f, atol=0.06)

    # Already-converged warm start executes zero Newton steps.
    res_warm = core_solve_mbar(
        prob, counts, initial_free_energies=res.free_energies, backend="numpy", return_state_weights=False
    )
    assert res_warm.converged
    assert res_warm.diagnostics["newton_iterations"] == 0
    assert res_warm.diagnostics["polish_iterations"] == 0

    # Single-state K=1 takes zero Newton and zero polish iterations.
    u1 = umbrella_problem(x[:400], np.array([[0.0]]), np.array([[[4.0]]]), beta)
    res1 = core_solve_mbar(u1, [400], return_state_weights=False)
    assert res1.diagnostics["newton_iterations"] == 0
    assert res1.diagnostics["polish_iterations"] == 0

    # Force Newton budget exhaustion (max_iterations=1) or tight tolerance on legacy
    # to verify fixed-point polish iteration counting in both core and analysis entry points.
    dense_u = np.asarray(prob)
    res_one = core_solve(
        ReducedPotentials(dense_u), counts, np.zeros(len(x)), np.zeros(len(counts)),
        tolerance=1e-13, max_iterations=1, overlap_threshold=1e-6,
        combine_identical_states=True, return_state_weights=False, backend="numpy", threads=1,
        warm_start=True,
    )
    assert res_one.diagnostics["newton_iterations"] == 1
    if not res_one.converged:
        assert res_one.diagnostics["polish_iterations"] == 1

    # In legacy mode, passing an initial guess that fails warm_steps (max_iterations=1)
    # and leaving residual >= tolerance exercises the polish counter in both modules.
    bad_init = np.array([0.0, 4.0, -4.0])
    for legacy_fn in (core_solve_mbar, analysis_solve_mbar):
        leg = legacy_fn(
            dense_u, counts, initial_free_energies=bad_init,
            tolerance=1e-15, max_iterations=2, method="legacy", return_state_weights=False,
        )
        assert leg.diagnostics["newton_iterations"] == 0
        if not leg.converged:
            assert leg.diagnostics["polish_iterations"] == 2


def test_cv_natoms_inference_and_builtin_trust_across_surface_and_periodic_cvs():
    """Surface, projection, periodic, and dihedral CVs infer exact atom counts and trust."""
    masses_5 = np.array([1.0, 12.0, 16.0, 195.0, 195.0])
    masses_1 = np.array([1.0])
    cell = np.diag([12.0, 12.0, 20.0])
    pbc_3d = (True, True, True)
    pbc_2d = (True, True, False)

    sh_5 = SurfaceHeight([0], masses_5, normal=(0, 0, 1), reference_atoms=[3, 4])
    sl_5 = SurfaceLateral([0, 1], masses_5, direction=(1, 0, 0), reference_atoms=[3, 4])
    sh_1 = SurfaceHeight([0], masses_1, normal=(0, 0, 1))
    lp_5 = LinearProjection(0, (0.0, 0.0, 1.0), masses_5, reference_atoms=[3, 4])
    fc_5 = FractionalCoordinate(0, 2, cell, pbc_2d, masses_5, reference_atoms=[3, 4])
    pd_4 = PeriodicDistance((1, 4), cell, pbc_3d)
    pbd_4 = PeriodicBondDifference(cell, pbc_3d, bonds=((0, 2), (2, 4)))
    pa_4 = PeriodicAngle((0, 2, 4), cell, pbc_3d)
    dih_4 = Dihedral((0, 1, 3, 4), cell=cell, pbc=pbc_3d)

    assert infer_cv_natoms(sh_5) == 5
    assert infer_cv_natoms(sl_5) == 5
    assert infer_cv_natoms(sh_1) == 1
    assert infer_cv_natoms(lp_5) == 5
    assert infer_cv_natoms(fc_5) == 5
    assert infer_cv_natoms(pd_4) == 5
    assert infer_cv_natoms(pbd_4) == 5
    assert infer_cv_natoms(pa_4) == 5
    assert infer_cv_natoms(dih_4) == 5

    for cv in (sh_5, sl_5, sh_1, lp_5, fc_5, pd_4, pbd_4, pa_4, dih_4):
        assert is_unmodified_builtin_cv(cv) is True
        assert _is_trusted_centroid_cv(cv) is True

    stack_const = CVStack([sh_5, sl_5, lp_5, fc_5, Cartesian(4, "z")])
    assert infer_cv_natoms(stack_const) == 5
    assert is_unmodified_builtin_cv(stack_const) is True
    assert _is_trusted_centroid_cv(stack_const) is True
    assert _is_constant_metric_centroid_cv(stack_const) is True

    stack_periodic = CVStack([pd_4, pa_4, dih_4])
    assert is_unmodified_builtin_cv(stack_periodic) is True
    assert _is_trusted_centroid_cv(stack_periodic) is True
    assert _is_constant_metric_centroid_cv(stack_periodic) is False

    # Instance method override on LinearProjection must invalidate trust and constant-metric cache.
    tampered_lp = LinearProjection(0, (1.0, 0.0, 0.0), masses_5)
    tampered_lp.centroid_value_gradient = lambda q: (0.0, np.zeros_like(q))
    assert is_unmodified_builtin_cv(tampered_lp) is False
    assert _is_trusted_centroid_cv(tampered_lp) is False
    assert _is_constant_metric_centroid_cv(tampered_lp) is False

    # Class-level monkeypatch on CVStack must also be rejected.
    orig_value = CVStack.value
    try:
        CVStack.value = lambda self, q: orig_value(self, q)
        assert is_unmodified_builtin_cv(CVStack([Distance((0, 1))])) is False
    finally:
        CVStack.value = orig_value

    # Custom CollectiveVariable / LinearProjection / SurfaceHeight subclasses must never
    # be trusted as unmodified built-in CVs or skip bead-uniformity checks.
    class _BrokenBeadSubclassCV(CollectiveVariable):
        def value_and_jacobian(self, q):
            jac = np.zeros((1,) + q.shape)
            jac[0, 0, 0, 0] = 1.0
            return CVResult(np.array([0.0]), jac)

    class _CustomProjectionSubclass(LinearProjection):
        def value_and_jacobian(self, q):
            jac = np.zeros((1,) + q.shape)
            jac[0, 0, 0, 0] = 1.0
            return CVResult(np.array([0.0]), jac)

    class _CustomSurfaceSubclass(SurfaceHeight):
        pass

    sub_cv = _BrokenBeadSubclassCV(estimator="centroid")
    sub_lp = _CustomProjectionSubclass(0, (1.0, 0.0, 0.0), masses_5)
    sub_sh = _CustomSurfaceSubclass([0], masses_5, normal=(0, 0, 1))
    for custom_cv in (sub_cv, sub_lp, sub_sh):
        assert is_unmodified_builtin_cv(custom_cv) is False
        assert _is_trusted_centroid_cv(custom_cv) is False
        assert _is_constant_metric_centroid_cv(custom_cv) is False

    from pyrpmd.sampling.ves import VESBias

    ves_bias = VESBias(sub_lp, beta=1.0, ranges=[[-2.0, 2.0]], orders=2)
    with pytest.raises(ValueError, match="identical on every bead"):
        ves_bias.energy_force(np.zeros((4, 5, 3)))


class _ZeroRandomGenerator:
    """Generator proxy returning exact 0.0 on random() while preserving bit_generator."""

    def __init__(self, inner: np.random.Generator):
        self._inner = inner

    @property
    def bit_generator(self):
        return self._inner.bit_generator

    def normal(self, *args, **kwargs):
        return self._inner.normal(*args, **kwargs)

    def random(self):
        return 0.0


def test_metropolis_zero_uniform_guard_in_steered_kc_and_mv_rpmd():
    """u == 0.0 in rng.random() never divides by zero under np.errstate(divide='raise')."""
    masses = np.array([1836.0])
    beta = 2.0
    nbeads = 4

    # 1. Non-FSAL SteeredMD equilibration step (stateful PES forces non-FSAL path).
    pot = _HarmonicPotential(masses, omega=0.2, stateful=True)
    dyn = Dynamics(pot, masses, beta=beta, nbeads=nbeads, dt=0.1, seed=7)
    cv = Cartesian(0, 0)
    bias = SteeredBias(cv, np.array([[0.0], [0.25], [0.5]]), stiffness=2.0)
    state = State(np.zeros((nbeads, 1, 3)), dyn.sample_momenta())
    smd = SteeredMD(dyn, state, bias, equilibration_steps=1, thermostat="langevin")
    assert smd._fsal_eligible() is False

    dyn.rng = _ZeroRandomGenerator(dyn.rng)
    with np.errstate(divide="raise", invalid="raise"):
        out_state = smd.step()
    assert out_state is smd.state
    assert smd.equilibrated == 1
    assert smd.equilibration_accepted == 1

    # 2. KCRPMDSampler.step() with u == 0.0
    diab = _TwoStateLinearCoupling()
    cal = KCCalibration(mean_gap_gradient=1.0, mean_inverse_coupling=12.5)
    kc_dyn = KCRPMDDynamics(
        diab, masses, beta=beta, nbeads=nbeads, dt=0.05, calibration=cal, a=0.5, b=5.0
    )
    kc_state = KCRPMDState(np.zeros((nbeads, 1, 3)), np.zeros((nbeads, 1, 3)), y=0.0)
    kc_sampler = KCRPMDSampler(kc_dyn, position_step=0.02, auxiliary_step=0.1, seed=11)
    kc_sampler.rng = _ZeroRandomGenerator(kc_sampler.rng)
    with np.errstate(divide="raise", invalid="raise"):
        assert kc_sampler.step(kc_state) is True
    assert kc_sampler.accepted == 1

    # 3. MVRPMDSampler.step() with u == 0.0
    mv_dyn = MVRPMDDynamics(diab, masses, beta=beta, nbeads=nbeads, dt=0.05, nstates=2)
    mv_state = MVRPMDState(
        np.full((nbeads, 1, 3), 0.1),
        np.zeros((nbeads, 1, 3)),
        mapping_q=np.full((nbeads, 2), 0.8),
        mapping_p=np.full((nbeads, 2), 0.3),
    )
    mv_sampler = MVRPMDSampler(mv_dyn, position_step=0.01, mapping_step=0.02, seed=13)
    mv_sampler.rng = _ZeroRandomGenerator(mv_sampler.rng)
    with np.errstate(divide="raise", invalid="raise"):
        assert mv_sampler.step(mv_state) is True
    assert mv_sampler.accepted == 1


def test_constants_units_cayley_symplecticity_and_quantum_harmonic_virial():
    """Verify CODATA 2018 unit identities, Cayley symplecticity, and finite-P QHO energy."""
    from scipy.constants import hbar, k as kb_si

    # Exact atomic-unit consistency relations
    assert math.isclose(
        constants.HARTREE_J * constants.ATOMIC_TIME_S, hbar, rel_tol=1e-12
    )
    assert math.isclose(
        constants.KB_AU * constants.HARTREE_J, kb_si, rel_tol=1e-15
    )
    assert math.isclose(
        (constants.BOHR_M**3) * 1e6 / constants.ATOMIC_TIME_S,
        constants.AU_RATE_TO_CM3_S,
        rel_tol=1e-15,
    )
    assert math.isclose(parse_quantity("1.0 fs", "time"), constants.FS_TO_AU, rel_tol=1e-15)
    assert math.isclose(parse_quantity("1.0 eV", "energy"), constants.EV_TO_AU, rel_tol=1e-15)

    # Cayley BCOCB half-step squared equals full Cayley BCB free step to machine precision
    masses = np.array([1000.0, 2000.0])
    beta = 8.0
    nbeads = 8
    dt = 0.35
    rng = np.random.default_rng(42)
    q0 = rng.normal(size=(nbeads, 2, 3))
    p0 = rng.normal(size=(nbeads, 2, 3)) * 30.0
    has_native = _has_module("pyrpmd._native")
    for native in ((False, True) if has_native else (False,)):
        integ = CayleyIntegrator(masses, beta, nbeads, dt, native=native, scheme="cayley-bcb")
        q_full, p_full = q0.copy(), p0.copy()
        integ.free_step(q_full, p_full)
        q_half, p_half = q0.copy(), p0.copy()
        integ.half_step(q_half, p_half)
        integ.half_step(q_half, p_half)
        np.testing.assert_allclose(q_half, q_full, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(p_half, p_full, rtol=1e-13, atol=1e-13)

    # Exact normal-mode-bab preserves free-ring energy identically
    integ_nm = CayleyIntegrator(masses, beta, nbeads, dt, native=has_native, scheme="normal-mode-bab")
    dq0 = q0 - np.roll(q0, -1, axis=0)
    e0 = np.sum(p0**2 / (2 * masses[None, :, None])) + 0.5 * (nbeads / beta) ** 2 * np.sum(
        masses[None, :, None] * dq0**2
    )
    q_nm, p_nm = q0.copy(), p0.copy()
    integ_nm.free_step(q_nm, p_nm)
    dq1 = q_nm - np.roll(q_nm, -1, axis=0)
    e1 = np.sum(p_nm**2 / (2 * masses[None, :, None])) + 0.5 * (nbeads / beta) ** 2 * np.sum(
        masses[None, :, None] * dq1**2
    )
    assert math.isclose(float(e0), float(e1), rel_tol=1e-14)

    # Exact finite-P 3D harmonic oscillator quantum energy from independent normal-mode sampling:
    # <E>_P = 3 * sum_{k=0}^{P-1} omega^2 / (beta * (omega^2 + omega_k^2))
    from pyrpmd.nonadiabatic.nonadiabatic_sampling import sample_harmonic_ring

    m1 = np.array([1.0])
    omega = 0.8
    beta_ho = 4.0
    p_ho = 8
    states = sample_harmonic_ring(
        m1, beta_ho, p_ho, [omega, omega, omega], coordinates=[0, 1, 2], count=4000, seed=99
    )
    pot_ho = _HarmonicPotential(m1, omega)
    paths = np.stack([st.q for st in states])
    temp_k = 1.0 / (constants.KB_AU * beta_ho)
    prim_action = PathIntegralAction(pot_ho, m1, temp_k, method="primitive")
    prim_energy = float(np.mean(prim_action.evaluate_batch(paths)["energy_estimator"]))
    # Centroid-virial energy estimator: 3/(2*beta) - (1/(2*P))<sum_j (q_j - q_bar).F_j> + <V>
    flat_res = pot_ho.evaluate(paths.reshape(-1, 1, 3))
    forces = flat_res.forces.reshape(paths.shape)
    pe = float(np.mean(flat_res.energy))
    q_bar = paths.mean(axis=1, keepdims=True)
    cv_ke = 1.5 / beta_ho - 0.5 * float(np.mean(np.sum((paths - q_bar) * forces, axis=(2, 3))))
    k_idx = np.arange(p_ho)
    omega_k = 2.0 * (p_ho / beta_ho) * np.sin(np.pi * k_idx / p_ho)
    exact_total = 3.0 * float(np.sum((omega**2) / (beta_ho * (omega**2 + omega_k**2))))
    assert abs((cv_ke + pe) - exact_total) < 0.025
    assert abs(prim_energy - exact_total) < 0.04


def test_nonadiabatic_mapping_flow_conservation_and_spin_mapping_trace():
    """Verify exact MInt flow backend parity, NRPMD energy conservation, and spin-mapping radii."""
    rng = np.random.default_rng(314159)
    z0 = rng.normal(size=(3, 4, 3)) + 1j * rng.normal(size=(3, 4, 3))
    raw_v = rng.normal(size=(3, 4, 3, 3)) + 1j * rng.normal(size=(3, 4, 3, 3))
    v = 0.5 * (raw_v + raw_v.swapaxes(-1, -2).conj())
    raw_g = rng.normal(size=(3, 4, 3, 3, 2, 3)) + 1j * rng.normal(size=(3, 4, 3, 3, 2, 3))
    g = 0.5 * (raw_g + raw_g.swapaxes(2, 3).conj())

    z_np, dp_np = electronic_mapping_flow(z0, v, g, 0.05, gamma=0.73, backend="numpy")
    has_elec_native = _has_module("pyrpmd._electronic")
    if has_elec_native:
        z_nat, dp_nat = electronic_mapping_flow(z0, v, g, 0.05, gamma=0.73, backend="native")
        np.testing.assert_allclose(z_nat, z_np, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(dp_nat, dp_np, rtol=1e-13, atol=1e-13)
    if _has_module("torch"):
        z_th, dp_th = electronic_mapping_flow(z0, v, g, 0.05, gamma=0.73, backend="torch")
        np.testing.assert_allclose(z_th, z_np, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(dp_th, dp_np, rtol=1e-13, atol=1e-13)
    # Unitary electronic propagation preserves |z|^2 on every bead
    np.testing.assert_allclose(np.sum(np.abs(z_np) ** 2, axis=-1), np.sum(np.abs(z0) ** 2, axis=-1))

    # NRPMD & SpinMapping Wigner dynamics conserve their respective mapping Hamiltonians
    diab = _TwoStateLinearCoupling()
    masses = np.array([200.0])
    nuc = State(np.full((4, 1, 3), 0.15), np.full((4, 1, 3), -1.2))
    nrpmd = NRPMDDynamics(
        diab,
        masses,
        beta=3.0,
        nbeads=4,
        dt=0.02,
        nstates=2,
        electronic_backend="native" if has_elec_native else "numpy",
    )
    n_state = NRPMDState.from_nuclear(nuc, nstates=2, initial_state=0, rng=5)
    e_start = nrpmd.energy(n_state)
    for _ in range(25):
        nrpmd.step(n_state)
    assert abs(nrpmd.energy(n_state) - e_start) < 2e-5

    # Two-state Stratonovich-Weyl W-spin radius r_W = sqrt(3)/2 and gamma_W = sqrt(3) - 1
    assert math.isclose(W_RADIUS, math.sqrt(3.0) / 2.0, rel_tol=1e-15)
    sm_dyn = SMNRPMDDynamics(diab, masses, beta=3.0, nbeads=4, dt=0.02, nstates=2)
    sm_state = SMNRPMDState.from_nuclear(nuc, initial_state=0, rng=9)
    sm_e0 = sm_dyn.energy(sm_state)
    for _ in range(25):
        sm_dyn.step(sm_state)
    assert abs(sm_dyn.energy(sm_state) - sm_e0) < 2e-5
