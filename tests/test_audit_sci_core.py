"""Scientific audit regression tests for MBAR diagnostics, rate-PMF support, and log-domain FES/QTST."""

from __future__ import annotations

import pickle
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from scipy.special import log_ndtr, ndtr

from pyrpmd.analysis import mbar as analysis_mbar
from pyrpmd.analysis.fes import mbar_rate_pmf, reconstruct_fes, solve_mbar
from pyrpmd.analysis.frozen_bias import frozen_bias_fes, weighted_histogram
from pyrpmd.analysis.surface import surface_rate_pmf
from pyrpmd.core import mbar_core


def test_mbar_solver_iteration_diagnostics_auto_and_legacy():
    """Damped-Newton and fixed-point polish loops report actual executed iteration counts."""
    rng = np.random.default_rng(20261225)
    centers = np.linspace(-1.0, 1.0, 5)
    stiffness = 6.0
    beta = 1.5
    counts = np.full(len(centers), 160)
    x = np.concatenate([
        rng.normal(c, 1.0 / np.sqrt(beta * stiffness), n)
        for c, n in zip(centers, counts)
    ])
    u = 0.5 * beta * stiffness * (x[None, :] - centers[:, None]) ** 2

    fit_auto = solve_mbar(u, counts, tolerance=1e-11, backend="numpy", return_state_weights=False)
    assert fit_auto.converged
    assert fit_auto.diagnostics["method"] == "damped_newton"
    assert fit_auto.diagnostics["newton_iterations"] >= 1
    assert fit_auto.diagnostics["polish_iterations"] == 0

    # Exact warm start already below tolerance performs zero Newton or polish updates.
    fit_exact_warm = solve_mbar(
        u,
        counts,
        tolerance=1e-9,
        initial_free_energies=fit_auto.free_energies,
        backend="numpy",
        return_state_weights=False,
    )
    assert fit_exact_warm.converged
    assert fit_exact_warm.diagnostics["newton_iterations"] == 0
    assert fit_exact_warm.diagnostics["polish_iterations"] == 0

    # Exercise post-L-BFGS fixed-point polish across all three solver paths:
    # (1) mbar_core.solve fallback, (2) mbar_core.solve_mbar(legacy), (3) analysis.mbar.solve_mbar(legacy).
    near_solution = fit_auto.free_energies[1:] + 1e-4

    def partial_lbfgs(*_args, **_kwargs):
        return SimpleNamespace(x=near_solution.copy(), nit=2)

    with (
        patch("scipy.linalg.cho_factor", side_effect=np.linalg.LinAlgError("force fallback")),
        patch("numpy.linalg.solve", side_effect=np.linalg.LinAlgError("force fallback")),
        patch.object(mbar_core, "minimize", side_effect=partial_lbfgs),
    ):
        fit_fallback = solve_mbar(
            u, counts, tolerance=1e-10, backend="numpy", return_state_weights=False
        )
    assert fit_fallback.converged
    assert fit_fallback.diagnostics["method"] == "lbfgs_fixed_point"
    assert fit_fallback.diagnostics["newton_iterations"] == 0
    assert fit_fallback.diagnostics["lbfgs_iterations"] == 2
    assert fit_fallback.diagnostics["polish_iterations"] >= 1

    # Stiff 8-window problem so 200 warm steps do not reach 1e-10 before L-BFGS + polish.
    stiff_centers = np.linspace(-1.4, 1.4, 8)
    stiff_x = np.concatenate([
        rng.normal(c, 1.0 / np.sqrt(beta * 18.0), 120) for c in stiff_centers
    ])
    stiff_u = 0.5 * beta * 18.0 * (stiff_x[None, :] - stiff_centers[:, None]) ** 2
    stiff_counts = np.full(len(stiff_centers), 120)
    stiff_ref = solve_mbar(
        stiff_u, stiff_counts, tolerance=1e-11, backend="numpy", return_state_weights=False
    )
    partial_stiff = lambda *_a, **_kw: SimpleNamespace(
        x=stiff_ref.free_energies[1:] + 1e-4, nit=3
    )

    for module in (mbar_core, analysis_mbar):
        with patch.object(module, "minimize", side_effect=partial_stiff):
            fit_legacy = module.solve_mbar(
                stiff_u,
                stiff_counts,
                method="legacy",
                tolerance=1e-10,
                return_state_weights=False,
            )
        assert fit_legacy.converged
        assert fit_legacy.diagnostics["lbfgs_iterations"] == 3
        assert fit_legacy.diagnostics["polish_iterations"] >= 1

    # Downstream mbar_rate_pmf solver provenance retains nonzero Newton iteration counts.
    streams = np.split(x, np.cumsum(counts)[:-1])
    rate_report = mbar_rate_pmf(
        streams,
        centers,
        stiffness,
        beta,
        reference=-0.8,
        xi_star=0.8,
        bins=np.linspace(-1.4, 1.4, 15),
        bootstrap=2,
        seed=11,
        min_count=1,
        min_weight_ess=None,
        min_endpoint_ess=None,
        max_center_displacement_sigma=None,
        solver_options={"backend": "numpy"},
    )
    assert rate_report["ready"]
    assert rate_report["solver"]["details"]["newton_iterations"] >= 1
    assert all(
        draw["solver_execution"]["newton_iterations"] >= 1
        for draw in rate_report["bootstrap"]["draws"]
    )


def test_rate_pmf_right_edge_endpoint_support_includes_closed_upper_boundary():
    """endpoint_details includes x == edges[-1] on the final bin, matching np.histogram and weight_diagnostics."""
    # Stream 0 populates interior of final bin [0.8, 1.0]; stream 1 contributes on the upper edge x == 1.0.
    s0 = np.array([0.10, 0.12, 0.30, 0.50, 0.70, 0.85, 0.90, 0.95])
    s1 = np.array([0.15, 0.35, 0.55, 0.75, 1.00, 1.00, 1.00, 1.00])
    edges = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])

    report = mbar_rate_pmf(
        [s0, s1],
        [0.5, 0.5],
        1e-12,
        1.0,
        bins=edges,
        reference=0.1,
        xi_star=0.9,
        bootstrap=0,
        min_count=1,
        min_weight_ess=None,
        min_endpoint_ess=None,
        max_center_displacement_sigma=None,
    )
    assert report["ready"]
    ts_bin_support = report["support"]["dividing_surface"]["bins"][0]
    ts_bin_weights = report["weight_diagnostics"]["endpoints"]["dividing_surface"]["bins"][0]

    assert ts_bin_support["bin"] == 4
    assert ts_bin_support["raw_count"] == 7
    assert ts_bin_weights["raw_count"] == 7
    assert ts_bin_support["contributing_streams"] == 2
    assert ts_bin_support["weighted_effective_samples_without_time_correction"] == pytest.approx(
        ts_bin_weights["kish_ess"], rel=1e-12
    )
    assert ts_bin_support["weighted_effective_samples_without_time_correction"] == pytest.approx(
        7.0, rel=1e-10
    )


def test_frozen_bias_weighted_histogram_and_fes_resist_cryogenic_exp_underflow():
    """Frozen-bias PMF remains finite and accurate when beta * Delta V > 745 underflows float64 exp."""
    beta = 1000.0
    stiffness = 2.0  # Corner (1.0, 1.0) has beta * U = 2000 > 745 (float64 exp underflow).
    # Exact stationary distribution under ideal frozen bias V_bias(x, y) = -U(x, y) is uniform.
    grid_1d = (np.arange(220) + 0.5) / 220.0 * 1.1
    xx, yy = np.meshgrid(grid_1d, grid_1d, indexing="ij")
    pts_2d = np.column_stack([xx.ravel(), yy.ravel()])
    potential_2d = 0.5 * stiffness * (pts_2d[:, 0] ** 2 + pts_2d[:, 1] ** 2)
    bias_2d = -potential_2d
    log_weights = beta * bias_2d

    # Confirm linear normalized weights underflow to exact zero in the high-barrier cells.
    shifted_exp = np.exp(log_weights - log_weights.max())
    assert np.any(shifted_exp == 0.0)

    edges_2d = [np.linspace(0.0, 1.1, 6), np.linspace(0.0, 1.1, 6)]
    free_2d, ess = weighted_histogram(pts_2d, log_weights, edges_2d, beta)
    free_2d_shifted, ess_shifted = weighted_histogram(pts_2d, log_weights - 2500.0, edges_2d, beta)
    assert np.isfinite(free_2d).all()
    assert ess > 1.0
    np.testing.assert_allclose(free_2d_shifted, free_2d, rtol=0.0, atol=1e-12)
    assert ess_shifted == pytest.approx(ess, rel=1e-11)

    # Analytical cell-integrated free energy via log_ndtr (exact at beta = 1000).
    e = edges_2d[0]
    sigma = 1.0 / np.sqrt(beta * stiffness)

    def log_gauss_interval(lo, hi):
        a = log_ndtr(-lo / sigma)
        b = log_ndtr(-hi / sigma)
        return 0.5 * np.log(2.0 * np.pi) + np.log(sigma) + a + np.log1p(-np.exp(b - a))

    log_1d = np.array([
        log_gauss_interval(lo, hi) - np.log(hi - lo) for lo, hi in zip(e[:-1], e[1:])
    ])
    exact_2d = -(log_1d[:, None] + log_1d[None, :]) / beta
    np.testing.assert_allclose(
        free_2d - free_2d[0, 0], exact_2d - exact_2d[0, 0], atol=6e-3, rtol=0.0
    )

    # Full frozen_bias_fes pipeline preserves all high-barrier cells unmasked.
    n = len(pts_2d)
    stream = {
        "samples": pts_2d,
        "sample_steps": np.arange(10, 10 + n, dtype=int),
        "sample_bias": bias_2d,
    }
    fes_out = frozen_bias_fes(
        [stream],
        beta,
        bins=[5, 5],
        ranges=[[0.0, 1.1], [0.0, 1.1]],
        periods=[None, None],
        widths=[0.1, 0.1],
        equilibration_steps=2,
        freeze_after_steps=5,
        min_count=1,
    )
    assert not fes_out["mask"].any()
    assert np.isfinite(fes_out["free_energy"]).all()
    np.testing.assert_allclose(
        fes_out["free_energy"], exact_2d - exact_2d[0, 0], atol=6e-3, rtol=0.0
    )


def test_reconstruct_fes_and_surface_rate_pmf_resist_cryogenic_mbar_underflow():
    """MBAR reconstruct_fes (ND) and surface_rate_pmf (direct & reused) work past exp(-745) underflow."""
    beta = 1000.0
    physical_k = 2.0  # At x = 0.925, beta * F = 1000 * 0.925^2 = 855.625 > 745.
    umbrella_k = 8.0  # Window sigma = 1/sqrt(1000*(2+8)) = 0.01; 41 windows have spacing 0.025 = 2.5 sigma.
    centers_1d = np.linspace(0.0, 1.25, 51)
    rng = np.random.default_rng(9025)
    eff_k = physical_k + umbrella_k
    sigma = 1.0 / np.sqrt(beta * eff_k)

    samples_1d = [
        rng.normal(c * umbrella_k / eff_k, sigma, size=(400, 1))
        for c in centers_1d
    ]
    edges_1d = np.linspace(0.0, 1.0, 26)

    fes_1d = reconstruct_fes(
        samples_1d,
        centers_1d[:, None],
        [[umbrella_k]],
        beta,
        bins=[edges_1d],
        bootstrap=4,
        seed=33,
        min_count=5,
        return_reweighting=True,
        solver_options={"backend": "numpy"},
    )
    assert fes_1d["connected"]
    # Confirm linear MBAR weights genuinely underflowed to 0.0 in the high-energy windows.
    assert np.any(fes_1d["weights"] == 0.0)
    assert not fes_1d["mask"].any()
    assert np.isfinite(fes_1d["free_energy"]).all()
    assert np.isfinite(fes_1d["standard_error"]).all()

    phys_sigma = 1.0 / np.sqrt(beta * physical_k)
    exact_log_1d = np.array([
        0.5 * np.log(2.0 * np.pi)
        + np.log(phys_sigma)
        + log_ndtr(-lo / phys_sigma)
        + np.log1p(-np.exp(log_ndtr(-hi / phys_sigma) - log_ndtr(-lo / phys_sigma)))
        - np.log(hi - lo)
        for lo, hi in zip(edges_1d[:-1], edges_1d[1:])
    ])
    expected_1d = -exact_log_1d / beta
    expected_1d -= expected_1d.min()
    np.testing.assert_allclose(fes_1d["free_energy"], expected_1d, atol=0.008, rtol=0.01)

    # surface_rate_pmf at dividing_surface = 0.92 (beta * F = 846.4 > 745):
    # both direct solve and pickled UmbrellaReweighting reuse succeed and match analytically.
    fes_1d_auto = reconstruct_fes(
        samples_1d,
        centers_1d[:, None],
        [[umbrella_k]],
        beta,
        bins=[edges_1d],
        min_count=5,
        return_reweighting=True,
    )
    surface_kwargs = dict(
        basin=(0.02, 0.30),
        dividing_surface=0.92,
        mass_metric=0.5,
        bins=edges_1d,
        min_count=5,
        bootstrap=4,
        seed=77,
    )
    direct = surface_rate_pmf(
        samples_1d, centers_1d[:, None], umbrella_k, beta, **surface_kwargs
    )
    reused_auto = surface_rate_pmf(
        samples_1d,
        centers_1d[:, None],
        umbrella_k,
        beta,
        reweighting=pickle.loads(pickle.dumps(fes_1d_auto["_reweighting"])),
        **surface_kwargs,
    )
    reused_numpy = surface_rate_pmf(
        samples_1d,
        centers_1d[:, None],
        umbrella_k,
        beta,
        reweighting=pickle.loads(pickle.dumps(fes_1d["_reweighting"])),
        **surface_kwargs,
    )
    assert direct["ready"] and reused_auto["ready"] and reused_numpy["ready"]
    assert direct["log_k_qtst_au"] == pytest.approx(
        reused_auto["log_k_qtst_au"], rel=0.0, abs=1e-12
    )
    assert direct["log_k_qtst_au"] == pytest.approx(
        reused_numpy["log_k_qtst_au"], rel=1e-11, abs=1e-8
    )

    # Analytical log(k_QTST) = 0.5*log(g/(2*pi*beta)) - beta*F(xi*) - log(int_basin exp(-beta*F(x)) dx)
    xi_star = 0.92
    basin_lo, basin_hi = 0.02, 0.30
    basin_integral = (
        np.sqrt(2.0 * np.pi)
        * phys_sigma
        * (ndtr(basin_hi / phys_sigma) - ndtr(basin_lo / phys_sigma))
    )
    exact_log_k_au = (
        0.5 * np.log(0.5 / (2.0 * np.pi * beta))
        - beta * 0.5 * physical_k * xi_star**2
        - np.log(basin_integral)
    )
    assert direct["log_k_qtst_au"] == pytest.approx(exact_log_k_au, rel=0.05)
