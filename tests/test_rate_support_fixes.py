"""Regression tests for P0 #1 (evaluated-domain weight ESS & log-domain binned ESS)
and P1 #4 (precision-aligned block-bootstrap support for rate.auto).
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import cumulative_trapezoid

from pyrpmd.analysis.fes import mbar_rate_pmf
from pyrpmd.analysis.fes_statistics import _bootstrap_block_plan
from pyrpmd.analysis.rate_pmf import mbar_rate_pmf as raw_mbar_rate_pmf
from pyrpmd.analysis.rate_support import (
    kish_ess,
    log_binned_kish_ess,
    weight_diagnostics,
)
from pyrpmd.workflows.rate_pmf import _auto_rate_min_blocks, _ui_rate_pmf


def test_log_binned_kish_ess_resists_float64_underflow_1d_and_2d():
    """Log-domain binned Kish ESS is shift-invariant even below float64 exp(-745) underflow."""
    rng = np.random.default_rng(1234)
    x = rng.uniform(0.0, 1.0, 2000)
    # Include exact right-edge inclusive points and out-of-range points
    x[:5] = 1.0
    x[5:10] = -0.2
    x[10:15] = 1.3
    lw = rng.normal(0.0, 1.5, 2000)
    g = rng.uniform(1.0, 8.0, 2000)
    edges_1d = np.linspace(0.0, 1.0, 11)

    # Normal range vs linear reference
    w = np.exp(lw)
    mass, _ = np.histogram(x, bins=edges_1d, weights=w)
    var, _ = np.histogram(x, bins=edges_1d, weights=(w**2) * g)
    ref_1d = np.divide(mass**2, var, out=np.zeros_like(mass), where=var > 0)

    got_1d = log_binned_kish_ess(x, lw, edges_1d, frame_inefficiency=g)
    np.testing.assert_allclose(got_1d, ref_1d, rtol=1e-12, atol=1e-12)

    # Shift all interior weights by -1200 log units -> linear w**2 underflows to 0.0 everywhere
    lw_shifted = lw - 1200.0
    assert np.all(np.exp(lw_shifted) ** 2 == 0.0)
    got_shifted = log_binned_kish_ess(x, lw_shifted, [edges_1d], frame_inefficiency=g)
    np.testing.assert_allclose(got_shifted, ref_1d, rtol=1e-12, atol=1e-12)
    assert np.all(np.isfinite(got_shifted)) and np.all(got_shifted > 1.0)

    # NaN coordinates are ignored cleanly without affecting finite bins
    x_nan = np.concatenate([x, [np.nan, np.inf, -np.inf]])
    lw_nan = np.concatenate([lw_shifted, [0.0, 0.0, 0.0]])
    g_nan = np.concatenate([g, [1.0, 1.0, 1.0]])
    got_nan = log_binned_kish_ess(x_nan, lw_nan, edges_1d, frame_inefficiency=g_nan)
    np.testing.assert_allclose(got_nan, ref_1d, rtol=1e-12, atol=1e-12)

    # 2D grid with extreme shift and empty cells
    pts_2d = np.column_stack([rng.uniform(0.0, 1.0, 800), rng.uniform(0.0, 1.0, 800)])
    pts_2d[0] = [1.0, 1.0]
    lw_2d = rng.normal(-900.0, 1.0, 800)
    g_2d = rng.uniform(1.0, 4.0, 800)
    e2 = [np.linspace(0.0, 1.0, 5), np.linspace(0.0, 1.0, 4)]
    got_2d = log_binned_kish_ess(pts_2d, lw_2d, e2, frame_inefficiency=g_2d)
    ref_2d = log_binned_kish_ess(pts_2d, lw_2d + 900.0, e2, frame_inefficiency=g_2d)
    assert got_2d.shape == (4, 3)
    np.testing.assert_allclose(got_2d, ref_2d, rtol=1e-12, atol=1e-12)

    # Without frame_inefficiency matches per-bin kish_ess directly
    got_uncorr = log_binned_kish_ess(x, lw_shifted, edges_1d)
    for b in range(10):
        sel = (x >= edges_1d[b]) & ((x < edges_1d[b + 1]) | ((b == 9) & (x == edges_1d[-1])))
        assert got_uncorr[b] == pytest.approx(kish_ess(lw_shifted[sel]), rel=1e-12)


def test_stiff_barrier_upper_edge_excursion_does_not_falsely_fail_weight_ess():
    """H+CH4 500 K-like stiff upper edge windows collapse global ESS but keep a healthy PMF."""
    beta = 631.5  # ~500 K in 1/Eh
    barrier_eh = 0.029  # ~18.2 kcal/mol
    # Realistic AUS window schedule: moderate spacing/stiffness on reactant side,
    # refined spacing with stiff springs (K=35 Eh) across the steep barrier/product shoulder.
    reactant_centers = np.linspace(-0.05, 0.80, 18)
    barrier_centers = np.linspace(0.82, 1.10, 19)
    centers = np.concatenate([reactant_centers, barrier_centers])
    stiffness = np.concatenate([
        np.full(len(reactant_centers), 2.5),
        np.full(len(barrier_centers), 35.0),
    ])
    grid = np.linspace(-0.20, 1.35, 30001)
    # Smooth barrier peaking at xi=1.0, then steep exothermic drop into products past xi=1.0
    physical = np.where(
        grid < 0.0,
        0.02 * grid**2,
        np.where(
            grid <= 1.0,
            barrier_eh * (3.0 * grid**2 - 2.0 * grid**3),
            barrier_eh - 0.12 * (grid - 1.0) ** 2,
        ),
    )
    rng = np.random.default_rng(202605)
    samples = []
    for c, k in zip(centers, stiffness):
        log_d = -beta * (physical + 0.5 * k * (grid - c) ** 2)
        log_d -= log_d.max()
        dens = np.exp(log_d)
        cdf = cumulative_trapezoid(dens, grid, initial=0.0)
        cdf /= cdf[-1]
        samples.append(np.interp(rng.random(1000), cdf, grid))
    # Inject a realistic thermal tail excursion past the last stiff umbrella center c=1.10
    # (~8.9 sigma in the outer window, strictly outside search_range=[0.0, 1.05]).
    samples[-1][0] = 1.16

    result = mbar_rate_pmf(
        samples,
        centers,
        stiffness,
        beta,
        reference=0.0,
        search_range=(0.0, 1.05),
        bins=120,
        ranges=(-0.10, 1.15),
        bootstrap=8,
        seed=71,
        min_count=2,
    )
    weights = result["weight_diagnostics"]
    assert weights["global_kish_ess"] < 2.0
    assert weights["evaluated_domain_kish_ess"] > 20.0
    assert weights["path_minimum_bin_kish_ess"] > 5.0
    assert weights["dominant_frame"]["in_evaluated_domain"] is False
    assert weights["dominant_frame"]["outside_umbrella_centers"] is True
    assert result["ready"] is True, result["status"]
    assert abs(result["free_energy_barrier_hartree"] - barrier_eh) < 2e-3
    gate = {g["name"]: g for g in result["gates"]}["global_weight_ess"]
    assert gate["passed"] is True
    assert gate["scope"] == "evaluated_domain"
    assert gate["global_value"] == pytest.approx(weights["global_kish_ess"])
    assert any("outer-tail frames outside the evaluated PMF domain" in w for w in result["warnings"])


def test_genuine_in_domain_weight_collapse_still_rejected_for_auto_search():
    """A single dominant frame inside search_range still triggers weight_ess_collapse."""
    rng = np.random.default_rng(42)
    centers = np.linspace(-0.05, 1.10, 12)
    stiffness = np.full(len(centers), 4.0)
    beta = 100.0
    samples = [rng.normal(c, 1.0 / np.sqrt(beta * 4.0), 400) for c in centers]
    x_all = np.concatenate(samples)
    in_search = np.flatnonzero((x_all >= 0.4) & (x_all <= 0.6))
    assert len(in_search)

    from pyrpmd.analysis.mbar import solve_mbar

    def bad_interior_solver(*args, **kwargs):
        fit = solve_mbar(*args, **kwargs)
        lw = fit.log_weights.copy()
        lw[int(in_search[0])] = float(lw.max()) + 100.0
        lw -= np.logaddexp.reduce(lw)
        fit.log_weights = lw
        fit.weights = np.exp(lw)
        return fit

    result = raw_mbar_rate_pmf(
        samples,
        centers,
        stiffness,
        beta,
        reference=0.0,
        search_range=(0.0, 1.05),
        bins=60,
        ranges=(-0.10, 1.15),
        bootstrap=0,
        min_count=1,
        _solve_mbar=bad_interior_solver,
    )
    assert result["ready"] is False
    assert result["status"] == "weight_ess_collapse"
    assert result["free_energy_barrier_hartree"] is None
    assert np.isfinite(result["diagnostic_free_energy_barrier_hartree"])
    assert result["weight_diagnostics"]["evaluated_domain_kish_ess"] == pytest.approx(1.0)
    assert result["weight_diagnostics"]["dominant_frame"]["in_evaluated_domain"] is True
    gate = {g["name"]: g for g in result["gates"]}["global_weight_ess"]
    assert gate["passed"] is False and gate["scope"] == "evaluated_domain"


def test_bootstrap_block_plan_min_blocks_and_validation():
    """_bootstrap_block_plan keeps default min_blocks=20 and supports configurable min_blocks."""
    # Cl+HBr-like profile: 56 fast streams (ESS=1500) + 2 slow entrance streams (ESS=80 -> 16 blocks)
    counts = np.full(58, 4000, dtype=int)
    gs = np.full(58, 2.5)
    gs[:2] = 50.0  # block=250 -> 16 blocks/stream, ESS=80

    default_plan = _bootstrap_block_plan(counts, gs)
    assert default_plan["min_blocks"] == 20
    assert default_plan["status"] == "limited_blocks"

    auto_plan = _bootstrap_block_plan(counts, gs, min_blocks=4)
    assert auto_plan["min_blocks"] == 4
    assert auto_plan["status"] == "finite_block_estimate"
    assert auto_plan["warnings"] == []

    # Tight preset (min_blocks=10 -> ESS>=50) also passes at ESS=80 (16 blocks)
    tight_plan = _bootstrap_block_plan(counts, gs, min_blocks=10)
    assert tight_plan["status"] == "finite_block_estimate"

    # Truly under-sampled stream (ESS=15 -> 3 blocks) still fails min_blocks=4
    gs_short = gs.copy()
    gs_short[0] = 4000.0 / 15.0
    short_plan = _bootstrap_block_plan(counts, gs_short, min_blocks=4)
    assert short_plan["status"] == "limited_blocks"
    assert "fewer than 4 blocks" in short_plan["warnings"][0]

    # Capped stream (5*g > N//2) always stays limited_blocks even with min_blocks=2
    capped_plan = _bootstrap_block_plan(np.array([100]), np.array([25.0]), min_blocks=2)
    assert capped_plan["block_length_capped"][0]
    assert capped_plan["status"] == "limited_blocks"

    # Unavailable stream (g >= N or N < 4) stays unavailable regardless of min_blocks
    unavail_plan = _bootstrap_block_plan(np.array([100]), np.array([100.0]), min_blocks=4)
    assert unavail_plan["status"] == "unavailable"

    for bad in (0, 1, -2, True, 4.5):
        with pytest.raises(ValueError, match="min_blocks"):
            _bootstrap_block_plan(counts, gs, min_blocks=bad)


def test_auto_rate_min_blocks_and_mbar_ui_bootstrap_deferral_alignment():
    """rate.auto aligns bootstrap block deferral with precision/ESS instead of hardcoded ESS>=100."""
    assert _auto_rate_min_blocks({}) is False
    assert _auto_rate_min_blocks({"rate": {"auto": False}}) is False
    assert _auto_rate_min_blocks({"rate": {"auto": {"precision": "loose"}}}) == 4
    assert _auto_rate_min_blocks({"rate": {"auto": {"precision": "normal"}}}) == 4
    assert _auto_rate_min_blocks({"rate": {"auto": {"precision": "tight"}}}) == 10
    assert _auto_rate_min_blocks({
        "rate": {"auto": {"precision": "normal"}},
        "adaptive_umbrella": {"min_effective_samples": 100.0},
    }) == 20
    assert _auto_rate_min_blocks({
        "rate": {"auto": {"precision": "loose"}},
        "adaptive_umbrella": {"min_effective_samples": 10.0},
    }) == 4

    # Construct correlated streams with ESS ~ 45-60 (9-12 blocks of 5*g: <20 legacy, >=4 auto)
    rng = np.random.default_rng(707)
    centers = np.array([0.0, 0.5, 1.0])
    phi = 0.88  # g ~ (1+0.88)/(1-0.88) ~ 15.7; for n=800 -> ESS ~ 50, blocks ~ 10
    innov = np.sqrt(1.0 - phi**2)
    samples = []
    for c in centers:
        z = np.empty(800)
        eps = rng.standard_normal(800)
        z[0] = eps[0]
        for i in range(1, 800):
            z[i] = phi * z[i - 1] + innov * eps[i]
        samples.append(c + 0.16 * z)

    common = dict(
        centers=centers,
        stiffness=np.full(3, 12.0),
        beta=1.0,
        bins=np.linspace(-0.4, 1.4, 16),
        reference=0.0,
        xi_star=1.0,
        bootstrap=6,
        seed=19,
        min_count=1,
        min_weight_ess=None,
        min_endpoint_ess=None,
        max_center_displacement_sigma=None,
    )

    # Legacy boolean require_block_support=True still requires 20 blocks (ESS>=100) and defers
    strict_res = mbar_rate_pmf(samples, require_block_support=True, **common)
    assert strict_res["bootstrap"]["block_plan"]["status"] == "limited_blocks"
    assert strict_res["bootstrap"]["attempted"] == 0
    assert strict_res["bootstrap"]["skipped_reason"] == "insufficient_correlated_blocks"

    # Precision-aligned require_block_support=4 runs all bootstrap draws cleanly
    aligned_res = mbar_rate_pmf(samples, require_block_support=4, **common)
    assert aligned_res["bootstrap"]["block_plan"]["status"] == "finite_block_estimate"
    assert aligned_res["bootstrap"]["block_plan"]["min_blocks"] == 4
    assert aligned_res["bootstrap"]["attempted"] == 6
    assert aligned_res["bootstrap"]["valid"] == 6
    assert aligned_res["barrier_uncertainty"]["available"] is True
    assert aligned_res["barrier_uncertainty"]["reasons"] == []

    # Invalid require_block_support values rejected cleanly
    for bad in (0, 1, -3, 2.5, "auto"):
        with pytest.raises(ValueError, match="require_block_support"):
            mbar_rate_pmf(samples, require_block_support=bad, **common)

    # UI path under rate.auto uses the same aligned min_blocks
    edges = np.linspace(-0.4, 1.4, 16)
    sampled_ui = {
        "data": {
            "connected": True,
            "statistical_inefficiency": aligned_res["statistical_inefficiency"],
            "effective_samples_per_stream": aligned_res["effective_samples_per_stream"],
            "weight_ess": aligned_res["weight_ess"],
            "edges": [edges],
            "mask": np.zeros(len(edges) - 1, dtype=bool),
            "free_energy": np.zeros(len(edges) - 1),
            "raw_count": np.full(len(edges) - 1, 50),
        }
    }
    ui_opts = {
        "points": 51, "search_range": [0.0, 1.0], "xi_star": 1.0,
        "bootstrap": 6, "analysis_seed": 19,
    }
    ui_cfg = {"beta": 1.0, "rate": {"auto": {"precision": "normal"}}}
    ui_res = _ui_rate_pmf(sampled_ui, ui_cfg, centers, samples, np.full(3, 12.0), ui_opts)
    assert ui_res["bootstrap"]["block_plan"]["min_blocks"] == 4
    assert ui_res["bootstrap"]["block_plan"]["status"] == "finite_block_estimate"
    assert ui_res["bootstrap"]["attempted"] == 6
    assert ui_res["barrier_uncertainty"]["available"] is True


def test_weight_diagnostics_domain_and_dominant_frame_metadata():
    """Verify backward-compatible and new evaluated-domain weight_diagnostics fields."""
    x = np.array([-0.5, 0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 1.8])
    offsets = np.array([0, 4, 8])
    edges = np.array([0.0, 0.2, 0.4, 0.6])
    lw = np.array([0.0, -500.0, -500.0, -500.0, -500.0, -500.0, -500.0, -500.0])
    lw -= np.logaddexp.reduce(lw)

    report = weight_diagnostics(
        lw, x, offsets, edges,
        brackets={"reference": (0, 0), "dividing_surface": (2, 2)},
        domain_bins=(0, 2),
        center_range=(0.0, 0.6),
    )
    assert report["global_kish_ess"] == pytest.approx(1.0)
    assert report["evaluated_domain_bins"] == [0, 2]
    assert report["evaluated_domain_frames"] == 6
    assert report["evaluated_domain_kish_ess"] == pytest.approx(6.0)
    assert report["path_minimum_bin_kish_ess"] == pytest.approx(2.0)
    assert report["dominant_frame"]["frame"] == 0
    assert report["dominant_frame"]["stream"] == 0
    assert report["dominant_frame"]["in_evaluated_domain"] is False
    assert report["dominant_frame"]["in_histogram_range"] is False
    assert report["dominant_frame"]["outside_umbrella_centers"] is True


def test_bootstrap_block_plan_multi_replica_window_grouping_and_guards():
    """Multi-replica windows resist 1-in-K*R extreme-value dips while catching stuck replicas."""
    # Exact bkmp2_auto.inp Rd 4 layout: 24 windows x 16 replicas = 384 streams.
    n_win, n_rep = 24, 16
    counts = np.full(n_win * n_rep, 400, dtype=int)
    groups = np.repeat(np.arange(n_win, dtype=int), n_rep)
    gs = np.full(n_win * n_rep, 400.0 / 104.4)
    # One unlucky replica stream dips to ESS=18.8 (blocks=3.74 < 4, uncapped).
    gs[7 * n_rep + 3] = 400.0 / 18.8

    # Ungrouped call retains exact legacy per-stream behavior.
    ungrouped = _bootstrap_block_plan(counts, gs, min_blocks=4)
    assert ungrouped["grouping"] == "per_stream"
    assert ungrouped["status"] == "limited_blocks"

    # Grouped multi-replica call passes cleanly for both normal (4) and tight (10).
    for min_blocks in (4, 10):
        grouped = _bootstrap_block_plan(
            counts, gs, min_blocks=min_blocks, stream_groups=groups
        )
        assert grouped["grouping"] == "per_window_replicas"
        assert grouped["min_stream_blocks"] == 2
        assert grouped["status"] == "finite_block_estimate"
        assert grouped["warnings"] == []
        assert len(grouped["window_groups"]) == n_win
        assert not any(w["limited"] for w in grouped["window_groups"])

    # A single capped/stuck replica (ESS=8.0 -> 5*g=250 > N//2=200) is still caught.
    gs_capped = gs.copy()
    gs_capped[7 * n_rep + 3] = 400.0 / 8.0
    capped_plan = _bootstrap_block_plan(counts, gs_capped, min_blocks=4, stream_groups=groups)
    assert capped_plan["status"] == "limited_blocks"
    assert capped_plan["window_groups"][7]["limited"] is True
    assert capped_plan["window_groups"][7]["any_capped"] is True

    # A replica below an explicit min_stream_blocks floor is still caught.
    strict_floor = _bootstrap_block_plan(
        counts, gs, min_blocks=4, stream_groups=groups, min_stream_blocks=4
    )
    assert strict_floor["status"] == "limited_blocks"

    # A completely frozen/unavailable replica (g >= N) still marks unavailable.
    gs_frozen = gs.copy()
    gs_frozen[0] = 400.0
    frozen_plan = _bootstrap_block_plan(counts, gs_frozen, min_blocks=4, stream_groups=groups)
    assert frozen_plan["status"] == "unavailable"

    # An entire under-sampled window (all 16 replicas at ESS=15 -> median 3.0 < 4) fails.
    gs_weak_win = gs.copy()
    gs_weak_win[3 * n_rep : 4 * n_rep] = 400.0 / 15.0
    weak_plan = _bootstrap_block_plan(counts, gs_weak_win, min_blocks=4, stream_groups=groups)
    assert weak_plan["status"] == "limited_blocks"
    assert weak_plan["window_groups"][3]["limited"] is True

    # Single-replica windows (R=1) retain the exact per-stream rule even with stream_groups.
    single_counts = np.full(n_win, 400, dtype=int)
    single_gs = np.full(n_win, 400.0 / 104.4)
    single_gs[7] = 400.0 / 18.8
    single_plan = _bootstrap_block_plan(
        single_counts, single_gs, min_blocks=4, stream_groups=np.arange(n_win)
    )
    assert single_plan["grouping"] == "per_stream"
    assert single_plan["status"] == "limited_blocks"

    # Validation checks on stream_groups and min_stream_blocks.
    for bad_groups in ([0, 1], np.full(n_win * n_rep, -1), np.zeros(n_win * n_rep, float)):
        with pytest.raises(ValueError, match="stream_groups"):
            _bootstrap_block_plan(counts, gs, min_blocks=4, stream_groups=bad_groups)
    for bad_floor in (0, 1, 5, True, 2.5):
        with pytest.raises(ValueError, match="min_stream_blocks"):
            _bootstrap_block_plan(
                counts, gs, min_blocks=4, stream_groups=groups, min_stream_blocks=bad_floor
            )


def test_multi_replica_auto_mbar_and_ui_do_not_falsely_defer_on_single_replica_dip():
    """rate.auto MBAR and UI run full bootstrap when 1 replica dips below min_blocks in an R>1 window."""
    rng = np.random.default_rng(202606)
    unique_centers = np.array([0.0, 0.5, 1.0])
    n_rep = 4
    n_pts = 400

    # Construct 3 windows x 4 independent replicas = 12 streams:
    # 11 fast streams (ESS > 100) + 1 moderately correlated replica in window 1
    # whose ESS sits in [11, 19] (uncapped blocks in [2.1, 3.8], < 4).
    centers = np.repeat(unique_centers, n_rep)
    stiffness = np.full(len(centers), 12.0)
    samples = [rng.normal(c, 0.16, n_pts) for c in centers]

    phi = 0.91
    innov = np.sqrt(1.0 - phi**2)
    z = np.empty(n_pts)
    eps = rng.standard_normal(n_pts)
    z[0] = eps[0]
    for i in range(1, n_pts):
        z[i] = phi * z[i - 1] + innov * eps[i]
    dipped_idx = n_rep + 1  # window 1, replica 1
    samples[dipped_idx] = unique_centers[1] + 0.16 * z

    from pyrpmd.analysis.fes_statistics import cv_statistical_inefficiency

    dipped_g = cv_statistical_inefficiency(samples[dipped_idx])
    dipped_ess = n_pts / dipped_g
    dipped_blocks = n_pts / int(np.ceil(5.0 * dipped_g))
    assert 10.5 <= dipped_ess < 20.0, (dipped_ess, dipped_blocks)
    assert 2.0 <= dipped_blocks < 4.0, (dipped_ess, dipped_blocks)

    common = dict(
        beta=1.0,
        bins=np.linspace(-0.4, 1.4, 16),
        reference=0.0,
        xi_star=1.0,
        bootstrap=6,
        seed=31,
        min_count=1,
        min_weight_ess=None,
        min_endpoint_ess=None,
        max_center_displacement_sigma=None,
    )

    # rate.auto precision-aligned integer mode groups replicas per window and unlocks bootstrap.
    auto_res = mbar_rate_pmf(
        samples, centers, stiffness, require_block_support=4, **common
    )
    assert auto_res["bootstrap"]["block_plan"]["grouping"] == "per_window_replicas"
    assert auto_res["bootstrap"]["block_plan"]["status"] == "finite_block_estimate"
    assert auto_res["bootstrap"]["attempted"] == 6
    assert auto_res["bootstrap"]["valid"] == 6
    assert auto_res["bootstrap"]["skipped_reason"] is None
    assert auto_res["barrier_uncertainty"]["available"] is True
    assert auto_res["barrier_uncertainty"]["reasons"] == []

    # Legacy boolean require_block_support=True stays per-stream with min_blocks=20 and defers.
    legacy_res = mbar_rate_pmf(
        samples, centers, stiffness, require_block_support=True, **common
    )
    assert legacy_res["bootstrap"]["block_plan"]["grouping"] == "per_stream"
    assert legacy_res["bootstrap"]["block_plan"]["status"] == "limited_blocks"
    assert legacy_res["bootstrap"]["attempted"] == 0
    assert legacy_res["bootstrap"]["skipped_reason"] == "insufficient_correlated_blocks"

    # Single-replica (R=1) containing the same dipped stream still defers even at min_blocks=4.
    single_samples = [samples[0], samples[dipped_idx], samples[2 * n_rep]]
    single_res = mbar_rate_pmf(
        single_samples, unique_centers, np.full(3, 12.0), require_block_support=4, **common
    )
    assert single_res["bootstrap"]["block_plan"]["grouping"] == "per_stream"
    assert single_res["bootstrap"]["block_plan"]["status"] == "limited_blocks"
    assert single_res["bootstrap"]["attempted"] == 0

    # UI path under rate.auto matches the same multi-replica per-window policy.
    edges = np.linspace(-0.4, 1.4, 16)
    sampled_ui = {
        "data": {
            "connected": True,
            "statistical_inefficiency": auto_res["statistical_inefficiency"],
            "effective_samples_per_stream": auto_res["effective_samples_per_stream"],
            "weight_ess": auto_res["weight_ess"],
            "edges": [edges],
            "mask": np.zeros(len(edges) - 1, dtype=bool),
            "free_energy": np.zeros(len(edges) - 1),
            "raw_count": np.full(len(edges) - 1, 50),
        }
    }
    ui_opts = {
        "points": 51, "search_range": [0.0, 1.0], "xi_star": 1.0,
        "bootstrap": 6, "analysis_seed": 31,
    }
    ui_cfg = {"beta": 1.0, "rate": {"auto": {"precision": "normal"}}}
    ui_res = _ui_rate_pmf(sampled_ui, ui_cfg, centers, samples, stiffness, ui_opts)
    assert ui_res["bootstrap"]["block_plan"]["grouping"] == "per_window_replicas"
    assert ui_res["bootstrap"]["block_plan"]["status"] == "finite_block_estimate"
    assert ui_res["bootstrap"]["attempted"] == 6
    assert ui_res["barrier_uncertainty"]["available"] is True
