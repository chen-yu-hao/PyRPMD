"""Exactness, determinism, edge-case, and performance tests for MBAR bootstrap acceleration."""

from concurrent.futures import ThreadPoolExecutor
import time
from unittest.mock import patch

import numpy as np
import pytest
from scipy.integrate import cumulative_trapezoid

from pyrpmd.analysis import rate_pmf as rate_pmf_module
from pyrpmd.analysis.fes import mbar_rate_pmf, solve_mbar
from pyrpmd.analysis.mbar_problem import ReducedPotentials, umbrella_problem
from pyrpmd.analysis.umbrella import umbrella_reduced_potentials
from pyrpmd.parallel import TaskExecutor


def _double_well_workload(n_windows=10, n_samples=600, duplicates=False, seed=4242):
    """Exact Boltzmann samples from a non-Gaussian double-well reaction PMF."""
    beta = 1.5
    k_val = 12.0
    base_centers = np.linspace(-0.2, 2.2, n_windows)
    centers = np.repeat(base_centers, 2) if duplicates else base_centers
    stiffness = np.full(len(centers), k_val)
    grid = np.linspace(-1.0, 3.0, 30001)
    physical = 1.1 * grid**2 * (grid - 2.0) ** 2
    rng = np.random.default_rng(seed)
    samples = []
    for c, k in zip(centers, stiffness):
        log_d = -beta * (physical + 0.5 * k * (grid - c) ** 2)
        log_d -= log_d.max()
        dens = np.exp(log_d)
        cdf = cumulative_trapezoid(dens, grid, initial=0.0)
        cdf /= cdf[-1]
        samples.append(np.interp(rng.random(n_samples), cdf, grid))
    return samples, centers, stiffness, beta


def test_accelerated_bootstrap_matches_reference_mbar_within_tight_tolerance():
    """Accelerated Chord-Newton bootstrap matches unaccelerated and legacy MBAR."""
    samples, centers, stiffness, beta = _double_well_workload(
        n_windows=8, n_samples=500, duplicates=True, seed=771
    )
    opts = dict(
        centers=centers,
        stiffness=stiffness,
        beta=beta,
        xi_star=1.0,
        reference=0.0,
        bins=48,
        ranges=(-0.5, 2.5),
        bootstrap=16,
        seed=909,
        min_count=5,
        compare_ui=True,
        ui_points=101,
    )
    fast = mbar_rate_pmf(samples, bootstrap_workers=2, **opts)
    assert fast["ready"]
    assert fast["bootstrap"]["valid"] == 16
    assert fast["bootstrap"]["draws"][0]["solver_execution"]["backend"] == "sparse_chord_newton"

    # Reference 1: streaming solve_mbar without bootstrap accelerator (same default tolerance=1e-9)
    with patch.object(rate_pmf_module._BootstrapAccelerator, "build", return_value=None):
        unaccel = mbar_rate_pmf(samples, bootstrap_workers=2, **opts)
    # Reference 2: independent legacy dense MBAR solver at tight tolerance=1e-11
    fast_tight = mbar_rate_pmf(
        samples, bootstrap_workers=2, solver_options={"tolerance": 1e-11}, **opts
    )
    legacy = mbar_rate_pmf(
        samples,
        bootstrap_workers=1,
        solver_options={"method": "legacy", "tolerance": 1e-11},
        **opts,
    )

    for ref_name, actual, ref, pt_tol, boot_tol in (
        ("unaccelerated", fast, unaccel, 1e-12, 1e-8),
        ("legacy-tight", fast_tight, legacy, 1e-9, 2e-8),
    ):
        assert actual["ready"] and ref["ready"], ref_name
        assert ref["bootstrap"]["valid"] == actual["bootstrap"]["valid"], ref_name
        assert actual["free_energy_barrier_hartree"] == pytest.approx(
            ref["free_energy_barrier_hartree"], abs=pt_tol
        )
        np.testing.assert_allclose(
            actual["free_energy"], ref["free_energy"], atol=pt_tol, rtol=pt_tol, equal_nan=True
        )
        np.testing.assert_allclose(
            actual["pmf_bootstrap_barriers"],
            ref["pmf_bootstrap_barriers"],
            atol=boot_tol,
            rtol=boot_tol,
        )
        np.testing.assert_allclose(
            actual["bootstrap"]["endpoint_values_hartree"],
            ref["bootstrap"]["endpoint_values_hartree"],
            atol=boot_tol,
            rtol=boot_tol,
        )
        assert actual["barrier_standard_error_hartree"] == pytest.approx(
            ref["barrier_standard_error_hartree"], abs=boot_tol
        )
        np.testing.assert_allclose(
            actual["barrier_percentile_95_ci_hartree"],
            ref["barrier_percentile_95_ci_hartree"],
            atol=boot_tol,
        )
        np.testing.assert_allclose(
            actual["standard_error"], ref["standard_error"], atol=boot_tol, equal_nan=True
        )
        np.testing.assert_allclose(
            actual["ui_comparison"]["paired_ui_bootstrap_barriers"],
            ref["ui_comparison"]["paired_ui_bootstrap_barriers"],
            atol=1e-14,
        )
        np.testing.assert_allclose(
            actual["ui_comparison"]["paired_difference_bootstrap_hartree"],
            ref["ui_comparison"]["paired_difference_bootstrap_hartree"],
            atol=boot_tol,
        )
        np.testing.assert_allclose(actual["weights"], ref["weights"], atol=1e-9, rtol=2e-8)
        np.testing.assert_allclose(actual["overlap"], ref["overlap"], atol=1e-9, rtol=2e-8)


def test_determinism_across_serial_thread_custom_and_process_executors():
    """Serial, thread, custom executor, and static/dynamic TaskExecutor match bit-for-bit."""
    rng = np.random.default_rng(1337)
    centers = np.linspace(0.0, 1.0, 5)
    samples = [rng.normal(c, 0.16, 240) for c in centers]
    opts = dict(
        centers=centers,
        stiffness=np.full(5, 10.0),
        beta=1.2,
        bins=np.linspace(-0.4, 1.4, 18),
        reference=0.0,
        xi_star=1.0,
        bootstrap=8,
        seed=515,
        min_count=1,
        compare_ui=True,
        ui_points=41,
        min_weight_ess=None,
        min_endpoint_ess=None,
        max_center_displacement_sigma=None,
    )

    serial = mbar_rate_pmf(samples, bootstrap_workers=1, **opts)
    threaded = mbar_rate_pmf(samples, bootstrap_workers=2, **opts)
    assert serial["bootstrap"]["draws"][0]["solver_execution"]["backend"] == "sparse_chord_newton"

    class CountingExecutor:
        def __init__(self):
            self.calls = 0

        def map(self, fn, tasks):
            self.calls += 1
            assert len(tasks) <= 2
            assert all(isinstance(t[1], dict) for t in tasks)
            with ThreadPoolExecutor(max_workers=2) as pool:
                return list(pool.map(fn, tasks))

    custom = CountingExecutor()
    custom_res = mbar_rate_pmf(samples, bootstrap_workers=2, bootstrap_executor=custom, **opts)
    assert custom.calls == 4  # 8 draws / 2 workers

    static_exec = TaskExecutor({"backend": "process", "trajectory_workers": 2, "threads_per_rank": 1})
    with patch.object(TaskExecutor, "map", autospec=True, wraps=TaskExecutor.map) as wrapped_map:
        proc_static = mbar_rate_pmf(
            samples, bootstrap_workers=2, bootstrap_executor=static_exec, **opts
        )
        # Single TaskExecutor.map call instead of bootstrap // workers process pool spawns.
        assert wrapped_map.call_count == 1
        assert len(wrapped_map.call_args.args[2]) == 8

    dyn_exec = TaskExecutor(
        {"backend": "process", "trajectory_workers": 2, "threads_per_rank": 1, "scheduling": "dynamic"}
    )
    proc_dynamic = mbar_rate_pmf(
        samples, bootstrap_workers=2, bootstrap_executor=dyn_exec, **opts
    )

    # Scoped TaskExecutor honors bootstrap_workers < trajectory_workers across serial, bead, and gpu modes.
    for cfg in (
        {"backend": "process", "trajectory_workers": 4, "threads_per_rank": 1},
        {"backend": "process", "mode": "bead", "trajectory_workers": 4, "bead_workers": 2, "threads_per_rank": 1},
        {"backend": "process", "mode": "gpu", "devices": [0, 1], "trajectories_per_gpu": 2, "threads_per_rank": 1},
    ):
        oversized_exec = TaskExecutor(cfg)
        with patch.object(TaskExecutor, "map", autospec=True, wraps=TaskExecutor.map) as wrapped_scoped:
            proc_scoped = mbar_rate_pmf(
                samples, bootstrap_workers=2, bootstrap_executor=oversized_exec, **opts
            )
            assert wrapped_scoped.call_count == 1
            scoped_self = wrapped_scoped.call_args.args[0]
            assert scoped_self.config["backend"] == "process"
            assert scoped_self.config["mode"] == "serial"
            assert scoped_self.config["trajectory_workers"] == 2
        np.testing.assert_array_equal(
            serial["pmf_bootstrap_barriers"], proc_scoped["pmf_bootstrap_barriers"]
        )
        assert serial["bootstrap"]["draws"] == proc_scoped["bootstrap"]["draws"]

    # Aggregate multi-process CSR cache cap scales per-process budget by (bootstrap_workers + 1).
    captured_budgets = {}
    orig_build = rate_pmf_module._BootstrapAccelerator.build

    def capture_build(*args, **kwargs):
        captured_budgets["last"] = args[-1]
        return orig_build(*args, **kwargs)

    avail = 64 * 1024 * 1024
    with (
        patch.object(rate_pmf_module, "_available_memory_bytes", return_value=avail),
        patch.object(rate_pmf_module._BootstrapAccelerator, "build", side_effect=capture_build),
    ):
        mbar_rate_pmf(samples, bootstrap_workers=2, **opts)
        thread_budget = captured_budgets["last"]
        mbar_rate_pmf(samples, bootstrap_workers=2, bootstrap_executor=custom, **opts)
        exec_budget = captured_budgets["last"]
    assert thread_budget == avail // 8
    assert exec_budget == avail // (8 * 3)

    for label, other in (
        ("threaded", threaded),
        ("custom", custom_res),
        ("proc_static", proc_static),
        ("proc_dynamic", proc_dynamic),
    ):
        np.testing.assert_array_equal(
            serial["pmf_bootstrap_barriers"], other["pmf_bootstrap_barriers"], err_msg=label
        )
        np.testing.assert_array_equal(
            serial["standard_error"], other["standard_error"], err_msg=label
        )
        np.testing.assert_array_equal(
            serial["ui_comparison"]["paired_ui_bootstrap_barriers"],
            other["ui_comparison"]["paired_ui_bootstrap_barriers"],
            err_msg=label,
        )
        assert serial["bootstrap"]["draws"] == other["bootstrap"]["draws"], label


def test_edge_cases_single_state_out_of_range_masked_and_compare_ui_toggle():
    """Cover bootstrap=0, K=1, out-of-range samples, exact right edge, masked bins, compare_ui."""
    # 1. Single-window with samples outside histogram edges AND exactly on edges[-1]
    rng = np.random.default_rng(88)
    x = np.concatenate([
        np.full(50, -0.5),   # below edges[0]
        rng.uniform(0.0, 1.0, 400),
        np.full(5, 1.0),     # exactly on edges[-1] (inclusive)
        np.full(45, 1.8),    # above edges[-1]
    ])
    rng.shuffle(x)
    opts_1 = dict(
        centers=[0.5],
        stiffness=2.0,
        beta=1.0,
        bins=np.linspace(0.0, 1.0, 6),
        reference=0.1,
        xi_star=0.9,
        bootstrap=20,
        seed=31,
        min_count=2,
        compare_ui=True,
        min_weight_ess=None,
        min_endpoint_ess=None,
        max_center_displacement_sigma=None,
    )
    fast_1 = mbar_rate_pmf([x], **opts_1)
    with patch.object(rate_pmf_module._BootstrapAccelerator, "build", return_value=None):
        ref_1 = mbar_rate_pmf([x], **opts_1)
    assert fast_1["ready"] and ref_1["ready"]
    np.testing.assert_allclose(
        fast_1["pmf_bootstrap_barriers"], ref_1["pmf_bootstrap_barriers"], atol=1e-12
    )
    np.testing.assert_allclose(
        fast_1["standard_error"], ref_1["standard_error"], atol=1e-12, equal_nan=True
    )

    # 2. bootstrap=0 skips accelerator build completely
    with patch.object(
        rate_pmf_module._BootstrapAccelerator,
        "build",
        side_effect=AssertionError("accelerator must not build for bootstrap=0"),
    ):
        no_boot = mbar_rate_pmf([x], **{**opts_1, "bootstrap": 0})
    assert no_boot["ready"]
    assert no_boot["barrier_standard_error_hartree"] is None

    # 3. Multi-window with samples outside histogram ranges + compare_ui toggle invariance
    samples, centers, stiffness, beta = _double_well_workload(n_windows=6, n_samples=350, seed=321)
    opts_out = dict(
        centers=centers,
        stiffness=stiffness,
        beta=beta,
        bins=24,
        ranges=(-0.1, 2.1),  # deliberately drops tail samples outside [-0.1, 2.1]
        reference=0.0,
        xi_star=1.0,
        bootstrap=12,
        seed=44,
        min_count=3,
    )
    with_ui = mbar_rate_pmf(samples, compare_ui=True, **opts_out)
    no_ui = mbar_rate_pmf(samples, compare_ui=False, **opts_out)
    with patch.object(rate_pmf_module._BootstrapAccelerator, "build", return_value=None):
        ref_out = mbar_rate_pmf(samples, compare_ui=True, **opts_out)
    assert with_ui["ready"] and ref_out["ready"]
    np.testing.assert_array_equal(
        with_ui["pmf_bootstrap_barriers"], no_ui["pmf_bootstrap_barriers"]
    )
    np.testing.assert_allclose(
        with_ui["pmf_bootstrap_barriers"], ref_out["pmf_bootstrap_barriers"], atol=1e-8
    )

    # 4. Sparse middle bin that fails support in some bootstrap draws
    sparse = np.r_[np.full(120, 0.5), 1.5, np.full(120, 2.5)]
    np.random.default_rng(7).shuffle(sparse)
    sparse_opts = dict(
        centers=[1.5],
        stiffness=1e-12,
        beta=1.0,
        bins=[0.0, 1.0, 2.0, 3.0],
        reference=0.5,
        xi_star=2.5,
        bootstrap=24,
        seed=8,
        min_count=1,
    )
    fast_sp = mbar_rate_pmf([sparse], **sparse_opts)
    with patch.object(rate_pmf_module._BootstrapAccelerator, "build", return_value=None):
        ref_sp = mbar_rate_pmf([sparse], **sparse_opts)
    assert fast_sp["bootstrap"]["valid"] == ref_sp["bootstrap"]["valid"]
    assert fast_sp["bootstrap"]["failure_counts"] == ref_sp["bootstrap"]["failure_counts"]
    assert fast_sp["barrier_standard_error_hartree"] is None
    assert fast_sp["supported_draw_barrier_standard_error_hartree"] == pytest.approx(
        ref_sp["supported_draw_barrier_standard_error_hartree"], abs=1e-12
    )


def test_fallback_on_disconnected_draw_tight_memory_and_no_dense_materialization(monkeypatch):
    """Verify spanning-tree fallback, memory cap fallback, nonconvergence, and lazy matrix guard."""
    # Never materialize a dense K x N reduced-potential matrix during acceleration or fallback.
    def forbidden(*args, **kwargs):
        raise AssertionError("K x N matrix materialization")

    monkeypatch.setattr(ReducedPotentials, "__array__", forbidden)

    # 1. Borderline overlap: two distant clusters bridged by a single rare frame -> some draws disconnect.
    rng = np.random.default_rng(19)
    s0 = np.r_[rng.normal(0.0, 0.04, 150), 0.5]
    s1 = np.r_[rng.normal(1.0, 0.04, 150), 0.5]
    rng.shuffle(s0)
    rng.shuffle(s1)
    disc_opts = dict(
        centers=[0.0, 1.0],
        stiffness=[25.0, 25.0],
        beta=1.0,
        bins=np.linspace(-0.2, 1.2, 8),
        reference=0.0,
        xi_star=1.0,
        bootstrap=20,
        seed=11,
        min_count=1,
        overlap_threshold=1e-4,
        min_weight_ess=None,
        min_endpoint_ess=None,
        max_center_displacement_sigma=None,
    )
    fast_disc = mbar_rate_pmf([s0, s1], **disc_opts)
    with patch.object(rate_pmf_module._BootstrapAccelerator, "build", return_value=None):
        ref_disc = mbar_rate_pmf([s0, s1], **disc_opts)
    assert fast_disc["ready"] == ref_disc["ready"]
    assert fast_disc["bootstrap"]["valid"] == ref_disc["bootstrap"]["valid"]
    assert fast_disc["bootstrap"]["failure_counts"] == ref_disc["bootstrap"]["failure_counts"]
    assert [r["reason"] for r in fast_disc["bootstrap"]["draws"]] == [
        r["reason"] for r in ref_disc["bootstrap"]["draws"]
    ]

    # 2. Tight memory budget disables accelerator cleanly without errors.
    samples, centers, stiffness, beta = _double_well_workload(n_windows=5, n_samples=250, seed=55)
    opts = dict(
        centers=centers,
        stiffness=stiffness,
        beta=beta,
        bins=24,
        ranges=(-0.5, 2.5),
        reference=0.0,
        xi_star=1.0,
        bootstrap=4,
        seed=17,
        min_count=2,
    )
    with patch.object(rate_pmf_module, "_available_memory_bytes", return_value=1024):
        low_mem = mbar_rate_pmf(samples, bootstrap_workers=1, **opts)
    assert low_mem["ready"] and low_mem["bootstrap"]["valid"] == 4
    assert low_mem["bootstrap"]["draws"][0]["solver_execution"]["backend"] != "sparse_chord_newton"

    # 3. Search boundary hit flag preserved identically with acceleration enabled.
    auto_res = mbar_rate_pmf(
        samples,
        centers=centers,
        stiffness=stiffness,
        beta=beta,
        bins=24,
        ranges=(-0.5, 2.5),
        reference=0.0,
        search_range=(0.0, 0.7),
        bootstrap=4,
        seed=17,
        min_count=2,
    )
    assert auto_res["ready"]
    assert auto_res["support"]["search_boundary_hit"] is True


def test_mbar_streaming_call_reduction_and_1d_block_equivalence():
    """Verify general solve_mbar optimizations (K=1, warm start, 1D block fast path)."""
    rng = np.random.default_rng(606)
    # 1D ReducedPotentials.block fast path vs reference umbrella_reduced_potentials
    centers = np.linspace(-0.5, 1.5, 6)
    stiffness = np.array([4.0, 6.0, 8.0, 10.0, 7.0, 5.0])
    beta = 1.7
    counts = np.full(6, 200)
    x = np.concatenate([rng.normal(c, 0.25, 200) for c in centers])
    prob = umbrella_problem(x[:, None], centers[:, None], stiffness[:, None, None], beta)
    dense_ref = umbrella_reduced_potentials(
        x[:, None], centers[:, None], stiffness[:, None, None], beta
    )
    np.testing.assert_allclose(prob.block(0, len(x)), dense_ref, rtol=1e-14, atol=1e-14)

    # K=1 single-state fast path uses exactly 1 reduction call
    u1 = umbrella_problem(x[:200, None], np.array([[0.0]]), np.array([[[2.0]]]), beta)
    fit1 = solve_mbar(u1, [200], return_state_weights=False)
    fit1_legacy = solve_mbar(np.asarray(u1), [200], method="legacy", return_state_weights=False)
    assert fit1.converged and fit1.residual < 1e-12
    assert fit1.diagnostics["newton_iterations"] == 0
    assert fit1.diagnostics["polish_iterations"] == 0
    if fit1.diagnostics["backend"] == "native":
        assert fit1.diagnostics["native_calls"] == 1
    np.testing.assert_allclose(fit1.log_weights, fit1_legacy.log_weights, atol=1e-12)

    # Warm-started multi-window solve agrees with legacy and uses fewer calls than cold start
    cold = solve_mbar(prob, counts, return_state_weights=False)
    warm = solve_mbar(
        prob,
        counts,
        initial_free_energies=cold.free_energies + rng.normal(0.0, 1e-3, len(counts)),
        return_state_weights=False,
    )
    legacy = solve_mbar(dense_ref, counts, method="legacy", return_state_weights=False)
    assert cold.converged and warm.converged and legacy.converged
    assert warm.diagnostics["warm_steps"] == 0
    if cold.diagnostics["backend"] == "native":
        assert warm.diagnostics["native_calls"] < cold.diagnostics["native_calls"]
        assert warm.diagnostics["native_calls"] <= 6
    for field in ("free_energies", "weights", "overlap", "log_weights"):
        np.testing.assert_allclose(
            getattr(warm, field), getattr(legacy, field), rtol=2e-8, atol=2e-9
        )

    # Subnormal totals (< 1e-290) in numpy_blocked Reduction route cleanly to exact log-domain fallback.
    from pyrpmd.analysis.mbar_streaming import Reduction
    from scipy.special import logsumexp

    u_extreme = ReducedPotentials(np.array([[0.0, 0.0], [725.0, 725.0]]))
    ev = Reduction(u_extreme, np.array([1, 1]), np.zeros(2), "numpy", 1)
    new_f, _, _, _, _, _ = ev(np.array([0.0, 0.0]), mode=0)
    logd_ref = logsumexp(np.array([[0.0, 0.0], [-725.0, -725.0]]), axis=0)
    expected = -logsumexp(-np.array([[0.0, 0.0], [725.0, 725.0]]) - logd_ref[None], axis=1)
    expected -= expected[0]
    np.testing.assert_allclose(new_f, expected, atol=1e-12, rtol=1e-12)


def test_bootstrap_accelerator_meaningful_speedup_over_unaccelerated():
    """Performance regression guard: accelerated bootstrap is markedly faster and exact."""
    samples, centers, stiffness, beta = _double_well_workload(
        n_windows=18, n_samples=2500, duplicates=False, seed=2026
    )
    opts = dict(
        centers=centers,
        stiffness=stiffness,
        beta=beta,
        xi_star=1.0,
        reference=0.0,
        bins=60,
        ranges=(-0.5, 2.5),
        bootstrap=50,
        seed=2026,
        min_count=5,
        compare_ui=True,
        bootstrap_workers=2,
        bootstrap_total_cores=2,
    )

    t0 = time.perf_counter()
    fast = mbar_rate_pmf(samples, **opts)
    t_fast = time.perf_counter() - t0

    with patch.object(rate_pmf_module._BootstrapAccelerator, "build", return_value=None):
        t1 = time.perf_counter()
        baseline = mbar_rate_pmf(samples, **opts)
        t_base = time.perf_counter() - t1

    assert fast["ready"] and baseline["ready"]
    assert fast["bootstrap"]["valid"] == 50
    np.testing.assert_allclose(
        fast["pmf_bootstrap_barriers"], baseline["pmf_bootstrap_barriers"], atol=1e-8, rtol=1e-8
    )
    assert fast["barrier_standard_error_hartree"] == pytest.approx(
        baseline["barrier_standard_error_hartree"], abs=1e-9
    )
    speedup = t_base / max(t_fast, 1e-6)
    assert speedup >= 3.0, (
        f"Expected >=3x speedup from MBAR bootstrap accelerator; got {speedup:.2f}x "
        f"(fast={t_fast:.2f}s vs baseline={t_base:.2f}s)"
    )
