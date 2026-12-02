"""Regression tests for automatic rate adaptability, scientific gates, reporting and recovery."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pytest

from pyrpmd.analysis import report_sampling
from pyrpmd.analysis.reporting import collect_run
from pyrpmd.checkpoint import atomic_savez
from pyrpmd.constants import KB_AU
from pyrpmd.cv import RPMDrateBranchError
from pyrpmd.input import InputError, JobSpec
from pyrpmd.io import write_json
from pyrpmd.progress_readers import CheckpointProgress
from pyrpmd.runner import resume_run
from pyrpmd.stability import classify_stability
from pyrpmd.system import System
from pyrpmd.units import time_steps
from pyrpmd.workflows import adaptive_umbrella as adaptive
from pyrpmd.workflows import auto_rate, auto_recrossing, prepare, rate_pmf


EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "rate"


def test_production_refinement_accepts_schema4_per_window_stiffness():
    plan = {
        "schema_version": 4,
        "centers": [[0.0], [0.2], [0.8], [1.0]],
        "stiffness": [[[1.0]], [[4.0]], [[9.0]], [[16.0]]],
        "options": {"min_effective_samples": 20.0},
    }
    production = {
        "overlap_components": [0, 0, 1, 1],
        "effective_samples_per_window": [30.0, 15.0, 25.0, 30.0],
        "coverage": {"target_met": True},
    }
    refined = adaptive._production_refinement(plan, production, (None,))
    assert refined["suggested_additional_centers"] == [[0.5]]
    assert refined["windows_needing_more_effective_samples"] == [1]

    plan_2d = {
        "schema_version": 4,
        "centers": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
        "stiffness": [
            [[2.0, 0.0], [0.0, 2.0]],
            [[4.0, 0.0], [0.0, 4.0]],
            [[8.0, 0.0], [0.0, 8.0]],
        ],
        "options": {"min_effective_samples": 10.0},
    }
    prod_2d = {
        "overlap_components": [0, 1, 1],
        "effective_samples_per_window": [20.0, 20.0, 20.0],
    }
    refined_2d = adaptive._production_refinement(plan_2d, prod_2d, (None, None))
    assert refined_2d["suggested_additional_centers"] == [[0.5, 0.0]]


def test_continuation_pilot_uses_per_window_stiffness_matrices(tmp_path, monkeypatch):
    order = []

    def fake_sample(task):
        order.append(task["window"])
        return {
            "window": task["window"],
            "replica": task["replica"],
            "samples": np.zeros((2, 1)),
            "last_q": np.zeros((1, 1, 3)),
            "checkpoint": str(tmp_path / f"w{task['window']}.npz"),
        }

    monkeypatch.setattr(adaptive, "_sample_window", fake_sample)

    class DummyCV:
        periods = (None,)

        def value(self, q):
            return np.array([0.0])

    config = {
        "beads": 1, "beta": 1.0, "dt_au": 0.1, "seed": 1,
        "sampling": {"equilibration_steps": 1, "production_steps": 2},
        "parallel": {"backend": "serial"},
    }
    system = System(("H",), np.array([1.0]), np.zeros((1, 3)))
    tasks = [
        {"window": 0, "replica": 0, "center": [0.2], "stiffness": [[100.0]]},
        {"window": 1, "replica": 0, "center": [0.5], "stiffness": [[1.0]]},
    ]
    # Under per-window metric, window 1 (0.5^2 * 1 = 0.25) is closer to reference 0
    # than window 0 (0.2^2 * 100 = 4.0).
    streams = adaptive._continuation_pilot(tasks, DummyCV(), config, system, tmp_path, executor=None)
    assert order == [1, 0]
    assert [s["window"] for s in streams] == [0, 1]


def test_pmf_decision_handles_null_search_endpoints_and_checks_dividing_surface():
    config = {
        "beta": 1.0,
        "rate": {"auto": {"target_relative_error": 0.1, "pmf_relative_error": 0.01}},
    }
    frozen = {"umbrella": {"centers_au": [[0.0], [0.5], [1.0]], "stiffness_au": [[1.0]]}}
    state = {
        "sampling_config": {"adaptive_umbrella": {"max_windows": 10, "min_spacing": 0.05}},
        "frozen_config": frozen,
    }
    pmf_masked = {
        "ready": False,
        "barrier_standard_error_hartree": 0.005,
        "free_energy_barrier_hartree": 1.0,
        "pmf_bootstrap_barriers": [0.995, 1.005],
        "uncertainty": {"available": True, "reasons": []},
        "effective_samples_per_stream": [40.0] * 6,
        "support": {
            "search_endpoints": None,
            "reference_endpoint": {"status": "supported", "coordinate": 0.0},
            "dividing_surface_endpoint": {
                "status": "masked", "coordinate": 0.85, "bracket_centers": [0.84, 0.86],
            },
        },
    }
    decision = auto_rate._pmf_decision(pmf_masked, state, config)
    assert decision["action"] == "refine_windows"
    assert any(np.isclose(c, 0.84) for c in decision["centers"])

    pmf_ok = deepcopy(pmf_masked)
    pmf_ok["ready"] = True
    pmf_ok["support"]["dividing_surface_endpoint"] = {"status": "supported", "coordinate": 0.85}
    assert auto_rate._pmf_decision(pmf_ok, state, config)["action"] == "recrossing"


def test_rpmdrate_branch_error_roundtrips_through_pickle():
    original = RPMDrateBranchError(1.25, 2.5)
    restored = pickle.loads(pickle.dumps(original))
    assert isinstance(restored, RPMDrateBranchError)
    assert str(restored) == str(original)
    assert restored.branch == original.branch


def test_auto_rate_sampling_and_checkpoint_defaults_avoid_io_thrash():
    spec = JobSpec.from_file(EXAMPLES / "automatic.inp")
    config, _ = spec.resolve()
    dt = config["dt_au"]
    assert config["output"]["checkpoint_steps"] == time_steps("500 fs", dt)
    assert config["sampling"]["equilibration_steps"] == time_steps("500 fs", dt)
    assert config["sampling"]["interval_steps"] == time_steps("5 fs", dt)
    assert config["adaptive_umbrella"]["pilot_equilibration_steps"] == time_steps("200 fs", dt)
    assert config["adaptive_umbrella"]["max_pilot_steps"] == time_steps("10000 fs", dt)
    assert config["adaptive_umbrella"]["max_rounds"] == 12
    assert config["recrossing"]["equilibration_steps"] == time_steps("100 fs", dt)
    assert config["recrossing"]["parent_thermostat"]["andersen_interval"] == time_steps("20 fs", dt)

    spec_time = JobSpec.from_file(EXAMPLES / "automatic.inp")
    spec_time.data["sampling"] = {"andersen_interval": "40 fs"}
    cfg_time, _ = spec_time.resolve()
    assert cfg_time["sampling"]["andersen_interval"] == time_steps("40 fs", cfg_time["dt_au"])


def test_auto_recrossing_scales_equilibration_when_parent_spacing_increases():
    options = {
        "parent_replicas": 4, "parent_samples": 16, "child_pairs": 2,
        "child_steps": 50, "equilibration_steps": 20, "parent_interval_steps": 10,
        "plateau_fraction": 0.25,
    }
    result = {
        "kappa": 0.5, "kappa_standard_error": 0.1, "plateau_drift": 0.0,
        "plateau_detected": False,
        "plateau_diagnostics": {"tail_samples": 10, "absolute_tolerance": 0.05,
                                "maximum_tail_deviation": 0.01},
        "rate_uncertainty": {
            "parent_block_lengths": {"0": 3},
            "recrossing_support": {"independent_parent_chains": 4,
                                   "nonzero_flux_parent_configurations": 64},
        },
    }
    updated, actions = auto_recrossing._next_options(result, [], options, 0.1)
    assert "increase_parent_spacing" in actions
    assert updated["parent_interval_steps"] == 30
    assert updated["equilibration_steps"] >= 4 * updated["parent_interval_steps"]


def _signed_plan(plan):
    clean = {k: v for k, v in plan.items() if k != "checksum"}
    canonical = json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {**clean, "checksum": hashlib.sha256(canonical.encode()).hexdigest()}


def test_report_sampling_accepts_schema4_per_window_stiffness(tmp_path):
    plan = _signed_plan({
        "schema_version": 4,
        "status": "frozen",
        "overlap_metric": "normalized_mbar_cosine",
        "stiffness_policy": "per_window_moments",
        "centers": [[0.0], [0.5], [1.0]],
        "stiffness": [[[2.0]], [[8.0]], [[4.0]]],
        "options": {"target_overlap": 0.03, "min_effective_samples": 20.0},
        "pilot_samples_used_in_production": 0,
        "rounds": [{
            "round": 0, "overlap_metric": "normalized_mbar_cosine",
            "centers": [[0.0], [0.5], [1.0]], "spanning_overlap": 0.2,
            "effective_samples_per_window": [30.0, 35.0, 28.0],
            "pilot": {"production_steps": 200},
        }],
    })
    (tmp_path / "adaptive-plan.json").write_text(json.dumps(plan))
    (tmp_path / "checkpoints").mkdir()
    for i, (c, k) in enumerate((([0.0], [[2.0]]), ([0.5], [[8.0]]), ([1.0], [[4.0]]))):
        np.savez(
            tmp_path / "checkpoints" / f"window_{i:05d}_replica_0000.npz",
            values=np.array([[c[0] - 0.02], [c[0] + 0.02]]),
            center=np.array(c),
            stiffness=np.array(k),
        )
    run = {
        "id": "r", "label": "auto", "path": str(tmp_path),
        "_config": {"adaptive_umbrella": {"enabled": True}},
        "_plots": [], "_sources": {}, "metrics": {}, "findings": [], "skipped": [],
    }
    report_sampling.collect_sampling(
        run, tmp_path, {"task": "fes", "units": ["dimensionless"]},
        [("xi (dimensionless)", 1.0)], "hartree",
    )
    windows = run["sampling_diagnostics"]["sampling"]["windows"]
    assert [row["stiffness_atomic"] for row in windows] == [[[2.0]], [[8.0]], [[4.0]]]
    assert run["sampling_diagnostics"]["sampling"]["adaptive"]["schema_version"] == 4
    assert run["sampling_diagnostics"]["sampling"]["adaptive"]["overlap_metric"] == "normalized_mbar_cosine"


def test_reporting_follows_active_auto_rate_generation_directory(tmp_path):
    run_dir = tmp_path / "moved-run"
    gen1 = run_dir / "umbrella-generation-001"
    gen1.mkdir(parents=True)
    write_json(run_dir / "results" / "summary.json", {
        "task": "rate", "status": "auto_rate_incomplete", "temperature_K": 1000.0,
        "beads": 1, "warnings": [],
    })
    # Point to an old unmoved absolute path to exercise basename fallback too.
    write_json(run_dir / "auto-rate" / "state.json", {
        "schema_version": 1, "phase": "pmf", "generation": 1, "round": 1,
        "sampling_directory": "/nonexistent/original/umbrella-generation-001",
    })
    plan = _signed_plan({
        "schema_version": 4, "status": "incomplete",
        "failure_reason": "max_rounds before overlap/effective-sample targets",
        "overlap_metric": "normalized_mbar_cosine",
        "centers": [[0.0], [1.0]], "stiffness": [[[2.0]], [[4.0]]],
        "options": {"target_overlap": 0.03, "min_effective_samples": 20.0},
        "pilot_samples_used_in_production": 0,
        "rounds": [{
            "round": 0, "overlap_metric": "normalized_mbar_cosine",
            "centers": [[0.0], [1.0]], "spanning_overlap": 0.01,
            "effective_samples_per_window": [12.0, 15.0],
            "pilot": {"production_steps": 200},
        }],
    })
    (gen1 / "adaptive-plan.json").write_text(json.dumps(plan))
    report = collect_run(run_dir, energy_unit="hartree")
    assert report["metrics"]["umbrella_adaptive_status"] == "incomplete"
    assert report["sampling_diagnostics"]["umbrella"]["adaptive"]["schema_version"] == 4


def test_prepare_rate_infers_equivalent_paths_for_symmetric_reactants():
    # Direct unit test of automorphism inference for H+H2, H+HD, H+CH4, Cl+HBr
    h3 = prepare._infer_equivalent_paths(
        [[0], [1, 2]], {(1, 2)}, [[0, 1]], [[1, 2]],
        ("H", "H", "H"), [1.008, 1.008, 1.008],
    )
    assert h3 == [[0, 2, 1]]

    h_hd = prepare._infer_equivalent_paths(
        [[0], [1, 2]], {(1, 2)}, [[0, 1]], [[1, 2]],
        ("H", "H", "H"), [1.008, 1.008, 2.014],
    )
    assert h_hd == []

    h_ch4 = prepare._infer_equivalent_paths(
        [[0], [1, 2, 3, 4, 5]], {(1, 2), (1, 3), (1, 4), (1, 5)}, [[0, 2]], [[1, 2]],
        ("H", "C", "H", "H", "H", "H"), [1.008, 12.0, 1.008, 1.008, 1.008, 1.008],
    )
    assert len(h_ch4) == 3
    assert set(tuple(p) for p in h_ch4) == {
        (0, 1, 3, 2, 4, 5),
        (0, 1, 4, 3, 2, 5),
        (0, 1, 5, 3, 4, 2),
    }

    cl_hbr = prepare._infer_equivalent_paths(
        [[0], [1, 2]], {(1, 2)}, [[0, 1]], [[1, 2]],
        ("Cl", "H", "Br"), [35.45, 1.008, 79.90],
    )
    assert cl_hbr == []

    # Full prepare_rate on examples/rate/automatic.inp (definition="infer"):
    # ToyExchange fixes atom 1 as central (non-PIPES), so PES-symmetry checking
    # must reject [0, 2, 1] with a clear diagnostic warning.
    spec = JobSpec.from_file(EXAMPLES / "automatic.inp")
    config, system = spec.resolve()
    prepared = prepare.prepare_rate(config, system, numerical=True)
    assert prepared["ready"]
    assert "equivalent_paths" not in prepared["reaction"]
    assert any(
        "break PES permutation invariance" in line and "[0, 2, 1]" in line
        for line in prepared["diagnostics"]
    )

    # Invalid entry_side is rejected cleanly at validation time
    bad_spec = JobSpec.from_file(EXAMPLES / "automatic.inp")
    bad_spec.data["reaction"] = {"definition": "infer", "entry_side": "plus"}
    with pytest.raises(InputError, match="entry_side must be 0 or 1"):
        bad_spec.resolve()


def test_schema4_optional_softening_stiffness_limit_and_4x_ramp():
    centers = np.arange(3.0)[:, None]
    noise = np.tile([-1.0, 1.0], 100)[:, None]
    plan = {
        "initial_stiffness": np.full((3, 1, 1), 4.0).tolist(),
        "options": {"min_effective_samples": 20.0, "adapt_stiffness": True},
    }
    # 1. All targets already met and centered -> narrow flat window does NOT block freezing
    streams_flat = [{"window": i, "samples": c + noise * 0.1} for i, c in enumerate(centers)]
    report_met = {
        "target_met": True,
        "effective_samples_per_window": [100.0, 100.0, 100.0],
        "next_centers": centers.tolist(),
    }
    kept = adaptive._window_stiffness_decision(
        streams_flat, centers, np.full((3, 1, 1), 4.0), 1.0, (None,), report_met, plan
    )
    assert not kept["changed"]
    assert kept["centering_target_met"]
    assert all(w["reason"] == "targets_met_keep_stiffness" for w in kept["windows"])

    # 2. Displaced window already at 1024x upper cap -> reports terminal stiffness_limit
    streams_shifted = [
        {"window": 0, "samples": centers[0] + noise * 0.5},
        {"window": 1, "samples": centers[1] + 2.0 + noise * 0.5},
        {"window": 2, "samples": centers[2] + noise * 0.5},
    ]
    capped_k = np.array([[[4.0]], [[4.0 * 1024.0]], [[4.0]]])
    report_unmet = {
        "target_met": False,
        "effective_samples_per_window": [100.0, 100.0, 100.0],
        "next_centers": centers.tolist(),
    }
    at_limit = adaptive._window_stiffness_decision(
        streams_shifted, centers, capped_k, 1.0, (None,), report_unmet, plan
    )
    assert not at_limit["changed"]
    assert not at_limit["centering_target_met"]
    assert at_limit["reason"] == "stiffness_limit"
    assert at_limit["windows"][1]["reason"] == "stiffness_limit"

    # 3. Severe displacement (shift > 1.0) ramps up to 4x in one round
    ramped = adaptive._window_stiffness_decision(
        streams_shifted, centers, np.full((3, 1, 1), 4.0), 1.0, (None,), report_unmet, plan
    )
    assert ramped["windows"][1]["factor"] == pytest.approx(4.0)


def test_pmf_decision_uses_barrier_ratio_and_gates_ui_mbar_discrepancy():
    config = {
        "beta": 1.0,
        "rate": {"auto": {"target_relative_error": 0.1, "pmf_relative_error": 0.01}},
    }
    frozen = {"umbrella": {"centers_au": [[0.0], [0.5], [1.0]], "stiffness_au": [[1.0]]}}
    state = {
        "sampling_config": {"adaptive_umbrella": {"max_windows": 10, "min_spacing": 0.05}},
        "frozen_config": frozen,
    }
    # Barrier relative error is 5x target while QTST error is below target -> growth = 2.0
    pmf = {
        "ready": True, "barrier_standard_error_hartree": 0.005,
        "free_energy_barrier_hartree": 0.1, "pmf_bootstrap_barriers": [0.095, 0.105],
        "uncertainty": {"available": True, "reasons": []},
        "effective_samples_per_stream": [40.0] * 6,
    }
    dec = auto_rate._pmf_decision(pmf, state, config)
    assert dec["action"] == "add_replicas"
    assert dec["growth_factor"] == pytest.approx(2.0)

    # Discrepant UI/MBAR comparison blocks recrossing and triggers refinement (or stop at cap)
    pmf_ui_bad = {
        "ready": True, "barrier_standard_error_hartree": 0.0005,
        "free_energy_barrier_hartree": 0.1, "pmf_bootstrap_barriers": [0.0995, 0.1005],
        "uncertainty": {"available": True, "reasons": []},
        "effective_samples_per_stream": [40.0] * 6,
        "ui_mbar_comparison": {"status": "discrepant", "mbar_minus_ui_hartree": 0.05},
    }
    dec_refine = auto_rate._pmf_decision(pmf_ui_bad, state, config)
    assert dec_refine["action"] == "refine_windows"
    assert dec_refine["reason"] == "ui_mbar_discrepancy"

    state_capped = deepcopy(state)
    state_capped["sampling_config"]["adaptive_umbrella"]["max_windows"] = 3
    dec_stop = auto_rate._pmf_decision(pmf_ui_bad, state_capped, config)
    assert dec_stop["action"] == "stop"
    assert dec_stop["reason"] == "ui_mbar_discrepancy"


def test_ui_rate_pmf_flags_search_range_boundary_maximum():
    rng = np.random.default_rng(7)
    centers = np.linspace(0.0, 1.0, 5)
    stiffness = np.full(5, 25.0)
    # Linearly increasing slope pushes biased means slightly right -> monotone increasing PMF
    samples = [rng.normal(c - 0.08, 0.05, size=200) for c in centers]
    edges = np.linspace(-0.2, 1.2, 41)
    sampled = {
        "data": {
            "connected": True,
            "statistical_inefficiency": np.ones(5),
            "effective_samples_per_stream": np.full(5, 200.0),
            "weight_ess": 1000.0,
            "edges": [edges],
            "mask": np.zeros(40, dtype=bool),
            "free_energy": np.zeros(40),
            "raw_count": np.full(40, 20),
        }
    }
    options = {
        "points": 51, "search_range": [0.0, 1.0], "xi_star": None,
        "bootstrap": 0, "analysis_seed": 0,
    }
    est = rate_pmf._ui_rate_pmf(sampled, {"beta": 10.0}, centers, samples, stiffness, options)
    assert est["support"]["search_boundary_hit"] is True
    assert any("edge of rate.pmf_search_range" in w for w in est["warnings"])


def test_auto_rate_classified_as_beta_while_manual_rate_stays_stable():
    assert classify_stability({"task": "rate"})["level"] == "stable"
    assert classify_stability({"task": "rate", "rate": {"auto": False}})["level"] == "stable"
    assert classify_stability({"task": "rate", "rate": {"auto": {"enabled": False}}})["level"] == "stable"
    beta_bool = classify_stability({"task": "rate", "rate": {"auto": True}})
    assert beta_bool["level"] == "beta"
    assert any(o["selector"] == "feature:auto_rate" for o in beta_bool["overrides"])
    beta_dict = classify_stability({"task": "rate", "rate": {"auto": {"precision": "normal"}}})
    assert beta_dict["level"] == "beta"


def test_extend_auto_rate_budget_recovers_from_pmf_budget_exhausted(tmp_path, monkeypatch):
    config = {
        "task": "rate", "beta": 1.0, "temperature_K": 300.0, "beads": 1,
        "dt_au": 0.01, "seed": 7, "native": False,
        "potential": {"provider": "free"},
        "sampling": {"equilibration_steps": 5, "production_steps": 20,
                     "sample_interval": 1, "andersen_interval": 10, "replicas": 2},
        "umbrella": {"centers_au": [[0.0], [0.5], [1.0]], "stiffness_au": [[1.0]]},
        "adaptive_umbrella": {"enabled": True, "max_windows": 10},
        "rate": {"auto": {"max_rounds": 1, "target_relative_error": 0.1}},
        "recrossing": {"equilibration_steps": 5, "parent_interval_steps": 2, "child_steps": 20},
        "output": {"checkpoint_steps": 10},
    }
    system = System(("H",), np.ones(1), np.zeros((1, 3)))
    monkeypatch.setattr(auto_rate, "_prepare", lambda cfg, sys, *a: (cfg, sys))
    monkeypatch.setattr(auto_rate, "_production_hook", lambda *a: None)

    def sample(cfg, sys, output, **kwargs):
        steps = kwargs.get("production_steps", cfg["sampling"]["production_steps"])
        frozen = deepcopy(cfg)
        frozen.pop("adaptive_umbrella", None)
        return {"sampling_config": frozen, "steps": steps}

    def analyze(sampled, *args):
        noisy = sampled["steps"] == 20
        err = 0.2 if noisy else 0.005
        pmf = {
            "ready": True, "status": "ready", "warnings": [], "method": "ui",
            "barrier_standard_error_hartree": err, "free_energy_barrier_hartree": 1.0,
            "pmf_bootstrap_barriers": [1.0 - err, 1.0 + err],
            "uncertainty": {"available": True, "reasons": []},
            "effective_samples_per_stream": [5.0 if noisy else 40.0] * 6,
        }
        return pmf, [{}]

    monkeypatch.setattr(auto_rate, "sample_umbrellas", sample)
    monkeypatch.setattr(auto_rate, "_pmf_and_parent_tasks", analyze)
    monkeypatch.setattr(
        auto_recrossing, "run_auto_recrossing",
        lambda *a, **k: {"status": "complete", "sampling_converged": True, "rate_cm3_s": 1.5},
    )

    first = auto_rate.run_auto_rate(config, system, tmp_path)
    assert first["status"] == "auto_rate_incomplete"
    assert first["automatic_rate"]["reason"] == "pmf_budget_exhausted"

    auto_rate.extend_auto_rate_budget(tmp_path, 3)
    resumed = auto_rate.run_auto_rate(config, system, tmp_path)
    assert resumed["sampling_converged"] is True
    assert resumed["rate_cm3_s"] == 1.5


def test_progress_reader_reports_auto_rate_stages_without_fake_percent(tmp_path):
    gen1 = tmp_path / "umbrella-generation-001"
    pilot_ckpt = gen1 / "adaptation" / "round_002" / "checkpoints" / "window_00000_replica_0000.npz"
    atomic_savez(pilot_ckpt, elapsed=450)
    write_json(gen1 / "adaptive-plan.json", {"status": "adapting", "next_round": 2})
    write_json(tmp_path / "auto-rate" / "state.json", {
        "schema_version": 1, "phase": "pmf", "generation": 1, "round": 2,
        "sampling_directory": str(gen1),
    })
    cfg = {"task": "rate", "rate": {"auto": {"precision": "normal"}}}
    snap = CheckpointProgress(tmp_path, cfg).snapshot()
    assert snap["stage"] == "auto pmf gen 1 (aus pilot round 2)"
    assert snap["completed_steps"] == 450
    assert snap["total_steps"] is None
    assert snap["percent"] is None

    # Now simulate recrossing round 1
    write_json(gen1 / "adaptive-plan.json", {"status": "frozen", "next_round": 3})
    atomic_savez(gen1 / "checkpoints" / "window_00000_replica_0000.npz", elapsed=1000)
    rec_round = tmp_path / "auto-rate" / "recrossing" / "round-001"
    atomic_savez(rec_round / "checkpoints" / "parent_0000.npz", elapsed=80)
    atomic_savez(rec_round / "checkpoints" / "child_0000_00000_0000.npz", numerator=np.zeros(25))
    write_json(tmp_path / "auto-rate" / "state.json", {
        "schema_version": 1, "phase": "recrossing", "generation": 1, "round": 2,
        "sampling_directory": str(gen1),
    })
    snap_rec = CheckpointProgress(tmp_path, cfg).snapshot()
    assert snap_rec["stage"] == "auto recrossing round-001 child"
    assert snap_rec["completed_steps"] == 1000 + 80 + 50  # paired children count 2x
    assert snap_rec["total_steps"] is None
    assert snap_rec["percent"] is None
