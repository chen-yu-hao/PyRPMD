"""Regression tests for automatic rate workflow, AUS, input, and UX fixes."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from pyrpmd.checkpoint import atomic_savez
from pyrpmd.input import InputError, JobSpec
from pyrpmd.io import write_json
from pyrpmd.progress_readers import CheckpointProgress
from pyrpmd.runner import propagation_backend_plan, resume_run, run
from pyrpmd.system import System
from pyrpmd.units import time_steps
from pyrpmd.workflows import adaptive_umbrella as adaptive
from pyrpmd.workflows import auto_rate, auto_recrossing, fes, prepare
from pyrpmd.workflows.rate_options import _parent_thermostat


EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "rate"


def _minimal_auto_rate_config():
    return {
        "task": "rate", "beta": 1.0, "temperature_K": 300.0, "beads": 1,
        "dt_au": 0.01, "seed": 7, "native": False,
        "potential": {"provider": "free"},
        "sampling": {"equilibration_steps": 5, "production_steps": 20,
                     "sample_interval": 1, "andersen_interval": 10, "replicas": 2},
        "umbrella": {"centers_au": [[0.0], [0.5], [1.0]], "stiffness_au": [[1.0]]},
        "adaptive_umbrella": {"enabled": True, "max_windows": 10, "min_spacing": 0.05},
        "rate": {"auto": {"max_rounds": 3, "target_relative_error": 0.1,
                          "pmf_relative_error": 0.01}},
        "recrossing": {"equilibration_steps": 5, "parent_interval_steps": 2,
                       "child_steps": 20},
        "output": {"checkpoint_steps": 10},
    }


def _auto_state(config=None):
    cfg = _minimal_auto_rate_config() if config is None else deepcopy(config)
    frozen = deepcopy(cfg)
    frozen.pop("adaptive_umbrella", None)
    return {"sampling_config": cfg, "frozen_config": frozen, "history": []}


def _ready_pmf(error=0.005, ess=40.0):
    return {
        "ready": True, "status": "ready", "warnings": [], "method": "mbar",
        "xi_star": 1.0,
        "barrier_standard_error_hartree": error,
        "free_energy_barrier_hartree": 1.0,
        "pmf_bootstrap_barriers": [1.0 - error, 1.0 + error],
        "uncertainty": {"available": True, "reasons": []},
        "effective_samples_per_stream": [ess] * 6,
        "support": {"search_boundary_hit": False, "search_range": [0.0, 1.05]},
    }


# ---------------------------------------------------------------------------
# P0 #1b: Log-domain coverage diagnostic under extreme MBAR weights
# ---------------------------------------------------------------------------

def test_coverage_diagnostic_avoids_float64_underflow_on_tiny_weights():
    options = {
        "coverage_bins": [2], "coverage_ranges": [[-1.0, 1.0]],
        "min_bin_effective_samples": 1.55, "target_coverage": 1.0,
    }
    values = np.array([[-0.5]] * 3 + [[0.5]] * 3)
    base_weights = np.array([1.0, 1.0, 2.0, 3.0, 3.0, 3.0])
    factors = np.array([1.0, 1.0, 2.0, 2.0, 2.0, 2.0])

    # Linear weights at 1e-250 are representable in float64, but weights**2 == 0.0!
    tiny_weights = base_weights * 1e-250
    assert np.all(tiny_weights > 0.0)
    assert np.all(tiny_weights ** 2 == 0.0)

    report, _, ess, _ = adaptive._coverage_diagnostic(
        values, tiny_weights, factors, [None], options,
    )
    np.testing.assert_allclose(report["effective_samples"], [1.6, 1.5], rtol=1e-12)
    np.testing.assert_allclose(ess, [1.6, 1.5], rtol=1e-12)
    assert report["sample_counts"] == [3, 3]
    assert report["fraction"] == pytest.approx(0.5)

    # Extreme log_weights (-5000) where even exp(log_weights) == 0.0 in float64.
    extreme_lw = np.log(base_weights) - 5000.0
    assert np.all(np.exp(extreme_lw) == 0.0)
    report_lw, _, ess_lw, _ = adaptive._coverage_diagnostic(
        values, np.zeros_like(base_weights), factors, [None], options,
        log_weights=extreme_lw,
    )
    np.testing.assert_allclose(report_lw["effective_samples"], [1.6, 1.5], rtol=1e-12)
    np.testing.assert_allclose(ess_lw, [1.6, 1.5], rtol=1e-12)


def test_coverage_diagnostic_log_domain_2d_and_right_edge_inclusive():
    options = {
        "coverage_bins": [2, 2], "coverage_ranges": [[0.0, 2.0], [0.0, 2.0]],
        "min_bin_effective_samples": 1.0, "target_coverage": 0.5,
    }
    # Include an exact upper-edge point [2.0, 2.0] which must fall into cell (1, 1).
    values = np.array([[0.5, 0.5], [0.5, 0.5], [2.0, 2.0], [1.5, 1.5]])
    lw = np.array([-2000.0, -2000.0, -3000.0, -3000.0])
    factors = np.array([1.0, 1.0, 2.0, 2.0])
    report, _, ess, _ = adaptive._coverage_diagnostic(
        values, np.zeros(4), factors, [None, None], options, log_weights=lw,
    )
    assert report["sample_counts"] == [[2, 0], [0, 2]]
    np.testing.assert_allclose(ess, [[2.0, 0.0], [0.0, 1.0]], rtol=1e-12)
    assert report["target_met"] is True


def test_production_diagnostic_reconstructs_underflowed_log_weights_without_solving(monkeypatch):
    # Simulate an edge tail excursion collapsing linear data["weights"] to 0 in other windows.
    rng = np.random.default_rng(11)
    centers = [[0.0], [0.5], [1.0]]
    beta = 100.0
    k = 50.0
    streams = [
        {"window": i, "replica": 0, "samples": np.asarray(c) + rng.normal(0.0, 0.01, (80, 1)),
         "center": c, "stiffness": [[k]]}
        for i, c in enumerate(centers)
    ]
    # Add one far tail frame in window 2 so linear weights in windows 0 and 1 underflow to 0.
    streams[2]["samples"][-1, 0] = 2.5
    n_tot = sum(len(s["samples"]) for s in streams)
    data = {
        "overlap": np.full((3, 3), 1.0 / 3.0),
        "connected": True,
        "effective_samples_per_stream": np.full(3, 50.0),
        "statistical_inefficiency": np.ones(3),
        "window_free_energies": np.zeros(3),
        "weights": np.zeros(n_tot),
    }
    data["weights"][-1] = 1.0  # linear weights underflowed everywhere except the tail frame!
    plan = {
        "schema_version": 4,
        "overlap_metric": adaptive.NORMALIZED_OVERLAP_METRIC,
        "centers": centers,
        "options": adaptive.adaptive_options({
            "adaptive_umbrella": {
                "enabled": True, "coverage_bins": [3], "coverage_ranges": [[-0.1, 1.1]],
                "min_bin_effective_samples": 5.0, "target_coverage": 1.0,
                "min_effective_samples": 20.0, "target_overlap": 0.03,
            }
        }),
        "production_seed": 7,
        "rounds": [{"pilot": {"production_steps": 100},
                    "effective_sample_observables": adaptive.CV_CORRELATION_OBSERVABLES}],
    }
    monkeypatch.setattr(adaptive, "solve_mbar", lambda *a, **kw: pytest.fail("must not re-solve MBAR"))
    prod = adaptive._production_diagnostic(
        {"data": data, "streams": streams}, plan, [None], beta=beta,
    )
    assert prod["coverage"]["target_met"] is True
    assert all(val > 5.0 for val in prod["coverage"]["effective_samples"])


# ---------------------------------------------------------------------------
# P0 #1c: auto_rate._pmf_decision handling weight_ess_collapse
# ---------------------------------------------------------------------------

def test_pmf_decision_refines_or_stops_on_weight_ess_collapse_never_extends_time():
    config = _minimal_auto_rate_config()
    state = _auto_state(config)
    pmf = {
        "ready": False,
        "status": "unsupported_pmf",
        "failure_reason": "weight_ess_collapse",
        "barrier_standard_error_hartree": None,
        "free_energy_barrier_hartree": None,
        "pmf_bootstrap_barriers": [],
        "uncertainty": {"available": False, "reasons": ["weight_ess_collapse"]},
        "effective_samples_per_stream": [80.0] * 6,
        "support": {"histogram": {"centers": [0.1, 0.3, 0.5, 0.7, 0.9]}, "failure_reason": "weight_ess_collapse"},
        "gates": [{"name": "global_weight_ess", "passed": False, "value": 1.0, "minimum": 2.0}],
        "weight_diagnostics": {
            "global_kish_ess": 1.0,
            "evaluated_domain_kish_ess": 1.0,
            "dominant_frame": {"in_evaluated_domain": True, "coordinate": 0.75},
            "per_stream": [
                {"stream": 0, "max_normalized_weight": 1e-4, "weight_fraction": 0.01},
                {"stream": 1, "max_normalized_weight": 0.99, "weight_fraction": 0.99},
                {"stream": 2, "max_normalized_weight": 1e-4, "weight_fraction": 0.01},
            ],
        },
        "window_moments": [
            {"stream": 0, "center": 0.0},
            {"stream": 1, "center": 0.5},
            {"stream": 2, "center": 1.0},
        ],
    }

    # With room for new windows and an in-domain collapse, refine around the dominant region.
    dec = auto_rate._pmf_decision(pmf, state, config)
    assert dec["action"] == "refine_windows"
    assert dec["reason"] == "weight_ess_collapse"
    assert any(np.isclose(c, 0.75) for c in dec["centers"])

    # When max_windows is saturated, stop with actionable diagnostic (NEVER extend_time).
    capped_state = deepcopy(state)
    capped_state["sampling_config"]["adaptive_umbrella"]["max_windows"] = 3
    dec_stop = auto_rate._pmf_decision(pmf, capped_state, config)
    assert dec_stop["action"] == "stop"
    assert dec_stop["reason"] == "weight_ess_collapse"
    assert "weight_ess_collapse" in dec_stop["message"]

    # When dominant frame is outside the evaluated domain, do not waste rounds refining interior windows.
    pmf_tail = deepcopy(pmf)
    pmf_tail["weight_diagnostics"]["dominant_frame"] = {
        "in_evaluated_domain": False, "coordinate": 1.35,
    }
    dec_tail = auto_rate._pmf_decision(pmf_tail, state, config)
    assert dec_tail["action"] == "stop"
    assert dec_tail["reason"] == "weight_ess_collapse"

    # After 2 prior weight-collapse refinements, stop cleanly instead of looping.
    repeated_state = deepcopy(state)
    repeated_state["history"] = [
        {"decision": {"action": "refine_windows", "reason": "weight_ess_collapse"}},
        {"decision": {"action": "refine_windows", "reason": "weight_ess_collapse"}},
    ]
    dec_rep = auto_rate._pmf_decision(pmf, repeated_state, config)
    assert dec_rep["action"] == "stop"
    assert dec_rep["reason"] == "weight_ess_collapse"


# ---------------------------------------------------------------------------
# P1 #6: Resume skips redundant numerical _prepare using cached preparation.json
# ---------------------------------------------------------------------------

def test_auto_rate_resume_reuses_cached_preparation_and_falls_back_on_corruption(tmp_path, monkeypatch):
    spec = JobSpec.from_file(EXAMPLES / "automatic.inp")
    spec.data.update(beads=1, seed=72)
    spec.data["dynamics"] = {"timestep": "0.01 fs", "loop_backend": "python"}
    spec.data["sampling"] = {"equilibration_steps": 2, "production_steps": 8,
                             "sample_interval": 1}
    spec.data["umbrella"] = {"centers": [-0.05, 0.5, 1.1]}
    spec.data["adaptive_umbrella"] = {
        "pilot_steps": 8, "pilot_equilibration_steps": 2, "max_rounds": 1,
        "max_windows": 3, "min_effective_samples": 1e6,
    }
    output = tmp_path / "cached-prep"

    prepare_calls = []
    orig_prepare_rate = prepare.prepare_rate

    def counting_prepare_rate(*args, **kwargs):
        if kwargs.get("numerical"):
            prepare_calls.append(1)
        return orig_prepare_rate(*args, **kwargs)

    monkeypatch.setattr(prepare, "prepare_rate", counting_prepare_rate)
    monkeypatch.setattr("pyrpmd.workflows.rate_pmf.prepare_rate", counting_prepare_rate)

    # Fresh run performs numerical preparation once.
    first = run(spec, output=output)
    assert first["status"] == "auto_rate_incomplete"
    assert first["automatic_rate"]["reason"] == "aus_budget_exhausted"
    assert len(prepare_calls) == 1
    assert (output / "preparation.json").is_file()
    saved_state = json.loads((output / "auto-rate" / "state.json").read_text())
    assert saved_state.get("preparation_fingerprint")
    assert saved_state.get("preparation_sha256")

    # Resume reuses cached preparation.json with ZERO numerical prepare_rate calls!
    resumed = resume_run(output)
    assert resumed["automatic_rate"] == first["automatic_rate"]
    assert len(prepare_calls) == 1

    # Execution-only parallel override on resume STILL reuses cached preparation.json.
    resumed_par = resume_run(output, parallel={"workers": 1})
    assert resumed_par["automatic_rate"] == first["automatic_rate"]
    assert len(prepare_calls) == 1

    # Corrupting preparation.json triggers a clean fallback to full numerical preparation.
    (output / "preparation.json").write_text("{corrupted json", encoding="utf-8")
    repaired = resume_run(output)
    assert repaired["automatic_rate"] == first["automatic_rate"]
    assert len(prepare_calls) == 2
    assert json.loads((output / "preparation.json").read_text())["ready"] is True

    # Deleting preparation.json also falls back cleanly.
    (output / "preparation.json").unlink()
    rebuilt = resume_run(output)
    assert rebuilt["automatic_rate"] == first["automatic_rate"]
    assert len(prepare_calls) == 3
    assert (output / "preparation.json").is_file()


# ---------------------------------------------------------------------------
# P1 #7 & P2: parent_thermostat.andersen_interval & default checkpoint_steps
# ---------------------------------------------------------------------------

def test_auto_rate_sets_physical_parent_thermostat_and_500fs_checkpoint_steps():
    # Default dt = 0.1 fs (automatic.inp)
    spec = JobSpec.from_file(EXAMPLES / "automatic.inp")
    cfg, _ = spec.resolve()
    dt = cfg["dt_au"]
    assert cfg["sampling"]["andersen_interval"] == time_steps("20 fs", dt)
    assert cfg["recrossing"]["parent_thermostat"]["andersen_interval"] == time_steps("20 fs", dt)
    assert _parent_thermostat(cfg) == (time_steps("20 fs", dt), "fixed")
    assert cfg["output"]["checkpoint_steps"] == time_steps("500 fs", dt)

    # Finer timestep dt = 0.05 fs -> 400 steps (20 fs), NOT hardcoded 10 steps (0.5 fs)!
    spec_fine = JobSpec.from_file(EXAMPLES / "automatic.inp")
    spec_fine.data["dynamics"] = {"timestep": "0.05 fs"}
    cfg_fine, _ = spec_fine.resolve()
    dt_fine = cfg_fine["dt_au"]
    assert cfg_fine["recrossing"]["parent_thermostat"]["andersen_interval"] == time_steps("20 fs", dt_fine) == 400
    assert _parent_thermostat(cfg_fine) == (400, "fixed")
    assert cfg_fine["output"]["checkpoint_steps"] == time_steps("500 fs", dt_fine) == 10000

    # Independent PMF stage clock: parent uses parent_dt, PMF uses pmf_dt
    spec_split = JobSpec.from_file(EXAMPLES / "automatic.inp")
    spec_split.data["dynamics"] = {"timestep": "0.05 fs"}
    spec_split.data["rate"]["pmf"] = {
        "method": "umbrella", "estimator": "mbar",
        "dynamics": {"timestep": "0.1 fs"},
    }
    cfg_split, _ = spec_split.resolve()
    assert cfg_split["recrossing"]["parent_thermostat"]["andersen_interval"] == 400
    assert cfg_split["rate"]["pmf_stage"]["config"]["sampling"]["andersen_interval"] == 200

    # Explicit user overrides are preserved
    spec_override = JobSpec.from_file(EXAMPLES / "automatic.inp")
    spec_override.data["dynamics"] = {"timestep": "0.05 fs"}
    spec_override.data["recrossing"] = {
        "parent": {
            "thermostat": {
                "type": "andersen", "schedule": "geometric",
                "mean_refresh_interval": "5 fs",
            }
        }
    }
    spec_override.data["output"] = {"checkpoint_steps": 1234}
    cfg_over, _ = spec_override.resolve()
    assert _parent_thermostat(cfg_over) == (100, "geometric")
    assert cfg_over["output"]["checkpoint_steps"] == 1234

    # Geometric schedule without explicit interval still gets physical 20 fs
    spec_geom = JobSpec.from_file(EXAMPLES / "automatic.inp")
    spec_geom.data["dynamics"] = {"timestep": "0.05 fs"}
    spec_geom.data["recrossing"] = {
        "parent": {"thermostat": {"type": "andersen", "schedule": "geometric"}}
    }
    cfg_geom, _ = spec_geom.resolve()
    assert _parent_thermostat(cfg_geom) == (400, "geometric")

    # Direct parent_thermostat override is preserved
    spec_direct = JobSpec.from_file(EXAMPLES / "automatic.inp")
    spec_direct.data["recrossing"] = {
        "parent_thermostat": {"thermostat": "andersen", "andersen_interval": 17}
    }
    cfg_direct, _ = spec_direct.resolve()
    assert _parent_thermostat(cfg_direct) == (17, "fixed")


# ---------------------------------------------------------------------------
# P1 #8: search_boundary_hit=True blocks futile recrossing
# ---------------------------------------------------------------------------

def test_search_boundary_hit_blocks_recrossing_and_stops_cleanly(tmp_path, monkeypatch):
    config = _minimal_auto_rate_config()
    state = _auto_state(config)
    pmf = _ready_pmf()
    pmf["xi_star"] = 0.645
    pmf["support"] = {"search_boundary_hit": True, "search_range": [0.0, 0.65]}

    decision = auto_rate._pmf_decision(pmf, state, config)
    assert decision["action"] == "stop"
    assert decision["reason"] == "search_boundary_hit"
    assert "pmf_search_range" in decision["message"]

    # End-to-end run_auto_rate: recrossing must never be invoked
    monkeypatch.setattr(auto_rate, "_prepare", lambda cfg, sys, *a: (cfg, sys))
    monkeypatch.setattr(auto_rate, "_production_hook", lambda *a: None)
    monkeypatch.setattr(
        auto_rate, "sample_umbrellas",
        lambda cfg, sys, out, **kw: {"sampling_config": {k: v for k, v in cfg.items() if k != "adaptive_umbrella"}},
    )
    monkeypatch.setattr(auto_rate, "_pmf_and_parent_tasks", lambda *a: (deepcopy(pmf), [{}]))
    monkeypatch.setattr(
        auto_recrossing, "run_auto_recrossing",
        lambda *a, **k: pytest.fail("recrossing must not run on search_boundary_hit"),
    )

    result = auto_rate.run_auto_rate(config, System(("H",), np.ones(1), np.zeros((1, 3))), tmp_path)
    assert result["status"] == "auto_rate_incomplete"
    assert result["sampling_converged"] is False
    assert result["rate_cm3_s"] is None
    assert result["automatic_rate"]["reason"] == "search_boundary_hit"
    assert "pmf_search_range" in result["automatic_rate"]["message"]

    with pytest.raises(ValueError, match="search_boundary_hit"):
        auto_rate.extend_auto_rate_budget(tmp_path, 10)


# ---------------------------------------------------------------------------
# P1 #9: stiffness_limit propagation & rejecting --auto-max-rounds on AUS halt
# ---------------------------------------------------------------------------

def test_stiffness_limit_propagates_and_rejects_auto_max_rounds(tmp_path, monkeypatch):
    config = _minimal_auto_rate_config()
    system = System(("H",), np.ones(1), np.zeros((1, 3)))
    monkeypatch.setattr(auto_rate, "_prepare", lambda cfg, sys, *a: (cfg, sys))

    def fail_stiffness(cfg, sys, output, **kw):
        write_json(Path(output) / "adaptive-plan.json", {
            "status": "incomplete",
            "failure_reason": "stiffness_limit before centering target",
            "next_round": 13,
            "rounds": [{"round": 12}],
        })
        raise RuntimeError("Adaptive umbrella targets were not reached; stiffness_limit before centering target")

    monkeypatch.setattr(auto_rate, "sample_umbrellas", fail_stiffness)

    result = auto_rate.run_auto_rate(config, system, tmp_path)
    assert result["status"] == "auto_rate_incomplete"
    assert result["sampling_converged"] is False
    assert result["rate_cm3_s"] is None
    assert result["automatic_rate"]["reason"] == "stiffness_limit"
    assert "stiffness_limit" in result["automatic_rate"]["aus_failure_reason"]
    assert any("stiffness limit" in w.lower() for w in result["warnings"])

    saved_summary = json.loads((tmp_path / "summary.json").read_text())
    assert saved_summary["automatic_rate"]["reason"] == "stiffness_limit"

    # Reject --auto-max-rounds on stiffness_limit
    for bad_target in (1, 2, 10):
        with pytest.raises(ValueError, match="stiffness_limit"):
            auto_rate.extend_auto_rate_budget(tmp_path, bad_target)


def test_resume_rejects_auto_max_rounds_after_aus_budget_exhausted_without_prepare(tmp_path, monkeypatch):
    spec = JobSpec.from_file(EXAMPLES / "automatic.inp")
    spec.data.update(beads=1, seed=72)
    spec.data["dynamics"] = {"timestep": "0.01 fs", "loop_backend": "python"}
    spec.data["sampling"] = {"equilibration_steps": 2, "production_steps": 8,
                             "sample_interval": 1}
    spec.data["umbrella"] = {"centers": [-0.05, 0.5, 1.1]}
    spec.data["adaptive_umbrella"] = {
        "pilot_steps": 8, "pilot_equilibration_steps": 2, "max_rounds": 1,
        "max_windows": 3, "min_effective_samples": 1e6,
    }
    output = tmp_path / "aus-halt"
    first = run(spec, output=output)
    assert first["automatic_rate"]["reason"] == "aus_budget_exhausted"

    state_before = (output / "auto-rate" / "state.json").read_bytes()
    monkeypatch.setattr(
        "pyrpmd.workflows.rate_pmf.prepare_rate",
        lambda *a, **k: pytest.fail("prepare_rate must not run when --auto-max-rounds is rejected"),
    )

    for target in (1, 2, 5):
        with pytest.raises(InputError, match="aus_budget_exhausted"):
            resume_run(output, auto_max_rounds=target)
    assert (output / "auto-rate" / "state.json").read_bytes() == state_before

    # Legacy pre-patch state.json (phase="pmf", no result, empty history, incomplete plan) is also rejected.
    legacy_state = json.loads(state_before.decode())
    legacy_state["phase"] = "pmf"
    legacy_state.pop("result", None)
    write_json(output / "auto-rate" / "state.json", legacy_state)
    with pytest.raises(InputError, match="aus_budget_exhausted"):
        resume_run(output, auto_max_rounds=2)

    # Reopening via adaptive_budget works cleanly and runs round 1!
    write_json(output / "auto-rate" / "state.json", json.loads(state_before.decode()))
    resumed = resume_run(output, adaptive_budget={"max_rounds": 2})
    plan = json.loads((output / "umbrella" / "adaptive-plan.json").read_text())
    assert len(plan["rounds"]) == 2
    assert resumed["automatic_rate"]["reason"] == "aus_budget_exhausted"


# ---------------------------------------------------------------------------
# P2: Schema-4 AUS per-window centering stiffness floor & pilot reuse
# ---------------------------------------------------------------------------

def test_schema4_centering_floor_prevents_softening_oscillation():
    centers = np.arange(3.0)[:, None]
    noise = np.tile([-1.0, 1.0], 100)[:, None]
    initial = np.full((3, 1, 1), 4.0)
    plan = {
        "initial_stiffness": initial.tolist(),
        "stiffness_floor_scales": [1.0 / 64.0] * 3,
        "options": {"min_effective_samples": 20.0, "adapt_stiffness": True},
    }
    # Round 0: window 1 is displaced -> stiffens by 2x (4.0 -> 8.0) and sets floor_scale[1] = 2.0
    streams_r0 = [
        {"window": 0, "samples": centers[0] + noise * 0.5},
        {"window": 1, "samples": centers[1] + 0.8 + noise * 0.5},
        {"window": 2, "samples": centers[2] + noise * 0.5},
    ]
    report_r0 = {
        "target_met": False,
        "effective_samples_per_window": [100.0, 100.0, 100.0],
        "next_centers": centers.tolist() + [[1.5]],
    }
    dec_r0 = adaptive._window_stiffness_decision(
        streams_r0, centers, initial, 1.0, (None,), report_r0, plan,
    )
    assert dec_r0["windows"][1]["reason"] == "increase_for_center_displacement"
    assert dec_r0["windows"][1]["factor"] == pytest.approx(2.0)
    assert dec_r0["windows"][1]["stiffness_floor_scale"] == pytest.approx(2.0)
    # Existing windows preserve their floors; newly inserted midpoint starts at 1/64
    assert dec_r0["next_stiffness_floor_scales"] == pytest.approx(
        [1.0 / 64.0, 2.0, 1.0 / 64.0, 1.0 / 64.0]
    )

    # Round 1: window 1 is now centered but narrow (width < 0.35).
    # Window 0 (no centering failure) may soften, while window 1 is held at centering_floor!
    next_centers = np.asarray(report_r0["next_centers"], float)
    next_k = np.asarray(dec_r0["next_stiffness"], float)
    plan_r1 = {
        "initial_stiffness": dec_r0["next_initial_stiffness"],
        "stiffness_floor_scales": dec_r0["next_stiffness_floor_scales"],
        "options": {"min_effective_samples": 20.0, "adapt_stiffness": True},
    }
    streams_r1 = [
        {"window": 0, "samples": next_centers[0] + noise * 0.08},
        {"window": 1, "samples": next_centers[1] + noise * 0.05},
        {"window": 2, "samples": next_centers[2] + noise * 0.2},
        {"window": 3, "samples": next_centers[3] + noise * 0.2},
    ]
    report_r1 = {
        "target_met": False,
        "effective_samples_per_window": [100.0] * 4,
        "next_centers": next_centers.tolist(),
    }
    dec_r1 = adaptive._window_stiffness_decision(
        streams_r1, next_centers, next_k, 1.0, (None,), report_r1, plan_r1,
    )
    assert dec_r1["windows"][1]["reason"] == "centering_floor"
    assert dec_r1["windows"][1]["factor"] == pytest.approx(1.0)
    assert np.asarray(dec_r1["next_stiffness"])[1, 0, 0] == pytest.approx(8.0)
    assert dec_r1["windows"][0]["reason"] == "soften_local_curvature"
    assert dec_r1["windows"][0]["factor"] < 1.0


def test_schema4_reuses_converged_unchanged_window_pilots(tmp_path, monkeypatch):
    # Create a 4-window 1D harmonic system where window 3 starts very stiff (narrow)
    # and softens while windows 0, 1, 2 are already well-behaved & unchanged.
    config = {
        "task": "fes", "beta": 1.0, "beads": 1, "dt_au": 0.03,
        "native": False, "seed": 41,
        "potential": {"provider": "builtin", "name": "harmonic", "params": {"k": 0.1}},
        "sampling": {"equilibration_steps": 10, "production_steps": 40,
                     "sample_interval": 1, "andersen_interval": 10, "replicas": 1},
        "cvs": [{"name": "x", "kind": "cartesian", "atom": 0, "axis": "x"}],
        "umbrella": {
            "centers_au": [[-1.5], [-0.5], [0.5], [1.5]],
            "stiffness_au": [[[3.0]], [[3.0]], [[3.0]], [[40.0]]],
        },
        "adaptive_umbrella": {
            "enabled": True, "adapt_stiffness": True,
            "pilot_steps": 120, "pilot_equilibration_steps": 20,
            "max_rounds": 6, "max_windows": 16,
            "target_overlap": 0.01, "min_effective_samples": 1.0,
        },
        "analysis": {"bins": [6], "bootstrap": 0},
        "output": {"checkpoint_steps": 30},
    }
    system = System(("H",), np.array([1.0]), np.zeros((1, 3)))

    simulated_by_round = {}
    orig_sample_window = adaptive._sample_window

    def tracking_sample_window(task):
        out_name = Path(task["output"]).name
        simulated_by_round.setdefault(out_name, []).append(task["window"])
        return orig_sample_window(task)

    monkeypatch.setattr(adaptive, "_sample_window", tracking_sample_window)

    result = fes.run_fes(config, system, tmp_path / "run", return_data=True)
    plan = json.loads((tmp_path / "run" / "adaptive-plan.json").read_text())
    assert plan["schema_version"] == 4
    assert plan["status"] == "frozen"
    assert plan["pilot_samples_used_in_production"] == 0
    assert len(plan["rounds"]) >= 2

    # Round 0 simulates all 4 windows; at least one later round reuses unchanged windows!
    assert sorted(simulated_by_round["round_000"]) == [0, 1, 2, 3]
    later_reused = [r for r in plan["rounds"][1:] if r.get("reused_windows")]
    assert later_reused, f"expected unchanged pilot reuse in later rounds: {simulated_by_round}"
    reused_round = later_reused[0]
    rname = f"round_{reused_round['round']:03d}"
    for win_str in reused_round["reused_windows"]:
        assert int(win_str) not in simulated_by_round.get(rname, [])
    assert all(len(s["samples"]) == 40 for s in result["streams"])


# ---------------------------------------------------------------------------
# P2 UX: AUS incomplete status stage & inferred rate propagation_plan
# ---------------------------------------------------------------------------

def test_progress_reader_reports_aus_incomplete_instead_of_umbrella_round0(tmp_path):
    umb = tmp_path / "umbrella"
    pilot_ckpt = umb / "adaptation" / "round_002" / "checkpoints" / "window_00000_replica_0000.npz"
    atomic_savez(pilot_ckpt, elapsed=320)
    write_json(umb / "adaptive-plan.json", {
        "status": "incomplete",
        "failure_reason": "max_rounds before overlap/effective-sample targets",
        "next_round": 3,
        "rounds": [{"round": 0}, {"round": 1}, {"round": 2}],
    })
    write_json(tmp_path / "auto-rate" / "state.json", {
        "schema_version": 1, "phase": "incomplete", "generation": 0, "round": 0,
        "sampling_directory": str(umb),
    })
    cfg = {"task": "rate", "rate": {"auto": {"precision": "normal"}}}
    snap = CheckpointProgress(tmp_path, cfg).snapshot()
    assert snap["stage"] == "auto pmf gen 0 (aus incomplete after round 2)"
    assert "(umbrella)" not in snap["stage"]
    assert snap["completed_steps"] == 320
    assert snap["total_steps"] is None
    assert snap["percent"] is None


def test_propagation_backend_plan_explains_deferred_inferred_rate_cv():
    spec = JobSpec.from_file(EXAMPLES / "automatic.inp")
    config, system = spec.resolve()
    plan = propagation_backend_plan(config, system)
    umbrella_entries = [entry for entry in plan if entry["stage"] == "umbrella"]
    assert len(umbrella_entries) == 1
    reason = umbrella_entries[0]["reason"]
    assert "at least one CV is required" not in reason
    assert "numerical TS preparation" in reason
    assert umbrella_entries[0]["backend"] == "unknown"


# ---------------------------------------------------------------------------
# Wave 4: Multi-replica per-window ESS gating & stiff-window dt advisory
# ---------------------------------------------------------------------------

def test_pmf_decision_multi_replica_ess_avoids_extreme_value_extend_time_dip():
    # Reproduce #38 Check 4: 24 windows x 16 replicas = 384 streams; med=104.4,
    # 1 single unlucky replica dips to 18.8 < 20 while error needs more replicas.
    k_win, reps = 24, 16
    centers = [[float(x)] for x in np.linspace(-0.05, 1.1, k_win)]
    config = _minimal_auto_rate_config()
    config["umbrella"] = {"centers_au": centers, "stiffness_au": [[1.0]]}
    state = _auto_state(config)

    ess_384 = np.full(k_win * reps, 104.4, dtype=float)
    ess_384[7 * reps + 3] = 18.8
    pmf = _ready_pmf(error=0.2, ess=104.4)
    pmf["effective_samples_per_stream"] = ess_384.tolist()

    # Window-major fallback layout (e.g. UI or no solver.stream_to_state)
    dec = auto_rate._pmf_decision(pmf, state, config)
    assert dec["action"] == "add_replicas"

    # Explicit solver.stream_to_state with shuffled stream order
    rng = np.random.default_rng(5)
    state_ids = np.repeat(np.arange(k_win), reps)
    perm = rng.permutation(len(ess_384))
    pmf_shuffled = deepcopy(pmf)
    pmf_shuffled["effective_samples_per_stream"] = ess_384[perm].tolist()
    pmf_shuffled["solver"] = {"stream_to_state": state_ids[perm].tolist()}
    assert auto_rate._pmf_decision(pmf_shuffled, state, config)["action"] == "add_replicas"

    # A genuinely stuck/frozen replica below the hard floor (10.0) MUST still extend_time.
    pmf_stuck = deepcopy(pmf)
    ess_stuck = ess_384.copy()
    ess_stuck[7 * reps + 3] = 4.0
    pmf_stuck["effective_samples_per_stream"] = ess_stuck.tolist()
    assert auto_rate._pmf_decision(pmf_stuck, state, config)["action"] == "extend_time"

    # A window whose median replica ESS is below 20 MUST still extend_time even if min >= 10.
    config_r4 = _minimal_auto_rate_config()
    state_r4 = _auto_state(config_r4)
    pmf_slow_win = _ready_pmf(error=0.2, ess=40.0)
    pmf_slow_win["effective_samples_per_stream"] = [
        12.0, 14.0, 16.0, 40.0,  # window 0: min=12 >= 10, sum=82 >= 40, median=15 < 20!
        50.0, 50.0, 50.0, 50.0,
        50.0, 50.0, 50.0, 50.0,
    ]
    assert auto_rate._pmf_decision(pmf_slow_win, state_r4, config_r4)["action"] == "extend_time"

    # Single-replica (R == 1) behavior stays unchanged: 18.8 < 20 triggers extend_time.
    pmf_r1 = _ready_pmf(error=0.2, ess=40.0)
    pmf_r1["effective_samples_per_stream"] = [18.8, 100.0, 100.0]
    assert auto_rate._pmf_decision(pmf_r1, state_r4, config_r4)["action"] == "extend_time"


def test_stiff_window_timestep_advisory_distinguishes_005fs_vs_010fs(tmp_path):
    from pyrpmd.units import parse_quantity

    dt_005 = parse_quantity("0.05 fs", "time")
    dt_010 = parse_quantity("0.10 fs", "time")
    h_mass_au = 1.00794 * 1822.888486  # ~1837.36 a.u.
    h3_sys = System(
        ("H", "H", "H"),
        np.full(3, h_mass_au),
        np.array([[-1.8, 0.0, 0.0], [0.0, 0.0, 0.0], [1.8, 0.0, 0.0]]),
    )
    c_sys = System(
        ("C", "C"),
        np.full(2, 12.0 * 1822.888486),
        np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]]),
    )

    for k_stiff in (20.22, 34.9):
        plan = {
            "centers": [[0.0], [0.5], [1.0]],
            "stiffness": [[[1.0]], [[4.0]], [[k_stiff]]],
        }
        # dt = 0.05 fs at k = 20-35 Eh must NOT false-warn!
        cfg_safe = {"task": "rate", "dt_au": dt_005, "beads": 16}
        assert adaptive._stiff_timestep_advisory(plan, cfg_safe, h3_sys) is None

        # dt = 0.10 fs at k = 20-35 Eh MUST emit a clear non-fatal advisory warning!
        cfg_agg = {"task": "rate", "dt_au": dt_010, "beads": 16}
        advisory = adaptive._stiff_timestep_advisory(plan, cfg_agg, h3_sys)
        assert advisory is not None
        assert advisory["advisory"] is True
        assert advisory["k_max_au"] == pytest.approx(k_stiff)
        assert advisory["omega_dt"] >= 0.35
        assert advisory["recommended_max_dt_fs"] <= 0.05 + 1e-9
        assert "0.05 fs" in advisory["message"]

    # Moderate stiffness (Cl+HBr k=2.76 Eh) at dt=0.10 fs must NOT false-warn.
    plan_mod = {"centers": [[0.0], [1.0]], "stiffness": [[[0.5]], [[2.76]]]}
    assert adaptive._stiff_timestep_advisory(plan_mod, {"task": "rate", "dt_au": dt_010, "beads": 16}, h3_sys) is None

    # Heavy atoms (C-C) at k=35 Eh, dt=0.10 fs must NOT false-warn.
    plan_heavy = {"centers": [[0.0], [1.0]], "stiffness": [[[1.0]], [[35.0]]]}
    assert adaptive._stiff_timestep_advisory(plan_heavy, {"task": "rate", "dt_au": dt_010, "beads": 16}, c_sys) is None

    # Non-fatal integration through _record_round and _annotate (and UserWarning on freeze)
    cfg = {
        "task": "fes", "beta": 1.0, "beads": 1, "dt_au": 0.12,
        "native": False, "seed": 5,
        "potential": {"provider": "builtin", "name": "harmonic", "params": {"k": 0.1}},
        "sampling": {"equilibration_steps": 5, "production_steps": 20,
                     "sample_interval": 1, "andersen_interval": 10, "replicas": 1},
        "cvs": [{"name": "x", "kind": "cartesian", "atom": 0, "axis": "x"}],
        "umbrella": {"centers_au": [[-0.05], [0.05]], "stiffness_au": [[[25.0]], [[25.0]]]},
        "adaptive_umbrella": {
            "enabled": True, "adapt_stiffness": False,
            "pilot_steps": 40, "pilot_equilibration_steps": 5,
            "max_rounds": 2, "max_windows": 8,
            "target_overlap": 0.01, "min_effective_samples": 1.0,
        },
        "analysis": {"bins": [4], "bootstrap": 0},
        "output": {"checkpoint_steps": 20},
    }
    light_sys = System(("H",), np.array([1.0]), np.zeros((1, 3)))  # omega*dt = sqrt(25/1)*0.12 = 0.60 >= 0.35
    with pytest.warns(UserWarning, match="stiff umbrella window"):
        result = fes.run_fes(cfg, light_sys, tmp_path / "stiff-fes", return_data=True)
    saved_plan = json.loads((tmp_path / "stiff-fes" / "adaptive-plan.json").read_text())
    assert saved_plan["status"] == "frozen"
    assert saved_plan["timestep_advisory"]["omega_dt"] == pytest.approx(0.60)
    assert result["summary"]["adaptive_umbrella"]["timestep_advisory"]["omega_dt"] == pytest.approx(0.60)
    assert any("stiff umbrella window" in w for w in result["summary"]["warnings"])

