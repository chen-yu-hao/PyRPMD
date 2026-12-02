"""Solver capacity, temperature-robust grids and failure isolation (issue #195).

A P = 256 H + H2 rate run at 350/400 K ended its subspace stage in a generic
``ValueError`` from the quantum solver after the full PMF/recrossing run: the
2D box had jumped to the end of the reaction path once ``product_drop_kt`` kT
exceeded the barrier, the retained grid exceeded ``dense_limit``, and the
automatic route chose the iterative solver, which cannot honour the energy
truncation, energy floor or slice normalization of the 2D model.
"""

import json

import numpy as np
import pytest

from pyrpmd.analysis import DenseRouteUnavailable, exact_quantum_rate, quantum_solver_plan
from pyrpmd.analysis.subspace_correction import validity_gates
from pyrpmd.analysis.subspace_model import SubspaceModel
from pyrpmd.analysis.subspace_pipeline import _product_absorber_start
from pyrpmd.analysis.subspace_quantum import _GridOperators
import pyrpmd.analysis.subspace_execution as execution

from test_subspace_validity import CONVERGED, barrier, pipeline_spec

KB = 3.166811563e-6  # hartree per kelvin


def plane(nx=81, ny=15):
    x, y = np.linspace(-8.0, 8.0, nx), np.linspace(-2.0, 2.0, ny)
    values = 1.0 / np.cosh(x)[:, None] ** 2 + 0.5 * y[None, :] ** 2
    return SubspaceModel((x, y), values, [1.0, 1.0], 0.0, reactant_reference=-5.0)


TWO_D = {"truncation_energy": 1.5, "energy_floor": 0.0, "normalization": "slice"}


# --- quantum solver plan ------------------------------------------------------

def test_dense_only_options_beyond_dense_limit_fail_before_any_solve(monkeypatch):
    model = plane()
    retained = int(np.count_nonzero(model.values <= TWO_D["truncation_energy"]))
    plan = quantum_solver_plan(model, dense_limit=retained - 1, **TWO_D)
    assert not plan["feasible"] and plan["status"] == "dense_limit_exceeded"
    assert plan["route"] == "flux_eigenstates" and plan["retained_points"] == retained
    assert plan["required_dense_limit"] == retained and plan["grid_points"] == model.values.size
    assert plan["dense_only_options"] == ["truncation_energy", "energy_floor", "slice normalization"]
    assert plan["dense_memory_mb"] > 0 and any("dense_limit" in a for a in plan["alternatives"])

    monkeypatch.setattr(_GridOperators, "dense_hamiltonian", lambda *a, **k: pytest.fail("allocated dense DVR"))
    with pytest.raises(DenseRouteUnavailable, match="need the dense route") as raised:
        exact_quantum_rate(model, 2.0, dense_limit=retained - 1, **TWO_D)
    # Still a ValueError, now with the numbers needed to act on it.
    assert isinstance(raised.value, ValueError)
    assert raised.value.diagnostic["retained_points"] == retained
    assert raised.value.diagnostic["dense_limit"] == retained - 1
    assert str(retained) in str(raised.value)


def test_the_plan_is_the_route_the_solver_takes():
    model = plane(41, 9)
    plan = quantum_solver_plan(model, dense_limit=8000, **TWO_D)
    assert plan["feasible"] and plan["route"] == "sylvester"
    result = exact_quantum_rate(model, 2.0, dense_limit=8000, **TWO_D)
    assert result.method == "sylvester" and result.rate > 0
    recorded = result.diagnostics["solver_plan"]
    assert recorded["retained_points"] == plan["retained_points"]
    assert recorded["dense_memory_mb"] == pytest.approx(plan["dense_memory_mb"])
    # The scheduler budgets the same estimate.
    assert execution._memory_mb("quantum", model, 2.0, 4, dict(TWO_D, dense_limit=8000)) == \
        pytest.approx(plan["estimated_memory_mb"])
    # Without dense-only options the iterative route stays available.
    free = quantum_solver_plan(model, dense_limit=10)
    assert free["feasible"] and free["route"] == "flux_eigenstates" and free["required_dense_limit"] is None


def test_explicit_iterative_route_and_memory_budget_are_planned():
    model = plane(41, 9)
    conflict = quantum_solver_plan(model, method="flux_eigenstates", energy_floor=0.0)
    assert not conflict["feasible"] and conflict["status"] == "dense_route_required"
    with pytest.raises(DenseRouteUnavailable, match="energy_floor need the dense route"):
        exact_quantum_rate(model, 2.0, method="flux_eigenstates", energy_floor=0.0)
    budget = quantum_solver_plan(model, dense_limit=8000, memory_limit_mb=1.0, **TWO_D)
    assert not budget["feasible"] and budget["status"] == "memory_limit_exceeded"
    with pytest.raises(ValueError, match="dense_limit"):
        quantum_solver_plan(model, dense_limit=0)


# --- product absorber ---------------------------------------------------------

def thermoneutral(barrier_height=0.0153, length=600.0, width=60.0):
    """A symmetric H + H2-like profile along arc length (barrier ~ BKMP2)."""
    arc = np.linspace(-length, length, 1201)
    return arc, barrier_height / np.cosh(arc / width) ** 2, 600


def former_rule(energies, k_ts, beta, drop_kt):
    top = float(energies[k_ts:].max())
    hits = np.flatnonzero((np.arange(len(energies)) > k_ts) & (energies < top - drop_kt / beta))
    return int(hits[0]) if len(hits) else len(energies) - 1


def test_product_absorber_is_unchanged_while_the_channel_can_drop_15_kt():
    arc, energies, k_ts = thermoneutral()
    for temperature in (150.0, 200.0, 250.0, 300.0):
        beta = 1.0 / (KB * temperature)
        k_p, record = _product_absorber_start(energies, k_ts, beta, 15.0, 0.3)
        assert record["criterion"] == "product_drop"
        assert k_p == former_rule(energies, k_ts, beta, 15.0)


def test_product_absorber_does_not_jump_to_the_end_of_the_path_at_high_temperature():
    """Issue #195: above ~320 K the former rule put the absorber at the path end."""
    arc, energies, k_ts = thermoneutral()
    temperatures = np.arange(200.0, 601.0, 5.0)
    starts, criteria = [], []
    for temperature in temperatures:
        beta = 1.0 / (KB * temperature)
        k_p, record = _product_absorber_start(energies, k_ts, beta, 15.0, 0.3)
        starts.append(arc[k_p])
        criteria.append(record["criterion"])
        if record["criterion"] == "product_asymptote":
            assert record["energy_above_end"] <= record["asymptote_tolerance"]
            assert 15.0 / beta > record["available_drop"] - record["asymptote_tolerance"]
    assert former_rule(energies, k_ts, 1.0 / (KB * 400.0), 15.0) == len(arc) - 1
    assert "product_asymptote" in criteria and "path_end" not in criteria
    # Monotone in temperature until the asymptote criterion takes over, and
    # bounded far from the end of the path everywhere.
    assert max(starts) < 0.5 * arc[-1]
    assert np.max(np.abs(np.diff(starts))) < 0.1 * (arc[-1] - arc[k_ts])


def test_product_absorber_waits_until_a_product_well_has_settled():
    arc = np.linspace(-300.0, 300.0, 601)
    energies = 0.0153 / np.cosh(arc / 40.0) ** 2 - 0.004 * np.exp(-((arc - 120.0) / 25.0) ** 2)
    beta = 1.0 / (KB * 500.0)  # 15 kT exceeds the barrier
    k_p, record = _product_absorber_start(energies, 300, beta, 15.0, 0.3)
    assert record["criterion"] == "product_asymptote"
    assert np.all(np.abs(energies[k_p:] - energies[-1]) <= record["asymptote_tolerance"])
    assert arc[k_p] > 120.0


def test_a_channel_that_never_descends_keeps_the_whole_path():
    energies = np.concatenate([np.linspace(0.0, 0.01, 50), np.linspace(0.01, 0.02, 50)])
    k_p, record = _product_absorber_start(energies, 49, 1.0 / (KB * 300.0), 15.0, 0.3)
    assert record["criterion"] == "path_end" and k_p == len(energies) - 1


# --- grid gate ------------------------------------------------------------------

def test_outside_grid_reason_names_the_estimator_that_left_the_grid():
    exits = {"ti_sample_outside_fraction": 0.33, "surface_sample_outside_fraction": 0.02,
             "recrossing_contaminated_flux_fraction": 0.0, "estimator_outside_fraction": 0.33}
    gates = validity_gates({}, {"grid_exit": exits})
    assert not gates["valid"]
    reason = gates["failures"][0]
    assert "outside its grid" in reason and "ti 0.33" in reason and "dominant: ti" in reason
    assert gates["gates"][0]["detail"]["dominant_component"] == "ti"


# --- pipeline -------------------------------------------------------------------

def test_pipeline_refuses_an_unsolvable_dimension_before_solving_and_keeps_the_others(tmp_path, monkeypatch):
    from pyrpmd.analysis import run_subspace_pipeline
    from pyrpmd.analysis import subspace_pipeline as pipeline

    model2 = plane()
    retained = int(np.count_nonzero(model2.values <= TWO_D["truncation_energy"]))
    spec, built = pipeline_spec(monkeypatch, tmp_path, termination=CONVERGED, plane=model2, dimension=[1, 2],
                                plane_quantum=dict(TWO_D, dense_limit=retained - 1))
    real = pipeline.subspace_correction

    def solve(**case):
        assert case["model"] is not model2, "solved a model the solver plan refused"
        return real(**case)

    monkeypatch.setattr(pipeline, "subspace_correction", solve)
    report = run_subspace_pipeline(spec)
    assert report["status"] == "complete" and report["applied_dimension"] == 1
    assert report["dimensions_computed"] == [1]
    assert report["validity"]["refused_by_solver_plan"] == [2]
    assert report["validity"]["rejected_before_solving"] == [2]
    plan = report["solver_plans"]["2"]
    assert plan["status"] == "dense_limit_exceeded" and plan["retained_points"] == retained
    assert plan["dense_limit"] == retained - 1 and plan["dense_memory_mb"] > 0
    assert any(f"quantum.dense_limit = {retained}" in r for r in plan["recommendations"])
    assert report["solver_plans"]["1"]["feasible"]
    gate = report["validity"]["dimensions"]["2"]["gates"][-1]
    assert gate["gate"] == "solver" and not gate["passed"] and not gate["overridden"]


def test_pipeline_reports_solver_capacity_when_nothing_can_be_solved(tmp_path, monkeypatch):
    from pyrpmd.analysis import run_subspace_pipeline
    from pyrpmd.analysis import subspace_pipeline as pipeline

    spec, _ = pipeline_spec(monkeypatch, tmp_path, termination=CONVERGED, plane=plane(), dimension=2,
                            plane_quantum=dict(TWO_D, dense_limit=10), validity={"on_invalid": "diagnose"})
    monkeypatch.setattr(pipeline, "subspace_correction", lambda **case: pytest.fail("solved a refused model"))
    report = run_subspace_pipeline(spec)
    assert report["status"] == "solver_capacity_exceeded" and report["corrected_rate"] is None
    assert report["applied_dimension"] is None and report["dimensions_computed"] == []
    assert "solver capacity" in report["validity"]["failures"]["2"][0]
    saved = json.loads((tmp_path / "subspace_pipeline.json").read_text())
    assert saved["status"] == "solver_capacity_exceeded"
    assert saved["solver_plans"]["2"]["route"] == "flux_eigenstates"


def test_one_failed_dimension_does_not_discard_the_others(tmp_path, monkeypatch):
    from pyrpmd.analysis import run_subspace_pipeline
    from pyrpmd.analysis import subspace_pipeline as pipeline

    model2 = plane(41, 9)
    spec, _ = pipeline_spec(monkeypatch, tmp_path, termination=CONVERGED, plane=model2, dimension=[1, 2])
    real = pipeline.subspace_correction

    def solve(**case):
        if case["model"] is model2:
            raise FloatingPointError("non-finite 2D flux")
        return real(**case)

    monkeypatch.setattr(pipeline, "subspace_correction", solve)
    report = run_subspace_pipeline(spec)
    assert report["status"] == "complete" and report["applied_dimension"] == 1
    assert report["validity"]["failed_to_solve"] == [2]
    assert report["solve_failures"]["2"] == {"type": "FloatingPointError", "message": "non-finite 2D flux"}
    assert "solve failed" in report["validity"]["failures"]["2"][0]

    spec, _ = pipeline_spec(monkeypatch, tmp_path, termination=CONVERGED, plane=model2, dimension=2)
    failed = run_subspace_pipeline(spec)
    assert failed["status"] == "failed" and failed["corrected_rate"] is None
    assert failed["solve_failures"]["2"]["type"] == "FloatingPointError"


def test_the_native_stage_records_plans_and_raises_on_a_failed_explicit_stage(tmp_path, monkeypatch):
    from test_rate_subspace import saved_run
    from pyrpmd.workflows import rate_subspace as stage

    config, _, root = saved_run(tmp_path)
    monkeypatch.setattr(stage, "_check_centroid_path", lambda *a: None)
    report = {"status": "failed", "dimensions_computed": [], "applied_dimension": None, "corrections": {},
              "corrected_rate": None, "validity": {"valid": False}, "warnings": [],
              "solver_plans": {"2": {"feasible": True, "route": "sylvester"}},
              "solve_failures": {"2": {"type": "FloatingPointError", "message": "non-finite 2D flux"}}}
    monkeypatch.setattr("pyrpmd.analysis.subspace_pipeline.run_subspace_pipeline", lambda *a, **k: dict(report))
    with pytest.warns(RuntimeWarning, match="non-finite 2D flux"):
        status = stage.postprocess_rate_subspace(config, root)
    assert status["status"] == "failed" and status["solver_plans"]["2"]["route"] == "sylvester"
    with pytest.raises(RuntimeError, match="2D: FloatingPointError"):
        stage.postprocess_rate_subspace(config, root, strict=True)
    saved = json.loads((root / "subspace" / "status.json").read_text())
    assert saved["solve_failures"]["2"]["message"] == "non-finite 2D flux"

    report.update(status="solver_capacity_exceeded", solve_failures={})
    assert stage.postprocess_rate_subspace(config, root, strict=True)["status"] == "solver_capacity_exceeded"


# --- automatic md_time bounding and outside_grid guidance ---------------------

def _toy_9d_rate_run(temperature_k=200.0, nbeads=16):
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace

    from pyrpmd.analysis.subspace_paths import refine_saddle
    from pyrpmd.analysis.subspace_pipeline import RateRun
    from pyrpmd.constants import AMU_TO_AU, KB_AU
    from pyrpmd.cv import RPMDrateCoordinate

    toy_path = Path(__file__).resolve().parents[1] / "examples" / "rate" / "toy_exchange.py"
    spec_mod = importlib.util.spec_from_file_location("toy_exchange_for_solver_plan", toy_path)
    mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(mod)
    pes = mod.build(depth=0.036, alpha=2.0, equilibrium=1.2, coupling=0.144, bending=0.14)
    masses_au = np.full(3, 1.00782503223 * AMU_TO_AU)
    masses_cart = np.repeat(masses_au, 3)
    grad_fn = lambda x: -np.asarray(pes.evaluate(np.asarray(x, float).reshape(1, 3, 3)).forces[0], float).ravel()
    ts_guess = np.array([[-1.5, 0.0, 0.0], [0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
    saddle_flat, rec = refine_saddle(grad_fn, ts_guess.ravel(), masses_cart, rigid_body=True, gradient_tolerance=1e-9)
    assert rec["saddle"]
    ts_bohr = saddle_flat.reshape(3, 3)
    coord = RPMDrateCoordinate([[0], [1, 2]], masses_au, ts_bohr, [[0, 1]], [[1, 2]], 10.0,
                               equivalent_paths=[[0, 2, 1]])
    return RateRun(
        root=None,
        config={},
        system=SimpleNamespace(masses=masses_au, geometry=ts_bohr),
        reaction={"fragments": [[0], [1, 2]], "forming_bonds": [[0, 1]], "breaking_bonds": [[1, 2]]},
        coordinate=coord,
        provider=pes,
        beta=1.0 / (KB_AU * float(temperature_k)),
        nbeads=int(nbeads),
        xi_star=1.0,
    )


def test_omitted_md_time_is_bounded_inside_open_low_mass_channels_and_explicit_is_honored(tmp_path):
    """When rpmd.md_time is omitted, automatic bounding prevents post-plateau ballistic edge exits."""
    from pyrpmd.analysis import run_subspace_pipeline

    run = _toy_9d_rate_run(200.0, nbeads=12)
    spec = {
        "output": {"directory": str(tmp_path / "auto_md"), "reuse": False},
        "path": {"source": "mep", "step": 4.0, "asymptote_tolerance": 1e-9},
        "subspace": {"dimension": "auto", "threshold": 0.4, "environment": "adiabatic", "model_2d": "rph"},
        "quantum": {"spacing_2d": [5.2, 4.5], "refinement": 3, "truncation_kt": 30.0,
                    "truncation_min": 0.08, "product_drop_kt": 22.0, "dense_limit": 8000},
        # Deliberately omit rpmd.md_time: generic 0.3*L*sqrt(beta) is > 5500 a.u. and overruns the box.
        "rpmd": {"windows": 16, "walkers": 12, "burn_in": 30, "sweeps": 60, "trajectories": 96, "seed": 11},
    }
    report = run_subspace_pipeline(spec, apply=False, run=run)
    assert report["status"] == "complete"
    assert report["validity"]["valid"] is True
    assert report["validity"]["valid_dimensions"] == [1, 2]
    for d_key in ("1", "2"):
        plan = report["solver_plans"][d_key]
        auto_info = report["models"][d_key]["auto_rpmd_md_time"]
        assert plan["rpmd_md_time_source"] == "bounded_auto"
        assert auto_info["default_md_time"] > 5000.0
        assert 600.0 < plan["rpmd_md_time"] < 2000.0
        rpmd_diag = report["corrections"][d_key]["rpmd"]["diagnostics"]
        assert 0.0 <= rpmd_diag["md_time"] - plan["rpmd_md_time"] <= 1.01 * rpmd_diag["md_time_step"]
        assert rpmd_diag["grid_exit"]["recrossing_exited_fraction"] == 0.0
        assert rpmd_diag["grid_exit"]["estimator_outside_fraction"] == 0.0

    # Explicit rpmd.md_time must never be altered by automatic bounding.
    explicit_spec = dict(spec, output={"directory": str(tmp_path / "explicit_md"), "reuse": False},
                         subspace={"dimension": 1, "environment": "adiabatic"},
                         rpmd={**spec["rpmd"], "md_time": 900.0})
    explicit_report = run_subspace_pipeline(explicit_spec, apply=False, run=run)
    assert explicit_report["status"] == "complete"
    assert explicit_report["solver_plans"]["1"]["rpmd_md_time"] == pytest.approx(900.0)
    assert explicit_report["solver_plans"]["1"]["rpmd_md_time_source"] == "explicit"
    assert "auto_rpmd_md_time" not in explicit_report["models"]["1"]


def test_auto_md_time_never_hides_uphill_truncated_or_narrow_boxes_and_reports_remedies(tmp_path, monkeypatch):
    """Genuinely too-small or sloped grids still fail outside_grid and emit actionable recommendations."""
    from pyrpmd.analysis import run_subspace_pipeline
    from pyrpmd.analysis import subspace_pipeline as pipeline

    # 1. Outward-rising boundary slopes (both mild ramp=0.05 with Delta V < 0.5 kT over 0.15*u_max
    #    but dimensionless slope 1.13 > 0.1, and steeper ramp=0.15): _auto_rpmd_md_time returns None.
    for ramp_val in (0.05, 0.15):
        sloped_1d = barrier(ramp=ramp_val)
        assert pipeline._auto_rpmd_md_time(sloped_1d, 8.0, 4) is None
        out_sub = tmp_path / f"slope_{ramp_val:.2f}"
        spec_slope, _ = pipeline_spec(monkeypatch, out_sub, termination=CONVERGED, model=sloped_1d, dimension=1)
        rep_slope = run_subspace_pipeline(spec_slope)
        assert rep_slope["status"] == "invalid_model" and rep_slope["corrected_rate"] is None
        assert not (out_sub / "rate_quantum_corrected.json").exists()
        assert rep_slope["solver_plans"]["1"]["rpmd_md_time_source"] == "default"
        recs_1d = rep_slope["validity"]["recommendations"]["1"]
        assert any("rpmd.md_time" in r and "product_drop_kt" in r for r in recs_1d)
        assert any("outside_grid" in w and "rpmd.md_time" in w for w in rep_slope["warnings"])

    # 2. Longitudinal box truncated mid-hill [-1.2, 1.2]: barrier floor t_min keeps trajectories probing the edge.
    short_axis = np.linspace(-1.2, 1.2, 65)
    short_1d = SubspaceModel((short_axis,), 1.0 / np.cosh(short_axis) ** 2, [1.0], 0.0)
    spec_short, _ = pipeline_spec(monkeypatch, tmp_path / "short", termination=CONVERGED, model=short_1d, dimension=1)
    rep_short = run_subspace_pipeline(spec_short)
    assert rep_short["status"] == "invalid_model" and rep_short["corrected_rate"] is None
    assert "outside its grid" in rep_short["validity"]["failures"]["1"][0]

    # 3. Transverse 2D box too narrow for ring-polymer beads: surfaces quantum.padding + quantum.dense_limit guidance.
    x2, y2 = np.linspace(-8.0, 8.0, 81), np.linspace(-0.4, 0.4, 17)
    narrow_2d = SubspaceModel((x2, y2), 1.0 / np.cosh(x2)[:, None] ** 2 + 0.5 * y2[None, :] ** 2,
                              [1.0, 1.0], 0.0, "asymptotic", -5.0)
    spec_narrow, _ = pipeline_spec(monkeypatch, tmp_path / "narrow", termination=CONVERGED, plane=narrow_2d,
                                   dimension=2, plane_quantum={"dense_limit": 8000})
    spec_narrow["rpmd"] = dict(spec_narrow["rpmd"], nbeads=16)
    rep_narrow = run_subspace_pipeline(spec_narrow)
    assert rep_narrow["status"] == "invalid_model" and rep_narrow["corrected_rate"] is None
    assert not (tmp_path / "narrow" / "rate_quantum_corrected.json").exists()
    recs_2d = rep_narrow["validity"]["recommendations"]["2"]
    assert rep_narrow["validity"]["dimensions"]["2"]["recommendations"] == recs_2d
    assert any("quantum.padding" in r and "quantum.dense_limit" in r for r in recs_2d)
    assert any("2D model failed the outside_grid validity gate" in w and "quantum.padding" in w
               for w in rep_narrow["warnings"])
