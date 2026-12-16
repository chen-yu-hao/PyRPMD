"""The CLI exposes the independently resolved PMF clock before propagation."""

import json
from pathlib import Path

import pytest

from pyrpmd.cli import main
from pyrpmd.input import JobSpec
from pyrpmd.runner import prepare
from pyrpmd.workflows.rate_plan import rate_pmf_plan


EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "rate"


@pytest.mark.parametrize("method", ["umbrella", "metadynamics", "opes"])
def test_cli_validation_shows_effective_pmf_and_recrossing_stages(method, capsys):
    status = main(["validate", str(EXAMPLES / f"pmf_{method}.inp")])
    assert status in (None, 0)
    result = json.loads(capsys.readouterr().out)
    plan = result["pmf_plan"]
    assert plan["sampler"] == method
    assert plan["sampling"]["timestep_fs"] == pytest.approx(0.2)
    assert plan["recrossing"]["timestep_fs"] == pytest.approx(0.1)
    assert plan["sampling"]["thermostat"] == "pile-l"
    assert plan["recrossing"]["parent_thermostat"] == "andersen"
    if method != "umbrella":
        assert plan["sampling"]["retained_samples_per_replica"] == 140
        assert [phase["steps"] for phase in plan["sampling"]["phases"]] == [50, 200, 100, 700]
        assert [phase["duration_fs"] for phase in plan["sampling"]["phases"]] == pytest.approx([10, 40, 20, 140])
        assert "unavailable" in plan["barrier_uncertainty"]


def test_numerical_preparation_preserves_the_same_visible_plan():
    source = EXAMPLES / "pmf_opes.inp"
    config, _ = JobSpec.from_file(source).resolve()
    result = prepare(source, numerical=True)
    assert result["ready"]
    assert result["pmf_plan"] == rate_pmf_plan(config)


@pytest.mark.parametrize("adaptive, message", [
    ({"max_windows": 2}, "initial umbrella count exceeds adaptive_umbrella.max_windows"),
    ({"coverage_bins": [10, 10], "coverage_ranges": [[-0.05, 1.10], [-0.05, 1.10]]},
     "coverage_bins dimension must match selected CVs"),
])
def test_numerical_preparation_rejects_invalid_adaptive_window_geometry(adaptive, message):
    source = JobSpec.from_file(EXAMPLES / "pmf_umbrella.inp")
    source.data["rate"]["pmf"]["adaptive_umbrella"] = {"enabled": True, **adaptive}
    with pytest.raises(ValueError, match=message):
        prepare(source, numerical=True)


def test_numerical_preparation_skips_disabled_adaptive_window_geometry():
    source = JobSpec.from_file(EXAMPLES / "pmf_umbrella.inp")
    source.data["rate"]["pmf"]["adaptive_umbrella"] = {
        "enabled": False, "max_windows": 2,
        "coverage_bins": [10, 10], "coverage_ranges": [[-0.05, 1.10], [-0.05, 1.10]],
    }
    assert prepare(source, numerical=True)["ready"]


def test_legacy_rate_plan_exposes_implicit_windows_and_spring():
    source = EXAMPLES / "pilot.inp"
    spec = JobSpec.from_file(source)
    spec.data.pop("umbrella", None)
    spec.data["schema_version"] = 1
    config, _ = spec.resolve()
    plan = rate_pmf_plan(config)
    assert plan["umbrella"]["kappa_au"] * config["beta"] == pytest.approx(50.0)
    assert plan["umbrella"]["centers"] == pytest.approx(
        [-0.05 + i * 1.10 / 22 for i in range(23)]
    )


@pytest.mark.parametrize("filename, start, count", [
    ("research.inp", 0.0, 211),
    ("pmf_umbrella.inp", -0.05, 231),
])
def test_validate_reports_regional_and_unit_bearing_springs(filename, start, count, capsys):
    assert main(["validate", str(EXAMPLES / filename)]) == 0
    plan = json.loads(capsys.readouterr().out)["pmf_plan"]["umbrella"]
    assert plan["centers"] == pytest.approx([start + i * .005 for i in range(count)])
    assert plan["kappa_au"] == pytest.approx(100.)


def test_preview_preserves_each_regional_spring():
    config, _ = JobSpec.from_file(EXAMPLES / "subspace.inp").resolve()
    plan = rate_pmf_plan(config)["umbrella"]
    assert len(plan["centers"]) == 73
    assert plan["centers"][40] == pytest.approx(.8)
    assert "kappa_au" not in plan
    assert plan["kappa_au_by_window"] == pytest.approx([8.] * 40 + [20.] * 33)


def test_preview_keeps_explicit_window_order_and_overrides():
    spec = JobSpec.from_file(EXAMPLES / "minimal.inp")
    spec.data["umbrella"] = {"force_constant": .1, "windows": [
        {"center": 0.0}, {"center": 1.0, "kappa": "2 hartree"}, {"center": .5},
    ]}
    config, _ = spec.resolve()
    plan = rate_pmf_plan(config)["umbrella"]
    assert plan["centers"] == [0., 1., .5]
    assert plan["kappa_au_by_window"] == pytest.approx([.1 * config["temperature_K"], 2., .1 * config["temperature_K"]])


def test_preview_keeps_auto_and_historical_resolved_springs():
    config, _ = JobSpec.from_file(EXAMPLES / "automatic.inp").resolve()
    assert rate_pmf_plan(config)["umbrella"]["kappa_au"] * config["beta"] == pytest.approx(400.)
    config, _ = JobSpec.from_file(EXAMPLES / "minimal.inp").resolve()
    config.pop("umbrella")  # Historical resolved inputs did not persist the spring.
    assert rate_pmf_plan(config)["umbrella"]["kappa_au"] * config["beta"] == pytest.approx(50.)
    assert "umbrella" not in config


@pytest.mark.parametrize("version, reduced_spring", [(1, 50.), (2, 500.)])
def test_independent_pmf_inherits_input_schema(version, reduced_spring):
    spec = JobSpec.from_file(EXAMPLES / "pmf_umbrella.inp")
    spec.data["schema_version"] = version
    spec.data["reaction"]["definition"] = "infer"
    spec.data["rate"]["pmf"]["umbrella"].pop("kappa")
    config, _ = spec.resolve()
    preview = rate_pmf_plan(config)["umbrella"]
    assert preview["kappa_au"] * config["beta"] == pytest.approx(reduced_spring)
