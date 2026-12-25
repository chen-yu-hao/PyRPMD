"""Regression tests for UX, CLI, input validation, and example onboarding fixes."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import os
from pathlib import Path
import subprocess
import sys
import warnings

import pytest

from pyrpmd.app.cli import _missing_dependency_hint, main as cli_main
from pyrpmd.config.input import InputError, JobSpec
from pyrpmd.pesgen import cli as pesgen_cli
from pyrpmd.workflows.subspace.pipeline import read_specification

ROOT = Path(__file__).resolve().parents[1]


def _invoke(fn, argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = fn(argv)
    return code, out.getvalue(), err.getvalue()


def test_malformed_system_reaction_and_path_fields_report_input_error_without_traceback(tmp_path):
    base_sys = {
        "symbols": ["H", "H"],
        "masses": [1.0, 1.0],
        "geometry": [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]],
    }
    base_pot = {"provider": "harmonic", "params": {"k": 1.0}}

    with pytest.raises(InputError, match=r"system\.transition_state must be an XYZ file path"):
        JobSpec.from_mapping(
            {
                "task": "rate",
                "system": {"symbols": ["H", "H"], "transition_state": [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]]},
                "potential": base_pot,
            }
        ).resolve()

    # Inline (N, 3) reactant/product endpoints ARE valid when system.symbols is supplied,
    # whereas omitting system.symbols or passing non-path scalars must raise InputError.
    resolved_ep, sys_ep = JobSpec.from_mapping(
        {
            "task": "rate",
            "system": {
                "symbols": ["H", "H"],
                "reactant": [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]],
                "product": [[0.0, 0.0, 0.0], [0.0, 0.0, 2.8]],
            },
            "potential": base_pot,
        }
    ).resolve()
    assert resolved_ep["task"] == "rate" and sys_ep.natoms == 2

    for field in ("reactant", "product"):
        other = "product" if field == "reactant" else "reactant"
        with pytest.raises(InputError, match=rf"system\.{field} must be an XYZ file path or inline"):
            JobSpec.from_mapping(
                {
                    "task": "rate",
                    "system": {field: [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], other: "other.xyz"},
                    "potential": base_pot,
                }
            ).resolve()
        with pytest.raises(InputError, match=rf"system\.{field} must be an XYZ file path or inline"):
            JobSpec.from_mapping(
                {
                    "task": "rate",
                    "system": {"symbols": ["H", "H"], field: 123, other: "other.xyz"},
                    "potential": base_pot,
                }
            ).resolve()

    for bad_reactants in ("reactant_a.xyz", 123, [[[0.0, 0.0, 0.0]], [[0.0, 0.0, 2.0]]]):
        with pytest.raises(InputError, match=r"system\.reactants must be a list of two XYZ file paths"):
            JobSpec.from_mapping(
                {"task": "drpmd", "system": {"reactants": bad_reactants}, "potential": base_pot}
            ).resolve()

    malformed_cases = [
        {"task": "pimd", "system": {"geometry": 123}, "potential": base_pot},
        {"task": "pimd", "system": {"symbols": ["H"], "masses": 1.0, "geometry": [[0.0, 0.0, 0.0]]}, "potential": base_pot},
        {"task": "pimd", "system": {"symbols": 123, "masses": [1.0], "geometry": [[0.0, 0.0, 0.0]]}, "potential": base_pot},
        {"task": "pimd", "system": {**base_sys, "fixed_atoms": 0}, "potential": base_pot},
        {"task": "pimd", "system": {**base_sys, "isotopes": [2.0]}, "potential": base_pot},
        {"task": "pimd", "system": base_sys, "potential": {"provider": "cabi", "library": 123}},
        {"task": "pimd", "system": base_sys, "potential": base_pot, "output": {"directory": 123}},
        {"task": "rate", "system": base_sys, "potential": base_pot, "reaction": {"forming_bonds": "0-1"}},
        {"task": "rate", "system": base_sys, "potential": base_pot, "reaction": {"breaking_bonds": [123]}},
    ]
    for cfg in malformed_cases:
        with pytest.raises(InputError):
            JobSpec.from_mapping(cfg).resolve()

    bad_inp = tmp_path / "inline_ts.inp"
    bad_inp.write_text(
        'task = "rate"\n'
        '[system]\nsymbols = ["H", "H"]\ntransition_state = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]]\n'
        '[potential]\nprovider = "harmonic"\nparams = { k = 1.0 }\n',
        encoding="utf-8",
    )
    code, out, err = _invoke(cli_main, ["validate", str(bad_inp)])
    assert code == 2
    assert out == ""
    assert "system.transition_state must be an XYZ file path" in err
    assert "Traceback" not in err


def test_subspace_correct_validates_tables_and_rejects_typos_without_traceback(tmp_path):
    bad_source = tmp_path / "bad_source.toml"
    bad_source.write_text('source = "runs/my-rate"\n', encoding="utf-8")
    code, out, err = _invoke(cli_main, ["subspace-correct", str(bad_source)])
    assert code == 2
    assert out == ""
    assert "subspace-correct 'source' must be a table" in err
    assert "[source] rate_run" in err
    assert "Traceback" not in err

    bad_json = tmp_path / "array.json"
    bad_json.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(InputError, match="subspace-correct specification must be a table/object"):
        read_specification(bad_json)

    with pytest.raises(InputError, match=r"Unknown subspace-correct fields: quantm.*'quantum'"):
        read_specification({"source": {"rate_run": "runs/r"}, "quantm": {"dense_limit": 4000}})

    with pytest.raises(InputError, match=r"Unknown source fields: rate_dir.*'rate_run'"):
        read_specification({"source": {"rate_dir": "runs/r"}})

    merged, _ = read_specification(
        {"source": {"rate_run": "runs/r"}, "rpmd": {"backend": "native", "threads": 2}, "execution": None}
    )
    assert merged["source"]["rate_run"] == "runs/r"
    assert merged["rpmd"]["backend"] == "native" and merged["rpmd"]["threads"] == 2


def test_standalone_inputs_passed_to_validate_or_run_name_their_dedicated_commands(tmp_path):
    expected_hints = [
        (ROOT / "examples/nonadiabatic/thermal_rate.inp", "pyrpmd nonadiabatic-rate"),
        (ROOT / "examples/pesgen/water.toml", "pyrpmd pesgen generate"),
        (ROOT / "examples/ensembles/native_nvt.toml", "pyrpmd-native"),
        (ROOT / "examples/instanton/production.py", "pyrpmd instanton"),
        (ROOT / "examples/studies/drpmd.json", "pyrpmd study"),
        (ROOT / "examples/pes/pes.toml", "pyrpmd pes build"),
    ]
    for path, expected_cmd in expected_hints:
        code, out, err = _invoke(cli_main, ["validate", str(path)])
        assert code == 2
        assert out == ""
        assert expected_cmd in err
        assert "Did you mean 'nonadiabatic'?" not in err
        assert "Traceback" not in err

    subspace_toml = tmp_path / "subspace.toml"
    subspace_toml.write_text('[source]\nrate_run = "runs/rate"\n', encoding="utf-8")
    code, _, err = _invoke(cli_main, ["validate", str(subspace_toml)])
    assert code == 2 and "pyrpmd subspace-correct" in err

    precision_toml = tmp_path / "precision.toml"
    precision_toml.write_text('format = "PyRPMD.precision.request.v1"\nmax_cost = 1000\n', encoding="utf-8")
    code, _, err = _invoke(cli_main, ["validate", str(precision_toml)])
    assert code == 2 and "pyrpmd precision plan" in err


def test_pesgen_module_cli_error_formatting_debug_and_optional_dependency_hints(tmp_path, monkeypatch):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    help_proc = subprocess.run(
        [sys.executable, "-m", "pyrpmd.pesgen", "--help"],
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert help_proc.returncode == 0
    assert "usage: python -m pyrpmd.pesgen" in help_proc.stdout

    water_toml = ROOT / "examples/pesgen/water.toml"
    code, out, err = _invoke(pesgen_cli.main, ["generate", str(water_toml), "--output", str(tmp_path / "out")])
    assert code == 2
    assert out == ""
    assert "Caracal native build not found" in err
    assert "pyrpmd pesgen build-native" in err
    assert "Traceback" not in err

    for argv in (
        ["--debug", "generate", str(water_toml), "--output", str(tmp_path / "out")],
        ["generate", str(water_toml), "--output", str(tmp_path / "out"), "--debug"],
    ):
        with pytest.raises(FileNotFoundError, match="Caracal native build not found"):
            pesgen_cli.main(argv)

    assert "pyrpmd[jax]" in _missing_dependency_hint(ModuleNotFoundError("No module named 'jax'"))
    assert "pyrpmd[jaxpip]" in _missing_dependency_hint(ModuleNotFoundError("No module named 'equinox'"))
    assert "pyrpmd[metatomic]" in _missing_dependency_hint(ModuleNotFoundError("No module named 'metatomic'"))
    assert "pyrpmd[mace-batched]" in _missing_dependency_hint(ModuleNotFoundError("No module named 'vesin'"))

    monkeypatch.setattr(
        pesgen_cli,
        "_dispatch",
        lambda *_a, **_kw: (_ for _ in ()).throw(ModuleNotFoundError("No module named 'equinox'")),
    )
    code, _, err = _invoke(pesgen_cli.main, ["jaxpip-fit", "in.toml", "--output", str(tmp_path / "fit")])
    assert code == 2
    assert "pyrpmd[jaxpip]" in err
    assert "Traceback" not in err


def test_pt111_examples_resolve_without_deprecation_warning_and_explain_missing_prerequisite(tmp_path, monkeypatch):
    for script in ("pilot.py", "production.py"):
        path = ROOT / "examples/surface/pt111" / script
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            resolved, _ = JobSpec.from_file(path).resolve()
        deprecations = [w for w in caught if issubclass(w.category, (DeprecationWarning, FutureWarning))]
        assert deprecations == []
        assert resolved["task"] == "fes"
        assert resolved["fes"]["method"] == "metadynamics"

    missing_fes = tmp_path / "unbuilt-pt111-pilot"
    monkeypatch.setenv("PYRPMD_PT111_FES", str(missing_fes))
    rate_script = ROOT / "examples/surface/pt111/rate_from_fes.py"
    code, out, err = _invoke(cli_main, ["validate", str(rate_script)])
    assert code == 2
    assert out == ""
    assert "Prerequisite surface FES run not found" in err
    assert "examples/surface/pt111/pilot.py" in err
    assert "PYRPMD_PT111_FES" in err
    assert "Traceback" not in err
