"""Regression tests for Pillar 2 software-engineering audit fixes."""

from __future__ import annotations

import hashlib
import importlib
from importlib.metadata import EntryPoint
import json
from pathlib import Path
import sys
import tomllib
import types

import numpy as np
import pytest

from pyrpmd.config.input import InputError, JobSpec
from pyrpmd.core.checkpoint import CheckpointError, atomic_savez
from pyrpmd.core.system import System
from pyrpmd.potentials import PotentialError, make_potential
from pyrpmd.potentials.diabatic import DiabaticPythonPotential, check_diabatic_potential
from pyrpmd.potentials.nonadiabatic_types import DiabaticResult


ROOT = Path(__file__).resolve().parents[1]


def test_app_pimd_checkpoint_imports_and_rejects_unknown_kind(tmp_path):
    mod = importlib.import_module("pyrpmd.app.pimd_checkpoint")
    assert callable(mod.inspect_pimd_checkpoint)
    assert mod.pimd_checkpoint_info is mod.inspect_pimd_checkpoint
    assert mod.read_pimd_checkpoint is mod.inspect_pimd_checkpoint
    assert callable(mod.main)

    bad_ckpt = tmp_path / "unsupported.npz"
    atomic_savez(bad_ckpt, kind="unknown.kind.v1", q=np.zeros((1, 2, 1, 3)))
    with pytest.raises(CheckpointError, match="Unsupported PIMD checkpoint kind"):
        mod.inspect_pimd_checkpoint(bad_ckpt)


def test_pyproject_scripts_point_to_canonical_existing_modules():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = pyproject["project"]["scripts"]
    assert scripts["pyrpmd"] == "pyrpmd.app.cli:main"
    assert scripts["pyrpmd-native"] == "pyrpmd.engine.native_ensemble:main"

    for ep_name, target in scripts.items():
        mod_path, _, attr = target.partition(":")
        file_path = ROOT / "src" / Path(*mod_path.split(".")).with_suffix(".py")
        assert file_path.is_file(), f"Missing canonical script module for {ep_name}: {file_path}"
        fn = EntryPoint(name=ep_name, value=target, group="console_scripts").load()
        assert callable(fn) and fn.__name__ == attr


def test_manifest_in_includes_test_fixtures_docs_assets_examples_and_tools(monkeypatch):
    from setuptools.command.egg_info import FileList

    monkeypatch.chdir(ROOT)
    filelist = FileList()
    for raw_line in (ROOT / "MANIFEST.in").read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line and not line.startswith("#"):
            filelist.process_template_line(line)
    included = {p.replace("\\", "/") for p in filelist.files}

    required = {
        "CONTRIBUTING.md",
        "docs/references.bib",
        "docs/_static/gifs/ring_polymer.gif",
        "examples/potentials/lammps_lj.in",
        "examples/anharmonic_quantum/requirements.txt",
        "tests/fixtures/excited_state/orca/success.out",
        "tests/fixtures/excited_state/qchem/success.out",
        "tests/fixtures/excited_state/openmolcas/success.out",
        "tools/prepare_archive_manifest.py",
        "tools/render_release_notes.py",
    }
    missing = required - included
    assert not missing, f"MANIFEST.in omitted required files: {sorted(missing)}"
    assert not any(p.endswith((".so", ".pyc")) for p in included)
    assert not any(p.startswith("docs/validation/") for p in included)


def test_diabatic_python_unit_scaling_overflow_and_status_preservation():
    def huge_grad_pes(q):
        b, n, _ = q.shape
        m = np.zeros((b, 2, 2), dtype=float)
        g = np.full((b, 2, 2, n, 3), 1e307, dtype=float)
        return DiabaticResult(m, g, np.zeros(b, dtype=int), ("ok",) * b)

    # length="pm" (< 1 bohr) makes grad_scale = energy_factor / length_factor > 52,
    # overflowing 1e308 -> inf; must fail closed with PotentialError.
    pot_overflow = DiabaticPythonPotential(huge_grad_pes, units={"length": "pm", "energy": "hartree"})
    with pytest.raises(PotentialError, match="nonfinite"):
        pot_overflow.evaluate(np.zeros((1, 1, 3)))

    # Coordinate division q / length_factor overflow must also fail closed with PotentialError.
    pot_coord_overflow = DiabaticPythonPotential(
        lambda q: (np.zeros((len(q), 2, 2)), np.zeros((len(q), 2, 2, q.shape[1], 3))),
        units={"length": "pm", "energy": "hartree"},
    )
    with pytest.raises(PotentialError, match="overflowed"):
        pot_coord_overflow.evaluate(np.full((1, 1, 3), 1e308))

    # Unbatched single-frame callable preserves validated status and messages arrays.
    def unbatched_pes(frame):
        assert frame.ndim == 2
        m = np.array([[1.0, 0.2], [0.2, 2.0]])
        g = np.zeros((2, 2, frame.shape[0], 3))
        return DiabaticResult(m, g, np.array([0]), ("frame-ok",))

    pot_unbatched = DiabaticPythonPotential(
        unbatched_pes,
        units={"length": "angstrom", "energy": "eV"},
        batched=False,
    )
    res = pot_unbatched.evaluate(np.zeros((2, 1, 3)))
    assert res.status is not None and res.status.shape == (2,)
    assert np.array_equal(res.status, np.zeros(2, dtype=int))
    assert res.messages == ("frame-ok", "frame-ok")


def test_check_diabatic_potential_copies_reused_provider_buffers():
    class BufferReusingDiabatic:
        def __init__(self):
            self._m = np.zeros((1, 2, 2), dtype=float)
            self._g = np.zeros((1, 2, 2, 1, 3), dtype=float)

        def evaluate(self, q):
            x = float(q[0, 0, 0])
            y = float(q[0, 0, 1])
            z = float(q[0, 0, 2])
            self._m.fill(0.0)
            self._m[0, 0, 0] = 0.5 * (x * x + y * y + z * z)
            self._m[0, 1, 1] = x * x
            self._m[0, 0, 1] = self._m[0, 1, 0] = 0.3 * x
            self._g.fill(0.0)
            self._g[0, 0, 0, 0] = [x, y, z]
            self._g[0, 1, 1, 0] = [2.0 * x, 0.0, 0.0]
            self._g[0, 0, 1, 0] = self._g[0, 1, 0, 0] = [0.3, 0.0, 0.0]
            return DiabaticResult(self._m, self._g)

    q = np.array([[[0.4, -0.2, 0.1]]])
    report = check_diabatic_potential(BufferReusingDiabatic(), q, nstates=2, epsilon=1e-5)
    assert report["max_absolute_gradient_error"] < 1e-9


def test_build_diabatic_python_and_ase_close_factory_on_error(tmp_path):
    plugin = tmp_path / "closable_plugin.py"
    plugin.write_text(
        """import numpy as np
CLOSED = []

class ClosableDiabatic:
    def evaluate(self, q):
        frame = np.asarray(q)
        if frame.ndim != 2:
            raise ValueError("unbatched only")
        return np.zeros((2, 2)), np.zeros((2, 2, frame.shape[0], 3))

    def close(self):
        CLOSED.append("diabatic")

def make_diabatic():
    return ClosableDiabatic()

class ClosableCalc:
    def close(self):
        CLOSED.append("ase")

def make_calc():
    return ClosableCalc()
""",
        encoding="utf-8",
    )
    system = System(["H"], [1837.15], np.zeros((1, 3)))

    with pytest.raises(ValueError, match="factory or function"):
        make_potential({"provider": "diabatic_python"}, system)

    with pytest.raises(ValueError):
        make_potential(
            {
                "provider": "diabatic_python",
                "factory": f"{plugin}:make_diabatic",
                "derivative": "invalid",
            },
            system,
        )

    pot = make_potential(
        {
            "provider": "diabatic_python",
            "factory": f"{plugin}:make_diabatic",
            "batched": False,
            "trajectory_batch_safe": True,
        },
        system,
    )
    assert pot._batched is False
    assert pot.metadata.get("trajectory_batch_safe") is True
    pot.close()

    with pytest.raises(ValueError, match="ASE PES requires factory"):
        make_potential({"provider": "ase"}, system)

    # Pass an invalid periodic cell without PBC incompatibility or missing ASE so construction fails
    with pytest.raises((PotentialError, ValueError, KeyError, ImportError)):
        make_potential(
            {"provider": "ase", "factory": f"{plugin}:make_calc"},
            types.SimpleNamespace(symbols=["InvalidElementSymbol"], cell=None, pbc=(False, False, False)),
        )

    loaded_mods = [m for k, m in sys.modules.items() if getattr(m, "__file__", None) == str(plugin)]
    assert loaded_mods
    closed_events = loaded_mods[0].CLOSED
    assert closed_events.count("diabatic") >= 2
    assert "ase" in closed_events


def test_jobspec_from_file_cleans_sys_modules_on_failed_python_load(tmp_path):
    bad_syntax = tmp_path / "syntax_broken.py"
    bad_syntax.write_text("def build(:\n    pass\n", encoding="utf-8")
    expected_syn_name = "_pyrpmd_input_" + hashlib.sha256(str(bad_syntax.resolve()).encode()).hexdigest()[:12]
    with pytest.raises(InputError):
        JobSpec.from_file(bad_syntax)
    assert expected_syn_name not in sys.modules

    bad_runtime = tmp_path / "runtime_broken.py"
    bad_runtime.write_text("PARTIAL = 1\nraise RuntimeError('boom during import')\n", encoding="utf-8")
    expected_rt_name = "_pyrpmd_input_" + hashlib.sha256(str(bad_runtime.resolve()).encode()).hexdigest()[:12]
    with pytest.raises(RuntimeError, match="boom during import"):
        JobSpec.from_file(bad_runtime)
    assert expected_rt_name not in sys.modules

    no_build = tmp_path / "missing_build.py"
    no_build.write_text("X = 1\n", encoding="utf-8")
    expected_nb_name = "_pyrpmd_input_" + hashlib.sha256(str(no_build.resolve()).encode()).hexdigest()[:12]
    with pytest.raises(InputError, match="build"):
        JobSpec.from_file(no_build)
    assert expected_nb_name not in sys.modules

    bad_ret = tmp_path / "bad_return.py"
    bad_ret.write_text("def build():\n    return 123\n", encoding="utf-8")
    expected_br_name = "_pyrpmd_input_" + hashlib.sha256(str(bad_ret.resolve()).encode()).hexdigest()[:12]
    with pytest.raises(InputError, match="JobSpec or dict"):
        JobSpec.from_file(bad_ret)
    assert expected_br_name not in sys.modules


def test_native_ensemble_cli_writes_atomic_summary_json(tmp_path, monkeypatch):
    pytest.importorskip("pyrpmd._thermal")
    import pyrpmd.core.io as core_io
    from pyrpmd.engine import native_ensemble

    calls = []
    real_write_json = core_io.write_json

    def spy_write_json(path, data, **kwargs):
        calls.append(Path(path))
        return real_write_json(path, data, **kwargs)

    monkeypatch.setattr(core_io, "write_json", spy_write_json)

    inp = tmp_path / "native.toml"
    out_dir = tmp_path / "out"
    inp.write_text(
        """masses = [1837.15]
positions = [[0.0, 0.0, 0.0]]
temperature = "300 K"
beads = 2
timestep = "0.2 fs"
seed = 1234

[thermostat]
mode = "pile-g"
tau = "50 fs"

[potential]
kind = "harmonic"
k = "0.01 hartree/bohr^2"

[run]
steps = 2
stride = 1
""",
        encoding="utf-8",
    )
    rc = native_ensemble.main([str(inp), "--output", str(out_dir)])
    assert rc == 0
    summary_path = out_dir / "summary.json"
    assert summary_path in calls
    assert summary_path.is_file()
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["frames"] >= 1
    assert not list(out_dir.glob("*.tmp"))


def test_cli_type_error_handling_pesgen_cli_and_windows_portability(tmp_path, monkeypatch, capsys):
    from pyrpmd.app import cli as app_cli
    from pyrpmd.pesgen import cli as pesgen_cli
    from pyrpmd.pesgen.reference import PySCFReference

    # 1. Top-level CLI catches TypeError cleanly with exit code 2 (and re-raises with --debug).
    bad_plugin = tmp_path / "not_callable.py"
    bad_plugin.write_text("NOT_A_FUNC = 42\n", encoding="utf-8")
    geom = tmp_path / "h.xyz"
    geom.write_text("1\nH\nH 0.0 0.0 0.0\n", encoding="utf-8")
    rc = app_cli.main(["pes", "check", "--geometry", str(geom), f"python:{bad_plugin}:NOT_A_FUNC"])
    captured = capsys.readouterr()
    assert rc == 2
    assert "PyRPMD error:" in captured.err
    with pytest.raises(TypeError):
        app_cli.main(["--debug", "pes", "check", "--geometry", str(geom), f"python:{bad_plugin}:NOT_A_FUNC"])

    # 2. Standalone pyrpmd.pesgen CLI returns exit code 2 on error, 0 on success, and rejects NaN JSON.
    rc_err = pesgen_cli.main(["generate", str(tmp_path / "missing.toml"), "--output", str(tmp_path / "out")])
    err_out = capsys.readouterr()
    assert rc_err == 2
    assert "pyrpmd.pesgen error:" in err_out.err

    import pyrpmd.pesgen.workflow as pesgen_wf

    monkeypatch.setattr(pesgen_wf, "generate", lambda *a, **kw: {"status": "ok", "rmse": 0.0})
    rc_ok = pesgen_cli.main(["generate", "dummy.toml", "--output", str(tmp_path / "out")])
    ok_out = capsys.readouterr()
    assert rc_ok == 0
    assert json.loads(ok_out.out) == {"status": "ok", "rmse": 0.0}

    monkeypatch.setattr(pesgen_wf, "generate", lambda *a, **kw: {"rmse": float("nan")})
    rc_nan = pesgen_cli.main(["generate", "dummy.toml", "--output", str(tmp_path / "out")])
    assert rc_nan == 2

    # 3. Importing pyrpmd.pesgen.workflow does not require POSIX-only fcntl at module import time.
    monkeypatch.setitem(sys.modules, "fcntl", None)
    reloaded = importlib.reload(pesgen_wf)
    assert callable(reloaded.generate)

    # 4. Broken PEP-420 namespace pyscf module raises ImportError rather than AttributeError.
    empty_ns = types.ModuleType("pyscf")
    monkeypatch.setitem(sys.modules, "pyscf", empty_ns)
    monkeypatch.setitem(sys.modules, "pyscf.gto", None)
    with pytest.raises(ImportError):
        PySCFReference()
