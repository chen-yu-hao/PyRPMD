"""Regression tests for the 5 verified bugs and P0/P1 potential-calling UX improvements."""

from __future__ import annotations

import importlib.util
import json
import os
import pickle
import subprocess
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import pyrpmd
from pyrpmd import (
    DoubleWellPotential,
    Dynamics,
    FreePotential,
    HarmonicPotential,
    JobSpec,
    MorsePairPotential,
    PESResult,
    PeriodicCosinePotential,
    Potential,
    PythonPotential,
    State,
    System,
    as_potential,
    check_potential,
    make_potential,
)
from pyrpmd.cli import main as cli_main
from pyrpmd.constants import (
    AMU_TO_AU,
    ANGSTROM_TO_AU,
    BOHR_ANGSTROM,
    EV_TO_AU,
    KCAL_MOL_TO_AU,
    KB_AU,
    WAVENUMBER_TO_AU,
)
from pyrpmd.input_diagnostics import input_diagnostics
from pyrpmd.input_schema import InputError
from pyrpmd.io import fingerprint
from pyrpmd.potentials import PotentialError, from_ase, validate_periodic_spec
from pyrpmd.potentials.python import unit_factors
from pyrpmd.potentials.torch_workflow import (
    TENSOR_WORKFLOW_BRIDGE_PROVIDERS,
    validate_workflow_torch_provider_spec,
)
from pyrpmd.propagation import scientific_config
from pyrpmd.runner import analyze_run, prepare, resume_run, run
from pyrpmd.workflows.native_pimd import resolve_native_pimd


ROOT = Path(__file__).resolve().parents[1]


def _base_pimd_job(potential, *, beads=2, system=None, extra=None):
    data = {
        "task": "pimd",
        "temperature": "300 K",
        "beads": beads,
        "seed": 7,
        "system": (
            system
            if system is not None
            else {
                "symbols": ["H", "H"],
                "masses": [1836.15, 1836.15],
                "geometry": [[0.1, -0.2, 0.3], [1.2, 0.1, -0.1]],
                "geometry_unit": "bohr",
            }
        ),
        "potential": potential,
        "dynamics": {"timestep": "0.1 fs", "integrator": "cayley-bcb"},
        "sampling": {
            "thermostat": "pile-l",
            "equilibration_steps": 1,
            "production_steps": 4,
            "sample_interval": 2,
            "replicas": 1,
        },
        "output": {"checkpoint_steps": 4},
    }
    if extra:
        data.update(extra)
    return data


# ---------------------------------------------------------------------------
# Bug 1: Non-root MPI ranks crashing in cli.py on result["output"]
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("report_flag", [False, True])
def test_bug1_cli_run_non_root_mpi_rank_without_output_key(tmp_path, monkeypatch, capsys, report_flag):
    inp = tmp_path / "dummy.inp"
    inp.write_text('task = "pimd"\n', encoding="utf-8")

    import pyrpmd.parallel as parallel
    import pyrpmd.runner as runner

    report_calls = []

    monkeypatch.setattr(parallel, "is_root", lambda: False)
    monkeypatch.setattr(
        runner,
        "run",
        lambda *args, **kwargs: {"rank": 1, "completed": True},  # no "output" key
    )
    monkeypatch.setattr(
        "pyrpmd.cli._report_after_result",
        lambda *args, **kwargs: report_calls.append((args, kwargs)) or args[1],
    )

    argv = ["run", str(inp)]
    if report_flag:
        argv.append("--report")
    code = cli_main(argv)
    captured = capsys.readouterr()

    assert code == 0
    assert captured.out == ""
    assert captured.err == ""
    assert report_calls == []


def test_bug1_cli_report_after_result_skips_non_root_even_with_output(tmp_path, monkeypatch):
    inp = tmp_path / "dummy.inp"
    inp.write_text('task = "pimd"\n', encoding="utf-8")

    import pyrpmd.parallel as parallel
    import pyrpmd.runner as runner
    import pyrpmd.analysis.reporting as reporting

    called = []
    monkeypatch.setattr(parallel, "is_root", lambda: False)
    monkeypatch.setattr(
        runner,
        "run",
        lambda *args, **kwargs: {"output": str(tmp_path), "status": "complete"},
    )
    monkeypatch.setattr(
        reporting,
        "generate_report",
        lambda *args, **kwargs: called.append(True),
    )
    assert cli_main(["run", str(inp), "--report"]) == 0
    assert called == []


# ---------------------------------------------------------------------------
# Bug 2: MLColvar deep-lda float64 labels contract
# ---------------------------------------------------------------------------


def test_bug2_mlcolvar_deep_lda_labels_are_float64_and_deep_tica_unchanged():
    example = ROOT / "examples" / "mlcolvar_cv.py"
    spec = importlib.util.spec_from_file_location("_test_mlcolvar_example", example)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class _FakeTorch:
        float64 = np.float64
        int64 = np.int64

        @staticmethod
        def as_tensor(arr, dtype=None):
            return np.asarray(arr, dtype=dtype)

        @staticmethod
        def ones(n, dtype=None):
            return np.ones(n, dtype=dtype)

    lda = module._training_data(_FakeTorch, "deep-lda", 64, 2026)
    assert lda["data"].dtype == np.float64
    assert lda["labels"].dtype == np.float64
    assert set(np.unique(lda["labels"]).tolist()) == {0.0, 1.0}
    assert np.isfinite(np.mean(lda["labels"]))

    tica = module._training_data(_FakeTorch, "deep-tica", 64, 2026)
    assert set(tica) == {"data", "data_lag", "weights", "weights_lag"}
    for tensor in tica.values():
        assert tensor.dtype == np.float64


# ---------------------------------------------------------------------------
# Bug 3: CUDA cabi/native accepted in TENSOR_WORKFLOW_BRIDGE_PROVIDERS & GPU rate
# ---------------------------------------------------------------------------


def test_bug3_cuda_cabi_and_native_allowed_in_torch_rate_and_cpu_rejected(tmp_path):
    assert "cabi" in TENSOR_WORKFLOW_BRIDGE_PROVIDERS
    assert "native" in TENSOR_WORKFLOW_BRIDGE_PROVIDERS

    for provider in ("cabi", "native"):
        validate_workflow_torch_provider_spec(
            {"provider": provider, "library": "libpes.so", "params": {"device": "cuda:0"}},
            context="sampling.engine='torch' rate workflow",
        )
        with pytest.raises(ValueError, match="CUDA device"):
            validate_workflow_torch_provider_spec(
                {"provider": provider, "library": "libpes.so", "params": {"device": "cpu"}},
                context="sampling.engine='torch' rate workflow",
            )
        with pytest.raises(ValueError, match="CUDA device"):
            validate_workflow_torch_provider_spec(
                {"provider": provider, "library": "libpes.so"},
                context="sampling.engine='torch' rate workflow",
                device="cpu",
            )

    lib = tmp_path / "dummy.so"
    lib.write_bytes(b"")
    rate_job = {
        "task": "rate",
        "temperature": "300 K",
        "beads": 4,
        "system": {
            "symbols": ["H", "H", "H"],
            "masses": [1836.0, 1836.0, 1836.0],
            "geometry": [[-1.5, 0.0, 0.0], [0.0, 0.0, 0.0], [1.5, 0.0, 0.0]],
            "geometry_unit": "bohr",
            "fragments": [[0], [1, 2]],
        },
        "potential": {"provider": "cabi", "library": str(lib), "params": {"device": "cuda:0"}},
        "reaction": {
            "forming_bonds": [[0, 1]],
            "breaking_bonds": [[1, 2]],
            "rinf": "8 bohr",
        },
        "umbrella": {"start": -0.05, "stop": 1.05, "count": 5},
        "dynamics": {"timestep": "0.1 fs", "integrator": "cayley-bcb"},
        "sampling": {
            "engine": "torch",
            "device": "cuda:0",
            "thermostat": "andersen",
            "equilibration_steps": 2,
            "production_steps": 4,
            "sample_interval": 2,
        },
        "recrossing": {
            "parent_replicas": 1,
            "parent_samples": 1,
            "equilibration_steps": 2,
            "parent_interval_steps": 1,
            "child_pairs": 1,
            "child_steps": 2,
        },
    }
    resolved, _ = JobSpec.from_mapping(rate_job).resolve()
    assert resolved["sampling"]["engine"] == "torch"
    assert resolved["sampling"]["device"] == "cuda:0"

    cpu_rate = json.loads(json.dumps(rate_job))
    cpu_rate["potential"] = {"provider": "cabi", "library": str(lib)}
    cpu_rate["sampling"]["device"] = "cpu"
    with pytest.raises(InputError, match="CUDA device"):
        JobSpec.from_mapping(cpu_rate).resolve()


# ---------------------------------------------------------------------------
# Bug 4: native_pimd preflight rejects rpmdrate and f2py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("provider", ["rpmdrate", "f2py"])
def test_bug4_native_pimd_preflight_rejects_rpmdrate_and_f2py(provider):
    job = _base_pimd_job({"provider": provider, "module": "nonexistent_pes_mod"})
    job["sampling"]["engine"] = "native"
    with pytest.raises(InputError, match="compiled PES|not native"):
        JobSpec.from_mapping(job).resolve()

    config = {
        "task": "pimd",
        "beads": 4,
        "dt_au": 1.0,
        "potential": {"provider": provider, "module": "nonexistent_pes_mod"},
        "sampling": {
            "engine": "native",
            "thermostat": "pile-l",
            "equilibration_steps": 0,
            "production_steps": 4,
            "sample_interval": 1,
        },
    }
    system = System(["H"], [1836.0], np.zeros((1, 3)))
    with pytest.raises(ValueError, match="compiled PES|not native"):
        resolve_native_pimd(config, system)


# ---------------------------------------------------------------------------
# Bug 5: Harmonic top-level k/center + unit strings + identity preservation
# ---------------------------------------------------------------------------


def test_bug5_harmonic_top_level_k_center_and_builtin_unit_strings(tmp_path):
    inp = tmp_path / "harmonic.inp"
    inp.write_text(
        '\n'.join([
            'task = "pimd"',
            'temperature = "300 K"',
            'beads = 2',
            '[system]',
            'symbols = ["H"]',
            'masses = [1836.0]',
            'geometry = [[0.5, 0.0, 0.0]]',
            'geometry_unit = "bohr"',
            '[potential]',
            'provider = "harmonic"',
            'k = "1 eV/angstrom^2"',
            'center = ["0.5 angstrom", "0 bohr", "0 bohr"]',
            '[dynamics]',
            'timestep = "0.1 fs"',
            '[sampling]',
            'equilibration_steps = 1',
            'production_steps = 4',
            'sample_interval = 2',
        ]),
        encoding="utf-8",
    )
    resolved, system = JobSpec.from_file(inp).resolve()
    pot = make_potential(resolved["potential"], system)
    assert isinstance(pot, HarmonicPotential)
    expected_k = EV_TO_AU / (ANGSTROM_TO_AU**2)
    assert float(pot.k) == pytest.approx(expected_k, rel=1e-12)
    np.testing.assert_allclose(pot.center, [0.5 * ANGSTROM_TO_AU, 0.0, 0.0], rtol=1e-12)

    # Double-well unit strings
    dw = make_potential({
        "provider": "double_well",
        "params": {"height": "0.5 eV", "width": "0.5 angstrom", "confinement": "0.2 eV/angstrom^2"},
    })
    assert isinstance(dw, DoubleWellPotential)
    assert dw.height == pytest.approx(0.5 * EV_TO_AU, rel=1e-12)
    assert dw.width == pytest.approx(0.5 * ANGSTROM_TO_AU, rel=1e-12)
    assert dw.confinement == pytest.approx(0.2 * expected_k, rel=1e-12)

    # Morse unit strings (including inverse length alpha)
    morse = make_potential({
        "provider": "morse_pair",
        "params": {"depth": "4.5 eV", "alpha": "2.0 angstrom^-1", "equilibrium": "0.74 angstrom"},
    })
    assert isinstance(morse, MorsePairPotential)
    assert morse.depth == pytest.approx(4.5 * EV_TO_AU, rel=1e-12)
    assert morse.alpha == pytest.approx(2.0 / ANGSTROM_TO_AU, rel=1e-12)
    assert morse.equilibrium == pytest.approx(0.74 * ANGSTROM_TO_AU, rel=1e-12)

    # Periodic cosine unit strings (scalar and 3-vector heights)
    cell = np.eye(3) * 10.0
    pbc_sys = System(["H"], [1836.0], np.zeros((1, 3)), cell=cell, pbc=(True, True, False))
    pc = make_potential(
        {
            "provider": "periodic_cosine",
            "params": {"height": ["0.2 eV", "0.3 eV", "0 eV"], "confinement": "0.1 eV/angstrom^2"},
        },
        pbc_sys,
    )
    assert isinstance(pc, PeriodicCosinePotential)
    np.testing.assert_allclose(pc.height, [0.2 * EV_TO_AU, 0.3 * EV_TO_AU, 0.0], rtol=1e-12)
    assert pc.confinement == pytest.approx(0.1 * expected_k, rel=1e-12)

    # Duplicate k in top-level and params fails at preflight
    with pytest.raises(InputError, match="not both"):
        JobSpec.from_mapping(_base_pimd_job({"provider": "harmonic", "k": 0.2, "params": {"k": 0.3}})).resolve()

    # Wrong unit dimension fails at preflight
    with pytest.raises(InputError, match="wrong dimension"):
        JobSpec.from_mapping(_base_pimd_job({"provider": "harmonic", "k": "1 fs"})).resolve()

    # Top-level k on non-harmonic provider fails at preflight
    with pytest.raises(InputError, match="only for harmonic"):
        JobSpec.from_mapping(_base_pimd_job({"provider": "free", "k": 0.2})).resolve()

    # 2-element mixed numeric + quantity-string list falls back to elementwise parsing
    mixed_k = make_potential({"provider": "harmonic", "k": [[0.5, "1 eV/angstrom^2", 0.25]]})
    np.testing.assert_allclose(mixed_k.k, [[0.5, expected_k, 0.25]], rtol=1e-12)
    mixed_2 = make_potential({"provider": "harmonic", "k": [0.5, "1 eV/angstrom^2"]})
    np.testing.assert_allclose(mixed_2.k, [0.5, expected_k], rtol=1e-12)

    # Nonfinite bare floats/arrays fail at validate_periodic_spec preflight
    for bad_k in (float("nan"), float("inf"), [0.5, float("nan")], np.array([0.5, np.inf])):
        with pytest.raises(PotentialError, match="finite"):
            validate_periodic_spec({"provider": "harmonic", "k": bad_k})


def test_verifier_edge_case_live_periodic_native_pimd_rejects_molecular_native_binding():
    class _FakeMolecularNative(Potential):
        metadata = {"provider": "cabi", "periodic": True, "supports_pbc": True}

        def evaluate(self, x):
            return PESResult(np.zeros(len(x)), np.zeros_like(x))

        def bind_system(self, system):
            pass

        def native_binding(self):
            return object()

    from pyrpmd.potentials import _LivePotentialSpec

    cell = np.eye(3) * 10.0
    pbc_sys = System(["H"], [1836.0], np.zeros((1, 3)), cell=cell, pbc=(True, True, True))
    config = {
        "task": "pimd",
        "beads": 4,
        "dt_au": 1.0,
        "potential": _LivePotentialSpec(_FakeMolecularNative()),
        "sampling": {
            "engine": "native",
            "thermostat": "pile-l",
            "equilibration_steps": 0,
            "production_steps": 4,
            "sample_interval": 1,
        },
    }
    with pytest.raises(ValueError, match="molecular native PES bindings do not carry cell/virial data"):
        resolve_native_pimd(config, pbc_sys)


def test_bug5_bare_float_harmonic_retains_historical_scientific_identity():
    # Exact historical fixture from tests/test_torch_materials_input.py
    raw = {
        "task": "pimd",
        "temperature": "300 K",
        "beads": 4,
        "seed": 17,
        "system": {
            "symbols": ["H", "He"],
            "masses": [2.0, 5.0],
            "geometry": [[0.1, -0.2, 0.3], [0.4, 0.5, -0.1]],
            "geometry_unit": "bohr",
        },
        "potential": {"provider": "harmonic", "params": {"k": 0.2}},
        "dynamics": {"timestep": 0.04, "integrator": "cayley-bcb"},
        "sampling": {
            "thermostat": "pile-l",
            "integrator": "bcocb",
            "gamma_centroid": 0.7,
            "equilibration_steps": 3,
            "production_steps": 24,
            "sample_interval": 2,
            "replicas": 2,
        },
        "output": {"checkpoint_steps": 4, "chunk_frames": 3},
    }
    config, system = JobSpec.from_mapping(raw).resolve()
    assert fingerprint(scientific_config(config), system) == (
        "e9a18c8abc32a747a9b1269f6550c5c8a7f0b06fef12e62c4734caffd2bf5a02"
    )


# ---------------------------------------------------------------------------
# P0.1: Unified lazy public exports
# ---------------------------------------------------------------------------


def test_p0_unified_lazy_exports_without_importing_optional_deps():
    top_level_expected = (
        "make_potential",
        "as_potential",
        "PESResult",
        "Potential",
        "PythonPotential",
        "check_potential",
        "HarmonicPotential",
        "FreePotential",
        "MorsePairPotential",
        "DoubleWellPotential",
        "PeriodicCosinePotential",
    )
    import pyrpmd.potentials as potentials_mod

    for name in top_level_expected:
        assert name in pyrpmd.__all__
        assert getattr(pyrpmd, name) is getattr(potentials_mod, name)

    potentials_lazy = (
        "ASEPotential",
        "TorchPotential",
        "DeePMDPotential",
        "TBLitePotential",
        "PySCFPotential",
        "OpenMMPotential",
        "LAMMPSPotential",
        "IPIPotential",
        "DiabaticPythonPotential",
        "as_potential",
        "from_ase",
    )
    for name in potentials_lazy:
        assert name in potentials_mod.__all__
        assert getattr(potentials_mod, name) is not None

    # Verify optional-dependency isolation in a fresh interpreter so earlier
    # tests in the same pytest process (e.g. ASE/Torch suites) cannot pollute sys.modules.
    probe = "\n".join([
        "import sys",
        "import pyrpmd",
        "import pyrpmd.potentials as potentials_mod",
        f"for name in {top_level_expected!r}: getattr(pyrpmd, name)",
        f"for name in {potentials_lazy!r}: getattr(potentials_mod, name)",
        "leaked = [m for m in ('torch', 'ase', 'deepmd', 'tblite', 'pyscf', 'openmm', 'lammps') if m in sys.modules]",
        "assert not leaked, f'optional deps leaked: {leaked}'",
    ])
    env = dict(os.environ)
    src_path = str(ROOT / "src")
    env["PYTHONPATH"] = src_path + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr + proc.stdout


# ---------------------------------------------------------------------------
# P0.2: Direct callable & live Potential support (Dynamics, instanton, vtst, JobSpec)
# ---------------------------------------------------------------------------


def test_p0_as_potential_and_callable_support_in_dynamics_instanton_vtst():
    k = 0.25
    ref = HarmonicPotential(k)

    def batched_fn(q):
        return 0.5 * k * np.sum(q * q, axis=(1, 2)), -k * q

    def single_fn(q):
        assert q.ndim == 2
        return 0.5 * k * float(np.sum(q * q)), -k * q

    assert as_potential(ref) is ref
    with pytest.raises(TypeError):
        as_potential(HarmonicPotential)
    with pytest.raises(TypeError):
        as_potential(42)

    # Dynamics(None, ...) remains supported for checkpoint/operator inspection (ABF/VES)
    dyn_none = Dynamics(None, [1836.0], beta=1000.0, nbeads=1, dt=1.0, seed=0, loop_backend="python")
    assert dyn_none.potential is None

    q0 = np.array([[[0.2, -0.1, 0.3], [-0.2, 0.4, 0.1]]] * 4)
    p0 = np.zeros_like(q0)

    # Dynamics accepts both batched and single-frame callables
    ref_dyn = Dynamics(ref, [1836.0, 1836.0], beta=1000.0, nbeads=4, dt=1.0, seed=5, loop_backend="python")
    ref_state = State(q0.copy(), p0.copy())
    ref_dyn.propagate(ref_state, 3)
    for fn in (batched_fn, single_fn):
        dyn = Dynamics(fn, [1836.0, 1836.0], beta=1000.0, nbeads=4, dt=1.0, seed=5, loop_backend="python")
        state = State(q0.copy(), p0.copy())
        dyn.propagate(state, 3)
        np.testing.assert_allclose(state.q, ref_state.q, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(state.p, ref_state.p, rtol=1e-13, atol=1e-13)

    # vtst_core accepts plain callables
    from pyrpmd.vtst_core import evaluate_energy_gradient_hessian

    geom = np.array([[0.2, -0.1, 0.3], [-0.2, 0.4, 0.1]])
    e_ref, g_ref, h_ref = evaluate_energy_gradient_hessian(ref, geom)
    for fn in (batched_fn, single_fn):
        e, g, h = evaluate_energy_gradient_hessian(fn, geom)
        assert e == pytest.approx(e_ref, rel=1e-13)
        np.testing.assert_allclose(g, g_ref, rtol=1e-13)
        np.testing.assert_allclose(h, h_ref, rtol=1e-10)

    # instanton accepts plain callables
    from pyrpmd.instanton import RingPolymerAction, crossover_temperature

    dw = DoubleWellPotential(height=0.01, width=1.0, atom=0, axis=0, confinement=0.01)

    def dw_fn(q):
        res = dw.evaluate(q)
        return res.energy, res.forces

    ts = np.zeros((1, 3))
    mask = np.array([[True, False, False]])
    tc_ref = crossover_temperature(dw, ts, [1836.0], active_mask=mask)
    tc_fn = crossover_temperature(dw_fn, ts, [1836.0], active_mask=mask)
    assert tc_fn == pytest.approx(tc_ref, rel=1e-12)

    path = np.zeros((8, 1, 3))
    path[:, 0, 0] = 0.2 * np.cos(2 * np.pi * (np.arange(8) + 0.5) / 8)
    act_ref = RingPolymerAction(dw, [1836.0], tc_ref * 0.8, active_mask=mask).evaluate(path)
    act_fn = RingPolymerAction(dw_fn, [1836.0], tc_ref * 0.8, active_mask=mask).evaluate(path)
    assert act_fn["action_hbar"] == pytest.approx(act_ref["action_hbar"], rel=1e-12)
    np.testing.assert_allclose(act_fn["gradient"], act_ref["gradient"], rtol=1e-12)


def test_p0_jobspec_and_run_accept_live_potential_and_callables_serial_only(tmp_path):
    class LockedHarmonic(Potential):
        metadata = {"provider": "custom_locked", "thread_safety": "context_serial", "execution_device": "cpu"}

        def __init__(self, k):
            self.k = k
            self._lock = threading.Lock()  # not deepcopy-able or picklable
            self.closed = False
            self.calls = 0

        def evaluate(self, x):
            with self._lock:
                self.calls += 1
                return PESResult(0.5 * self.k * np.sum(x * x, axis=(1, 2)), -self.k * x)

        def close(self):
            self.closed = True

    live_pot = LockedHarmonic(0.2)
    system = System(["H", "H"], [1836.15, 1836.15], np.array([[0.1, -0.2, 0.3], [1.2, 0.1, -0.1]]))
    job = _base_pimd_job(live_pot, system=system)

    # prepare() and run() succeed and never close caller-owned live potential
    prep = prepare(job, numerical=True)
    assert prep["ready"] is True
    assert not live_pot.closed

    out_dir = tmp_path / "live_run"
    summary = run(job, output=out_dir)
    assert summary["status"] == "complete"
    assert live_pot.calls > 0
    assert not live_pot.closed

    # analyze_run still works on saved outputs
    analyzed = analyze_run(out_dir)
    assert analyzed["status"] == "complete"

    # Resume is explicitly rejected for live potentials (both resume_run and run(..., resume=True))
    with pytest.raises((InputError, RuntimeError), match="Checkpoint resume is unsupported"):
        resume_run(out_dir)
    with pytest.raises((InputError, RuntimeError), match="Checkpoint resume is unsupported"):
        run(job, output=out_dir, resume=True)

    # Single-frame plain Python callable also works directly in pyrpmd.run()
    fn_calls = []

    def single_frame_harmonic(q):
        assert q.ndim == 2
        fn_calls.append(q.shape)
        return 0.5 * 0.2 * float(np.sum(q * q)), -0.2 * q

    fn_out = tmp_path / "fn_run"
    fn_summary = run(_base_pimd_job(single_frame_harmonic, system=system), output=fn_out)
    assert fn_summary["status"] == "complete"
    assert len(fn_calls) > 0

    # Umbrella FES workflow also works end-to-end with a live callable across multiple windows
    fes_job = {
        "task": "fes",
        "temperature": "300 K",
        "beads": 2,
        "seed": 11,
        "system": system,
        "potential": single_frame_harmonic,
        "dynamics": {"timestep": "0.1 fs", "integrator": "cayley-bcb"},
        "sampling": {
            "equilibration_steps": 1,
            "production_steps": 4,
            "sample_interval": 2,
            "replicas": 1,
        },
        "cvs": [{"kind": "cartesian", "name": "x0", "atom": 0, "axis": 0}],
        "umbrella": {"centers": [0.0, 0.2], "stiffness": 0.5},
        "analysis": {"bins": 4, "bootstrap": 0},
        "output": {"checkpoint_steps": 4},
    }
    fes_out = tmp_path / "fes_live"
    fes_summary = run(fes_job, output=fes_out)
    assert fes_summary["output"] == str(fes_out.resolve())
    with pytest.raises((InputError, RuntimeError), match="Checkpoint resume is unsupported"):
        resume_run(fes_out)

    # Non-serial execution (process, mpi, bead_workers, with_overrides(workers=2)) is explicitly rejected
    for parallel_cfg in (
        {"backend": "process", "trajectory_workers": 2},
        {"backend": "mpi", "trajectory_workers": 2},
        {"mode": "bead", "bead_workers": 2},
    ):
        bad = _base_pimd_job(live_pot, system=system, extra={"parallel": parallel_cfg})
        with pytest.raises(InputError, match="serial Python runs"):
            JobSpec.from_mapping(bad).resolve()

    with pytest.raises(InputError, match="serial Python runs"):
        JobSpec.from_mapping(job).with_overrides(workers=2).resolve()

    # Resolved live handle is explicitly non-picklable
    resolved, _ = JobSpec.from_mapping(job).resolve()
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(resolved["potential"])


# ---------------------------------------------------------------------------
# P0.3: TorchPotential batch_independent option
# ---------------------------------------------------------------------------


def test_p0_torch_potential_batch_independent_spec_and_constructor(monkeypatch):
    # Spec validation without importing torch
    validate_periodic_spec({"provider": "torch", "model": "m.pt", "batch_independent": True})
    validate_periodic_spec({"provider": "torch", "model": "m.pt", "batch_independent": False})
    with pytest.raises(PotentialError, match="boolean"):
        validate_periodic_spec({"provider": "torch", "model": "m.pt", "batch_independent": "yes"})
    with pytest.raises(PotentialError, match="only for provider='torch'"):
        validate_periodic_spec({"provider": "harmonic", "batch_independent": True})

    # Verify constructor & make_potential wiring using a minimal fake torch module
    class _FakeModule:
        def __init__(self, metadata=None):
            if metadata is not None:
                self.metadata = metadata

        def to(self, **kwargs):
            return self

        def eval(self):
            return self

        def parameters(self):
            return ()

    class _FakeDevice:
        def __init__(self, spec):
            self.type = "cpu" if str(spec).startswith("cpu") else "cuda"
            self.index = None
            self._spec = str(spec)

        def __str__(self):
            return self._spec

    fake_torch = types.ModuleType("torch")
    fake_torch.float64 = "float64"
    fake_torch.device = _FakeDevice
    fake_torch.nn = SimpleNamespace(Module=_FakeModule)
    fake_torch.cuda = SimpleNamespace(is_available=lambda: False, device_count=lambda: 0)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    from pyrpmd.potentials import TorchPotential

    # Explicit opt-in sets metadata['batch_independent']=True without monkey-patching nn.Module
    pot = TorchPotential(_FakeModule(), device="cpu", batch_independent=True)
    assert pot.metadata["batch_independent"] is True

    # Default (None) does not invent batch_independent
    pot_default = TorchPotential(_FakeModule(), device="cpu")
    assert "batch_independent" not in pot_default.metadata

    # Explicit False sets False
    pot_false = TorchPotential(_FakeModule(), device="cpu", batch_independent=False)
    assert pot_false.metadata["batch_independent"] is False

    # Safety veto cannot be overridden by batch_independent=True
    for veto in ({"stateful": True}, {"batch_independent": False}, {"capabilities": {"stateful": True}}):
        with pytest.raises(ValueError, match="rejects independent"):
            TorchPotential(_FakeModule(metadata=veto), device="cpu", batch_independent=True)

    # make_potential passes batch_independent through from spec
    pot_spec = make_potential({
        "provider": "torch",
        "model": _FakeModule(),
        "device": "cpu",
        "batch_independent": True,
    })
    assert pot_spec.metadata["batch_independent"] is True


# ---------------------------------------------------------------------------
# P1.1: input_diagnostics warning for serial ASE ML providers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("provider", ["mace", "nequip", "fairchem"])
def test_p1_input_diagnostics_warns_for_serial_ml_providers_with_beads_or_cuda(provider):
    system = System(["H", "H"], [1836.0, 1836.0], np.zeros((2, 3)))

    # beads >= 4 on CPU triggers warning
    notes_beads = input_diagnostics(
        {"beads": 4, "potential": {"provider": provider, "model": "m.model"}},
        {"beads": 4, "potential": {"provider": provider, "model": "m.model", "device": "cpu"}},
        system,
    )
    assert any(
        f"{provider}-batched" in n and "sampling.engine = 'torch'" in n
        for n in notes_beads
    )

    # CUDA even with beads=1 triggers warning
    notes_cuda = input_diagnostics(
        {"beads": 1, "potential": {"provider": provider, "model": "m.model", "device": "cuda:0"}},
        {"beads": 1, "potential": {"provider": provider, "model": "m.model", "device": "cuda:0"}},
        system,
    )
    assert any(f"{provider}-batched" in n and "cuda:0" in n for n in notes_cuda)

    # beads < 4 on CPU stays quiet
    notes_small_cpu = input_diagnostics(
        {"beads": 1, "potential": {"provider": provider, "model": "m.model", "device": "cpu"}},
        {"beads": 1, "potential": {"provider": provider, "model": "m.model", "device": "cpu"}},
        system,
    )
    assert not any("native_batch=false" in n for n in notes_small_cpu)


# ---------------------------------------------------------------------------
# P1.2: System.from_ase and potentials.from_ase
# ---------------------------------------------------------------------------


def test_p1_system_from_ase_and_potentials_from_ase(monkeypatch):
    class FixAtoms:
        def __init__(self, indices):
            self.index = np.asarray(indices, dtype=int)

    class _FakeCell:
        def __init__(self, array):
            self.array = np.asarray(array, dtype=float)

        def __array__(self, dtype=None):
            return np.asarray(self.array, dtype=dtype)

    class _FakeAtoms:
        def __init__(self, symbols, positions=None, masses=None, cell=None, pbc=(False, False, False),
                     constraints=(), calc=None):
            self._symbols = list(symbols)
            self.positions = np.zeros((len(self._symbols), 3)) if positions is None else np.asarray(positions, dtype=float)
            self._masses = np.ones(len(self._symbols)) if masses is None else np.asarray(masses, dtype=float)
            self.cell = _FakeCell(np.zeros((3, 3)) if cell is None else cell)
            self.pbc = np.asarray(pbc, dtype=bool)
            self.constraints = list(constraints)
            self.calc = calc

        def get_chemical_symbols(self):
            return list(self._symbols)

        def get_masses(self):
            return self._masses.copy()

        def get_positions(self):
            return self.positions.copy()

        def get_cell(self):
            return self.cell

        def get_pbc(self):
            return self.pbc.copy()

    # 1. Nonperiodic gas-phase molecule with ASE default zero cell
    mol = _FakeAtoms(
        ["H", "O"],
        positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.96]],
        masses=[1.007825, 15.994915],
    )
    sys_mol = System.from_ase(mol)
    assert sys_mol.symbols == ("H", "O")
    assert sys_mol.cell is None
    assert sys_mol.pbc == (False, False, False)
    np.testing.assert_allclose(sys_mol.masses, np.array([1.007825, 15.994915]) * AMU_TO_AU)
    np.testing.assert_allclose(sys_mol.geometry, np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.96]]) * ANGSTROM_TO_AU)

    # 2. Periodic 2D slab with FixAtoms
    slab_cell = np.diag([5.0, 5.0, 14.0])
    slab = _FakeAtoms(
        ["Cu", "Cu"],
        positions=[[0.0, 0.0, 0.0], [1.2, 1.2, 2.0]],
        masses=[63.546, 63.546],
        cell=slab_cell,
        pbc=[True, True, False],
        constraints=[FixAtoms([0])],
        calc=SimpleNamespace(name="attached"),
    )
    sys_slab = System.from_ase(slab)
    assert sys_slab.pbc == (True, True, False)
    assert sys_slab.fixed_atoms == (0,)
    np.testing.assert_allclose(sys_slab.cell, slab_cell * ANGSTROM_TO_AU)

    # 3. potentials.from_ase with fake ase module
    fake_ase = types.ModuleType("ase")
    fake_ase.Atoms = _FakeAtoms
    monkeypatch.setitem(sys.modules, "ase", fake_ase)

    pes_attached = from_ase(slab)
    assert pes_attached.atoms.calc.name == "attached"
    np.testing.assert_allclose(pes_attached.cell, slab_cell * ANGSTROM_TO_AU)
    assert tuple(pes_attached.pbc) == (True, True, False)

    override_calc = SimpleNamespace(name="override")
    pes_override = from_ase(slab, override_calc)
    assert pes_override.atoms.calc.name == "override"

    with pytest.raises(ValueError, match="calculator"):
        from_ase(mol)

    # 4. Scalar pbc=True / pbc=False on ASE-like objects expands cleanly to 3-tuple
    scalar_false = _FakeAtoms(["H"], positions=[[0.0, 0.0, 0.0]], masses=[1.007825], pbc=False)
    sys_sf = System.from_ase(scalar_false)
    assert sys_sf.pbc == (False, False, False)
    assert sys_sf.cell is None

    scalar_true = _FakeAtoms(
        ["H"],
        positions=[[0.0, 0.0, 0.0]],
        masses=[1.007825],
        cell=np.eye(3) * 4.0,
        pbc=True,
    )
    sys_st = System.from_ase(scalar_true)
    assert sys_st.pbc == (True, True, True)
    np.testing.assert_allclose(sys_st.cell, np.eye(3) * 4.0 * ANGSTROM_TO_AU)


# ---------------------------------------------------------------------------
# P1.3: PythonPotential unit_factors() & batched="auto"|True|False
# ---------------------------------------------------------------------------


def test_p1_unit_factors_delegates_to_units_and_unlocks_nm_pm_wavenumber_K():
    # Legacy keys preserved
    assert unit_factors(None) == (1.0, 1.0)
    lf, ef = unit_factors({"positions": "angstrom", "energy": "eV"})
    assert lf == pytest.approx(1.0 / BOHR_ANGSTROM, rel=1e-14)
    assert ef == pytest.approx(EV_TO_AU, rel=1e-14)

    _, ef_kcal = unit_factors({"energy": "kcal/mol"})
    assert ef_kcal == pytest.approx(KCAL_MOL_TO_AU, rel=1e-14)
    _, ef_kj = unit_factors({"energy": "kJ/mol"})
    assert ef_kj == pytest.approx(KCAL_MOL_TO_AU / 4.184, rel=1e-14)

    # Newly unlocked units
    lf_nm, ef_cm = unit_factors({"positions": "nm", "energy": "cm^-1"})
    assert lf_nm == pytest.approx(10.0 * ANGSTROM_TO_AU, rel=1e-14)
    assert ef_cm == pytest.approx(WAVENUMBER_TO_AU, rel=1e-14)

    lf_pm, ef_k = unit_factors({"positions": "pm", "energy": "K"})
    assert lf_pm == pytest.approx(0.01 * ANGSTROM_TO_AU, rel=1e-14)
    assert ef_k == pytest.approx(KB_AU, rel=1e-14)

    # Dimension mismatches rejected
    with pytest.raises(ValueError, match="unsupported provider units"):
        unit_factors({"positions": "eV"})
    with pytest.raises(ValueError, match="unsupported provider units"):
        unit_factors({"energy": "bohr"})
    with pytest.raises(ValueError, match="unsupported provider units"):
        unit_factors({"positions": "fs"})


def test_p1_python_potential_batched_modes_and_single_frame_ergonomics():
    calls = []

    def single_frame(q):
        calls.append(q.shape)
        if q.ndim != 2:
            raise ValueError("expected [N,3]")
        e = 0.5 * float(np.sum(q * q))
        f = -q
        v = -np.einsum("ni,nj->ij", q, q)
        return e, f, 0, "", v

    q = np.random.default_rng(99).normal(size=(4, 3, 3))
    ref = HarmonicPotential(1.0).evaluate(q)

    # Explicit batched=False
    pot_single = PythonPotential(single_frame, batched=False)
    r_single = pot_single.evaluate(q)
    np.testing.assert_allclose(r_single.energy, ref.energy, rtol=1e-14)
    np.testing.assert_allclose(r_single.forces, ref.forces, rtol=1e-14)
    assert r_single.virial.shape == (4, 3, 3)
    assert len(calls) == 4 and all(s == (3, 3) for s in calls)
    assert check_potential(pot_single, q)["max_absolute_force_error"] < 1e-10

    # Auto-detection: probes once then latches single-frame without re-evaluating frame 0
    calls.clear()
    pot_auto_single = PythonPotential(single_frame, batched="auto")
    r_auto = pot_auto_single.evaluate(q)
    np.testing.assert_allclose(r_auto.energy, ref.energy, rtol=1e-14)
    np.testing.assert_allclose(r_auto.forces, ref.forces, rtol=1e-14)
    assert calls[0] == (4, 3, 3)
    assert calls[1:] == [(3, 3)] * 4
    calls.clear()
    pot_auto_single.evaluate(q)
    assert calls == [(3, 3)] * 4  # latched to single-frame!

    # Auto-detection on batched callable latches batched on first call (1 call, not B)
    batched_calls = []

    def batched_fn(x):
        batched_calls.append(x.shape)
        return 0.5 * np.sum(x * x, axis=(1, 2)), -x

    pot_auto_batched = PythonPotential(batched_fn, batched="auto")
    r_b = pot_auto_batched.evaluate(q)
    np.testing.assert_allclose(r_b.energy, ref.energy, rtol=1e-14)
    assert batched_calls == [(4, 3, 3)]

    # Auto-detection never masks NaN/Inf in a batched callable
    pot_nan = PythonPotential(
        lambda x: (np.full(len(x), np.nan), np.zeros_like(x)),
        batched="auto",
    )
    with pytest.raises(PotentialError, match="nonfinite"):
        pot_nan.evaluate(q)

    # Units + gradient derivative work seamlessly with single-frame mode
    def single_grad(q_pm):
        return 0.5 * float(np.sum(q_pm * q_pm)), q_pm

    pot_units = PythonPotential(
        single_grad,
        units={"positions": "pm", "energy": "K"},
        derivative="gradient",
        batched=False,
    )
    assert check_potential(pot_units, q[:2])["max_absolute_force_error"] < 1e-10

    # Invalid batched value rejected
    with pytest.raises(ValueError, match="batched"):
        PythonPotential(single_frame, batched="invalid")
