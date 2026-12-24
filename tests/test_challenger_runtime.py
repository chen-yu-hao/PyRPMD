"""Gate 2 challenger regression tests for runtime, compatibility, workflows, and Torch FP32."""

from __future__ import annotations

import importlib.util
import json
import pickle
import subprocess
import sys
from unittest import mock

import numpy as np
import pytest


def test_legacy_reload_both_alias_and_canonical_preserves_identity():
    both_script = (
        "import importlib, sys\n"
        "from pyrpmd.potentials import HarmonicPotential\n"
        "alias_mod = importlib.import_module('pyrpmd.dynamics')\n"
        "canon_mod = importlib.import_module('pyrpmd.engine.dynamics')\n"
        "assert alias_mod is canon_mod\n"
        "dyn_before_reload = alias_mod.Dynamics\n"
        "reloaded_alias = importlib.reload(alias_mod)\n"
        "assert reloaded_alias is canon_mod\n"
        "assert sys.modules['pyrpmd.dynamics'] is sys.modules['pyrpmd.engine.dynamics']\n"
        "reloaded_canon = importlib.reload(canon_mod)\n"
        "assert reloaded_canon is alias_mod\n"
        "assert sys.modules['pyrpmd.dynamics'] is sys.modules['pyrpmd.engine.dynamics']\n"
        "dyn_instance = dyn_before_reload(\n"
        "    HarmonicPotential(k=1.0), [1836.0], beta=1000.0, nbeads=4, dt=1.0\n"
        ")\n"
        "assert dyn_instance.nbeads == 4\n"
    )
    subprocess.run([sys.executable, "-c", both_script], check=True)

    alias_only_script = (
        "import importlib, sys\n"
        "m = importlib.import_module('pyrpmd.dynamics')\n"
        "r = importlib.reload(m)\n"
        "assert r is sys.modules['pyrpmd.dynamics'] is sys.modules['pyrpmd.engine.dynamics']\n"
    )
    subprocess.run([sys.executable, "-c", alias_only_script], check=True)


def test_legacy_pickle_classes_and_unimported_mock_patch():
    from pyrpmd.config.input_schema import InputError as CanonInputError
    from pyrpmd.dynamics import Dynamics as LegDynamics
    from pyrpmd.engine.dynamics import Dynamics as CanonDynamics
    from pyrpmd.input_schema import InputError as LegInputError

    assert LegDynamics is CanonDynamics
    assert LegInputError is CanonInputError
    assert pickle.loads(pickle.dumps(LegDynamics)) is CanonDynamics
    assert pickle.loads(pickle.dumps(LegInputError)) is CanonInputError
    restored_err = pickle.loads(pickle.dumps(LegInputError("bad input")))
    assert type(restored_err) is CanonInputError and str(restored_err) == "bad input"

    script = (
        "from unittest import mock\n"
        "with mock.patch('pyrpmd.dynamics.Dynamics', 'PATCHED'):\n"
        "    import pyrpmd.engine.dynamics as cd\n"
        "    assert cd.Dynamics == 'PATCHED'\n"
        "import pyrpmd.engine.dynamics as cd2\n"
        "assert cd2.Dynamics != 'PATCHED'\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True)


def test_legacy_private_subspace_vtst_find_spec_and_lazy_import():
    from pyrpmd.analysis import subspace_pipeline as old_sp
    from pyrpmd.dynamics import _state_clock as leg_clock
    from pyrpmd.engine.dynamics import _state_clock as canon_clock
    import pyrpmd.vtst as vtst_pkg
    from pyrpmd.workflows.subspace import pipeline as canon_sp

    assert leg_clock is canon_clock
    assert old_sp is canon_sp
    assert hasattr(vtst_pkg, "compute_vtst")
    assert importlib.util.find_spec("pyrpmd.dynamics") is not None
    assert importlib.util.find_spec("pyrpmd.analysis.subspace_pipeline") is not None

    script = (
        "import sys, pyrpmd\n"
        "heavy = [m for m in ('numpy', 'scipy', 'torch', 'mpi4py', 'h5py') if m in sys.modules]\n"
        "sub = [m for m in sys.modules if m.startswith('pyrpmd.') and m != 'pyrpmd._compat']\n"
        "assert not heavy and not sub, (heavy, sub)\n"
        "assert dir(pyrpmd) == sorted(set(vars(pyrpmd)) | set(pyrpmd.__all__))\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True)


def test_dynamics_native_eligibility_failure_does_not_raise_name_error():
    from pyrpmd.core.errors import NativeUnavailableError
    from pyrpmd.core.system import System
    from pyrpmd.engine.dynamics import Dynamics, State
    from pyrpmd.potentials import HarmonicPotential, PythonPotential

    sys_h = System(masses=[1836.0], geometry=np.zeros((1, 3)), symbols=["H"])
    py_pot = PythonPotential(lambda q: (0.5 * np.sum(q * q, axis=(1, 2)), -q))
    dyn = Dynamics(py_pot, sys_h.masses, beta=1000.0, nbeads=4, dt=1.0, loop_backend="native")
    state = State(np.zeros((4, 1, 3)), np.zeros((4, 1, 3)))

    with pytest.raises(RuntimeError, match="native sampling block required") as exc_info:
        dyn.thermalize(state, 2, thermostat="pile-l")
    assert isinstance(exc_info.value.__cause__, NativeUnavailableError)

    with pytest.raises(NativeUnavailableError):
        dyn.propagate(state, 2)

    class _NonNativeBias:
        def evaluate(self, q, masses, beta):
            return 0.0, np.zeros_like(q)

    dyn_harm = Dynamics(
        HarmonicPotential(k=1.0), sys_h.masses, beta=1000.0, nbeads=4, dt=1.0, loop_backend="native"
    )
    with pytest.raises(RuntimeError, match="native sampling block required") as bias_exc:
        dyn_harm.thermalize(state, 2, thermostat="pile-l", bias=_NonNativeBias())
    assert isinstance(bias_exc.value.__cause__, NativeUnavailableError)


@pytest.mark.parametrize("kind", ["allegro-batched", "metatomic", "metatomic-batched"])
def test_make_task_potential_gpu_dispatch_registry_providers(kind):
    from pyrpmd.core.system import System
    from pyrpmd.parallel.execution import _context, execution_plan, make_task_potential

    sys_h = System(masses=[1836.0], geometry=np.zeros((1, 3)), symbols=["H"])
    plan = execution_plan({"mode": "gpu", "devices": ["cuda:0"], "trajectories_per_gpu": 1})
    fake_prov = mock.MagicMock()
    fake_prov.metadata = {"execution_device": "cuda:0"}
    with _context(plan, 0):
        with mock.patch("pyrpmd.potentials.make_potential", return_value=fake_prov) as mp:
            res = make_task_potential({"provider": kind, "model": "dummy.pt"}, sys_h)
            assert res is fake_prov
            assert mp.call_args.args[0]["device"] == "cuda:0"


def test_tempering_init_worker_exits_cm_on_on_provider_error():
    from pyrpmd.core.system import System
    from pyrpmd.parallel import worker_pool
    from pyrpmd.workflows import tempering

    sys_h = System(masses=[1836.0], geometry=np.zeros((1, 3)), symbols=["H"])
    exit_calls = []

    class _DummyCM:
        def __enter__(self):
            return "DUMMY_PROVIDER"

        def __exit__(self, *args):
            exit_calls.append(args)
            return False

    tempering._WORKER_STATE.clear()
    with mock.patch.object(worker_pool, "task_potential", return_value=_DummyCM()):
        with mock.patch.object(tempering, "_static", side_effect=RuntimeError("boom in _static")):
            with pytest.raises(RuntimeError, match="boom in _static"):
                tempering._init_tempering_worker(
                    {
                        "task": "pimd",
                        "beads": 4,
                        "beta": 1000.0,
                        "dt_au": 1.0,
                        "potential": {"provider": "harmonic", "k": 1.0},
                        "sampling": {"production_steps": 4},
                        "tempering": {"temperatures": [300.0, 600.0], "exchange_interval": 2},
                    },
                    sys_h,
                )
    assert len(exit_calls) == 1
    assert exit_calls[0][0] is RuntimeError


def test_gpu_rate_enabled_does_not_import_torch():
    script = (
        "import sys\n"
        "from pyrpmd.workflows import gpu_rate\n"
        "assert gpu_rate.enabled({'sampling': {'engine': 'torch'}}) is True\n"
        "assert gpu_rate.enabled({'sampling': {'engine': 'native'}}) is False\n"
        "assert 'torch' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True)


def test_cli_info_raterun_close_and_scoped_sys_path():
    from pyrpmd.core.io import scoped_sys_path
    from pyrpmd.core.system import System
    from pyrpmd.workflows.subspace.pipeline import RateRun

    proc = subprocess.run(
        [sys.executable, "-m", "pyrpmd", "info"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(proc.stdout)["unimplemented_methods"] == ["qcmd"]

    sys_h = System(masses=[1836.0], geometry=np.zeros((1, 3)), symbols=["H"])
    closed = []

    class _CloseProv:
        def close(self):
            closed.append(True)

    with pytest.raises(ValueError, match="inside RateRun"):
        with RateRun(None, {}, sys_h, {}, None, _CloseProv(), 1000.0, 4, 0.0) as rr:
            assert rr.provider is not None
            raise ValueError("inside RateRun")
    assert closed == [True] and rr.provider is None

    before_path = list(sys.path)
    extra = "/tmp/pyrpmd_challenger_nonexistent_path"
    with pytest.raises(KeyError, match="boom"):
        with scoped_sys_path(extra):
            assert sys.path[0] == extra
            raise KeyError("boom")
    assert sys.path == before_path


def test_double_well_confinement_fp32_parity_and_strict_torch_fp32():
    torch = pytest.importorskip("torch")
    from pyrpmd.engine.torch_backend import TorchDynamics, TorchPES
    from pyrpmd.potentials.base import PotentialError, TensorPotential
    from pyrpmd.potentials.builtin import DoubleWellPotential

    rng = np.random.default_rng(42)
    q_np = rng.normal(size=(7, 3, 3)).astype(np.float32)
    dw = DoubleWellPotential(height=0.02, width=1.2, atom=1, axis=2, confinement=0.35)
    np_res = dw.evaluate(q_np.astype(np.float64))
    mod32 = dw.as_torch_module(dtype=torch.float32, device="cpu")
    e_t32, f_t32 = mod32(torch.from_numpy(q_np))
    assert e_t32.dtype == torch.float32 and f_t32.dtype == torch.float32
    np.testing.assert_allclose(e_t32.detach().numpy(), np_res.energy, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(f_t32.detach().numpy(), np_res.forces, rtol=1e-5, atol=1e-6)

    class _Float64OnlyModule(torch.nn.Module):
        metadata = {"batch_independent": True, "analytic_forces": True}

        def __init__(self):
            super().__init__()
            self.register_buffer("k", torch.tensor(1.0, dtype=torch.float64))

        def to(self, *args, **kwargs):
            kwargs_no_dtype = {k: v for k, v in kwargs.items() if k != "dtype"}
            args_no_dtype = tuple(a for a in args if not isinstance(a, torch.dtype))
            return super().to(*args_no_dtype, **kwargs_no_dtype)

        def forward(self, q):
            return 0.5 * self.k * q.square().sum((1, 2)), -self.k * q

    with pytest.raises((PotentialError, ValueError)):
        TorchDynamics(
            TorchPES(_Float64OnlyModule(), dtype=torch.float32),
            [1836.0],
            1000.0,
            4,
            1.0,
            dtype=torch.float32,
        )

    class _Float64TensorPot:
        device = torch.device("cpu")
        dtype = torch.float64
        metadata = {"batch_independent": True}

        def evaluate_tensor(self, q):
            return 0.5 * q.square().sum((1, 2)), -q

    assert isinstance(_Float64TensorPot(), TensorPotential)
    with pytest.raises((PotentialError, ValueError)):
        TorchDynamics(_Float64TensorPot(), [1836.0], 1000.0, 4, 1.0, dtype=torch.float32)


def test_pr226_audit_regressions(monkeypatch):
    import threading
    from pyrpmd.app.runner import prepare
    from pyrpmd.config.input import JobSpec
    from pyrpmd.cv.advanced_cv import PathCV
    from pyrpmd.cv.cv import CVStack, SurfaceHeight
    from pyrpmd.cv.cv_periodic import LinearProjection
    from pyrpmd.cv.lowering import NotNative
    from pyrpmd.parallel import execution, execution_plan, root_call
    from pyrpmd.parallel.execution import _context as execution_context

    # 1. Tempering PIMD prepare(numerical=True) must not crash on missing materials_options.
    spec = JobSpec({
        "schema_version": 1,
        "task": "pimd",
        "temperature": 300.0,
        "beads": 2,
        "dynamics": {"timestep": "0.5 fs"},
        "system": {"symbols": ["H"], "geometry": [[0.0, 0.0, 0.0]]},
        "potential": {"provider": "harmonic", "k": 1.0},
        "sampling": {"equilibration_steps": 2, "production_steps": 4, "interval_steps": 2},
        "tempering": {"temperatures": [300.0, 400.0], "exchange_interval": "1.0 fs"},
    })
    prep = prepare(spec, numerical=True)
    assert prep["ready"] is True
    assert "pes_check" in prep

    # 2. Monkeypatch detection for LinearProjection and SurfaceHeight.
    lp = LinearProjection(0, [1.0, 0.0, 0.0], [1836.0])
    sh = SurfaceHeight([0], [1836.0], [0.0, 0.0, 1.0])
    assert lp.native_descriptor(1)["kind"] == "linear"
    assert sh.native_descriptor(1)["kind"] == "linear"
    monkeypatch.setattr(LinearProjection, "value", lambda self, q: np.zeros(1))
    with pytest.raises(NotNative):
        lp.native_descriptor(1)
    monkeypatch.setattr(SurfaceHeight, "_affine_gradient", lambda self: np.zeros((1, 3)))
    with pytest.raises(NotNative):
        sh.native_descriptor(1)

    # 3. CVStack / PathCV semantic_signature works with custom plugin CVs lacking semantic_signature.
    class _PluginCV:
        dimension = 1
        units = ("bohr",)
        periods = (0.0,)
        estimator = "centroid"

        def value_and_jacobian(self, q):
            raise NotImplementedError

    plug = _PluginCV()
    assert CVStack([plug]).semantic_signature()[0] == "stack"
    path_cv = PathCV(
        np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]]),
        path_lambda=1.0,
    )
    assert path_cv.semantic_signature()

    # 4. Parallel _context isolates concurrent threads via ContextVar.
    plan = execution_plan()
    barrier = threading.Barrier(2)
    seen = {}

    def _worker(slot):
        with execution_context(plan, slot) as ctx:
            barrier.wait(timeout=5.0)
            seen[slot] = (execution._CONTEXT is ctx, execution._current_context() is ctx)
            barrier.wait(timeout=5.0)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    assert seen == {0: (True, True), 1: (True, True)}
    assert execution._CONTEXT is None

    # 5. Nested root_call / dynamic exception subclasses produce picklable error classes.
    import pickle
    from pyrpmd.parallel.execution import _serializable_exc_type

    def _nested_fail():
        def _inner():
            raise ValueError("inner boom")
        root_call(_inner)

    with pytest.raises(ValueError, match="inner boom") as exc_info:
        root_call(_nested_fail)
    ser = _serializable_exc_type(exc_info.value)
    assert pickle.loads(pickle.dumps(ser)) is ValueError

    # 6. TorchPES.from_provider works on non-TorchPES TensorPotential returning TensorPESResult.
    torch = pytest.importorskip("torch")
    from pyrpmd.engine.torch_backend import TorchPES
    from pyrpmd.potentials.base import TensorPESResult

    class _CustomTensorPot:
        device = torch.device("cpu")
        dtype = torch.float64
        metadata = {"batch_independent": True}

        def evaluate_tensor(self, q):
            return TensorPESResult(0.5 * q.square().sum((1, 2)), -q)

    adapted = TorchPES.from_provider(_CustomTensorPot())
    q = torch.ones((2, 1, 3), dtype=torch.float64)
    res = adapted.evaluate_tensor(q)
    assert res.energy.shape == (2,) and res.forces.shape == (2, 1, 3)
