"""Unit tests for ProviderSpec registry, GPU dispatch, TensorPotential, and composites."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from pyrpmd.config import input as cfg_input
from pyrpmd.core.system import System
from pyrpmd.parallel import execution
from pyrpmd.potentials import builtin, cabi, native
from pyrpmd.potentials.base import PESResult, Potential, PotentialError, TensorPotential
from pyrpmd.potentials.batched_ml import BATCHED_ML_PROVIDERS
from pyrpmd.potentials.contraction import SplitPotential
from pyrpmd.potentials.jax_dlpack import JAXDLPackConfig, JAXDLPackPotential
from pyrpmd.potentials.lifecycle import CommitteePotential, DeltaLearningPotential
from pyrpmd.potentials.pyscf_multistate import PySCFMultistateConfig, PySCFMultistatePotential
from pyrpmd.potentials.registry import (
    ProviderSpec,
    all_provider_specs,
    batched_ml_providers,
    cli_pes_prefixes,
    get_provider_spec,
    gpu_supported_providers,
    model_path_providers,
    require_provider_spec,
    tensor_workflow_providers,
)
from pyrpmd.potentials.torch_workflow import TENSOR_WORKFLOW_BRIDGE_PROVIDERS


class _DummyPES(Potential):
    def __init__(self, scale=1.0):
        self.scale = scale
        self.closed = False
        self.cells = []
        self.bound_systems = []
        self.metadata = {"provider": "dummy"}

    def evaluate(self, x):
        e = np.full(len(x), self.scale, dtype=np.float64)
        f = np.zeros_like(x, dtype=np.float64)
        s = np.zeros(len(x), dtype=np.int32)
        return PESResult(e, f, s, ("",) * len(x))

    def set_cell(self, cell):
        self.cells.append(cell.copy())

    def bind_system(self, system):
        self.bound_systems.append(system)

    def close(self):
        self.closed = True


def test_registry_matches_batched_ml_and_config_derived_sets():
    assert batched_ml_providers() == BATCHED_ML_PROVIDERS
    assert "allegro-batched" in batched_ml_providers()
    assert "metatomic-batched" in batched_ml_providers()
    assert TENSOR_WORKFLOW_BRIDGE_PROVIDERS == tensor_workflow_providers()
    assert cfg_input._CLI_PES_PREFIXES == cli_pes_prefixes()
    assert cfg_input._MODEL_PATH_PROVIDERS == model_path_providers()

    spec = require_provider_spec("allegro-batched")
    assert isinstance(spec, ProviderSpec)
    assert spec.supports_gpu is True
    assert get_provider_spec("metatomic-batched").supports_gpu is True
    assert get_provider_spec("metatomic").supports_gpu is True
    assert get_provider_spec("builtin").supports_gpu is False
    assert len(all_provider_specs()) >= 15


@pytest.mark.parametrize("kind", ["allegro-batched", "metatomic", "metatomic-batched"])
def test_gpu_task_potential_accepts_registry_gpu_providers(kind):
    assert kind in gpu_supported_providers()
    provider = SimpleNamespace(metadata={"execution_device": "cuda:0"})
    plan = SimpleNamespace(mode="gpu", devices=("cuda:0",), trajectories_per_gpu=1)
    context = SimpleNamespace(plan=plan, slot=0, comm=None)
    with patch.object(execution, "_CONTEXT", context):
        with patch("pyrpmd.potentials.make_potential", return_value=provider) as factory:
            assert execution.make_task_potential({"provider": kind}, None) is provider
    assert factory.call_args.args[0] == {"provider": kind, "device": "cuda:0"}


@pytest.mark.parametrize("kind", ["builtin", "lammps", "tblite", "unknown_provider"])
def test_gpu_task_potential_rejects_non_gpu_providers(kind):
    plan = SimpleNamespace(mode="gpu", devices=("cuda:0",), trajectories_per_gpu=1)
    context = SimpleNamespace(plan=plan, slot=0, comm=None)
    with patch.object(execution, "_CONTEXT", context):
        with pytest.raises(ValueError, match="actual GPU implementation"):
            execution.make_task_potential({"provider": kind}, None)


def test_split_potential_owns_members_controls_close():
    a = _DummyPES(1.0)
    b = _DummyPES(2.0)
    borrowed = SplitPotential(a, b, 4, owns_members=False)
    borrowed.close()
    assert a.closed is False and b.closed is False

    owned = SplitPotential(a, b, 4, owns_members=True)
    owned.close()
    assert a.closed is True and b.closed is True


def test_committee_and_delta_learning_pbc_propagation():
    m1, m2 = _DummyPES(1.0), _DummyPES(3.0)
    committee = CommitteePotential([m1, m2])
    sys_pbc = System(("H",), np.array([1837.0]), np.zeros((1, 3)), cell=np.eye(3) * 8.0, pbc=[True, True, True])
    committee.set_cell(np.eye(3) * 9.0)
    assert len(m1.cells) == 1 and len(m2.cells) == 1
    committee.bind_system(sys_pbc)
    assert m1.bound_systems == [sys_pbc] and m2.bound_systems == [sys_pbc]

    ref, corr = _DummyPES(1.0), _DummyPES(0.5)
    delta = DeltaLearningPotential(ref, corr)
    delta.set_cell(np.eye(3) * 10.0)
    assert len(ref.cells) == 1 and len(corr.cells) == 1
    delta.bind_system(sys_pbc)
    assert ref.bound_systems == [sys_pbc] and corr.bound_systems == [sys_pbc]


def test_pyscf_multistate_and_jax_dlpack_config_dataclasses():
    cfg = PySCFMultistateConfig(basis="sto-3g", nstates=2)
    fake_nac = SimpleNamespace(NonAdiabaticCouplings=lambda *a, **kw: None)
    fake_pyscf = SimpleNamespace(__version__="2.5.0", gto=SimpleNamespace(charge=lambda s: 1, basis=SimpleNamespace(load=lambda b, s: [])))
    with patch.dict(
        "sys.modules",
        {
            "pyscf": fake_pyscf,
            "pyscf.gto": fake_pyscf.gto,
            "pyscf.nac": SimpleNamespace(sacasscf=fake_nac),
            "pyscf.nac.sacasscf": fake_nac,
        },
    ):
        pes = PySCFMultistatePotential(["H", "H"], config=cfg)
    assert isinstance(pes, Potential)
    assert pes.closed is False
    with pes as active:
        assert active is pes
    assert pes.closed is True
    with pytest.raises(PotentialError, match="closed"):
        pes.evaluate(np.zeros((1, 2, 3)))

    jcfg = JAXDLPackConfig(device="cpu")
    assert jcfg.device == "cpu"
    assert hasattr(JAXDLPackPotential, "__init__")


def test_tensor_potential_protocol_and_shared_library_locks(tmp_path):
    class Impl:
        device = "cpu"
        dtype = "float64"
        metadata = {"provider": "impl"}

        def evaluate_tensor(self, positions):
            return positions

    assert isinstance(Impl(), TensorPotential)
    p = tmp_path / "libfake.so"
    assert native.library_lock(p) is cabi._lock_for(p)
    assert native._LIBRARY_LOCKS is cabi._LIBRARY_LOCKS
    owner = object()
    fn = object()
    lock = native.library_lock(p)
    binding = native.NativePESBinding("cabi-v1", fn, 2, owner, lock)
    assert binding.natoms == 2
    assert native.NativePESBinding(owner, fn, lock, 3, kind=1) == native.NativePESBinding(
        "fortran-batch-v1", fn, 3, owner, lock
    )
    assert native.NativePESBinding(owner, fn, lock, 3) == native.NativePESBinding(
        "cabi-v1", fn, 3, owner, lock
    )


def test_builtin_as_torch_module_double_well_preserves_confinement():
    torch = pytest.importorskip("torch")
    dw = builtin.DoubleWellPotential(height=0.05, width=1.5, confinement=2.0)
    mod = dw.as_torch_module(dtype=torch.float64, device="cpu")
    q = torch.tensor([[[0.2, 0.3, -0.4], [-0.5, 0.1, 0.2]]], dtype=torch.float64, requires_grad=True)
    energy, forces = mod(q)
    expected = dw.evaluate(q.detach().numpy())
    np.testing.assert_allclose(energy.detach().numpy(), expected.energy, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(forces.detach().numpy(), expected.forces, rtol=1e-12, atol=1e-12)


def test_potentials_has_zero_ast_edges_to_pesgen_or_engine():
    pot_dir = Path(builtin.__file__).resolve().parent
    edges = []
    for path in sorted(pot_dir.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "pesgen" in alias.name or "engine" in alias.name:
                        edges.append((path.name, node.lineno, alias.name))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if "pesgen" in mod or "engine" in mod:
                    edges.append((path.name, node.lineno, mod))
    assert edges == []
