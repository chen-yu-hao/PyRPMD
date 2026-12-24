"""Compatibility, lazy-export, and layering checks for subpackage reorganization."""

from __future__ import annotations

import ast
from collections import defaultdict
import importlib
import importlib.util
from pathlib import Path
import pickle
import subprocess
import sys
from unittest import mock


import pyrpmd
from pyrpmd._compat import _ALIASES


ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = ROOT / "src" / "pyrpmd"


def test_flat_root_python_files_reduced_to_three():
    flat = sorted(p.name for p in PKG_ROOT.glob("*.py"))
    assert flat == ["__init__.py", "__main__.py", "_compat.py"]


def test_version_is_top_level_ast_literal_assign():
    tree = ast.parse((PKG_ROOT / "__init__.py").read_text(encoding="utf-8"))
    versions = [
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "__version__" for t in node.targets)
    ]
    assert versions == [pyrpmd.__version__]


def test_bare_import_pyrpmd_loads_no_submodules_or_heavy_deps():
    script = """
import sys
import pyrpmd
heavy = [m for m in ("numpy", "scipy", "torch", "mpi4py", "h5py") if m in sys.modules]
submods = [m for m in sys.modules if m.startswith("pyrpmd.") and m != "pyrpmd._compat"]
assert not heavy, f"heavy deps loaded: {heavy}"
assert not submods, f"submodules loaded: {submods}"
assert isinstance(pyrpmd.__version__, str)
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_all_191_exports_and_dir_contract():
    assert len(pyrpmd.__all__) == 191
    assert len(set(pyrpmd.__all__)) == 191
    directory = dir(pyrpmd)
    assert directory == sorted(set(vars(pyrpmd)) | set(pyrpmd.__all__))
    for name in pyrpmd.__all__:
        value = getattr(pyrpmd, name)
        assert value is not None
        assert name in vars(pyrpmd)


def test_all_legacy_aliases_find_spec_and_identity():
    assert len(_ALIASES) == 139
    for old_name, canonical_name in _ALIASES.items():
        spec = importlib.util.find_spec(old_name)
        assert spec is not None, old_name
        canon_spec = importlib.util.find_spec(canonical_name)
        assert canon_spec is not None, canonical_name
        assert spec.origin == canon_spec.origin
        try:
            old_mod = importlib.import_module(old_name)
        except ModuleNotFoundError as exc:
            # Optional backend modules (e.g., torch_* when torch is absent) still resolve find_spec.
            assert exc.name in {"torch", "jax", "equinox", "ase", "openmm", "lammps", "pyscf", "plumed"}
            continue
        canon_mod = importlib.import_module(canonical_name)
        assert old_mod is canon_mod
        assert sys.modules[old_name] is sys.modules[canonical_name]
        assert old_mod.__name__ == canonical_name


def test_forwarding_packages_and_real_vtst_package():
    for pkg_name, pub_sym, priv_sym in [
        ("cv", "Cartesian", "_coordinates"),
        ("engine", "ForceSplitting", "_integer"),
        ("nonadiabatic", "NRPMDDynamics", "_mint"),
        ("precision", "PrecisionSpec", "_digest"),
    ]:
        pkg = importlib.import_module(f"pyrpmd.{pkg_name}")
        canon = importlib.import_module(f"pyrpmd.{pkg_name}.{pkg_name}")
        assert hasattr(pkg, "__path__")
        assert getattr(pkg, pub_sym) is getattr(canon, pub_sym)
        assert getattr(pkg, priv_sym) is getattr(canon, priv_sym)

    import pyrpmd.vtst as vtst_pkg

    assert hasattr(vtst_pkg, "__path__")
    assert hasattr(vtst_pkg, "compute_vtst")
    importlib.import_module("pyrpmd.vtst_core")
    assert sys.modules["pyrpmd.vtst_core"] is sys.modules["pyrpmd.vtst.vtst_core"]


def test_from_imports_and_private_symbols():
    from pyrpmd import dynamics, input_fes
    from pyrpmd.input_fes import _FES_METHODS
    from pyrpmd.input_subspace import _VALIDITY
    from pyrpmd.analysis import subspace_execution, subspace_pipeline
    from pyrpmd.workflows.subspace import execution as canon_exec, pipeline as canon_pipe

    cli_proc = subprocess.run(
        [sys.executable, "-m", "pyrpmd.cli", "--version"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert pyrpmd.__version__ in cli_proc.stdout
    assert dynamics is sys.modules["pyrpmd.engine.dynamics"]
    assert input_fes is sys.modules["pyrpmd.config.input_fes"]
    assert _FES_METHODS
    assert _VALIDITY
    assert subspace_pipeline is canon_pipe
    assert subspace_execution is canon_exec


def test_monkeypatch_and_mock_patch_on_legacy_paths(monkeypatch):
    import pyrpmd.engine.dynamics as canon_dyn
    import pyrpmd.cv.cv as canon_cv
    import pyrpmd.workflows.subspace.pipeline as canon_pipe

    sentinel_dyn = object()
    monkeypatch.setattr("pyrpmd.dynamics.Dynamics", sentinel_dyn)
    assert canon_dyn.Dynamics is sentinel_dyn

    sentinel_cv = object()
    monkeypatch.setattr("pyrpmd.cv.make_cvs", sentinel_cv)
    assert importlib.import_module("pyrpmd.cv").make_cvs is sentinel_cv
    assert canon_cv.make_cvs is not None

    with mock.patch("pyrpmd.dynamics.State", object()) as patched_state:
        assert canon_dyn.State is patched_state

    with mock.patch("pyrpmd.analysis.subspace_pipeline.run_subspace_pipeline", object()) as patched_pipe:
        assert canon_pipe.run_subspace_pipeline is patched_pipe


def test_importlib_reload_on_alias_preserves_identity():
    old_mod = importlib.import_module("pyrpmd.constants")
    canon_mod = importlib.import_module("pyrpmd.core.constants")
    assert old_mod is canon_mod
    reloaded = importlib.reload(old_mod)
    assert reloaded is canon_mod
    assert sys.modules["pyrpmd.constants"] is sys.modules["pyrpmd.core.constants"]


def test_pickle_roundtrip_via_legacy_and_canonical_imports():
    from pyrpmd.dynamics import State as LegacyState
    from pyrpmd.engine.dynamics import State as CanonState
    import numpy as np

    assert LegacyState is CanonState
    state = LegacyState(np.zeros((2, 1, 3)), np.ones((2, 1, 3)))
    payload = pickle.dumps(state)
    restored = pickle.loads(payload)
    assert type(restored) is CanonState
    np.testing.assert_array_equal(restored.q, state.q)
    np.testing.assert_array_equal(restored.p, state.p)

    # Also verify unpickling payloads referencing the legacy module path.
    legacy_payload = pickle.dumps(state, protocol=0).replace(
        b"pyrpmd.engine.dynamics", b"pyrpmd.dynamics"
    )
    restored_legacy = pickle.loads(legacy_payload)
    assert type(restored_legacy) is CanonState


def test_zero_top_level_import_cycles_and_layer_purity():
    modules = {}
    for py in sorted(PKG_ROOT.rglob("*.py")):
        rel = py.relative_to(PKG_ROOT)
        if rel.parts[0] == "templates":
            continue
        if py.name == "__init__.py":
            mod = "pyrpmd" if len(rel.parts) == 1 else "pyrpmd." + ".".join(rel.parts[:-1])
        else:
            mod = "pyrpmd." + ".".join(rel.with_suffix("").parts)
        modules[mod] = py

    def resolve_mod(cur_mod, cur_is_pkg, level, mod_str):
        if level == 0:
            return mod_str
        parts = cur_mod.split(".")
        pkg_parts = parts if cur_is_pkg else parts[:-1]
        base = pkg_parts[: len(pkg_parts) - (level - 1)]
        return ".".join(base + (mod_str.split(".") if mod_str else []))

    edges: dict[str, set[str]] = defaultdict(set)
    analysis_to_workflows = []
    core_upward = []

    for mod, py in modules.items():
        is_pkg = py.name == "__init__.py"
        tree = ast.parse(py.read_text(encoding="utf-8"))

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if mod.startswith("pyrpmd.analysis") and a.name.startswith("pyrpmd.workflows"):
                        analysis_to_workflows.append((mod, a.name))
                    if mod.startswith("pyrpmd.core") and a.name.startswith("pyrpmd.") and not a.name.startswith("pyrpmd.core"):
                        core_upward.append((mod, a.name))
            elif isinstance(node, ast.ImportFrom):
                target = resolve_mod(mod, is_pkg, node.level, node.module)
                if mod.startswith("pyrpmd.analysis") and target.startswith("pyrpmd.workflows"):
                    analysis_to_workflows.append((mod, target))
                if (
                    mod.startswith("pyrpmd.core")
                    and target.startswith("pyrpmd.")
                    and not target.startswith("pyrpmd.core")
                ):
                    core_upward.append((mod, target))

        def visit_top(stmts, *, _mod=mod, _is_pkg=is_pkg):
            for s in stmts:
                if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(s, ast.If):
                    test = s.test
                    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
                        continue
                    if isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING":
                        continue
                    visit_top(s.body, _mod=_mod, _is_pkg=_is_pkg)
                    visit_top(s.orelse, _mod=_mod, _is_pkg=_is_pkg)
                elif isinstance(s, (ast.Try, ast.With)):
                    visit_top(s.body, _mod=_mod, _is_pkg=_is_pkg)
                    for h in getattr(s, "handlers", ()):
                        visit_top(h.body, _mod=_mod, _is_pkg=_is_pkg)
                    visit_top(getattr(s, "orelse", ()), _mod=_mod, _is_pkg=_is_pkg)
                    visit_top(getattr(s, "finalbody", ()), _mod=_mod, _is_pkg=_is_pkg)
                elif isinstance(s, ast.Import):
                    for a in s.names:
                        if a.name in modules:
                            edges[_mod].add(a.name)
                elif isinstance(s, ast.ImportFrom):
                    target = resolve_mod(_mod, _is_pkg, s.level, s.module)
                    if target in modules:
                        edges[_mod].add(target)
                    for a in s.names:
                        sub = f"{target}.{a.name}" if target else a.name
                        if sub in modules:
                            edges[_mod].add(sub)

        visit_top(tree.body)

    assert analysis_to_workflows == []
    assert core_upward == []

    index = [0]
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[list[str]] = []

    def strongconnect(v: str):
        indices[v] = lowlink[v] = index[0]
        index[0] += 1
        stack.append(v)
        on_stack.add(v)
        for w in edges.get(v, ()):
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            comp = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            if len(comp) > 1 or v in edges.get(v, ()):
                sccs.append(comp)

    for m in modules:
        if m not in indices:
            strongconnect(m)

    assert sccs == []


def test_restored_legacy_exports_and_live_provider_name():
    import pyrpmd.engine as eng
    import pyrpmd.validation as val
    from pyrpmd.potentials.excited_state import base as es_base
    from pyrpmd.core.provenance import LIVE_POTENTIAL_PROVIDER

    for name in (
        "AuxiliaryCompatibility",
        "AuxiliaryLayout",
        "AuxiliaryOperator",
        "AuxiliaryPropagationCore",
        "AuxiliarySplitPoint",
        "validate_auxiliary_operator",
    ):
        assert hasattr(eng, name), name
    assert callable(val.positive_quantity)
    assert hasattr(es_base, "ExcitedStateProvider")
    assert LIVE_POTENTIAL_PROVIDER == "live_python"
