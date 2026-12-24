"""Black-box architecture, packaging, import-graph, and complexity invariants."""

from __future__ import annotations

import ast
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys
import tomllib


ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = ROOT / "src" / "pyrpmd"

_NATIVE_MODULES = frozenset({"_native", "_thermal", "_electronic", "_subspace", "_mbar"})
_LAYERS = {
    "core": 0,
    "config": 1,
    "cv": 2,
    "potentials": 2,
    "parallel": 2,
    "pesgen": 2,
    "engine": 3,
    "nonadiabatic": 3,
    "sampling": 3,
    "vtst": 3,
    "electrochemistry": 3,
    "analysis": 4,
    "precision": 4,
    "workflows": 4,
    "app": 5,
}
_FORBIDDEN_TO_WORKFLOWS = frozenset(
    {"core", "config", "cv", "potentials", "engine", "nonadiabatic", "sampling", "vtst", "analysis"}
)


def _discover_modules() -> dict[str, Path]:
    modules: dict[str, Path] = {}
    for py in sorted(PKG_ROOT.rglob("*.py")):
        rel = py.relative_to(PKG_ROOT)
        if py.name == "__init__.py":
            mod = "pyrpmd" if len(rel.parts) == 1 else "pyrpmd." + ".".join(rel.parts[:-1])
        else:
            mod = "pyrpmd." + ".".join(rel.with_suffix("").parts)
        modules[mod] = py
    return modules


def _resolve_import(cur_mod: str, cur_is_pkg: bool, level: int, mod_str: str) -> str:
    if level == 0:
        return mod_str
    parts = cur_mod.split(".")
    pkg_parts = parts if cur_is_pkg else parts[:-1]
    base = pkg_parts[: len(pkg_parts) - (level - 1)]
    return ".".join(base + (mod_str.split(".") if mod_str else []))


def _subpackage(mod: str) -> str:
    parts = mod.split(".")
    return parts[1] if len(parts) > 1 else "__root__"


def _analyze_import_graph():
    modules = _discover_modules()
    edges: dict[str, set[str]] = defaultdict(set)
    cross_private: list[tuple[str, str, str]] = []

    for mod, py in modules.items():
        is_pkg = py.name == "__init__.py"
        src_sub = _subpackage(mod)
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    if name in modules:
                        edges[mod].add(name)
                    elif name.startswith("pyrpmd."):
                        parts = name.split(".")
                        for k in range(len(parts), 1, -1):
                            cand = ".".join(parts[:k])
                            if cand in modules:
                                edges[mod].add(cand)
                                break
                    if name.startswith("pyrpmd."):
                        parts = name.split(".")
                        tgt_sub = parts[1]
                        if tgt_sub != src_sub and src_sub != "__root__":
                            for seg in parts[1:]:
                                if seg.startswith("_") and not seg.startswith("__") and seg not in _NATIVE_MODULES:
                                    cross_private.append((mod, name, seg))
            elif isinstance(node, ast.ImportFrom):
                target = _resolve_import(mod, is_pkg, node.level, node.module or "")
                if not target.startswith("pyrpmd"):
                    continue
                tgt_sub = _subpackage(target)
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    cand = f"{target}.{alias.name}" if target else alias.name
                    if cand in modules:
                        edges[mod].add(cand)
                    elif target in modules:
                        edges[mod].add(target)
                    if (
                        alias.name.startswith("_")
                        and not alias.name.startswith("__")
                        and alias.name not in _NATIVE_MODULES
                        and tgt_sub != src_sub
                        and src_sub != "__root__"
                    ):
                        cross_private.append((mod, target, alias.name))
                if tgt_sub != src_sub and src_sub != "__root__":
                    for seg in target.split(".")[1:]:
                        if seg.startswith("_") and not seg.startswith("__") and seg not in _NATIVE_MODULES:
                            cross_private.append((mod, target, f"<module:{seg}>"))

    index = [0]
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[list[str]] = []

    def strongconnect(v: str) -> None:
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
                sccs.append(sorted(comp))

    for mod in modules:
        if mod not in indices:
            strongconnect(mod)

    inversions = []
    forbidden_wf = []
    potentials_pesgen = []
    analysis_workflows = []

    for src, tgts in edges.items():
        s_src = _subpackage(src)
        for tgt in tgts:
            s_tgt = _subpackage(tgt)
            if s_src == s_tgt:
                continue
            if src == "pyrpmd.__main__" and s_tgt == "app":
                continue
            if s_src == "templates" and s_tgt == "potentials":
                continue
            if s_src in ("__root__", "templates"):
                continue
            if s_tgt == "__root__":
                continue
            if s_src == "potentials" and s_tgt == "pesgen":
                potentials_pesgen.append((src, tgt))
            if s_src == "analysis" and s_tgt == "workflows":
                analysis_workflows.append((src, tgt))
            if s_src in _FORBIDDEN_TO_WORKFLOWS and s_tgt == "workflows":
                forbidden_wf.append((src, tgt))
            l_src = _LAYERS.get(s_src)
            l_tgt = _LAYERS.get(s_tgt)
            if l_src is not None and l_tgt is not None and l_src < l_tgt:
                inversions.append((src, tgt, l_src, l_tgt))

    return {
        "sccs": sccs,
        "inversions": inversions,
        "forbidden_wf": forbidden_wf,
        "potentials_pesgen": potentials_pesgen,
        "analysis_workflows": analysis_workflows,
        "cross_private": cross_private,
    }


def test_flat_root_py_count_at_most_three():
    flat = sorted(p.name for p in PKG_ROOT.glob("*.py"))
    assert len(flat) <= 3, flat
    assert flat == ["__init__.py", "__main__.py", "_compat.py"]


def test_full_ast_import_graph_acyclic_and_layered():
    report = _analyze_import_graph()
    assert report["sccs"] == [], f"Import cycles detected: {report['sccs']}"
    assert report["inversions"] == [], f"Layer inversions detected: {report['inversions']}"
    assert report["forbidden_wf"] == [], f"Forbidden -> workflows imports: {report['forbidden_wf']}"
    assert report["potentials_pesgen"] == [], f"potentials -> pesgen imports: {report['potentials_pesgen']}"
    assert report["analysis_workflows"] == [], f"analysis -> workflows imports: {report['analysis_workflows']}"
    assert report["cross_private"] == [], f"Cross-subpackage _private imports: {report['cross_private']}"


def test_cold_import_pyrpmd_isolated_and_all_191_exports():
    script = """
import sys
import pyrpmd

heavy = [m for m in ("numpy", "scipy", "torch", "mpi4py") if m in sys.modules]
submods = [m for m in sys.modules if m.startswith("pyrpmd.") and m != "pyrpmd._compat"]
assert not heavy, f"heavy deps imported on cold import: {heavy}"
assert not submods, f"submodules imported on cold import: {submods}"

exports = pyrpmd.__all__
assert len(exports) == 191, len(exports)
assert len(set(exports)) == 191
assert dir(pyrpmd) == sorted(set(vars(pyrpmd)) | set(exports))
for name in exports:
    assert getattr(pyrpmd, name) is not None, name
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_god_function_loc_and_refactored_entrypoint_param_bounds():
    too_long = []
    for py in sorted(PKG_ROOT.rglob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                loc = (node.end_lineno or node.lineno) - node.lineno + 1
                if loc > 300:
                    too_long.append((str(py.relative_to(ROOT)), node.name, loc))
    assert too_long == [], f"Functions exceeding 300 LOC: {too_long}"

    targets = [
        (PKG_ROOT / "analysis" / "rate_pmf.py", "mbar_rate_pmf"),
        (PKG_ROOT / "analysis" / "subspace_model.py", "relaxed_path"),
        (PKG_ROOT / "engine" / "block_propagation.py", "propagate_block"),
        (PKG_ROOT / "engine" / "batched.py", "_propagate_block"),
        (PKG_ROOT / "engine" / "dynamics.py", "__init__"),
        (PKG_ROOT / "potentials" / "__init__.py", "validate_periodic_spec"),
        (PKG_ROOT / "app" / "cli.py", "main"),
        (PKG_ROOT / "app" / "runner.py", "_prepare"),
    ]
    violations = []
    for path, fn_name in targets:
        assert path.is_file(), f"Missing target file: {path}"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        matches = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == fn_name
        ]
        assert matches, f"Function {fn_name} not found in {path}"
        for node in matches:
            args = node.args
            count = len(args.posonlyargs) + len(args.args) + len(args.kwonlyargs)
            if args.args and args.args[0].arg in ("self", "cls"):
                count -= 1
            if count > 15:
                violations.append((str(path.relative_to(ROOT)), fn_name, count))
    assert violations == [], f"Refactored entrypoints exceed 15 explicit parameters: {violations}"


def test_cli_info_retains_unimplemented_methods_qcmd():
    proc = subprocess.run(
        [sys.executable, "-m", "pyrpmd.app.cli", "info"],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["unimplemented_methods"] == ["qcmd"]


def test_gpu_rate_import_does_not_import_torch():
    script = """
import sys
import pyrpmd.workflows.gpu_rate
assert "torch" not in sys.modules, "workflows.gpu_rate imported torch at module import time"
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_pyproject_no_vcs_url_and_ruff_configured():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "@ git+https://" not in text
    data = tomllib.loads(text)
    ruff_cfg = data.get("tool", {}).get("ruff", {})
    assert ruff_cfg, "[tool.ruff] missing from pyproject.toml"
    assert ruff_cfg.get("lint", {}).get("select"), "[tool.ruff.lint].select missing"
