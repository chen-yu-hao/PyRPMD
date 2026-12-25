"""Regression tests for scientific paper reproduction benchmarks, docs, and tools."""

from __future__ import annotations

import glob
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

import pyrpmd


ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, rel_path: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_independent_soft_reproduces_liu2024_sac_reference_with_numpy_eigh(tmp_path):
    script = ROOT / "benchmarks/paper_validation/independent_soft.py"
    source = script.read_text(encoding="utf-8")
    assert "scipy.linalg" not in source
    assert "np.linalg.eigh" in source

    out = tmp_path / "quantum_soft_convergence.json"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.run(
        [sys.executable, str(script), "--output", str(out)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["verdict"]["reference_reproduced_max_abs_lt_1e-5"] is True
    assert payload["verdict"]["physical_method_validation"] is False
    for metrics in payload["metrics"].values():
        assert metrics["max_abs_error"] < 1e-5


def test_tully_sac_pilot_records_seed_and_provenance_deterministically(tmp_path):
    script = ROOT / "benchmarks/paper_validation/tully_sac_pilot.py"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    out_a = tmp_path / "sac_731_a.json"
    out_b = tmp_path / "sac_731_b.json"
    out_c = tmp_path / "sac_732.json"

    for seed, out in ((731, out_a), (731, out_b), (732, out_c)):
        proc = subprocess.run(
            [
                sys.executable,
                str(script),
                "--n",
                "4",
                "--dt",
                "40",
                "--seed",
                str(seed),
                "--output",
                str(out),
            ],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout

    data_a = json.loads(out_a.read_text(encoding="utf-8"))
    data_b = json.loads(out_b.read_text(encoding="utf-8"))
    data_c = json.loads(out_c.read_text(encoding="utf-8"))

    assert data_a == data_b
    runtime = data_a["runtime"]
    assert runtime["seed"] == 731
    assert runtime["pyrpmd"] == pyrpmd.__version__
    assert re.fullmatch(r"[0-9a-f]{64}", runtime["driver_sha256"])
    assert "git_head" in runtime
    if (ROOT / ".git").exists():
        assert runtime["git_head"] is not None and re.fullmatch(r"[0-9a-f]{40}", runtime["git_head"])

    for method in ("nrpmd", "sm-nrpmd", "rpsh"):
        assert data_a["methods"][method]["seed"] == 731
        assert data_c["methods"][method]["seed"] == 732
        assert data_a["methods"][method]["trajectories"] != data_c["methods"][method]["trajectories"]


def test_dac_spin_statistical_records_provenance_and_physical_converged_flag():
    dac = _load_module("audit_dac_spin_statistical", "benchmarks/paper_validation/dac_spin_statistical.py")
    payload, _ = dac.simulate(15, 16, 40.0, 731, 0, ("mmst-focused", "w-focused"))
    execution = payload["execution"]
    assert execution["seed"] == 731
    assert re.fullmatch(r"[0-9a-f]{64}", execution["driver_sha256"])
    assert "git_head" in execution
    assert payload["claims"]["physical_converged"] is False
    assert payload["claims"]["paper_level_method_agreement_certified"] is False


@pytest.mark.parametrize(
    "script_rel",
    [
        "benchmarks/h3/state_selected_reproduction.py",
        "benchmarks/h3/state_preparation_study.py",
        "benchmarks/h3/state_selected_sensitivity.py",
        "benchmarks/h3/run_reproduction_checks.py",
        "benchmarks/h3/run_preparation_study.py",
        "benchmarks/h3/preparation_audit.py",
        "benchmarks/h3/rate_pmf_comparison.py",
        "benchmarks/h3/quantum_umbrella_archive_v2.py",
        "benchmarks/hch4/verify.py",
        "benchmarks/hch4/verify_native.py",
        "benchmarks/hch4/verify_workflow.py",
        "benchmarks/hch4/timestep_control.py",
        "benchmarks/materials_reference/verify_eam4.py",
        "benchmarks/fes_methods/optimization_report.py",
    ],
)
def test_documented_benchmark_entrypoints_accept_direct_script_invocation(script_rel):
    # Deliberately omit "." from PYTHONPATH to verify direct `python benchmarks/...` execution.
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": str(ROOT / "src"),
        "MPLBACKEND": "Agg",
    }
    for var in ("HOME", "USERPROFILE", "SYSTEMROOT", "TEMP", "TMP", "TMPDIR"):
        if var in os.environ:
            env[var] = os.environ[var]
    proc = subprocess.run(
        [sys.executable, str(ROOT / script_rel), "--help"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{script_rel} --help failed:\n{proc.stderr or proc.stdout}"
    assert "usage:" in proc.stdout.lower()


def test_optimization_report_has_no_hardcoded_workspace_paths_and_collects_cleanly(tmp_path):
    report_path = ROOT / "benchmarks/fes_methods/optimization_report.py"
    assert "/workspace/" not in report_path.read_text(encoding="utf-8")

    baseline = tmp_path / "baseline"
    optimized = tmp_path / "optimized"
    output = tmp_path / "report"
    baseline.mkdir()
    optimized.mkdir()

    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "MPLBACKEND": "Agg"}
    proc = subprocess.run(
        [
            sys.executable,
            str(report_path),
            "--baseline",
            str(baseline),
            "--optimized",
            str(optimized),
            "--output",
            str(output),
            "--collect-only",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    summary = json.loads((output / "optimization_summary.json").read_text(encoding="utf-8"))
    assert summary["cases"] == []
    assert summary["paired_comparisons"] == []


def test_render_release_notes_supports_repo_changelog_and_utf8(tmp_path):
    mod = _load_module("audit_render_release_notes", "tools/render_release_notes.py")
    notes = mod.render(ROOT / "CHANGELOG.md", "0.2.0")
    assert notes.startswith("# 0.2.0\n\n")
    assert "docs/releases/0.2.0.md" in notes

    with pytest.raises(ValueError, match="No exact changelog section"):
        mod.render(ROOT / "CHANGELOG.md", "0.2")

    custom = tmp_path / "CHANGELOG.md"
    custom.write_text(
        "# Changelog\n\n## Unreleased\n\n- Pending ξ/κ check.\n\n"
        "## [1.2.3] - 2026-12-25\n\n- Converged rate within 0.01 Å.\n\n"
        "## 1.2.0\n\n- Earlier baseline.\n",
        encoding="utf-8",
    )
    rendered = mod.render(custom, "1.2.3")
    assert rendered == "# 1.2.3\n\n- Converged rate within 0.01 Å.\n"

    ambiguous = tmp_path / "AMBIGUOUS.md"
    ambiguous.write_text(
        "## [1.0.0] - draft\n\n- A\n\n## 1.0.0 final\n\n- B\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Ambiguous changelog sections"):
        mod.render(ambiguous, "1.0.0")


def test_docs_main_links_and_development_source_layout_resolve_on_head():
    github_re = re.compile(r"https://github\.com/chen-yu-hao/PyRPMD/(blob|tree)/([^\s\)#]+)")
    rel_src_re = re.compile(r"(?<!!)\[[^\]]+\]\((\.\./(?:\.\./)?src/pyrpmd/[^)#]+)\)")

    bad_branch_links = []
    missing_main_targets = []
    missing_rel_src = []

    for md in sorted((ROOT / "docs").rglob("*.md")):
        rel = md.relative_to(ROOT).as_posix()
        if rel.startswith(("docs/validation/", "docs/tasks/")):
            continue
        text = md.read_text(encoding="utf-8")
        for match in github_re.finditer(text):
            rest = match.group(2).rstrip(".,;:")
            if rest.startswith(("codex/", "feat/")):
                bad_branch_links.append((rel, rest))
            elif rest.startswith("main/"):
                target = rest[len("main/") :]
                if not (ROOT / target).exists():
                    missing_main_targets.append((rel, target))
        for match in rel_src_re.finditer(text):
            rel_target = match.group(1)
            if not (md.parent / rel_target).resolve().exists():
                missing_rel_src.append((rel, rel_target))

    assert bad_branch_links == []
    assert missing_main_targets == []
    assert missing_rel_src == []

    code_span_re = re.compile(r"`((?:src/pyrpmd/|config/|app/|core/|engine/|cv/|nonadiabatic/|workflows/|analysis/)[A-Za-z0-9_./*-]+)`")
    for dev_doc in (ROOT / "docs/manual/development.md", ROOT / "docs/zh/manual/development.md"):
        text = dev_doc.read_text(encoding="utf-8")
        for span in code_span_re.findall(text):
            candidate = span if span.startswith("src/") else f"src/pyrpmd/{span}"
            if "*" in candidate:
                assert glob.glob(str(ROOT / candidate)), f"No match for {span} in {dev_doc}"
            else:
                assert (ROOT / candidate).exists(), f"Missing {span} in {dev_doc}"
