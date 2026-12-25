"""Repository hygiene, notice provenance, archive confinement, and scaffold cleanliness tests."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tomllib
from unittest.mock import patch

import pytest

from pyrpmd._compat import _ALIASES
import pyrpmd._archive_paths as legacy_archive_paths
from pyrpmd.app import scaffold
from pyrpmd.app.scaffold import init_project
from pyrpmd.config.input import InputError, JobSpec
from pyrpmd.core import archive_paths
from pyrpmd.core.io import file_sha256


ROOT = Path(__file__).resolve().parents[1]
SRC_PYRPMD = ROOT / "src" / "pyrpmd"

_FORBIDDEN_TRACKED_RE = re.compile(
    r"(^|/)(__pycache__|\.pytest_cache|\.ruff_cache|\.mypy_cache|\.hypothesis|"
    r"\.ipynb_checkpoints|\.swarm-worktrees|\.worktrees|build|dist|wheelhouse|htmlcov)(/|$)"
    r"|\.(py[cod]|so|pyd|dll|dylib|o|obj|a|lib|exp|pdb|egg|swp|swo)$"
    r"|(^|/)(\.DS_Store|Thumbs\.db|\.coverage(\..*)?|coverage\.xml)$"
    r"|\.egg-info(/|$)|~$"
)


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(ROOT), *args],
        check=False,
        capture_output=True,
        text=True,
    )


def _has_git_checkout() -> bool:
    return (ROOT / ".git").exists() and shutil.which("git") is not None


@pytest.mark.skipif(not _has_git_checkout(), reason="requires git checkout")
def test_git_tracked_tree_has_no_build_cache_or_editor_artifacts():
    proc = _git("ls-files")
    assert proc.returncode == 0, proc.stderr
    polluted = [path for path in proc.stdout.splitlines() if _FORBIDDEN_TRACKED_RE.search(path)]
    assert polluted == [], f"Tracked build/cache/temp artifacts found: {polluted}"


@pytest.mark.skipif(not _has_git_checkout(), reason="requires git checkout")
def test_gitignore_covers_cross_platform_builds_caches_and_worktrees():
    samples = [
        "src/pyrpmd/_native.cp311-win_amd64.pyd",
        "src/pyrpmd/_native.cpython-311-x86_64-linux-gnu.so",
        "native/pes.dll",
        "native/libpes.dylib",
        "native/cayley.obj",
        "build/temp/foo.o",
        "dist/PyRPMD-0.2.0.tar.gz",
        "wheelhouse/PyRPMD-0.2.0.whl",
        ".ruff_cache/0.15.14/cache",
        ".mypy_cache/3.11/foo.json",
        ".coverage",
        "coverage.xml",
        "htmlcov/index.html",
        ".swarm-worktrees/cleanliness/README.md",
        "examples/notebooks/.ipynb_checkpoints/01-checkpoint.ipynb",
        ".DS_Store",
        "src/pyrpmd/.cli.py.swp",
    ]
    proc = subprocess.run(
        ["git", "-C", str(ROOT), "check-ignore", "--stdin"],
        input="\n".join(samples) + "\n",
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    ignored = set(proc.stdout.splitlines())
    missing = [sample for sample in samples if sample not in ignored]
    assert missing == [], f".gitignore failed to match: {missing}"

    # Ensure .gitignore does not match active non-validation source/test/doc files.
    tracked_ignored = _git("ls-files", "-i", "-c", "--exclude-standard")
    assert tracked_ignored.returncode == 0, tracked_ignored.stderr
    outside_validation = [
        p for p in tracked_ignored.stdout.splitlines() if not p.startswith("docs/validation/")
    ]
    assert outside_validation == [], f"Non-validation tracked files matched .gitignore: {outside_validation}"


def test_third_party_notices_and_license_files_resolve_to_existing_paths():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    license_files = pyproject["project"]["license-files"]
    for rel in license_files:
        assert (ROOT / rel).is_file(), f"Missing license-files entry: {rel}"

    notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    assert "native/thermal-NOTICE.md" in notices
    repo_prefixes = (
        "src/pyrpmd/",
        "benchmarks/",
        "docs/",
        "native/",
        "packaging/",
        "tools/",
        "tests/",
    )
    referenced = [
        match.group(1)
        for match in re.finditer(r"`([^`\s]+)`", notices)
        if match.group(1).startswith(repo_prefixes)
    ]
    assert referenced, "Expected repository path references in THIRD_PARTY_NOTICES.md"
    missing = [rel for rel in referenced if not (ROOT / rel).exists()]
    assert missing == [], f"Stale repository paths in THIRD_PARTY_NOTICES.md: {missing}"


def _write_minimal_generation(root: Path, steps: int = 25, *, note: str = "café-α") -> tuple[Path, dict]:
    root.mkdir(parents=True, exist_ok=True)
    fingerprint = "a" * 64
    (root / "manifest.json").write_text(
        json.dumps({"physics_fingerprint": fingerprint, "note": note}, ensure_ascii=False),
        encoding="utf-8",
    )
    rel = archive_paths.generation_name(steps)
    gen = root / rel
    (gen / "umbrella").mkdir(parents=True, exist_ok=True)
    summary = {"task": "rate", "effective_production_steps": steps, "kappa": None, "note": note}
    payloads = {
        "generation.json": json.dumps({"production_steps": steps, "note": note}, ensure_ascii=False).encode("utf-8"),
        "summary.json": json.dumps(summary, ensure_ascii=False).encode("utf-8"),
        "rate_pmf.json": b"{}",
        "rate_pmf.npz": b"NPZ0",
        "umbrella/fes.npz": b"NPZ1",
        "umbrella/summary.json": b"{}",
    }
    artifacts = {}
    for name, raw in payloads.items():
        file_path = gen / name
        file_path.write_bytes(raw)
        artifacts[name] = file_sha256(file_path)
    receipt = {
        "format": archive_paths.RECEIPT_FORMAT,
        "production_steps": steps,
        "generation": rel,
        "physics_fingerprint": fingerprint,
        "artifacts": artifacts,
    }
    receipt_path = gen / "receipt.json"
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False), encoding="utf-8")
    pointer = {
        "format": archive_paths.EXTENSION_FORMAT,
        "production_steps": steps,
        "generation": rel,
        "receipt_sha256": file_sha256(receipt_path),
    }
    (root / "results").mkdir(exist_ok=True)
    (root / "results" / "summary.json").write_text(
        json.dumps({**summary, "rate_extension": pointer}, ensure_ascii=False),
        encoding="utf-8",
    )
    return gen, pointer


def test_archive_paths_exports_utf8_and_symlink_confinement(tmp_path):
    assert set(archive_paths.__all__) >= {
        "EXTENSION_FORMAT",
        "RECEIPT_FORMAT",
        "active_rate_directory",
        "archive_path",
        "archive_path_mapping",
        "generation_name",
        "read_generation",
    }
    assert legacy_archive_paths.archive_path is archive_paths.archive_path
    assert legacy_archive_paths.archive_path_mapping is archive_paths.archive_path_mapping

    run_dir = tmp_path / "run_utf8"
    gen, pointer = _write_minimal_generation(run_dir, note="ΔG‡ — 温度 300 K")
    resolved_gen, summary, _ = archive_paths.read_generation(run_dir, pointer)
    assert resolved_gen == gen.resolve()
    assert summary["note"] == "ΔG‡ — 温度 300 K"
    assert archive_paths.active_rate_directory(run_dir) == gen.resolve()

    if os.name != "nt":
        # 1. Symlinked summary.json escaping generation directory must be rejected before parsing.
        outside_summary = tmp_path / "outside_summary.json"
        outside_summary.write_bytes((gen / "summary.json").read_bytes())
        (gen / "summary.json").unlink()
        (gen / "summary.json").symlink_to(outside_summary)
        with pytest.raises(ValueError, match="Invalid rate generation artifact path"):
            archive_paths.read_generation(run_dir, pointer)

        # Restore regular summary.json, then test symlinked receipt.json escaping generation directory.
        (gen / "summary.json").unlink()
        (gen / "summary.json").write_bytes(outside_summary.read_bytes())
        outside_receipt = tmp_path / "outside_receipt.json"
        outside_receipt.write_bytes((gen / "receipt.json").read_bytes())
        (gen / "receipt.json").unlink()
        (gen / "receipt.json").symlink_to(outside_receipt)
        with pytest.raises(ValueError, match="Invalid rate generation receipt path"):
            archive_paths.read_generation(run_dir, pointer)


def test_scaffold_rejects_file_parent_and_cleans_nested_created_dirs(tmp_path):
    blocker = tmp_path / "regular_file.txt"
    blocker.write_text("do not touch", encoding="utf-8")
    with pytest.raises(InputError, match="not a directory"):
        init_project(blocker / "nested" / "starter", task="fes")
    assert blocker.read_text(encoding="utf-8") == "do not touch"

    nested = tmp_path / "new_parent" / "new_child" / "starter"
    real_open = Path.open
    calls = 0

    def fail_second_write(self, mode="r", *args, **kwargs):
        nonlocal calls
        if mode == "x":
            calls += 1
            if calls == 2:
                raise OSError("simulated disk full")
        return real_open(self, mode, *args, **kwargs)

    with patch.object(Path, "open", fail_second_write), pytest.raises(OSError, match="simulated disk full"):
        init_project(nested, task="rate")
    assert not (tmp_path / "new_parent").exists()

    # Verify all 4 starter templates have LF-only UTF-8 text and resolve with zero warnings.
    template_dir = SRC_PYRPMD / "templates"
    for path in sorted(template_dir.iterdir()):
        if path.is_file():
            raw = path.read_bytes()
            assert b"\r\n" not in raw, f"CRLF line endings in template {path.name}"
            raw.decode("utf-8")
    for task in ("fes", "pimd", "rate", "drpmd"):
        dest = tmp_path / f"clean_{task}"
        info = scaffold.init_project(dest, task=task)
        cfg, _ = JobSpec.from_file(info["input"]).resolve()
        assert cfg["task"] == task
        assert cfg.get("_warnings", []) == []


def test_package_ast_compat_targets_and_dunder_all_hygiene():
    for py in sorted(SRC_PYRPMD.rglob("*.py")):
        source = py.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py))
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "__all__" and isinstance(
                        node.value, (ast.List, ast.Tuple)
                    ):
                        names = [
                            elt.value
                            for elt in node.value.elts
                            if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                        ]
                        assert len(names) == len(node.value.elts), f"Non-string entry in __all__ of {py}"
                        assert len(names) == len(set(names)), f"Duplicate entry in __all__ of {py}"

    for legacy_name, canonical_name in _ALIASES.items():
        rel = ROOT / "src" / Path(*canonical_name.split("."))
        assert rel.with_suffix(".py").is_file() or (rel / "__init__.py").is_file(), (
            f"Broken _compat alias: {legacy_name} -> {canonical_name}"
        )
