"""Regression tests for Pillar 4: scientific paper reproduction support."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import tomllib
import warnings

import pytest
import yaml

import pyrpmd
from pyrpmd.app.runner import extend_run, resume_run, run_resolved
from pyrpmd.app.studies import plan_rate_study, run_rate_study
from pyrpmd.config.input import JobSpec, rate_pmf_stage
from pyrpmd.config.input_rate_pmf import implicit_rate_kappa
from pyrpmd.config.rpmdrate_import import import_rpmdrate
from pyrpmd.core.constants import KB_AU
from pyrpmd.core.io import file_sha256, fingerprint
from pyrpmd.core.provenance import scientific_config
from pyrpmd.workflows.instanton import run_instanton_input
from pyrpmd.workflows.nonadiabatic_rate import load_nonadiabatic_rate_input, run_nonadiabatic_rate
from pyrpmd.workflows.run_state import checkout_git_commit
from pyrpmd.workflows.umbrella_plan import plan_preview


ROOT = Path(__file__).resolve().parents[1]
HEX_COMMIT = re.compile(r"^[0-9a-f]{40,64}$")


def test_citation_cff_and_bibliography_consistency():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert cff["cff-version"] == "1.2.0"
    assert cff["type"] == "software"
    assert cff["title"] == pyproject["project"]["name"] == "PyRPMD"
    assert str(cff["version"]) == pyproject["project"]["version"] == pyrpmd.__version__
    assert cff["repository-code"] == pyproject["project"]["urls"]["Repository"]
    assert set(cff["license"]) == {"MIT", "Apache-2.0"}
    assert cff["authors"] == [{"name": "PyRPMD contributors"}]

    method_refs = json.loads((ROOT / "docs" / "method-references.json").read_text(encoding="utf-8"))
    bib_text = (ROOT / "docs" / "references.bib").read_text(encoding="utf-8")
    bib_keys = re.findall(r"@\w+\{([^,\s]+),", bib_text)
    assert len(bib_keys) == len(set(bib_keys)) == 170
    json_keys = {entry["id"] for entry in method_refs["references"]}
    assert set(bib_keys) == json_keys


def test_readmes_and_active_docs_have_no_broken_local_links_or_stale_claims():
    zh_readme = (ROOT / "README.zh-CN.md").read_text(encoding="utf-8")
    assert "(docs/zh/manual/references.md)" in zh_readme
    assert "(docs/manual/references.md)" not in zh_readme

    api_en = (ROOT / "docs" / "manual" / "api.md").read_text(encoding="utf-8")
    assert "`resume_run`/`analyze_run`" in api_en

    tier2 = (ROOT / "docs" / "tier2-methods.md").read_text(encoding="utf-8")
    for stale in (
        "VES is not implemented",
        "no TOML workflow or infinite-swapping scheduler",
        "no ring-polymer IESH",
        "no asynchronous multi-process file sharing",
    ):
        assert stale not in tier2

    rpmdrate_doc = (ROOT / "docs" / "rpmdrate-import.md").read_text(encoding="utf-8")
    assert "未实测" not in rpmdrate_doc

    active_docs = [
        ROOT / "README.md",
        ROOT / "README.zh-CN.md",
        *sorted((ROOT / "docs").glob("*.md")),
        *sorted((ROOT / "docs" / "manual").glob("*.md")),
        *sorted((ROOT / "docs" / "zh").glob("*.md")),
        *sorted((ROOT / "docs" / "zh" / "manual").glob("*.md")),
        *sorted((ROOT / "docs" / "development").glob("*.md")),
        *sorted((ROOT / "docs" / "releases").glob("*.md")),
    ]
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    broken = []
    for doc in active_docs:
        stripped = re.sub(r"```.*?```", "", doc.read_text(encoding="utf-8"), flags=re.DOTALL)
        for match in link_re.finditer(stripped):
            raw_target = match.group(1).strip()
            if not raw_target or raw_target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            path_part = raw_target.split()[0].split("#")[0]
            if path_part and not (doc.parent / path_part).resolve().exists():
                broken.append(f"{doc.relative_to(ROOT)} -> {raw_target}")
    assert broken == []


def test_all_example_and_benchmark_inputs_resolve_without_deprecation_warnings():
    inp_files = sorted([
        *(ROOT / "examples").rglob("*.inp"),
        *(ROOT / "benchmarks").rglob("*.inp"),
        ROOT / "examples" / "surface" / "pt111" / "pilot.py",
        ROOT / "examples" / "surface" / "pt111" / "production.py",
    ])
    assert len(inp_files) >= 110
    for path in inp_files:
        if path.name == "thermal_rate.inp":
            cfg = load_nonadiabatic_rate_input(path)
            assert cfg["task"] == "nonadiabatic_rate"
            assert "pyrpmd nonadiabatic-rate" in path.read_text(encoding="utf-8")
            continue
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            JobSpec.from_file(path).resolve()
        deprecations = [
            f"{path.relative_to(ROOT)}: {w.message}"
            for w in caught
            if issubclass(w.category, (DeprecationWarning, FutureWarning))
        ]
        assert deprecations == []


def test_checkout_git_commit_supports_normal_repo_worktree_packed_refs_and_non_git(tmp_path):
    live_commit = checkout_git_commit()
    assert isinstance(live_commit, str) and HEX_COMMIT.match(live_commit)

    assert checkout_git_commit(tmp_path / "installed_package") is None

    # Standard .git directory with packed-refs
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    sha_a = "a" * 40
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (repo / ".git" / "packed-refs").write_text(f"# pack-refs\n{sha_a} refs/heads/main\n", encoding="utf-8")
    assert checkout_git_commit(repo) == sha_a

    # Linked Git worktree (.git file + commondir)
    wt = tmp_path / "worktree"
    wt.mkdir()
    gitdir = repo / ".git" / "worktrees" / "wt"
    gitdir.mkdir(parents=True)
    sha_b = "b" * 40
    (repo / ".git" / "refs" / "heads").mkdir(parents=True)
    (repo / ".git" / "refs" / "heads" / "feature").write_text(sha_b + "\n", encoding="utf-8")
    (wt / ".git").write_text(f"gitdir: {gitdir}\n", encoding="utf-8")
    (gitdir / "commondir").write_text("../..\n", encoding="utf-8")
    (gitdir / "HEAD").write_text("ref: refs/heads/feature\n", encoding="utf-8")
    assert checkout_git_commit(wt) == sha_b

    # Detached HEAD
    sha_c = "C" * 40
    (gitdir / "HEAD").write_text(sha_c + "\n", encoding="utf-8")
    assert checkout_git_commit(wt) == sha_c.lower()


def test_rate_study_preserves_pmf_stage_parent_thermostat_and_window_step_durations(tmp_path):
    # 1. [rate.pmf] umbrella input with implicit spring stiffness and timestep/temperature scan
    job_umb = JobSpec.from_file(ROOT / "examples" / "rate" / "pmf_umbrella.inp")
    raw_umb = json.loads(json.dumps(job_umb.data))
    for key in ("force_constant", "kappa", "stiffness", "stiffness_au", "force_matrix"):
        raw_umb["rate"]["pmf"]["umbrella"].pop(key, None)
    plan_umb = plan_rate_study({
        "job": raw_umb,
        "temperatures": ["500 K", "1000 K"],
        "convergence": {"timestep": ["0.2 fs", "0.1 fs"]},
    }, base_directory=job_umb.base_directory)
    umb_prod_durations = set()
    for case in plan_umb["cases"]:
        stage = rate_pmf_stage(case.config, case.system)
        assert stage["dt_au"] == pytest.approx(case.config["dt_au"])
        assert stage["temperature_K"] == pytest.approx(case.parameters["temperature_K"])
        expected_kappa = implicit_rate_kappa(case.config["beta"], stage.get("schema_version", 1))
        assert stage["umbrella"]["kappa"] == pytest.approx(expected_kappa)
        umb_prod_durations.add(round(stage["sampling"]["production_steps"] * stage["dt_au"], 9))
    assert len(umb_prod_durations) == 1

    # Top-level [umbrella] (without [rate.pmf]) must also refresh implicit kappa across temperatures.
    legacy_umb = {
        "task": "rate",
        "temperature": "300 K",
        "beads": 4,
        "seed": 5,
        "system": {
            "symbols": ["H", "H", "H"],
            "geometry": [[0.0, 0.0, -1.5], [0.0, 0.0, 0.0], [0.0, 0.0, 1.5]],
        },
        "potential": {"provider": "free"},
        "dynamics": {"timestep": "0.1 fs"},
        "sampling": {
            "equilibration": "1 fs",
            "production": "10 fs",
            "interval": "1 fs",
            "andersen_interval": 10,
        },
        "reaction": {
            "fragments": [[0, 1], [2]],
            "forming_bonds": [[1, 2]],
            "breaking_bonds": [[0, 1]],
            "rinf": 6.0,
        },
        "umbrella": {"centers": [0.0, 0.5, 1.0]},
        "recrossing": {
            "parent_samples": 1,
            "equilibration": "1 fs",
            "parent_interval": "1 fs",
            "child_pairs": 1,
            "child_time": "1 fs",
        },
    }
    plan_legacy_umb = plan_rate_study({"job": legacy_umb, "temperatures": ["300 K", "900 K"]})
    for case in plan_legacy_umb["cases"]:
        assert rate_pmf_stage(case.config, case.system) is None
        expected_legacy_kappa = implicit_rate_kappa(
            case.config["beta"], case.config.get("schema_version", 1)
        )
        assert case.config["umbrella"]["kappa"] == pytest.approx(expected_legacy_kappa)

    plan_res = plan_rate_study({
        "job": str(ROOT / "examples" / "rate" / "research.inp"),
        "convergence": {"timestep": ["0.2 fs", "0.1 fs"]},
    })
    parent_refresh_durations = {
        round(c.config["recrossing"]["parent_thermostat"]["andersen_interval"] * c.config["dt_au"], 9)
        for c in plan_res["cases"]
    }
    assert len(parent_refresh_durations) == 1

    # 2. Unscanned timestep preserves independent [rate.pmf.dynamics] timestep
    base_cfg, base_sys = job_umb.resolve()
    base_stage = rate_pmf_stage(base_cfg, base_sys)
    assert base_stage["dt_au"] != pytest.approx(base_cfg["dt_au"])
    plan_no_dt = plan_rate_study({
        "job": str(ROOT / "examples" / "rate" / "pmf_umbrella.inp"),
        "temperatures": ["500 K", "1000 K"],
        "convergence": {"beads": [4, 8]},
    })
    for case in plan_no_dt["cases"]:
        stage = rate_pmf_stage(case.config, case.system)
        assert stage["dt_au"] == pytest.approx(base_stage["dt_au"])
        assert stage["sampling"]["production_steps"] == base_stage["sampling"]["production_steps"]

    # 3. [rate.pmf] frozen-bias pace/freeze step durations (non-integer dt ratios & implicit pace=100)
    from pyrpmd.workflows.prepare import prepare_rate
    from pyrpmd.workflows.rate_pmf import configure_rate_umbrella

    job_meta = JobSpec.from_file(ROOT / "examples" / "rate" / "pmf_metadynamics.inp")
    raw_meta_nonint = json.loads(json.dumps(job_meta.data))
    raw_meta_nonint["dynamics"]["timestep"] = "0.10 fs"
    raw_meta_nonint["sampling"] = {
        "equilibration_steps": 7, "production_steps": 140, "interval_steps": 7, "andersen_interval": 14,
    }
    raw_meta_nonint["rate"]["pmf"].setdefault("dynamics", {})["timestep"] = "0.10 fs"
    raw_meta_nonint["rate"]["pmf"]["sampling"].update(
        equilibration_steps=7, production_steps=140, interval_steps=7, andersen_interval=14,
    )
    for key in ("equilibration", "production", "interval"):
        raw_meta_nonint["rate"]["pmf"]["sampling"].pop(key, None)
    raw_meta_nonint["rate"]["pmf"]["metadynamics"].update(
        pace=20, freeze_after_steps=60, freeze_equilibration_steps=10,
    )
    raw_meta_nonint["output"] = {"checkpoint_steps": 70}
    raw_meta_nonint["recrossing"].update(
        equilibration="0.7 fs", parent_interval="0.7 fs", child_time="1.4 fs",
    )
    plan_meta = plan_rate_study({
        "job": raw_meta_nonint,
        "convergence": {"timestep": ["0.10 fs", "0.07 fs"]},
    }, base_directory=job_meta.base_directory)
    base_meta_dt = JobSpec.from_mapping(
        raw_meta_nonint, base_directory=job_meta.base_directory
    ).resolve()[0]["dt_au"]
    for case in plan_meta["cases"]:
        stage = rate_pmf_stage(case.config, case.system)
        assert stage["dt_au"] == pytest.approx(case.config["dt_au"])
        meta = stage["metadynamics"]
        assert meta["pace"] >= 1 and meta["freeze_after_steps"] % meta["pace"] == 0
        if not math.isclose(case.config["dt_au"], base_meta_dt):
            assert meta["pace"] == 29 and meta["freeze_after_steps"] == 87
        prep = prepare_rate(case.config, case.system, numerical=True)
        configure_rate_umbrella(case.config, case.system, prep["reaction"])

    job_opes = JobSpec.from_file(ROOT / "examples" / "rate" / "pmf_opes.inp")
    raw_opes_imp = json.loads(json.dumps(job_opes.data))
    raw_opes_imp["dynamics"]["timestep"] = "0.15 fs"
    raw_opes_imp["sampling"] = {
        "equilibration_steps": 4, "production_steps": 300, "interval_steps": 10, "andersen_interval": 10,
    }
    raw_opes_imp["rate"]["pmf"].setdefault("dynamics", {})["timestep"] = "0.15 fs"
    raw_opes_imp["rate"]["pmf"]["sampling"].update(
        equilibration_steps=4, production_steps=300, interval_steps=10, andersen_interval=10,
    )
    for key in ("equilibration", "production", "interval"):
        raw_opes_imp["rate"]["pmf"]["sampling"].pop(key, None)
    raw_opes_imp["rate"]["pmf"]["opes"].pop("pace", None)
    raw_opes_imp["rate"]["pmf"]["opes"].update(
        freeze_after_steps=100, freeze_equilibration_steps=20,
    )
    raw_opes_imp["output"] = {"checkpoint_steps": 10}
    raw_opes_imp["recrossing"].update(
        equilibration="0.3 fs", parent_interval="0.3 fs", child_time="0.6 fs",
    )
    plan_opes = plan_rate_study({
        "job": raw_opes_imp,
        "convergence": {"timestep": ["0.15 fs", "0.10 fs"]},
    }, base_directory=job_opes.base_directory)
    base_opes_dt = JobSpec.from_mapping(
        raw_opes_imp, base_directory=job_opes.base_directory
    ).resolve()[0]["dt_au"]
    for case in plan_opes["cases"]:
        stage = rate_pmf_stage(case.config, case.system)
        assert stage["dt_au"] == pytest.approx(case.config["dt_au"])
        opes_cfg = stage["opes"]
        eff_pace = opes_cfg.get("pace", 100)
        assert opes_cfg["freeze_after_steps"] % eff_pace == 0
        if not math.isclose(case.config["dt_au"], base_opes_dt):
            assert opes_cfg["pace"] == 150 and opes_cfg["freeze_after_steps"] == 150
        prep = prepare_rate(case.config, case.system, numerical=True)
        configure_rate_umbrella(case.config, case.system, prep["reaction"])

    # 4. Imported RPMDrate input with per-window {"steps": N} budgets
    conv_dir = tmp_path / "imported"
    report = import_rpmdrate(
        ROOT / "examples" / "rpmdrate_import" / "input.py",
        temperature=1000,
        beads=4,
        output=conv_dir,
    )
    assert report["software"] == "PyRPMD"
    assert report["version"] == pyrpmd.__version__
    assert HEX_COMMIT.match(report["git_commit"])
    assert report["source_sha256"] == file_sha256(ROOT / "examples" / "rpmdrate_import" / "input.py")
    assert report["units"]["length"] == "bohr"

    plan_imp = plan_rate_study({
        "job": str(conv_dir / "rate.inp"),
        "convergence": {"timestep": ["0.0001 ps", "0.00005 ps"]},
    })
    window_prod_durations = set()
    window_eq_durations = set()
    imp_refresh_durations = set()
    for case in plan_imp["cases"]:
        cfg_preview = json.loads(json.dumps(case.config))
        cfg_preview["cvs"] = [{"name": "xi", "kind": "cartesian", "atom": 0, "axis": 0}]
        cfg_preview["umbrella"]["cvs"] = ["xi"]
        cfg_preview["umbrella"].pop("coordinate", None)
        preview = plan_preview(cfg_preview, case.system)
        w0 = preview["windows"][0]
        window_prod_durations.add(round(w0["production_steps"] * case.config["dt_au"], 9))
        window_eq_durations.add(round(w0["equilibration_steps"] * case.config["dt_au"], 9))
        parent_th = case.config["recrossing"]["parent_thermostat"]
        imp_refresh_durations.add(round(parent_th["andersen_interval"] * case.config["dt_au"], 9))
    assert len(window_prod_durations) == 1
    assert len(window_eq_durations) == 1
    assert len(imp_refresh_durations) == 1


def test_archival_provenance_across_run_study_extension_and_standalone_workflows(tmp_path):
    expected_commit = checkout_git_commit()
    assert HEX_COMMIT.match(expected_commit)

    # 1. Standard run + resume + rate extension provenance
    rate_job = {
        "task": "rate",
        "temperature": "300 K",
        "beads": 2,
        "seed": 42,
        "native": False,
        "system": {
            "symbols": ["H", "H", "H"],
            "geometry": [[0.0, 0.0, -1.5], [0.0, 0.0, 0.0], [0.0, 0.0, 1.5]],
        },
        "potential": {"provider": "free"},
        "dynamics": {"timestep": 0.01},
        "sampling": {
            "equilibration_steps": 2,
            "production_steps": 12,
            "interval_steps": 2,
            "andersen_interval": 4,
            "replicas": 1,
        },
        "reaction": {
            "fragments": [[0, 1], [2]],
            "forming_bonds": [[1, 2]],
            "breaking_bonds": [[0, 1]],
            "rinf": 6.0,
        },
        "umbrella": {"centers": [0.0, 0.5, 1.0], "kappa": 5.0},
        "analysis": {"bins": 10, "bootstrap": 0},
        "recrossing": {
            "parent_replicas": 1,
            "parent_samples": 1,
            "equilibration_steps": 2,
            "parent_interval_steps": 2,
            "child_pairs": 1,
            "child_steps": 4,
            "bootstrap": 0,
        },
        "output": {"checkpoint_steps": 4},
    }
    cfg, system = JobSpec.from_mapping(rate_job).resolve()
    expected_fp = fingerprint(scientific_config(cfg), system)
    run_dir = tmp_path / "rate-run"
    run_resolved(cfg, system, output=run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["software"] == "PyRPMD"
    assert manifest["version"] == pyrpmd.__version__
    assert manifest["git_commit"] == expected_commit
    assert manifest["task"] == "rate"
    assert manifest["seed"] == 42
    assert manifest["temperature_K"] == pytest.approx(300.0)
    assert manifest["beads"] == 2
    assert manifest["dt_au"] == pytest.approx(0.01)
    assert manifest["physics_fingerprint"] == expected_fp
    resume_run(run_dir)

    extended = extend_run(run_dir, production_steps=16)
    assert extended["git_commit"] == expected_commit
    gen_dir = run_dir / extended["rate_extension"]["generation"]
    receipt = json.loads((gen_dir / "receipt.json").read_text(encoding="utf-8"))
    assert receipt["software"] == "PyRPMD"
    assert receipt["version"] == pyrpmd.__version__
    assert receipt["git_commit"] == expected_commit

    # 2. Coordinated study manifest & results provenance
    study_dir = tmp_path / "study-run"
    study_result = run_rate_study({"job": rate_job, "seed": 77, "temperatures": ["300 K"]}, output=study_dir)
    study_manifest = json.loads((study_dir / "study.json").read_text(encoding="utf-8"))
    assert study_manifest["software"] == "PyRPMD"
    assert study_manifest["version"] == pyrpmd.__version__
    assert study_manifest["git_commit"] == expected_commit
    assert study_manifest["seed"] == 77
    assert study_manifest["units"]["rate"] == "cm^3 molecule^-1 s^-1"
    assert study_result["software"] == "PyRPMD"
    assert study_result["version"] == pyrpmd.__version__
    assert study_result["git_commit"] == expected_commit

    # 3. Thermal nonadiabatic rate workflow provenance
    na_cfg = load_nonadiabatic_rate_input(ROOT / "examples" / "nonadiabatic" / "thermal_rate.inp")
    na_cfg["sampling"].update(samples=4, burn_in=2, stride=1)
    na_cfg["dynamics"].update(steps=4, stride=2)
    na_dir = tmp_path / "na-rate"
    na_summary = run_nonadiabatic_rate(na_cfg, na_dir)
    na_manifest = json.loads((na_dir / "manifest.json").read_text(encoding="utf-8"))
    for record in (na_manifest, na_summary):
        assert record["software"] == "PyRPMD"
        assert record["version"] == pyrpmd.__version__
        assert record["git_commit"] == expected_commit
        assert record["temperature_K"] == pytest.approx(1.0 / (KB_AU * na_cfg["beta"]))
        assert record["beads"] == na_cfg["beads"]
        assert record["seed"] == na_cfg["seed"]
        assert record["units"]["rate"] == "s^-1"

    # 4. Instanton and golden-rule example workflows provenance
    for example_name in ("production.py", "golden_rule.py"):
        inst_report = run_instanton_input(ROOT / "examples" / "instanton" / example_name)
        assert inst_report["software"] == "PyRPMD"
        assert inst_report["version"] == pyrpmd.__version__
        assert inst_report["git_commit"] == expected_commit
        assert inst_report["units"]["rate"] == inst_report["final_rate"]["rate_unit"] == "s^-1"
