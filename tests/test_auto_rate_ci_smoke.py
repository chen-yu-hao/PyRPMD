"""Fast, deterministic end-to-end CI smoke tests for automatic rate (rate.auto).

These tests exercise the real CLI (`validate`, `run`, `status`, `resume`,
`report`), analytic `ToyExchange` dynamics, reaction symmetry inference, fixed
dividing-surface support checks, schema-4 per-window stiffness adaptation,
multi-generation recovery, and read-only reporting without mocking core
workflow stages.
"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from pyrpmd.analysis.reporting import collect_run
from pyrpmd.cli import main as cli_main
from pyrpmd.input import JobSpec
from pyrpmd.progress import RunProgress


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples" / "rate"


def _run_cli(argv):
    stdout, stderr = io.StringIO(), io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        code = cli_main(list(argv))
    return code, stdout.getvalue(), stderr.getvalue()


def _snapshot_tree(directory: Path) -> dict[str, str]:
    return {
        str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def test_auto_rate_examples_validate_via_cli_and_infer_symmetric_paths(tmp_path):
    code, out, err = _run_cli(["validate", str(EXAMPLES / "automatic.inp"), "--check-pes"])
    assert code == 0, err or out
    auto = json.loads(out)
    assert auto["valid"] is True
    assert auto["ready"] is True
    assert auto["task"] == "rate"
    assert auto["stability"]["level"] == "beta"
    assert any(
        item["selector"] == "feature:auto_rate" and item["level"] == "beta"
        for item in auto["stability"]["overrides"]
    )
    prep = auto["reaction_preparation"]
    assert prep["reaction_definition"] == "infer"
    assert prep["saddle_valid"] is True
    assert prep["channel_consistent"] is True
    # ToyExchange is non-PIPES (central atom 1 is fixed), so numerical
    # preparation must reject [0, 2, 1] with an explicit diagnostic warning.
    assert "equivalent_paths" not in prep["reaction"]
    assert any(
        "break PES permutation invariance" in line and "[0, 2, 1]" in line
        for line in prep["diagnostics"]
    )

    # On a genuinely S_3-symmetric 3H Sato-LEPS PES, `pyrpmd validate --check-pes`
    # with `definition = "infer"` must keep the PES-verified equivalent path.
    sym_pes = tmp_path / "sym_h3_leps.py"
    sym_pes.write_text(
        """
import numpy as np
from pyrpmd.potentials import PESResult, PotentialError


class SymmetricH3LEPS:
    def evaluate(self, positions):
        q = np.asarray(positions, dtype=float)
        pairs = ((0, 1), (1, 2), (0, 2))
        vecs = [q[:, i] - q[:, j] for i, j in pairs]
        rs = [np.linalg.norm(v, axis=1) for v in vecs]
        if any(np.any(r < 1e-10) for r in rs):
            raise PotentialError("coincident atoms")
        us = [v / r[:, None] for v, r in zip(vecs, rs)]
        depth, alpha, re, sato = 0.1745, 1.028, 1.401, 0.14
        factor = 0.5 * depth * (1.0 - sato) / (1.0 + sato)
        qs, dqs, js, djs = [], [], [], []
        for r in rs:
            x = np.exp(-alpha * (r - re))
            dx = -alpha * x
            e1, de1 = depth * (x * x - 2.0 * x), depth * (2.0 * x - 2.0) * dx
            e3, de3 = factor * (x * x + 2.0 * x), factor * (2.0 * x + 2.0) * dx
            qs.append(0.5 * (e1 + e3))
            dqs.append(0.5 * (de1 + de3))
            js.append(0.5 * (e1 - e3))
            djs.append(0.5 * (de1 - de3))
        rad = np.sqrt(0.5 * ((js[0] - js[1]) ** 2 + (js[1] - js[2]) ** 2 + (js[2] - js[0]) ** 2) + 1e-24)
        energy = qs[0] + qs[1] + qs[2] - rad
        j_sum = js[0] + js[1] + js[2]
        forces = np.zeros_like(q)
        for k, ((i, j), u) in enumerate(zip(pairs, us)):
            g = dqs[k] - ((3.0 * js[k] - j_sum) / (2.0 * rad)) * djs[k]
            f_pair = -g[:, None] * u
            forces[:, i] += f_pair
            forces[:, j] -= f_pair
        return PESResult(energy, forces)


def build(**params):
    return SymmetricH3LEPS()
""".lstrip(),
        encoding="utf-8",
    )
    sym_inp = tmp_path / "sym_auto.inp"
    sym_inp.write_text(
        f"""
schema_version = 2
task = "rate"
temperature = "1000 K"
beads = 1

[system]
symbols = ["H", "H", "H"]
masses_amu = [1.00782503223, 1.00782503223, 1.00782503223]
geometry_unit = "bohr"
geometry = [[-1.76, 0.0, 0.0], [0.0, 0.0, 0.0], [1.76, 0.0, 0.0]]
charge = 0
multiplicity = 2

[potential]
provider = "python"
factory = "{sym_pes.as_posix()}:build"

[reaction]
definition = "infer"
rinf = "10 bohr"

[preparation]
ts_action = "refine"
check_channel = true

[rate]
auto = true
""".lstrip(),
        encoding="utf-8",
    )
    sym_rc, sym_out, sym_err = _run_cli(["validate", str(sym_inp), "--check-pes"])
    assert sym_rc == 0, sym_err or sym_out
    sym_prep = json.loads(sym_out)["reaction_preparation"]
    assert sym_prep["ready"] is True
    assert sym_prep["saddle_valid"] is True
    assert sym_prep["channel_consistent"] is True
    expected_perm = [0, 2, 1] if [0] in sym_prep["reaction"]["fragments"] else [1, 0, 2]
    assert sym_prep["reaction"]["equivalent_paths"] == [expected_perm]
    assert any("PES-verified" in line for line in sym_prep["diagnostics"])

    for filename, expected_atoms in (("bkmp2_auto.inp", 3), ("hch4_auto.inp", 6)):
        code, out, err = _run_cli(["validate", str(EXAMPLES / filename)])
        assert code == 0, f"{filename}: {err or out}"
        payload = json.loads(out)
        assert payload["valid"] is True
        assert payload["ready"] is True
        assert payload["task"] == "rate"
        assert payload["natoms"] == expected_atoms
        assert payload["preset"] == "production"
        assert payload["stability"]["level"] == "beta"
        assert payload["pmf_plan"]["estimator"] == "mbar"
        assert any(
            item["selector"] == "feature:auto_rate" and item["level"] == "beta"
            for item in payload["stability"]["overrides"]
        )

    hch4_config, hch4_system = JobSpec.from_file(EXAMPLES / "hch4_auto.inp").resolve()
    assert hch4_system.natoms == 6
    paths = hch4_config["reaction"]["equivalent_paths"]
    assert len(paths) == 3
    assert len({tuple(p) for p in paths}) == 3
    assert all(sorted(p) == list(range(6)) for p in paths)
    assert float(hch4_config["reaction"]["symmetry_factor"]) == pytest.approx(1.0)


@pytest.fixture(scope="module")
def auto_rate_multigen_run(tmp_path_factory):
    """Run a real ToyExchange rate.auto job through gen-0 exhaustion and gen-1 resume."""
    work = tmp_path_factory.mktemp("auto-rate-ci-smoke")
    inp = work / "auto_smoke.inp"
    run_dir = work / "run"
    inp.write_text(
        f"""
schema_version = 2
task = "rate"
temperature = "1000 K"
beads = 1
seed = 101

[system]
transition_state = "{(EXAMPLES / "ts.xyz").as_posix()}"
charge = 0
multiplicity = 2

[potential]
provider = "python"
factory = "{(EXAMPLES / "toy_exchange.py").as_posix()}:build"

[reaction]
definition = "infer"

[dynamics]
timestep = "0.1 fs"
loop_backend = "python"

[umbrella]
centers = [-0.05, 0.20, 0.45, 0.70, 1.05]
stiffness = "0.4 hartree"

[sampling]
equilibration_steps = 4
production_steps = 30
interval_steps = 1
andersen_interval = 5
replicas = 2

[adaptive_umbrella]
enabled = true
adapt_stiffness = true
pilot_steps = 24
pilot_equilibration_steps = 4
max_pilot_steps = 48
max_rounds = 4
max_windows = 12
target_overlap = 1e-4
min_effective_samples = 1.0
target_coverage = 0.2
coverage_bins = [2]
coverage_ranges = [[0.0, 1.05]]
min_bin_effective_samples = 0.1

[analysis]
bins = 60
bootstrap = 100

[rate]
pmf_method = "mbar"
dividing_surface = 0.88

[rate.auto]
precision = "loose"
max_rounds = 1
target_relative_error = 0.0005
pmf_relative_error = 0.0005

[recrossing]
parent_replicas = 2
parent_samples = 2
equilibration_steps = 4
parent_interval_steps = 2
child_pairs = 1
child_steps = 10
bootstrap = 100

[output]
directory = "{run_dir.as_posix()}"
checkpoint_steps = 10
""".lstrip(),
        encoding="utf-8",
    )

    run_rc, run_out, run_err = _run_cli(["run", str(inp), "--output", str(run_dir)])
    assert run_rc == 0, run_err or run_out
    run_payload = json.loads(run_out)
    prep = json.loads((run_dir / "preparation.json").read_text(encoding="utf-8"))
    state_gen0 = json.loads((run_dir / "auto-rate" / "state.json").read_text(encoding="utf-8"))
    plan_gen0 = json.loads((run_dir / "umbrella" / "adaptive-plan.json").read_text(encoding="utf-8"))

    status0_rc, status0_out, status0_err = _run_cli(["status", str(run_dir)])
    assert status0_rc == 0, status0_err or status0_out
    status_gen0 = json.loads(status0_out)

    resume_rc, resume_out, resume_err = _run_cli(
        ["resume", str(run_dir), "--auto-max-rounds", "2"]
    )
    assert resume_rc == 0, resume_err or resume_out
    resume_payload = json.loads(resume_out)
    state_gen1 = json.loads((run_dir / "auto-rate" / "state.json").read_text(encoding="utf-8"))
    gen1_dir = Path(state_gen1["sampling_directory"])
    plan_gen1 = json.loads((gen1_dir / "adaptive-plan.json").read_text(encoding="utf-8"))

    status1_rc, status1_out, status1_err = _run_cli(["status", str(run_dir)])
    assert status1_rc == 0, status1_err or status1_out
    status_gen1 = json.loads(status1_out)

    return {
        "input": inp,
        "run_dir": run_dir,
        "run_payload": run_payload,
        "prep": prep,
        "state_gen0": state_gen0,
        "plan_gen0": plan_gen0,
        "status_gen0": status_gen0,
        "resume_payload": resume_payload,
        "state_gen1": state_gen1,
        "gen1_dir": gen1_dir,
        "plan_gen1": plan_gen1,
        "status_gen1": status_gen1,
    }


def test_auto_rate_infer_fixed_dividing_surface_and_resume_recovery(auto_rate_multigen_run):
    run_dir = auto_rate_multigen_run["run_dir"]
    run_payload = auto_rate_multigen_run["run_payload"]
    prep = auto_rate_multigen_run["prep"]
    state_gen0 = auto_rate_multigen_run["state_gen0"]
    plan_gen0 = auto_rate_multigen_run["plan_gen0"]
    resume_payload = auto_rate_multigen_run["resume_payload"]
    state_gen1 = auto_rate_multigen_run["state_gen1"]
    gen1_dir = auto_rate_multigen_run["gen1_dir"]
    plan_gen1 = auto_rate_multigen_run["plan_gen1"]

    # Round 0: inferred channel with PES-symmetry filtering on non-PIPES ToyExchange,
    # fixed dividing surface, schema-4 AUS, and clean budget exhaustion.
    assert run_payload["status"] == "auto_rate_incomplete"
    assert run_payload["sampling_converged"] is False
    assert run_payload["rate_cm3_s"] is None
    assert run_payload["automatic_rate"]["reason"] == "pmf_budget_exhausted"
    assert run_payload["stability"]["level"] == "beta"
    assert "equivalent_paths" not in prep["reaction"]
    assert any(
        "break PES permutation invariance" in line and "[0, 2, 1]" in line
        for line in prep["diagnostics"]
    )
    assert plan_gen0["schema_version"] == 4
    assert plan_gen0["status"] == "frozen"

    hist0 = state_gen0["history"][0]
    pmf0 = hist0["pmf"]
    assert pmf0["xi_star"] == pytest.approx(0.88)
    assert pmf0["support"]["selection"] == "fixed"
    assert pmf0["support"]["search_endpoints"] is None
    ds_endpoint = pmf0["support"]["dividing_surface_endpoint"]
    assert ds_endpoint["coordinate"] == pytest.approx(0.88)
    assert ds_endpoint["status"] == "masked"

    decision0 = hist0["decision"]
    assert decision0["action"] == "refine_windows"
    assert len(decision0["centers"]) > len(plan_gen0["centers"])
    assert any(0.75 < center < 0.95 for center in decision0["centers"])

    # Recovery via `pyrpmd resume --auto-max-rounds 2` advances to generation 1.
    assert resume_payload["status"] == "auto_rate_incomplete"
    assert resume_payload["automatic_rate"]["reason"] == "pmf_budget_exhausted"
    assert state_gen1["generation"] == 1
    assert state_gen1["round"] == 1
    assert state_gen1["max_rounds_override"] == 2
    assert [row["generation"] for row in state_gen1["history"]] == [0, 1]
    assert gen1_dir.name == "umbrella-generation-001"
    assert plan_gen1["schema_version"] == 4
    assert plan_gen1["status"] == "frozen"
    assert len(plan_gen1["centers"]) > len(plan_gen0["centers"])
    assert np.asarray(plan_gen1["stiffness"], float).shape == (len(plan_gen1["centers"]), 1, 1)

    # Non-increasing --auto-max-rounds fails cleanly without mutating saved state.
    before = _snapshot_tree(run_dir)
    bad_rc, _, bad_err = _run_cli(["resume", str(run_dir), "--auto-max-rounds", "2"])
    assert bad_rc != 0
    assert "must exceed" in bad_err
    assert _snapshot_tree(run_dir) == before


def test_auto_rate_status_tracks_generations_and_live_progress(auto_rate_multigen_run, tmp_path):
    run_dir = auto_rate_multigen_run["run_dir"]
    status_gen0 = auto_rate_multigen_run["status_gen0"]
    status_gen1 = auto_rate_multigen_run["status_gen1"]

    assert status_gen0["status"] == "completed"
    assert status_gen0["stage"] == "auto pmf gen 0 round 0 (umbrella)"
    assert status_gen0["completed_steps"] > 0
    assert status_gen0["total_steps"] is None
    assert status_gen0["percent"] is None

    assert status_gen1["status"] == "completed"
    assert status_gen1["stage"] == "auto pmf gen 1 round 1 (umbrella)"
    assert status_gen1["completed_steps"] > status_gen0["completed_steps"]
    assert status_gen1["total_steps"] is None
    assert status_gen1["percent"] is None

    events = [
        json.loads(line)
        for line in (run_dir / "run.log.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(ev["event"] == "run.started" and ev["status"] == "running" and not ev["resumed"] for ev in events)
    assert any(ev["event"] == "run.started" and ev["status"] == "running" and ev["resumed"] for ev in events)
    assert any(
        ev["event"] == "run.completed" and ev["stage"] == "auto pmf gen 1 round 1 (umbrella)"
        for ev in events
    )

    # Exercise live `pyrpmd status` while RunProgress is actively publishing heartbeats.
    live_dir = tmp_path / "live-run"
    shutil.copytree(run_dir, live_dir)
    resolved = json.loads((live_dir / "input" / "resolved.json").read_text(encoding="utf-8"))
    with RunProgress(live_dir, resolved, interval=0.05):
        live_rc, live_out, live_err = _run_cli(["status", str(live_dir)])
    assert live_rc == 0, live_err or live_out
    live = json.loads(live_out)
    assert live["status"] == "running"
    assert live["stale"] is False
    assert live["stage"] == "auto pmf gen 1 round 1 (umbrella)"
    assert live["completed_steps"] == status_gen1["completed_steps"]
    assert live["total_steps"] is None
    assert live["percent"] is None


def test_auto_rate_collect_run_follows_multigen_schema4(auto_rate_multigen_run):
    run_dir = auto_rate_multigen_run["run_dir"]
    plan_gen1 = auto_rate_multigen_run["plan_gen1"]

    report = collect_run(run_dir, energy_unit="hartree")
    assert report["metrics"]["umbrella_adaptive_status"] == "frozen"
    umbrella = report["sampling_diagnostics"]["umbrella"]
    assert umbrella["adaptive"]["schema_version"] == 4
    assert umbrella["adaptive"]["overlap_metric"] == "normalized_mbar_cosine"
    assert umbrella["adaptive"]["status"] == "frozen"
    windows = umbrella["windows"]
    assert len(windows) == len(plan_gen1["centers"])
    np.testing.assert_allclose(
        [row["stiffness_atomic"] for row in windows],
        plan_gen1["stiffness"],
        rtol=1e-12,
        atol=1e-15,
    )
    sources = list(report["_sources"])
    assert any("umbrella-generation-001" in src and src.endswith("adaptive-plan.json") for src in sources)
    assert any("umbrella-generation-001" in src and src.endswith("fes.npz") for src in sources)
    assert not any(Path(src).parent.name == "umbrella" and src.endswith("adaptive-plan.json") for src in sources)


def test_auto_rate_cli_report_renders_multigen_schema4_figures(auto_rate_multigen_run, tmp_path):
    pytest.importorskip("matplotlib")
    run_dir = auto_rate_multigen_run["run_dir"]
    plan_gen1 = auto_rate_multigen_run["plan_gen1"]
    report_dir = tmp_path / "report"

    before = _snapshot_tree(run_dir)
    rc, out, err = _run_cli(["report", str(run_dir), "--output", str(report_dir), "--formats", "svg"])
    assert rc == 0, err or out
    assert _snapshot_tree(run_dir) == before

    summary = json.loads(out)
    assert Path(summary["json"]).is_file()
    assert Path(summary["html"]).is_file()
    report = json.loads(Path(summary["json"]).read_text(encoding="utf-8"))

    run_entry = report["runs"][0]
    assert run_entry["metrics"]["umbrella_adaptive_status"] == "frozen"
    umbrella = run_entry["sampling_diagnostics"]["umbrella"]
    assert umbrella["adaptive"]["schema_version"] == 4
    assert len(umbrella["windows"]) == len(plan_gen1["centers"])

    source_paths = [src["path"] for src in report["sources"]]
    assert any("umbrella-generation-001" in path and path.endswith("adaptive-plan.json") for path in source_paths)
    assert any("umbrella-generation-001" in path and path.endswith("fes.npz") for path in source_paths)

    figures = {item["id"]: item for item in report["figures"]}
    for expected_id in (
        "run-001-pmf",
        "run-001-umbrella-stiffness-1",
        "run-001-umbrella-adaptive-windows",
        "run-001-umbrella-adaptive-overlap",
    ):
        assert expected_id in figures, f"missing expected figure {expected_id}"
        svg_path = report_dir / figures[expected_id]["files"]["svg"]
        csv_path = report_dir / figures[expected_id]["data"]
        assert svg_path.is_file() and svg_path.stat().st_size > 100
        assert csv_path.is_file() and csv_path.stat().st_size > 0
