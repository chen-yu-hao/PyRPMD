"""Selected optional resources must distinguish valid input from ready execution."""
import json
from types import SimpleNamespace

import pytest

from pyrpmd import resources
from pyrpmd.cli import main
from pyrpmd.runner import prepare
from pyrpmd.scaffold import init_project


def test_serial_resources_do_not_import_optional_backends(monkeypatch):
    def fail(name):
        raise AssertionError("unexpected optional import " + name)
    monkeypatch.setattr(resources.importlib, "import_module", fail)
    assert resources.resource_report({"task": "fes", "parallel": {"backend": "serial"}}) == {"available": True, "checks": {}}


def test_mpi_missing_package_is_unavailable_without_launch(monkeypatch):
    monkeypatch.setattr(resources.importlib.util, "find_spec", lambda name: None)
    result = resources.resource_report({"parallel": {"backend": "mpi", "trajectory_workers": 2}})
    assert result["available"] is False
    assert result["checks"]["mpi"]["required_ranks"] == 2
    assert "mpi extra" in result["checks"]["mpi"]["hint"]


def test_mpi_requires_matching_launcher_context(monkeypatch):
    monkeypatch.setattr(resources.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(resources.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))
    for name in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "MV2_COMM_WORLD_SIZE"):
        monkeypatch.delenv(name, raising=False)
    config = {"parallel": {"backend": "mpi", "trajectory_workers": 2}}
    assert resources.resource_report(config)["available"] is False
    monkeypatch.setenv("PMI_SIZE", "2")
    assert resources.resource_report(config)["available"] is True
    monkeypatch.setenv("PMI_SIZE", "3")
    assert resources.resource_report(config)["available"] is False


def test_mpi_runtime_loader_failure_remains_unavailable(monkeypatch):
    monkeypatch.setattr(resources.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(resources.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stderr="libmpi missing"))
    monkeypatch.setenv("PMI_SIZE", "2")
    report = resources.resource_report({"parallel": {"backend": "mpi", "trajectory_workers": 2}})
    assert not report["available"]
    assert "libmpi missing" in report["checks"]["mpi"]["reason"]


@pytest.mark.parametrize("version,available", [(7, False), (8, True)])
def test_plumed_probe_only_queries_api_without_input_or_init(monkeypatch, version, available):
    calls = []
    class Kernel:
        def cmd(self, name, output):
            calls.append(name)
            output[0] = version
        def finalize(self):
            calls.append("finalize")
    monkeypatch.setattr(resources.importlib, "import_module", lambda name: SimpleNamespace(Plumed=lambda **kwargs: Kernel()))
    report = resources.resource_report({"task": "plumed"})
    assert report["available"] is available
    assert calls == ["getApiVersion", "finalize"]


def test_missing_plumed_kernel_is_reported_with_hint(monkeypatch):
    def fail(name):
        raise RuntimeError("libplumedKernel missing")
    monkeypatch.setattr(resources.importlib, "import_module", fail)
    report = resources.resource_report({"task": "plumed"})
    assert report["available"] is False
    assert "PLUMED_KERNEL" in report["checks"]["plumed"]["hint"]


@pytest.mark.parametrize("device,available", [("cpu", True), ("cuda:0", True), ("cuda:2", False)])
def test_torch_probe_checks_requested_device_without_allocating(monkeypatch, device, available):
    fake = SimpleNamespace(
        device=lambda value: SimpleNamespace(type=value.split(":")[0], index=int(value.split(":")[1]) if ":" in value else None),
        cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 1))
    monkeypatch.setattr(resources.importlib, "import_module", lambda name: fake)
    report = resources.resource_report({"sampling": {"engine": "torch", "device": device}})
    assert report["available"] is available


def test_native_gpu_probe_does_not_require_python_torch_or_onnx(monkeypatch):
    def fail(name):
        raise AssertionError("unexpected optional import " + name)
    monkeypatch.setattr(resources.importlib, "import_module", fail)
    report = resources.resource_report({
        "potential": {"provider": "cabi", "params": {"device": "cuda:0"}},
    })
    assert report["available"] is True
    assert report["checks"]["native_gpu"]["deferred"] is True


def test_validate_valid_but_not_ready_and_prepare_skips_numerical_work(tmp_path, monkeypatch, capsys):
    starter = init_project(tmp_path / "project")
    unavailable = {"available": False, "checks": {"mpi": {"available": False, "hint": "launch with MPI"}}}
    monkeypatch.setattr(resources, "resource_report", lambda config: unavailable)
    assert main(["validate", starter["input"]]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["valid"] is True and result["ready"] is False
    assert result["resources"] == unavailable
    assert "input_warnings" in result
    from pyrpmd import runner
    original = runner._prepare
    seen = []
    def checked(*args, **kwargs):
        seen.append(kwargs["numerical"])
        return original(*args, **kwargs)
    monkeypatch.setattr(runner, "_prepare", checked)
    assert prepare(starter["input"], numerical=True)["ready"] is False
    assert seen == [False]
    assert not (tmp_path / "project/run").exists()


@pytest.mark.parametrize("device", [2, "cuda:2", ["02"]])
def test_gpu_probe_uses_the_same_device_ids_as_dispatch(device):
    report = resources.resource_report({
        "potential": {"provider": "cabi"}, "parallel": {"mode": "gpu", "devices": device},
    })
    assert report["checks"]["native_gpu"]["devices"] == ["cuda:2"]


def test_rate_parallel_bounds_keep_chain_samples_sequential(monkeypatch):
    monkeypatch.setattr(resources.os, "sched_getaffinity", lambda pid: {0, 1, 2, 3}, raising=False)
    report = resources.resource_report({
        "task": "rate", "parallel": {"workers": 32}, "sampling": {}, "dt_au": 0.1,
        "recrossing": {"parent_replicas": 4, "parent_samples": 16, "child_pairs": 2, "child_batch_pairs": 3},
    })
    assert report["available"]
    capacity = report["parallel"]
    assert capacity["stages"]["recrossing_parents"] == {"tasks": 4, "max_concurrent": 4}
    assert capacity["stages"]["recrossing_children"] == {"tasks": 43, "max_concurrent": 32}
    assert any("affinity" in message for message in capacity["warnings"])


def test_pimd_capacity_counts_batches_and_warns_about_idle_bead_workers():
    report = resources.resource_report({"task": "pimd", "beads": 4, "sampling": {"replicas": 5},
        "parallel": {"workers": 4, "trajectory_batch_size": 3}})
    assert report["parallel"]["stages"]["replicas"] == {"tasks": 2, "max_concurrent": 2}
    report = resources.resource_report({"beads": 4, "parallel": {"bead_workers": 8}})
    assert any("bead_workers" in m for m in report["parallel"]["warnings"])


def test_native_threads_probe_detects_missing_openmp(monkeypatch):
    thermal = pytest.importorskip("pyrpmd._thermal")
    monkeypatch.setattr(thermal, "has_openmp", lambda: False)
    report = resources.resource_report({"task": "pimd", "sampling": {"engine": "native"},
                                        "parallel": {"threads_per_rank": 2}})
    assert not report["available"] and not report["checks"]["openmp"]["available"]


def test_numpy_dynamics_does_not_claim_openmp_readiness(tmp_path):
    from pyrpmd.runner import run
    from test_runner_ux import small_fes

    config = small_fes()
    config.update(native=False, parallel={"threads_per_rank": 2})
    report = resources.resource_report(config)
    assert not report["available"] and not report["checks"]["openmp"]["available"]
    with pytest.raises(RuntimeError, match="OpenMP"):
        run(config, output=tmp_path / "unsupported")
    assert not (tmp_path / "unsupported").exists()


def test_fixed_windows_report_replica_batches_not_just_window_count():
    from test_runner_ux import small_fes

    config = small_fes()
    config["sampling"]["replicas"] = 5
    config["parallel"] = {"workers": 8, "trajectory_batch_size": 2}
    stage, = prepare(config)["propagation_plan"]
    assert stage["stage"] == "umbrella"
    assert (stage["planned_tasks"], stage["max_concurrent"]) == (3, 3)


def test_drpmd_capacity_does_not_assume_undeclared_pes_independence():
    config = {"task": "drpmd", "parallel": {"workers": 8}, "sampling": {"parents": 2},
              "collision": {"trajectories": 50}}
    stages = resources.resource_report(config)["parallel"]["stages"]
    assert stages["thermal_parents"]["max_concurrent"] == 2
    assert stages["independent_collisions"]["requires_independent_pes"]
    config["parallel"]["reuse_potentials"] = False
    stages = resources.resource_report(config)["parallel"]["stages"]
    assert "independent_collisions" not in stages
