"""Read-only probes for the execution resources selected by an input."""
from __future__ import annotations

import importlib
import importlib.util
import os
import shutil
import sys
import subprocess

import numpy as np


def _mpi(plan):
    expected = plan.coordinator_ranks + plan.trajectory_groups * plan.bead_workers * plan.pes_ranks
    report = {"available": False, "required_ranks": expected,
              "hint": "Install the mpi extra and an MPI runtime, then use mpiexec -n REQUIRED_RANKS pyrpmd run INPUT."}
    try:
        # Importing mpi4py.MPI can initialize transports and abort the process.
        # Probe the library in a child interpreter with initialization disabled;
        # the calling interpreter must remain usable for a subsequent MPI run.
        # Launched processes provide their rank count through MPI's environment.
        if importlib.util.find_spec("mpi4py") is None or importlib.util.find_spec("mpi4py.MPI") is None:
            report["reason"] = "mpi4py is not importable"
            return report
        probe = subprocess.run(
            [sys.executable, "-c", "import mpi4py; mpi4py.rc.initialize=False; from mpi4py import MPI; print(MPI.Get_version())"],
            capture_output=True, text=True, timeout=10)
        if probe.returncode:
            report["reason"] = "mpi4py cannot load its MPI runtime: " + probe.stderr.strip()[-1000:]
            return report
        world = sys.modules.get("mpi4py.MPI")
        size = None
        if world is not None and world.Is_initialized() and not world.Is_finalized():
            size = world.COMM_WORLD.Get_size()
        if size is None:
            for variable in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "MV2_COMM_WORLD_SIZE"):
                if variable in os.environ:
                    size = int(os.environ[variable])
                    break
        report.update(launcher=shutil.which("mpiexec") or shutil.which("mpirun"), launched_ranks=size)
        report["available"] = size == expected
        report["reason"] = None if report["available"] else "MPI launcher context is absent or its rank count differs"
    except (ImportError, ValueError, OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        report["reason"] = f"{type(error).__name__}: {error}"
    return report


def _plumed(config):
    kernel = None
    report = {"available": False,
              "hint": "Provide the PLUMED Python wrapper and compatible libplumedKernel (plumed.kernel or PLUMED_KERNEL); see docs/plumed.md."}
    try:
        module = importlib.import_module("plumed")
        path = config.get("plumed", {}).get("kernel")
        kernel = module.Plumed() if path is None else module.Plumed(kernel=path)
        version = np.zeros(1, dtype=np.intc)
        kernel.cmd("getApiVersion", version)  # no init, input script, files or MD
        report.update(available=int(version[0]) >= 8, api_version=int(version[0]))
        if not report["available"]:
            report["reason"] = "PLUMED API >= 8 is required"
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        report["reason"] = f"{type(error).__name__}: {error}"
    finally:
        if kernel is not None:
            kernel.finalize()
    return report


def _torch(devices):
    report = {"available": False, "devices": list(devices),
              "hint": "Install the gpu extra and select an available CPU/CUDA device with a compatible Torch runtime."}
    try:
        torch = importlib.import_module("torch")
        for value in devices:
            device = torch.device(value)
            if device.type == "cuda":
                if not torch.cuda.is_available() or (device.index or 0) >= torch.cuda.device_count():
                    raise ValueError(f"Torch device {value!r} is unavailable")
            elif device.type != "cpu":
                raise ValueError(f"Torch float64 workflows require CPU or CUDA, got {value!r}")
        report["available"] = True
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        report["reason"] = f"{type(error).__name__}: {error}"
    return report


def _jax(devices):
    report = {"available": False, "devices": list(devices),
              "hint": "Install the jax extra (or jaxpip extra) with a compatible CPU/CUDA JAX runtime."}
    try:
        jax = importlib.import_module("jax")
        for value in devices:
            text = str(value)
            if text == "cpu":
                if not list(jax.devices("cpu")):
                    raise ValueError("JAX CPU device is unavailable")
            elif text == "cuda" or text.startswith("cuda:"):
                index = 0 if text == "cuda" else int(text.split(":", 1)[1])
                gpus = list(jax.devices("gpu"))
                if not any(getattr(d, "local_hardware_id", d.id) == index or d.id == index for d in gpus):
                    raise ValueError(f"JAX device {value!r} is unavailable")
            else:
                raise ValueError(f"JAX float64 workflows require CPU or CUDA, got {value!r}")
        report["available"] = True
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        report["reason"] = f"{type(error).__name__}: {error}"
    return report


def _native_gpu(devices):
    """Describe native GPU availability without importing a Python ORT wheel.

    The native ONNX provider is loaded by the C ABI library and may be built
    against a different ONNX Runtime installation than Python.  Resource
    probing therefore cannot validate its CUDA execution provider without
    constructing the user's native PES; that check remains explicit during
    provider initialization.
    """
    return {
        "available": True,
        "devices": list(devices),
        "deferred": True,
        "hint": (
            "The native provider will validate its CUDA/ONNX Runtime SDK "
            "when the PES context is created."
        ),
    }


def _parallel_capacity(config, plan):
    """First-round bounds for a fresh run, before convergence or resume filters."""
    slots, batch = plan.trajectory_workers, plan.trajectory_batch_size
    stages, warnings = {}, []

    def stage(name, count, size=1):
        tasks = (count + size - 1) // size
        stages[name] = {"tasks": tasks, "max_concurrent": min(tasks, slots)}

    task, sampling = config.get("task"), config.get("sampling", {})
    if sampling.get("engine") != "torch":
        if (task in ("pimd", "diffusion") and "replicas" in sampling
                and "path_integral" not in config and not config.get("tempering")):
            stage("replicas", sampling["replicas"], batch)
        elif task in ("rate", "surface_rate", "site_rate"):
            from ..workflows.rate_options import recrossing_counts, recrossing_spec
            options = recrossing_counts(config)
            parents = options["parent_replicas"]
            pairs = parents * options["parent_samples"] * options["child_pairs"]
            from ..core.validation import checked_integer
            pair_batch = checked_integer(recrossing_spec(config).get("child_batch_pairs", 1),
                                         "recrossing.child_batch_pairs")
            stage("recrossing_parents", parents, batch if task == "site_rate" else 1)
            stage("recrossing_children", pairs, max(batch, pair_batch) if task == "site_rate" else pair_batch)
        elif task == "drpmd" and "trajectories" in config.get("collision", {}):
            from ..workflows.drpmd import can_defer_static_collisions, resolve_parent_count
            parents = resolve_parent_count(config)
            trajectories = config["collision"]["trajectories"]
            split = plan.scheduling == "dynamic" or batch > 1
            if config.get("initial_ensemble"):
                stage("selected_states", trajectories if split else parents, batch)
            else:
                stage("thermal_parents", parents, batch)
                if split or can_defer_static_collisions(config, plan, parents):
                    stage("independent_collisions", trajectories, batch)
                    if not split:
                        stages["independent_collisions"]["requires_independent_pes"] = True
    for name, info in stages.items():
        if info["tasks"] < slots:
            warnings.append(f"{name} can occupy at most {info['tasks']} of {slots} trajectory slots.")
    if plan.bead_workers > config.get("beads", plan.bead_workers):
        warnings.append("bead_workers exceeds the number of beads in a single ring.")
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = os.cpu_count()
    if plan.backend != "mpi" and cpus and slots * max(plan.threads, plan.bead_workers) > cpus:
        warnings.append("At full occupancy, the local layout exceeds the CPU affinity budget.")
    return {"trajectory_slots": slots, "visible_logical_cpus": cpus,
            "stages": stages, "warnings": warnings}


def openmp_report(config, threads):
    engine = config.get("sampling", {}).get("engine")
    module = "pyrpmd._thermal" if engine == "native" else "pyrpmd._native"
    native = config.get("native", config.get("dynamics", {}).get("native", True))
    try:
        available = native is not False and importlib.import_module(module).has_openmp()
    except (ImportError, OSError, AttributeError):
        available = False
    return {"available": available, "module": module, "threads": threads,
            "hint": "Enable native dynamics with OpenMP or use parallel.threads_per_rank=1."}


def resource_report(config):
    """Check selected resources without constructing a potential or launching MPI."""
    from ..parallel import execution_plan

    checks = {}
    parallel = config.get("parallel", {})
    plan = execution_plan(parallel)
    if plan.backend == "mpi":
        checks["mpi"] = _mpi(plan)
    if config.get("task") == "plumed":
        checks["plumed"] = _plumed(config)
    sampling, potential = config.get("sampling", {}), config.get("potential", {})
    if plan.threads > 1 and sampling.get("engine") != "torch":
        checks["openmp"] = openmp_report(config, plan.threads)
    provider = potential.get("provider", potential.get("type", ""))
    params = potential.get("params", {}) if isinstance(potential, dict) else {}
    native_gpu = provider in ("cabi", "native") and sampling.get("engine") != "torch" and (
        plan.mode == "gpu"
        or str(potential.get("device", "")).startswith("cuda")
        or isinstance(params, dict) and str(params.get("device", "")).startswith("cuda")
    )
    default_device = "cuda" if provider == "jaxpip" else "cpu"
    devices = [sampling.get("device", potential.get("device", params.get("device", default_device) if isinstance(params, dict) else default_device))]
    if plan.mode == "gpu":
        devices = list(plan.devices)
    if provider in ("jaxpip", "jax-dlpack"):
        checks["jax"] = _jax(devices)
    if native_gpu:
        checks["native_gpu"] = _native_gpu(devices)
    else:
        from ..potentials.registry import get_provider_spec

        provider_spec = get_provider_spec(provider) if isinstance(provider, str) else None
        is_torch_provider = provider == "torch" or (
            provider_spec is not None
            and (
                provider_spec.is_batched_ml
                or provider_spec.name in ("torch", "mace", "nequip", "fairchem", "metatomic")
            )
        )
        if (
            sampling.get("engine") == "torch"
            or is_torch_provider
            or (
                provider not in ("jaxpip", "jax-dlpack")
                and (
                    str(potential.get("device", "")).startswith("cuda")
                    or plan.mode == "gpu"
                )
            )
        ):
            checks["torch"] = _torch(devices)
    report = {"available": all(item["available"] for item in checks.values()), "checks": checks}
    if max(plan.trajectory_workers, plan.bead_workers, plan.threads, plan.pes_ranks) > 1:
        report["parallel"] = _parallel_capacity(config, plan)
    return report


def with_resources(result, config):
    resources = resource_report(config)
    return {**result, "resources": resources,
            "ready": bool(result.get("ready", True) and resources["available"])}
