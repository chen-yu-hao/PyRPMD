"""Pure execution-plan validation shared by config, parallel, and engine."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

MAX_TRAJECTORY_BATCH_SIZE = 256


def _int(value, name, minimum=1):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or value < minimum
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


@dataclass(frozen=True)
class ExecutionPlan:
    backend: str
    mode: str
    trajectory_workers: int
    bead_workers: int
    threads: int
    devices: tuple
    trajectories_per_gpu: int
    trajectory_groups: int
    scheduling: str = "static"
    coordinator_ranks: int = 0
    pes_ranks: int = 1
    reuse_potentials: bool = True
    trajectory_batch_size: int = 1


def execution_plan(config=None):
    c = dict(config or {})
    if "reuse_potentials" in c and not isinstance(c["reuse_potentials"], (bool, np.bool_)):
        raise ValueError("parallel.reuse_potentials must be a boolean")
    reuse_potentials = bool(c.get("reuse_potentials", True))
    backend = c.get("backend", "serial")
    mode = c.get("mode", c.get("pes_mode", "serial"))
    if backend in ("bead", "gpu"):
        mode, backend = backend, "process"
    if backend not in ("serial", "process", "mpi") or mode not in (
        "serial",
        "bead",
        "gpu",
    ):
        raise ValueError(
            "parallel backend must be serial/process/mpi and mode serial/bead/gpu"
        )
    workers = _int(
        c.get("trajectory_workers", c.get("trajectory_groups", 1)), "trajectory_workers"
    )
    beads = _int(c.get("bead_workers", 1), "bead_workers")
    batch_size = _int(c.get("trajectory_batch_size", 1), "trajectory_batch_size")
    if batch_size > MAX_TRAJECTORY_BATCH_SIZE:
        raise ValueError(f"trajectory_batch_size must be <= {MAX_TRAJECTORY_BATCH_SIZE}")
    if batch_size > 1 and beads != 1:
        raise ValueError("trajectory batching requires parallel.bead_workers=1")
    threads = _int(c.get("threads_per_rank", c.get("threads", 1)), "threads_per_rank")
    groups = _int(c.get("trajectory_groups", workers), "trajectory_groups")
    pes_ranks = _int(c.get("pes_ranks", 1), "pes_ranks")
    if pes_ranks > 1 and (backend != "mpi" or mode == "gpu"):
        raise ValueError(
            "pes_ranks>1 requires backend='mpi' with serial/bead task mode"
        )
    scheduling = c.get("scheduling", "static")
    if scheduling not in ("static", "dynamic"):
        raise ValueError("parallel.scheduling must be static or dynamic")
    default_coordinators = int(scheduling == "dynamic" and backend == "mpi")
    coordinators = _int(c.get("coordinator_ranks", default_coordinators),
                        "coordinator_ranks", 0)
    if scheduling == "dynamic":
        if backend == "mpi":
            if coordinators != 1:
                raise ValueError("Dynamic MPI scheduling requires coordinator_ranks=1")
        elif coordinators != 0 or mode != "serial" or beads != 1:
            raise ValueError(
                "Dynamic local scheduling requires mode='serial', bead_workers=1 "
                "and coordinator_ranks=0; use static or MPI scheduling for GPU/bead pools"
            )
    elif coordinators != 0:
        raise ValueError("Static scheduling requires coordinator_ranks=0")
    raw_devices = c.get("devices", c.get("gpus", [0] if mode == "gpu" else []))
    if isinstance(raw_devices, (str, int)):
        raw_devices = [raw_devices]
    devices = tuple(
        str(x) if str(x).startswith("cuda:") else f"cuda:{x}" for x in raw_devices
    )
    if any(not device[5:].isdigit() for device in devices):
        raise ValueError("GPU devices must be nonnegative integer IDs or cuda:<ID>")
    if len(set(devices)) != len(devices):
        raise ValueError("GPU device list contains duplicates")
    per_gpu = _int(c.get("trajectories_per_gpu", 1), "trajectories_per_gpu")
    if mode == "gpu":
        if not devices:
            raise ValueError("GPU mode requires at least one device")
        if beads != 1:
            raise ValueError(
                "GPU batching uses bead_workers=1; frames are batched within each GPU provider"
            )
        expected = len(devices) * per_gpu
        if "trajectory_workers" in c and workers != expected and backend != "mpi":
            raise ValueError(
                "trajectory_workers must equal len(devices)*trajectories_per_gpu in GPU mode"
            )
        if backend != "mpi":
            workers = expected
    if backend != "mpi" and workers > 1:
        backend = "process"
    if beads > 1:
        mode = "bead" if mode != "gpu" else mode
    return ExecutionPlan(
        backend, mode, workers, beads, threads, devices, per_gpu, groups,
        scheduling, coordinators, pes_ranks,
        reuse_potentials=reuse_potentials,
        trajectory_batch_size=batch_size,
    )
