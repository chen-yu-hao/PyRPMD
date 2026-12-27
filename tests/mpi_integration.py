"""Opt-in MPI integration: mpiexec -n 4 python tests/mpi_integration.py.

Exercises actual MPI collectives with two trajectories, each with two bead
ranks. Four ranks on one host verify communication, not multi-node scaling.
"""

import shutil
import tempfile
from unittest.mock import patch

import numpy as np

from pyrpmd.parallel import TaskExecutor, make_task_potential, task_potential, root_call, run_tasks
from pyrpmd.potentials import PESResult
from pyrpmd.workflows.drpmd import KB, run_drpmd

PARALLEL = {
    "backend": "mpi",
    "mode": "bead",
    "trajectory_groups": 2,
    "trajectory_workers": 2,
    "bead_workers": 2,
}
SYSTEM = {
    "symbols": ["H", "H"],
    "masses": np.array([1.0, 1.0]),
    "geometry": np.array([[0.0, 0.0, -2.0], [0.0, 0.0, 2.0]]),
    "fragments": [[0], [1]],
}


def evaluate_task(task):
    potential = make_task_potential({"provider": "harmonic", "k": 2.0}, SYSTEM)
    try:
        q = np.full((3, 2, 3), task, dtype=float)
        result = potential.evaluate(q)
        np.testing.assert_allclose(result.forces, -2.0 * q)
        return float(result.energy.sum())
    finally:
        potential.close()


def bad_initialization(task):
    make_task_potential({"provider": "missing-provider"}, SYSTEM)


def evaluate_reused_task(value):
    with task_potential({"provider": "harmonic", "k": 2.0}, SYSTEM) as potential:
        result = potential.evaluate(np.full((3, 2, 3), value, dtype=float))
        return potential.identifier, float(result.energy.sum())


def fail_reused_task(value):
    with task_potential({"provider": "harmonic", "k": 2.0}, SYSTEM) as potential:
        potential.evaluate(np.zeros((3, 2, 3)))
        if value == 2:
            raise ValueError("injected failure with a cached MPI potential")
        return value


def mock_gpu_route(task):
    # Routing-only test. This does not exercise CUDA or claim GPU correctness.
    class Provider:
        def __init__(self, device):
            self.metadata = {"execution_device": device}

    with patch(
        "pyrpmd.potentials.make_potential",
        side_effect=lambda spec, system: Provider(spec["device"]),
    ):
        return make_task_potential({"provider": "torch"}, SYSTEM).metadata[
            "execution_device"
        ]


def config():
    return {
        "beta": 1.0,
        "temperature_K": 1 / KB,
        "beads": 3,
        "dt_au": 0.1,
        "seed": 17,
        "native": False,
        "system": {"separation_au": 4.0},
        "potential": {"provider": "free"},
        "sampling": {
            "equilibration_steps": 4,
            "interval_steps": 2,
            "andersen_interval": 2,
        },
        "collision": {"trajectories": 5, "bmax_au": 0.5, "max_steps": 200},
        "outcomes": {
            "bond_cutoffs_au": {"H-H": 0.3},
            "channels": {},
            "exit_distance_au": 4.0,
            "persistence_steps": 2,
            "check_interval": 1,
        },
        "output": {"trajectory_stride": 5, "checkpoint_steps": 10},
        "parallel": PARALLEL,
    }


def _fail_on_load(rank):
    from mpi4py import MPI

    if MPI.COMM_WORLD.Get_rank() == rank:
        raise ValueError("injected decode failure")
    return 0


class _BadResult:
    def __init__(self, rank=0):
        self.rank = rank

    def __reduce__(self):
        return _fail_on_load, (self.rank,)


def check_collective_failures():
    from mpi4py import MPI

    rank = MPI.COMM_WORLD.Get_rank()
    executor = TaskExecutor(PARALLEL)

    def check(action, message):
        try:
            action()
        except (RuntimeError, ValueError) as exc:
            error = str(exc)
        else:
            error = ""
        errors = MPI.COMM_WORLD.allgather(error)
        assert len(set(errors)) == 1 and message in error, errors

    # Rank 2 leads group 1. Rank 1 services bead requests for group 0.
    class BrokenMessage(RuntimeError):
        def __str__(self):
            raise ValueError("formatting failed")

    def bad_error(i):
        if i:
            raise BrokenMessage()

    check(lambda: executor.map(bad_error, [0, 1]), "BrokenMessage")
    check(lambda: root_call(bad_error, 1), "BrokenMessage")

    class Provider:
        def evaluate(self, q):
            result = PESResult(np.zeros(len(q)), -2.0 * q)
            if rank == 1:
                result.local = self.extra
            return result

    for bad, message in ((lambda: None, "serialization failed"), (_BadResult(), "injected decode failure")):
        check(lambda bad=bad: executor.map(lambda i: bad if i else i, [0, 1]), message)
        check(lambda bad=bad: root_call(lambda: bad), message)
        provider = Provider()
        provider.extra = bad
        with patch("pyrpmd.potentials.make_potential", return_value=provider):
            check(lambda: executor.map(evaluate_task, [0]), message)

    check(lambda: executor.map(lambda _: make_task_potential({"provider": "free"}, _BadResult(1)), [0]),
          "injected decode failure")

    for other in ({"trajectory_groups": 1}, {"trajectory_groups": 0}, {"reuse_potentials": False},
                  {"trajectory_groups": 3, "bead_workers": 1, "scheduling": "dynamic"}):
        plan = dict(PARALLEL, **other) if rank == 1 else PARALLEL
        plan = dict(plan, trajectory_workers=plan["trajectory_groups"])
        check(lambda plan=plan: run_tasks(abs, [], plan), "MPI")

    gpu = {"backend": "mpi", "mode": "gpu", "trajectory_groups": 4,
           "devices": [1, 0] if rank == 1 else [0, 1], "trajectories_per_gpu": 2}
    check(lambda: run_tasks(abs, [], gpu), "MPI GPU")

    def broken_tasks():
        if rank == 2:
            raise ValueError("injected generator failure")
        yield 1

    check(lambda: executor.map(abs, broken_tasks()), "injected generator failure")
    check(lambda: executor.map(abs, [1] if rank else []), "same task")
    assert executor.map(abs, []) == ([] if rank == 0 else None)
    assert executor.map(abs, [-2, -3, -1]) == ([2, 3, 1] if rank == 0 else None)


def check_private_engine_beads():
    """Two bead workers with two communicating ranks apiece, no LAMMPS dependency."""
    class Engine:
        def __init__(self, spec, system):
            self.comm = spec["params"]["communicator"]

        def evaluate(self, q):
            assert len(q) > 0
            np.testing.assert_array_equal(q, self.comm.bcast(q, root=0))
            return PESResult(q[:, 0, 0].copy(), -q)

    def run(count):
        x = np.arange(count * 6, dtype=float).reshape(count, 2, 3)
        with task_potential({"provider": "lammps"}, SYSTEM) as potential:
            result = potential.evaluate(x)
            np.testing.assert_array_equal(result.energy, x[:, 0, 0])
            np.testing.assert_array_equal(result.forces, -x)

    with patch("pyrpmd.potentials.make_potential", side_effect=Engine):
        run_tasks(run, [1, 5, 2], {"backend": "mpi", "bead_workers": 2, "pes_ranks": 2})


def main():
    check_collective_failures()
    check_private_engine_beads()
    try:
        run_tasks(evaluate_task, [0.0], {"backend": "serial"})
    except ValueError as exc:
        assert "requires parallel.backend='mpi'" in str(exc), str(exc)
    else:
        raise AssertionError(
            "A local backend under multi-rank MPI would duplicate tasks"
        )
    results = run_tasks(evaluate_task, [0.0, 1.0, 2.0, 3.0, 4.0], PARALLEL)

    def check_results():
        np.testing.assert_allclose(results, 18 * np.arange(5.0) ** 2)

    root_call(check_results)
    reused = run_tasks(evaluate_reused_task, list(range(5)), PARALLEL)
    def check_reused():
        # Each group retains its first provider across all assigned tasks.
        assert [item[0] for item in reused] == [0] * 5
        np.testing.assert_allclose([item[1] for item in reused], 18*np.arange(5.)**2)
    root_call(check_reused)
    try:
        run_tasks(fail_reused_task, list(range(5)), PARALLEL)
    except RuntimeError as exc:
        assert "injected failure" in str(exc)
    else:
        raise AssertionError("cached MPI task failure was swallowed")
    # A fresh group must still communicate after cached-provider teardown.
    run_tasks(evaluate_reused_task, [1, 2, 3], PARALLEL)
    try:
        run_tasks(bad_initialization, [0, 1], PARALLEL)
    except RuntimeError as exc:
        assert "PES initialization failed" in str(exc), str(exc)
    else:
        raise AssertionError("MPI PES initialization failure was swallowed")
    routing = run_tasks(
        mock_gpu_route,
        range(4),
        {
            "backend": "mpi",
            "mode": "gpu",
            "trajectory_groups": 4,
            "bead_workers": 1,
            "devices": [0, 1],
            "trajectories_per_gpu": 2,
        },
    )
    root_call(
        lambda: np.testing.assert_array_equal(
            routing, ["cuda:0", "cuda:0", "cuda:1", "cuda:1"]
        )
    )
    directory = root_call(tempfile.mkdtemp, prefix="pyrpmd-mpi-test-")
    try:
        c = config()
        first = run_drpmd(c, SYSTEM, directory)
        assert first["trajectories"] == 5
        assert first["parent_thermal_steps"] == {"0": 10, "1": 8}
        assert first["counts"]["nonreactive"] == 5
        c["resume"] = True
        second = run_drpmd(c, SYSTEM, directory)
        assert first["records"] == second["records"]
        root_call(
            lambda: print(
                "MPI G=2 B=2: ordered tasks, collective failure, continuous parents and restart passed; MPI GPU node-local routing passed with a mock provider (no CUDA test)",
                flush=True,
            )
        )
    finally:
        root_call(shutil.rmtree, directory)


if __name__ == "__main__":
    main()
