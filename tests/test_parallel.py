import unittest
from unittest.mock import patch

import numpy as np
import pytest

from pyrpmd.parallel import execution_plan, run_tasks, ProcessBeadPotential
from pyrpmd.parallel.execution import _context, make_task_potential
from pyrpmd.potentials import HarmonicPotential


def square(x):
    return x * x


def _gpu_device_for_task(task):
    """Exercise real spawn placement without requiring CUDA or a model."""
    class Provider:
        def __init__(self, device):
            self.metadata = {"execution_device": device}

    with patch("pyrpmd.potentials.make_potential",
               side_effect=lambda spec, system: Provider(spec["device"])):
        potential = make_task_potential({"provider": "torch"}, None)
        return task, potential.metadata["execution_device"]


@pytest.mark.parametrize("devices,per_gpu,task_count,expected", [
    ([0, 2], 2, 2, [0, 2]),
    ([0, 2, 5], 2, 4, [0, 2, 5, 0]),
    ([0, 2], 3, 5, [0, 2, 0, 2, 0]),
    ([0, 2, 5], 1, 2, [0, 2]),
    ([5], 3, 2, [5, 5]),
    ([2, 5], 2, 1, [2]),
    # Full slots retain their established contiguous-per-card ordering.
    ([0, 2], 2, 4, [0, 0, 2, 2]),
    ([0, 2], 2, 9, [0, 0, 2, 2, 0, 0, 2, 2, 0]),
])
def test_gpu_tasks_spread_underfilled_slots_and_keep_full_layout(
        devices, per_gpu, task_count, expected):
    result = run_tasks(_gpu_device_for_task, range(task_count), {
        "backend": "process", "mode": "gpu", "devices": devices,
        "trajectories_per_gpu": per_gpu,
    })
    assert result == list(enumerate(f"cuda:{device}" for device in expected))


def test_mpi_gpu_slots_keep_node_local_contiguous_layout():
    plan = execution_plan({"backend": "mpi", "mode": "gpu", "devices": [0, 2],
                           "trajectories_per_gpu": 3, "trajectory_groups": 6})
    result = []
    for slot in range(6):
        with _context(plan, slot):
            result.append(_gpu_device_for_task(slot)[1])
    assert result == ["cuda:0"] * 3 + ["cuda:2"] * 3


@pytest.mark.parametrize("provider", ["cabi", "native"])
def test_gpu_cabi_routes_scheduler_device_into_nested_params(provider):
    plan = execution_plan({"mode": "gpu", "devices": [2], "trajectories_per_gpu": 2})
    seen = []

    class Provider:
        def __init__(self, spec):
            seen.append(spec)
            self.metadata = {"execution_device": spec["params"]["device"]}

    with patch("pyrpmd.potentials.make_potential",
               side_effect=lambda spec, system: Provider(spec)):
        with _context(plan, 1):
            potential = make_task_potential({
                "provider": provider,
                "library": "libpyrpmd_onnx.so",
                "params": {"model": "model.onnx", "device": "cpu"},
            }, None)

    assert potential.metadata["execution_device"] == "cuda:2"
    assert seen[0]["params"]["device"] == "cuda:2"


class ParallelTests(unittest.TestCase):
    def test_spawn_tasks_order(self):
        self.assertEqual(
            run_tasks(
                square, range(7), {"backend": "process", "trajectory_workers": 3}
            ),
            [x * x for x in range(7)],
        )

    def test_persistent_bead_chunks_match_serial(self):
        q = np.random.default_rng(7).normal(size=(5, 2, 3))
        HarmonicPotential(k=0.3).evaluate(q)
        p = ProcessBeadPotential({"provider": "harmonic", "k": 0.3}, None, 3)
        try:
            for x in (q, q + 1):
                result = p.evaluate(x)
                reference = HarmonicPotential(k=0.3).evaluate(x)
                np.testing.assert_allclose(result.energy, reference.energy)
                np.testing.assert_allclose(result.forces, reference.forces)
        finally:
            p.close()
        with self.assertRaises(RuntimeError):
            p.evaluate(q)

    def test_gpu_one_and_multiple_trajectories_per_card(self):
        for per_card in (1, 3):
            plan = execution_plan(
                {"mode": "gpu", "devices": [0, 2], "trajectories_per_gpu": per_card}
            )
            self.assertEqual(plan.trajectory_workers, 2 * per_card)
            devices = []

            class Provider:
                def __init__(self, device):
                    self.metadata = {"execution_device": device}

            def factory(spec, system, devices=devices):
                devices.append(spec["device"])
                return Provider(spec["device"])

            with patch("pyrpmd.potentials.make_potential", side_effect=factory):
                for slot in range(2 * per_card):
                    with _context(plan, slot):
                        make_task_potential(
                            {"provider": "torch", "model": "test"}, None
                        )
            self.assertEqual(devices, ["cuda:0"] * per_card + ["cuda:2"] * per_card)

    def test_periodic_ase_virial_survives_bead_processes(self):
        try:
            from ase.calculators.lj import LennardJones
        except ImportError:
            self.skipTest("optional ASE runtime not installed")
        from pyrpmd.potentials.optional import ASEPotential
        from pyrpmd.system import System

        system = System(("H", "D"), np.array([1837.0, 3671.0]),
                        np.array([[0.0, 0.0, 0.0], [2.2, 0.3, 0.0]]),
                        cell=np.diag([10.0, 11.0, 12.0]), pbc=[True, True, False])
        serial = ASEPotential(system.symbols, LennardJones(rc=2.5),
                              cell=system.cell, pbc=system.pbc)
        parallel = ProcessBeadPotential(
            {"provider": "ase", "factory": "ase.calculators.lj:LennardJones",
             "params": {"rc": 2.5}}, system, 3)
        q = np.repeat(system.geometry[None], 5, axis=0)
        q[:, 1, 0] += np.arange(5) * 0.02
        q[3, 0] += system.cell[0]
        try:
            reference, result = serial.evaluate(q), parallel.evaluate(q)
            for field in ("energy", "forces", "virial"):
                np.testing.assert_allclose(getattr(result, field), getattr(reference, field),
                                           rtol=1e-13, atol=1e-13)
        finally:
            serial.close()
            parallel.close()

    def test_inconsistent_chunk_virials_rejected(self):
        from pyrpmd.parallel.execution import _combine
        from pyrpmd.potentials import PESResult, PotentialError

        a = PESResult(np.zeros(1), np.zeros((1, 1, 3)), virial=np.zeros((1, 3, 3)))
        b = PESResult(np.zeros(1), np.zeros((1, 1, 3)))
        with self.assertRaisesRegex(PotentialError, "virial availability"):
            _combine([a, b])

    def test_gpu_does_not_accept_cpu_provider(self):
        plan = execution_plan({"mode": "gpu", "devices": [0]})
        with _context(plan, 0):
            with self.assertRaises(ValueError):
                make_task_potential({"provider": "free"}, None)

    def test_unsupported_resource_topology_rejected(self):
        for config in (
            {"pes_ranks": 2},
            {"coordinator_ranks": 1},
            {"mode": "gpu", "bead_workers": 2},
            {"devices": [0, 0], "mode": "gpu"},
        ):
            with self.assertRaises(ValueError):
                execution_plan(config)


@pytest.mark.parametrize("key", ["workers", "trajectory_groups", "trajectory_workers"])
def test_worker_aliases_agree_between_direct_and_input_plans(key):
    from pyrpmd.config.input_runtime import resolve_parallel
    options = {key: 3}
    direct = execution_plan(options)
    resolved = resolve_parallel({"parallel": options}, {})
    assert direct == execution_plan(resolved)
    assert direct.backend == "process" and direct.trajectory_groups == direct.trajectory_workers == 3


@pytest.mark.parametrize("options", [
    {"workers": 3, "trajectory_groups": 2},
    {"trajectory_workers": 2, "workers": 3},
    {"trajectory_workers": 3, "trajectory_groups": 2},
    {"workers": True, "trajectory_workers": 1},
    {"bead_workers": "4"},
    {"trajectory_groups": None},
    {"threads_per_rank": 2**31},
    {"mode": "gpu", "devices": [0, "cuda:00"]},
    {"mode": "gpu", "devices": 1.5},
    {"mode": "gpu", "devices": [0, 1], "trajectory_groups": 1},
])
def test_bad_parallel_layouts_fail_before_dispatch(options):
    from pyrpmd.config.input_runtime import resolve_parallel
    from pyrpmd.input import InputError
    with pytest.raises(ValueError):
        execution_plan(options)
    with pytest.raises(InputError):
        resolve_parallel({"parallel": options}, {})


def test_gpu_plan_counts_all_slots_and_preserves_explicit_placement():
    from pyrpmd.config.input_runtime import resolve_parallel
    options = {"mode": "gpu", "devices": [1, 3], "trajectories_per_gpu": 2}
    plan = execution_plan(options)
    assert plan.trajectory_workers == plan.trajectory_groups == 4
    assert plan == execution_plan(resolve_parallel({"parallel": options}, {"device": "cuda:5"}))
    assert execution_plan(resolve_parallel({}, {"device": "cuda:5"})).devices == ("cuda:5",)
    provider = {"provider": "native", "params": {"device": "cuda:2"}}
    gpu = resolve_parallel({"parallel": {"mode": "gpu"}}, provider)
    assert execution_plan(gpu).devices == ("cuda:2",)


def test_workers_override_drops_old_count_aliases():
    from pyrpmd.input import JobSpec
    from test_input_cli import small_collision
    cfg = dict(small_collision(), parallel={"workers": 2, "trajectory_groups": 2})
    spec = JobSpec.from_mapping(cfg).with_overrides(workers=3)
    parallel = spec.resolve()[0]["parallel"]
    assert execution_plan(parallel).trajectory_workers == 3
    assert "workers" not in parallel


@pytest.mark.parametrize("backend", ["gpu", "bead"])
def test_workers_override_preserves_legacy_pes_backend(backend):
    from pyrpmd.input import InputError, JobSpec
    from test_input_cli import small_collision

    cfg = small_collision()
    cfg["parallel"] = {"backend": backend, "workers": 2, "trajectory_groups": 2}
    if backend == "gpu":
        cfg["potential"] = {"provider": "cabi", "library": "libdummy.so"}
        cfg["parallel"].update(devices=[1, 2], trajectories_per_gpu=2)
    spec = JobSpec.from_mapping(cfg)
    plan = execution_plan(spec.with_overrides(workers=4).resolve()[0]["parallel"])
    assert (plan.backend, plan.mode, plan.trajectory_workers) == ("process", backend, 4)
    if backend == "gpu":
        assert plan.devices == ("cuda:1", "cuda:2")
        with pytest.raises(InputError, match="trajectories_per_gpu"):
            spec.with_overrides(workers=3).resolve()


if __name__ == "__main__":
    unittest.main()
