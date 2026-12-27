"""Direct-collision RPMD with thermal or independently prepared initial states.

This module keeps the established import paths and process/MPI worker entry
points. Sampling, propagation, outcome classification, restart conventions and
analysis live in focused modules; the coordinator only allocates and dispatches
work. Persistence and factory hooks are passed explicitly into worker kernels.
The array layout is [bead, atom, xyz], with physical forces equal to -grad(V).

Collision assembly, centroid connectivity and flux estimators are adapted from
chen-yu-hao/RPMDrate, commit 9a44d6b378d8bf835d67e1b3b7f78b27bdc84a78,
rpmdrate/drpmd.py (MIT). Original RPMDrate copyright (c) 2012 Joshua W. Allen,
William H. Green and Yury V. Suleimanov; see THIRD_PARTY_NOTICES.md and LICENSE.
"""

from __future__ import annotations

import copy
import json
from functools import partial
from pathlib import Path

from pyrpmd.core.checkpoint import save_metadata_npz as _atomic_npz
from pyrpmd.engine.dynamics import Dynamics, State as State
from pyrpmd.core.io import jsonable, write_json
from pyrpmd.parallel.execution import stage_executor
from pyrpmd.parallel import execution_plan, make_task_potential, root_call, run_tasks as run_tasks
from pyrpmd.engine.trajectory_batch import map_trajectory_tasks, trajectory_batch_size
from pyrpmd.core.validation import checked_integer as _integer
from . import drpmd_analysis, drpmd_sampling, drpmd_trajectory
from .drpmd_records import (
    PARENT_KIND, ParentRecordLedger, load_parent_checkpoint, matches_parent_allocation,
)
from .drpmd_analysis import (
    RATE_AU_TO_CM3_S,
    _electronic_summary as _electronic_summary,
    _wilson as _wilson,
    summarize,
)
from .drpmd_classification import (
    ConnectivityClassifier,
    PilotConnectivityClassifier,
    _CONNECTIVITY_CLASSIFIER_METHODS as _CONNECTIVITY_CLASSIFIER_METHODS,
    _PILOT_CLASSIFIER_METHODS as _PILOT_CLASSIFIER_METHODS,
    _STATUSES as _STATUSES,
    _bond_components as _bond_components,
    _canonical_formula as _canonical_formula,
    _centroid_bonds as _centroid_bonds,
    _connectivity_pair_data as _connectivity_pair_data,
    _formula_counts as _formula_counts,
    _make_classifier,
    _normalize_label as _normalize_label,
    _original_classifier_methods as _original_classifier_methods,
    formula,
    resolve_pilot_outcomes,
)
from .drpmd_persistence import (
    _checkpoint_clock_matches as _checkpoint_clock_matches,
    _dependency_fingerprints as _dependency_fingerprints,
    _load_npz as _load_npz,
    _mapping_arrays as _mapping_arrays,
    _physics_hash,
    _restore_rng as _restore_rng,
    _rng_state as _rng_state,
)
from .drpmd_sampling import (
    KB,
    _field as _field,
    _positive,
    _rotation as _rotation,
    fragment_com,
    fragment_velocity,
    launch_collision,
    sample_collision,
    validate_fragments,
)

_jsonable = partial(jsonable, dataclasses="asdict", callables=False, to_dict="ignore")
_atomic_json = partial(
    write_json,
    sort_keys=True,
    ensure_ascii=True,
    trailing_newline=False,
    dataclasses="asdict",
    callables=False,
    to_dict="ignore",
)

__all__ = [
    "KB", "RATE_AU_TO_CM3_S", "ConnectivityClassifier", "PilotConnectivityClassifier",
    "formula", "fragment_com", "fragment_velocity", "launch_collision",
    "resolve_pilot_outcomes", "run_drpmd", "sample_collision", "summarize",
    "validate_fragments",
]


def resolve_parent_count(config, *, legacy=False):
    """Only independent draws and legacy thermal jobs use execution slots."""
    n = _integer(config["collision"]["trajectories"], "collision.trajectories")
    sampling = config.get("sampling", {})
    if "parents" in sampling:
        return min(n, _integer(sampling["parents"], "sampling.parents"))
    if legacy or config.get("initial_ensemble"):
        from pyrpmd.core.execution_plan import saved_parallel_options
        parallel = config.get("parallel", {})
        plan = execution_plan(saved_parallel_options(parallel) if legacy else parallel)
        slots = plan.trajectory_groups if plan.backend == "mpi" else plan.trajectory_workers
        return min(n, slots)
    return min(n, 2)


def _worker_services():
    return drpmd_sampling.WorkerServices(
        dynamics=Dynamics,
        potential=make_task_potential,
        classifier=_make_classifier,
        launch=launch_collision,
        trajectory=_trajectory,
        save_arrays=_atomic_npz,
    )


def _trajectory(
    dynamics, state, classifier, config, out, trajectory_id, parent_id,
    launch, physics_hash, resume, *, extend_unresolved=False,
):
    if config.get("nonadiabatic"):
        if extend_unresolved:
            raise ValueError("Controlled extension is not implemented for NRPMD mapping states")
        return _nrpmd_trajectory(
            dynamics, state, classifier, config, out, trajectory_id, parent_id,
            launch, physics_hash, resume,
        )
    return drpmd_trajectory._trajectory(
        dynamics, state, classifier, config, out, trajectory_id, parent_id,
        launch, physics_hash, resume, extend_unresolved=extend_unresolved,
        save_arrays=_atomic_npz, write_metadata=_atomic_json,
    )


def _nrpmd_trajectory(
    dynamics, state, classifier, config, out, trajectory_id, parent_id,
    launch, physics_hash, resume,
):
    return drpmd_trajectory._nrpmd_trajectory(
        dynamics, state, classifier, config, out, trajectory_id, parent_id,
        launch, physics_hash, resume,
        save_arrays=_atomic_npz, write_metadata=_atomic_json,
    )


def _production_dynamics(config, system, potential, parent_id):
    return drpmd_sampling._production_dynamics(
        config, system, potential, parent_id, _worker_services(),
    )


def _saved_collision(task, production, classifier):
    return drpmd_sampling._saved_collision(
        task, production, classifier, _worker_services(),
    )


def _collision_task(task):
    return drpmd_sampling._collision_task(task, _worker_services())


def _parent_task(task):
    return drpmd_sampling._parent_task(task, _worker_services())


def _initial_ensemble_task(task):
    return drpmd_sampling._initial_ensemble_task(task, _worker_services())


def _write_summary(results, config, system, output, expected):
    return drpmd_analysis._write_summary(
        results, config, system, output, expected, write_metadata=_atomic_json,
    )


def _prepare_output(output):
    out = Path(output)
    for directory in ("checkpoints", "states", "trajectories", "results"):
        (out / directory).mkdir(parents=True, exist_ok=True)
    return str(out.resolve())


def can_defer_static_collisions(config, plan, parents):
    """The initialized provider must also confirm frame independence."""
    return (plan.trajectory_workers > parents and config["collision"]["trajectories"] > parents
            and plan.mode == "serial" and plan.pes_ranks == 1 and plan.reuse_potentials
            and not config.get("nonadiabatic") and not (config.get("outcomes") or {}).get("factory"))


def _deferred_collision_tasks(parent_tasks, sampled):
    complete = {record["trajectory_id"] for parent in sampled for record in parent["records"]}
    reusable = {parent["parent_id"] for parent in sampled if parent.get("reuse_collision_pes")}
    pending = []
    for task in parent_tasks:
        # A queued collision needs only its own ID, not the entire parent allocation.
        shared = task.copy()
        ids = shared.pop("trajectory_ids")
        shared["reuse_collision_pes"] = task["parent_id"] in reusable
        pending.extend(dict(shared, trajectory_id=i) for i in ids if i not in complete)
    return pending


def _write_dynamic_summary(sampled, collisions, config, system, output, expected):
    by_parent = {parent["parent_id"]: parent for parent in sampled}
    for record in collisions:
        by_parent[record["parent_id"]]["records"].append(record)
    # The coordinator alone updates ledgers after all child writers have
    # stopped. Before this point, completed trajectory files remain sufficient
    # for recovery even if a queue or the job is interrupted.
    for parent in sampled:
        parent["records"].sort(key=lambda record: record["trajectory_id"])
        path = Path(output) / "checkpoints" / f"parent-{parent['parent_id']:06d}.npz"
        meta, arrays = load_parent_checkpoint(path)
        actual_ids = [record["trajectory_id"] for record in parent["records"]]
        if (meta.get("parent_id") != parent["parent_id"]
                or not matches_parent_allocation(meta, actual_ids)):
            raise RuntimeError("Dynamic collision ledger has missing or duplicate global IDs")
        ledger = ParentRecordLedger(path)
        ledger.replace(parent["records"])
        meta.pop("records", None)
        meta.pop("trajectory_ids", None)
        meta.update(format=PARENT_KIND, trajectory_start=actual_ids[0],
                    trajectory_count=len(actual_ids),
                    record_count=ledger.count, record_digest=ledger.digest)
        _atomic_npz(path, meta, **arrays)
    return _write_summary(sampled, config, system, output, expected)


def run_drpmd(config, system, output, executor=None):
    """Run N collisions from thermal parents or independent selected states.

    Each parent gets N//n collisions plus one for the first N%n parents. A parent
    equilibrates once, advances by interval_steps before every child, and is
    never overwritten by the departing collision trajectory. All ranks call this
    function in MPI mode; its final summary is broadcast to all ranks.
    """
    from . import validate_bond_constraint_workflow
    validate_bond_constraint_workflow(system, "drpmd")
    from .sampling import validate_andersen_schedule
    validate_andersen_schedule(config, "drpmd")
    boundary = system if isinstance(system, dict) else system.to_dict()
    from ..core.geometry import validate_cell_pbc
    _, pbc = validate_cell_pbc(boundary.get("cell"), getattr(system, "pbc", boundary.get("pbc")))
    if pbc.any() or boundary.get("fixed_atoms"):
        raise ValueError("Gas-phase dRPMD does not support periodic/fixed-atom systems; use a surface workflow")
    config = copy.deepcopy(config)
    batch_size = trajectory_batch_size(config)
    state_selected = bool(config.get("initial_ensemble"))
    if state_selected:
        if config.get("nonadiabatic"):
            raise ValueError("State-selected nuclear ensembles currently require a single adiabatic PES")
        if config["collision"].get("sampling") != "fixed_energy":
            raise ValueError("State-selected scattering requires collision.sampling='fixed_energy'")
        _positive(config["collision"].get("energy_au"), "collision.energy_au")
        from pyrpmd.engine.initial_states import prepare_initial_ensemble
        prepare_initial_ensemble(config["initial_ensemble"], system, config["beads"], config["beta"])
    if ("nonadiabatic" in config
            or config.get("potential", {}).get("provider", config.get("potential", {}).get("type")) == "diabatic_python"):
        from pyrpmd.config.input import validate_nonadiabatic
        config.setdefault("task", "drpmd")
        validate_nonadiabatic(config, system=system)
        if set(config.get("outcomes", {}).get("channels", {})) & {"total_reaction", "nonreactive"}:
            raise ValueError("NRPMD product channel names total_reaction and nonreactive are reserved")
    config["outcomes"] = resolve_pilot_outcomes(
        system,
        config.get("outcomes"),
        separation_au=config["system"]["separation_au"],
        preset=config.get("preset", "pilot"),
    )
    n = _integer(config["collision"]["trajectories"], "collision.trajectories")
    _positive(config["collision"]["bmax_au"], "collision.bmax_au")
    if config["collision"].get("impact_sampling", "uniform_area") != "uniform_area":
        raise ValueError("Only uniform-area impact sampling is implemented")
    plan = execution_plan(config.get("parallel"))
    saved = Path(output) / "input/resolved.json"
    if (not state_selected and "parents" not in config.get("sampling", {})
            and config.get("resume", config.get("_resume", False)) and saved.is_file()):
        # An interrupted legacy run may have checkpointed only some chains.
        parents = resolve_parent_count(json.loads(saved.read_text()), legacy=True)
    else:
        parents = resolve_parent_count(config)
    physics_hash = root_call(_physics_hash, config, system, parents)
    directory = root_call(_prepare_output, output)
    tasks, start = [], 0
    for parent_id in range(parents):
        count = n // parents + (parent_id < n % parents)
        tasks.append(
            {
                "config": config,
                "system": system,
                "output": directory,
                "parent_id": parent_id,
                "trajectory_ids": list(range(start, start + count)),
                "physics_hash": physics_hash,
            }
        )
        start += count
    worker = _initial_ensemble_task if state_selected else _parent_task
    # Independent selected states already sample and propagate in one task;
    # only thermal parents need a separate collision queue after sampling.
    split_collisions = plan.scheduling == "dynamic" or batch_size > 1
    defer = None
    if not state_selected:
        if split_collisions:
            defer = "sample_only"
        elif can_defer_static_collisions(config, plan, parents):
            defer = "defer_if_independent"
    if defer:
        for task in tasks:
            task[defer] = True
    work = ([dict(task, trajectory_ids=[trajectory_id])
             for task in tasks for trajectory_id in task["trajectory_ids"]]
            if split_collisions and state_selected else tasks)
    with stage_executor(config.get("parallel", {}), executor) as stages:
        results = map_trajectory_tasks(worker, work, config, stages)
        if defer:
            collisions = root_call(_deferred_collision_tasks, tasks, results)
            if collisions:
                records = map_trajectory_tasks(_collision_task, collisions, config, stages)
                return root_call(_write_dynamic_summary, results, records, config, system, directory, n)
    return root_call(_write_summary, results, config, system, directory, n)
