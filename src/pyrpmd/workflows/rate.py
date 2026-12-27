"""Bennett--Chandler bimolecular RPMD rate with explicit sampling measures.

The RPMDrate/Caracal flux-metric PMF and paired-child estimator are used,
with a newly implemented centroid Cayley-RATTLE constrained parent sampler.
The rate is k_RPMD = k_QTST * kappa; kappa is always measured, never guessed.
Reference implementations are MIT licensed; see THIRD_PARTY_NOTICES.md.
The implementation is divided into geometry, options, recrossing, PMF and
analysis modules. Explicit re-exports preserve the established Python API.
"""

from __future__ import annotations

import copy
from pathlib import Path

from ..config.input import rate_pmf_options, rate_pmf_stage
from ..parallel.execution import stage_executor
from ..parallel import root_call, run_tasks
from .fes import sample_umbrellas
from .rate_analysis import _aggregate
from ..core.checkpoint import atomic_savez as _atomic_npz  # noqa: F401
from ..core.io import fingerprint as _fingerprint  # noqa: F401
from ..core.validation import checked_integer as checked_integer
from .rate_constraints import (
    _normal as _normal,
    constrained_step as constrained_step,
    project_momenta as project_momenta,
    project_positions as project_positions,
    rate_coordinate as rate_coordinate,
)
from .rate_options import (
    _pmf_method as _pmf_method,
    _recrossing_dynamics as _recrossing_dynamics,
    _recrossing_options,
    _recrossing_spec as _recrossing_spec,
)
from .rate_pmf import (
    FLUX_MEASURE as FLUX_MEASURE,
    _check_pmf_domain as _check_pmf_domain,
    _histogram_endpoint_support as _histogram_endpoint_support,
    _pmf_and_parent_tasks,
    _prepare,
    _save_pmf_arrays as _save_pmf_arrays,
    _ui_rate_pmf as _ui_rate_pmf,
)
from .rate_recrossing import _child_task, _child_tasks, _dispatch_children, _dispatch_parents, _parent_task
from .sampling import validate_andersen_schedule


def _record_sampling_failure(output, directory, sampler, error):
    """Mark the rate PMF incomplete when any biased history failed."""
    from ..core.io import write_report_json
    from .biased_sampling import history_failures

    failures = history_failures(directory)
    if not failures:
        return []
    write_report_json(Path(output) / "rate_pmf.json", {
        "schema_version": 2,
        "sampler": sampler,
        "ready": False,
        "status": "sampling_incomplete",
        "failure_reason": "biased_history_failed",
        "curve_role": None,
        "free_energy_barrier_hartree": None,
        "k_qtst_au": None,
        "k_qtst_cm3_s": None,
        "error": {"type": type(error).__name__, "message": str(error)},
        "failed_histories": failures,
        "partial_history_policy": (
            "A failed history makes the method incomplete. Completed histories "
            "are not selected or combined into a PMF unless a formally specified, "
            "unbiased restart/replacement protocol exists."
        ),
        "warnings": [
            "One or more biased histories failed; inspect each failure record "
            "(state, minimum pair distance, CV, bias state, propagation counters, checkpoint).",
        ],
    })
    return failures


from .rate_analysis import _parent_propagation  # noqa: F401


def run_rate(config, system, output, executor=None):
    if config.get("rate", {}).get("auto"):
        from .auto_rate import run_auto_rate

        return run_auto_rate(config, system, output, executor=executor)
    with stage_executor(config.get("parallel", {}), executor) as stages:
        return _run_rate(config, system, output, stages, executor)


def _run_rate(config, system, output, executor, analysis_executor):
    from ..config.input_subspace import normalize_rate_subspace
    from .rate_subspace import finish_rate
    from . import validate_bond_constraint_workflow

    config = copy.deepcopy(config)
    normalize_rate_subspace(config)
    validate_bond_constraint_workflow(system, "rate")
    validate_andersen_schedule(config, "rate")
    if any(system.pbc) or system.fixed_atoms:
        raise ValueError("Gas-phase run_rate does not support periodic/fixed-atom systems; use surface_rate")
    config, system = root_call(_prepare, config, system, str(output), True)
    options = _recrossing_options(config)
    pmf_options = rate_pmf_options(config)
    stage = rate_pmf_stage(config, system)
    sampling_config = stage if stage is not None else config
    if config.get("output", {}).get("centroid_path") and sampling_config is not config:
        # Analysis-only switch (excluded from stream fingerprints): accumulate
        # aligned ring-polymer centroid moments in every umbrella window.
        sampling_config = copy.deepcopy(sampling_config)
        sampling_config.setdefault("output", {})["centroid_path"] = True
    if stage is not None:
        from ..core.io import write_json
        root_call(write_json, Path(output) / "input" / "pmf-resolved.json", sampling_config)
    sampled = None
    if pmf_options["source"] is None:
        sampler = pmf_options.get("sampler", "umbrella")
        directory = Path(output) / ("umbrella" if sampler == "umbrella" else "pmf")
        try:
            if sampler == "umbrella":
                sampled = sample_umbrellas(sampling_config, system, directory,
                                           executor=executor)
            else:
                from ..analysis.fes_result import FESResult
                from .metadynamics import run_metadynamics
                from .opes import run_opes

                worker = {"metadynamics": run_metadynamics, "opes": run_opes}[sampler]
                sampled = worker(sampling_config, system, directory,
                                 executor=analysis_executor, return_data=True)
                sampled["rate_surface"] = root_call(FESResult.read, directory)
        except Exception as error:
            failures = root_call(_record_sampling_failure, str(output), str(directory),
                                 sampler, error)
            if failures:
                raise RuntimeError(
                    f"{sampler} PMF sampling is incomplete: {len(failures)} history/histories "
                    f"failed ({type(error).__name__}: {error}). Completed histories are not "
                    f"combined into a PMF and no rate is reported. See "
                    f"{Path(output) / 'rate_pmf.json'} and {directory / 'failures'}."
                ) from error
            raise
    pmf, parent_tasks = root_call(
        _pmf_and_parent_tasks, sampled, config, system, str(output), options, analysis_executor
    )

    def dispatch(function, tasks):
        return (
            executor.map(function, tasks)
            if executor is not None
            else run_tasks(function, tasks, config.get("parallel", {}))
        )

    children = []
    if parent_tasks:
        parents = _dispatch_parents(parent_tasks, config, dispatch, parent_task=_parent_task)
        # Keep parent counters separate from child recrossing counters.
        pmf["propagation_parents"] = root_call(_parent_propagation, parents)
        tasks = root_call(_child_tasks, parents, config, system, str(output), options, pmf)
        children = _dispatch_children(tasks, config, dispatch, child_task=_child_task)
    result = root_call(_aggregate, children, pmf, config, str(output), options)
    return root_call(finish_rate, config, str(output), result)


prepare_rate_pmf = _prepare
recrossing_options = _recrossing_options
