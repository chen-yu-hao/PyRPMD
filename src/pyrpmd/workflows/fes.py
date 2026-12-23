"""Independent umbrella trajectories and 1D/2D/3D MBAR reconstruction."""
from __future__ import annotations


from ..analysis.fes import reconstruct_fes  # noqa: F401
from ..core.trajectory import TrajectoryStream, read_fes_sample_history  # noqa: F401
from ..cv.cv import make_cvs  # noqa: F401
from ..parallel import root_call, task_potential  # noqa: F401
from .common import (  # noqa: F401
    _dimension,
    _fingerprint,
    checked_integer,
    fingerprint_matches,
    jsonable,
    write_json,
)
from .sampling import fes_sampler, validate_andersen_schedule
from ._umbrella_core import (  # noqa: F401
    _SAMPLE_STREAM_FORMAT,
    _analysis_ranges,
    _analyze_streams,
    _atomic_npz,
    _centroid_accumulator,
    _flux_coordinate,
    _make_tasks,
    _production_budget,
    _read_continuation,
    _read_window_checkpoint,
    _sample_schema,  # noqa: F401
    _reanalyze_fixed_windows,
    _sample_fixed_umbrellas,
    _sample_window,
    _validate_umbrella_sampling,
    _window_checkpoint,
    _window_fingerprint,
    _window_identity,
    _write_fes,
    _write_window_plan,
    resolve_umbrellas,
    resolve_window_plan,
    separate_reactants_to_xi,
    steer_to_center,
    validate_fes_request,
)


def validate_fes_checkpoints(config, system, checkpoint_output, *, production_steps=None):
    """Authenticate every expected independent stream without running a PES.

    The extension coordinator supplies the latest authorized total production
    budget, checks its own completed-generation lower bound, and acquires the
    run lock before calling this read-only preflight. Missing, corrupt, foreign
    or over-budget streams fail before that coordinator authorizes new work.
    """
    from . import validate_bond_constraint_workflow
    validate_bond_constraint_workflow(system, "fes")
    validate_andersen_schedule(config, "fes")
    fes_sampler(config)
    if config.get("replica_exchange"):
        from .replica_exchange import exchange_options
        if exchange_options(config, system)["enabled"]:
            raise ValueError("production extension requires independent fixed windows")
    if config.get("adaptive_umbrella"):
        from .adaptive_umbrella import adaptive_options
        if adaptive_options(config)["enabled"]:
            raise ValueError("production extension requires independent fixed windows")
    target = _production_budget(config, production_steps)
    cv, tasks = _make_tasks(config, system, checkpoint_output, production_steps=target)
    streams = []
    for task in tasks:
        checkpoint = _window_checkpoint(task)
        if not checkpoint.is_file():
            raise ValueError(f"missing umbrella checkpoint: {checkpoint}")
        saved = _read_window_checkpoint(task, cv, production_steps=target)
        streams.append({"window": task["window"], "replica": task["replica"],
                        "elapsed": saved["elapsed"], "samples": saved["samples"],
                        "checkpoint": str(checkpoint.resolve())})
    return streams




def sample_umbrellas(config, system, output, executor=None, *, production_steps=None,
                     checkpoint_output=None, _postprocess=None, replicas=None,
                     _floor_production_to_pilot=False):
    """Sample independent umbrella streams without reconstructing a FES."""
    _validate_umbrella_sampling(config, system)
    if config.get("replica_exchange"):
        from .replica_exchange import exchange_options
        if exchange_options(config, system)["enabled"]:
            raise ValueError("sample_umbrellas requires independent windows; use run_fes for REUS")
    if config.get("adaptive_umbrella"):
        from .adaptive_umbrella import adaptive_options, sample_adaptive_umbrellas
        if adaptive_options(config)["enabled"]:
            if production_steps is not None or checkpoint_output is not None or replicas is not None:
                raise ValueError("production extension requires independent fixed windows")
            return sample_adaptive_umbrellas(
                config, system, output, executor=executor,
                floor_production_to_pilot=_floor_production_to_pilot,
            )
    return _sample_fixed_umbrellas(
        config, system, output, executor=executor, production_steps=production_steps,
        checkpoint_output=checkpoint_output, _postprocess=_postprocess, replicas=replicas,
    )


def run_fes(config, system, output, executor=None, return_data=False, *, _postprocess=None,
            production_steps=None, checkpoint_output=None):
    """Compose umbrella sampling with the generic MBAR FES analysis."""
    if config.get("replica_exchange"):
        _validate_umbrella_sampling(config, system)
        from .replica_exchange import exchange_options, run_replica_exchange_fes
        if exchange_options(config, system)["enabled"]:
            if production_steps is not None or checkpoint_output is not None:
                raise ValueError("production extension requires independent fixed windows")
            return run_replica_exchange_fes(config, system, output, executor=executor,
                                            return_data=return_data)
    sampled = sample_umbrellas(
        config, system, output, executor=executor, production_steps=production_steps,
        checkpoint_output=checkpoint_output, _postprocess=_postprocess,
    )
    return root_call(
        _analyze_streams, sampled["streams"], sampled["sampling_config"], system,
        sampled["output"], return_data, sampled["postprocess"],
    )


def reanalyze_fes(config, system, output, return_data=False, *, _postprocess=None):
    """Reconstruct with new bins/bootstrap settings without propagating PESs."""
    if config.get("replica_exchange"):
        from .replica_exchange import exchange_options, reanalyze_replica_exchange_fes
        if exchange_options(config, system)["enabled"]:
            return reanalyze_replica_exchange_fes(config, system, output, return_data=return_data)
    if config.get("adaptive_umbrella"):
        from .adaptive_umbrella import adaptive_options, reanalyze_adaptive_fes
        if adaptive_options(config)["enabled"]:
            return reanalyze_adaptive_fes(config, system, output, return_data=return_data)
    return _reanalyze_fixed_windows(config, system, output, return_data=return_data, _postprocess=_postprocess)
