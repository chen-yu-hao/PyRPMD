"""Shared hook specification for distributed metadynamics workflows."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from ..cv.bias import CompositeBias
from ..potentials import make_potential
from ._distributed_walkers import DistributedWalkerSpec
from .common import _fingerprint, write_json
from ._meta_config import resolve_metadynamics, resolve_walls, validate_shared
from ._meta_shared_core import ASYNC_KIND, MPI_KIND, _analyze, _bias
from .sampling import checkpoint_cv_config


def _meta_fingerprint(config, system, mode, **extra):
    return _fingerprint(
        checkpoint_cv_config(config),
        system,
        {"shared_metadynamics": 2, "walkers_mode": mode, **extra},
    )


def _new_meta_bias(cv, config, options, payload=None):
    if config.get("metadynamics", {}).get("walkers_mode") == "async-files":
        from ..sampling.shared_metadynamics import AsynchronousMetadynamicsBias

        return AsynchronousMetadynamicsBias(
            cv,
            options["sigma"],
            options["height"],
            config["beta"],
            walkers=config["sampling"]["replicas"],
            mode=options["mode"],
            bias_factor=options["bias_factor"],
            records=payload,
        )
    return _bias(cv, config, options, payload)


def _meta_active_bias(bias, walls, elapsed, options, config):
    if elapsed >= options["neq"] or config["metadynamics"].get("walls_during_equilibration", True):
        return CompositeBias(bias, walls)
    return bias


def _validate_meta_mpi_bias(bias, options, walkers, elapsed, dt):
    production = max(0, elapsed - options["neq"])
    if bias.hill_count != walkers * (production // options["pace"]):
        raise ValueError("MPI shared metadynamics history disagrees with clock")
    for event, hill in enumerate(bias.hills):
        expected_step = options["neq"] + (event // walkers + 1) * options["pace"]
        if hill["step"] != expected_step or not np.isclose(
            hill["time"], expected_step * dt, rtol=1e-10, atol=1e-12
        ):
            raise ValueError("MPI shared metadynamics hill clock disagrees with schedule")


def _analyze_meta_async(
    config, system, output, cv, options, streams, records, clock0, log_dir, *, return_data
):
    bias = _new_meta_bias(cv, config, options, records)
    samples = np.stack([np.asarray(stream["samples"]) for stream in streams], axis=1)
    sampled_bias = np.stack([np.asarray(stream["sample_bias"]) for stream in streams], axis=1)
    configurations = []
    if options["store_configurations"]:
        configurations = np.stack([np.asarray(stream["configurations"]) for stream in streams], axis=1)
    ensemble = {
        "states": [],
        "rng": [],
        "bias": bias,
        "elapsed": min(stream["elapsed"] for stream in streams),
        "samples": list(samples),
        "sample_steps": list(clock0),
        "sample_bias": list(sampled_bias),
        "configurations": list(configurations),
    }
    result = _analyze(config, system, output, cv, options, ensemble, return_data)
    summary = result["summary"] if return_data else result
    summary["walkers_mode"] = "async-files"
    summary["status"] = (
        "finite_time_async_bias_estimate"
        if all(stream["elapsed"] == options["neq"] + options["nprod"] for stream in streams)
        else "partial_async_bias_estimate"
    )
    summary["files"]["checkpoints"] = [stream["checkpoint"] for stream in streams]
    summary["files"]["logs"] = str(log_dir)
    summary["warnings"] = [
        warning for warning in summary["warnings"] if "same pre-deposition bias" not in warning
    ]
    summary["warnings"].append(
        "Asynchronous hills retain the bias visible to their writer at publication; merged histories are eventually consistent, not trajectory-wise identical to mpi-sync."
    )
    write_json(Path(output) / "summary.json", summary)
    return result


def _analyze_meta_mpi(
    config, system, output, cv, options, bias, elapsed, saved, checkpoint, *, return_data, reanalyze=False
):
    ensemble = {
        "states": [],
        "rng": [],
        "bias": bias,
        "elapsed": elapsed,
        "samples": saved["samples"],
        "sample_steps": saved["sample_steps"],
        "sample_bias": saved["sample_bias"],
        "configurations": saved["configurations"],
    }
    result = _analyze(config, system, output, cv, options, ensemble, return_data)
    summary = result["summary"] if return_data else result
    summary["walkers_mode"] = "mpi-sync"
    summary["files"]["checkpoint"] = str(checkpoint)
    if not reanalyze:
        summary["warnings"].append(
            "MPI ranks commit every deposition from one rank-ordered allgather; this is the serial shared-batch algorithm."
        )
    write_json(Path(output) / "summary.json", summary)
    return result


META_WALKER_SPEC = DistributedWalkerSpec(
    method="metadynamics",
    mpi_kind=MPI_KIND,
    async_kind=ASYNC_KIND,
    seed_tag=2267,
    mpi_checkpoint_name="shared_metadynamics_mpi.npz",
    async_checkpoint_prefix="shared_metadynamics_async",
    async_label="asynchronous metadynamics",
    mpi_label="MPI shared metadynamics",
    mpi_error_prefix="MPI walker step failed",
    resolve_fn=resolve_metadynamics,
    validate_shared_fn=validate_shared,
    shared_fingerprint_fn=_meta_fingerprint,
    make_provider_fn=lambda config, system: make_potential(config["potential"], system),
    new_bias_fn=_new_meta_bias,
    bias_state_field="records",
    serialize_bias_fn=lambda bias: bias.records,
    bias_records_from_state_fn=lambda payload: payload,
    mpi_deposit_fn=lambda bias, values, step, time: bias.deposit_walkers(values, step=step, time=time),
    mpi_failure_bias_state_fn=lambda bias: {"hill_count": bias.hill_count},
    validate_mpi_bias_fn=_validate_meta_mpi_bias,
    analyze_async_fn=_analyze_meta_async,
    analyze_mpi_fn=_analyze_meta_mpi,
    pass_fixed_atoms_to_dynamics=True,
    store_energies=False,
    store_configurations=True,
    use_sampler=False,
    walls_factory=resolve_walls,
    active_bias_fn=_meta_active_bias,
    mpi_rollback_bias_fn=lambda bias, count: bias.truncate_history(count),
    mpi_bias_count_fn=lambda bias: bias.hill_count,
    record_python_step=False,
    async_mpi_label="an MPI launch",
)
