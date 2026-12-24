"""Distributed OPES workflow helpers and hook specification."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from ..analysis.fes_result import FESResult, write_fes_result
from ..parallel import make_task_potential
from ..sampling.opes import SharedOPESBias
from ._distributed_walkers import DistributedWalkerSpec
from .common import _fingerprint
from ._opes_config import _distributed_fes_sampler as fes_sampler, _validate_shared_options, resolve_opes
from .sampling import checkpoint_cv_config

MPI_KIND = "PyRPMD.shared-opes.mpi.v1"
ASYNC_KIND = "PyRPMD.shared-opes.async-walker.v1"


def _mode(config):
    return config.get("opes", {}).get("walkers_mode", "serial")


def _new_shared_bias(cv, options, beta, walkers, state=None):
    return SharedOPESBias(
        cv,
        options["sigma"],
        beta,
        walkers=walkers,
        barrier=options["barrier"],
        bias_factor=options["bias_factor"],
        mode=options.get("bias_mode", "metad"),
        state=state,
    )


def _shared_fingerprint(config, system, mode, **extra):
    return _fingerprint(
        checkpoint_cv_config(config),
        system,
        {"opes_shared": 1, "walkers_mode": mode, **extra},
    )


def _analyze_shared(
    bias,
    samples,
    config,
    system,
    output,
    options,
    *,
    mode,
    checkpoint_files,
    complete,
    return_data,
):
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim != 3 or samples.shape[2] != bias.cv.dimension or not samples.size:
        raise ValueError("shared OPES analysis needs finite [samples,walkers,D] observations")
    if not np.isfinite(samples).all():
        raise ValueError("shared OPES samples must be finite")
    cv = bias.cv
    pooled = samples.reshape(-1, cv.dimension).copy()
    bounds = options["ranges"]
    if bounds is None:
        bounds = []
        for index, period in enumerate(cv.periods):
            lo, hi = pooled[:, index].min(), pooled[:, index].max()
            width = max(float(hi - lo), options["sigma"][index])
            bounds.append(
                [-period / 2, period / 2]
                if period is not None
                else [lo - 0.05 * width, hi + 0.05 * width]
            )
    edges = [np.linspace(lo, hi, count + 1) for (lo, hi), count in zip(bounds, options["bins"], strict=False)]
    for index, period in enumerate(cv.periods):
        if period is not None:
            pooled[:, index] = (pooled[:, index] - bounds[index][0]) % period + bounds[index][0]
    grid = np.stack(
        np.meshgrid(*[0.5 * (edge[1:] + edge[:-1]) for edge in edges], indexing="ij"), axis=-1
    )
    counts = np.histogramdd(pooled, bins=edges)[0].astype(int)
    mask = counts < options["min_count"]
    density_factor = bias.bias_factor if bias.mode == "explore" else 1.0
    raw = -density_factor * bias.log_probability(grid) / config["beta"]
    mask |= ~np.isfinite(raw)
    free = np.full_like(raw, np.nan)
    reference = None
    if (~mask).any():
        reference = np.unravel_index(np.argmin(np.where(mask, np.inf, raw)), raw.shape)
        free[~mask] = raw[~mask] - raw[reference]
    nan = np.full_like(free, np.nan)
    data = {
        "free_energy": free,
        "free_energy_per_replica": free[None].copy(),
        "replica_spread": nan.copy(),
        "standard_error": nan.copy(),
        "mask": mask,
        "mask_per_replica": mask[None].copy(),
        "raw_count": counts,
        "raw_count_per_replica": counts[None].copy(),
        "edges": edges,
    }
    output = Path(output)
    warnings = list(config.get("_warnings", [])) + [
        "Shared OPES is uncompressed: every committed kernel is retained and normalization is rebuilt from the complete deterministic event order.",
        "One shared history couples walkers; walker spread is not an independent-replica uncertainty estimate.",
        "Finite-time KDE smoothing, CV adequacy, equilibration, bead and timestep convergence remain unverified.",
    ]
    if mode == "async-files":
        warnings.append(
            "Asynchronous kernel weights retain the bias visible to their writer at publication; the merged KDE is eventually consistent, not trajectory-wise identical to mpi-sync."
        )
    summary = {
        "task": "opes",
        "status": "finite_time_estimate" if complete else "partial_finite_time_estimate",
        "method": "opes",
        "algorithm": bias.method,
        "estimator": "kde",
        "measure": "cv_density",
        "energy_unit": "hartree",
        "dimension": cv.dimension,
        "units": cv.units,
        "walkers": samples.shape[1],
        "walkers_mode": mode,
        "independent_histories": 1,
        "samples": int(samples.shape[0] * samples.shape[1]),
        "kernels": len(bias),
        "log_z": bias.log_z,
        "weight_effective_sample_size": bias.effective_sample_size,
        "compression": "none",
        "common_support": bool((~mask).any()),
        "reference_bin": None if reference is None else list(reference),
        "converged": False,
        "sample_bias_convention": (
            "physical shared V before the probability update; H_P contains P*V; "
            "synchronous log weights use the common pre-commit bias"
            if mode == "mpi-sync"
            else "physical locally visible V before publication; H_P contains P*V"
        ),
        "warnings": warnings,
        "files": {
            "data": str(output / "fes.npz"),
            "table": str(output / "fes.csv"),
            "checkpoints": [str(path) for path in checkpoint_files],
        },
    }
    result = FESResult.from_data(data, method="opes", cv_units=cv.units, metadata=summary)
    summary = write_fes_result(output, result, summary)
    return {"summary": summary, "data": data, "bias": bias} if return_data else summary


def _validate_opes_mpi_bias(bias, options, walkers, elapsed, _dt):
    updates = max(0, elapsed - options["neq"]) // options["pace"]
    if len(bias) != updates * walkers:
        raise ValueError("shared MPI OPES kernel count disagrees with clock")


def _analyze_opes_async(
    config, system, output, cv, options, streams, records, _clock0, _log_dir, *, return_data
):
    walkers = config["sampling"]["replicas"]
    bias = _new_shared_bias(cv, options, config["beta"], walkers)
    bias.merge_records(records)
    samples = np.stack([np.asarray(stream["samples"]) for stream in streams], axis=1)
    complete = all(stream["elapsed"] == options["neq"] + options["nprod"] for stream in streams)
    return _analyze_shared(
        bias,
        samples,
        config,
        system,
        output,
        options,
        mode="async-files",
        checkpoint_files=[stream["checkpoint"] for stream in streams],
        complete=complete,
        return_data=return_data,
    )


def _analyze_opes_mpi(
    config, system, output, _cv, options, bias, elapsed, saved, checkpoint, *, return_data, reanalyze=False
):
    complete = elapsed == options["neq"] + options["nprod"] if reanalyze else True
    return _analyze_shared(
        bias,
        saved["samples"],
        config,
        system,
        output,
        options,
        mode="mpi-sync",
        checkpoint_files=[checkpoint],
        complete=complete,
        return_data=return_data,
    )


OPES_WALKER_SPEC = DistributedWalkerSpec(
    method="opes",
    mpi_kind=MPI_KIND,
    async_kind=ASYNC_KIND,
    seed_tag=811,
    mpi_checkpoint_name="opes_shared_mpi.npz",
    async_checkpoint_prefix="opes_shared_async",
    async_label="asynchronous OPES",
    mpi_label="shared MPI OPES",
    mpi_error_prefix="MPI OPES walker failed",
    resolve_fn=resolve_opes,
    validate_shared_fn=_validate_shared_options,
    shared_fingerprint_fn=_shared_fingerprint,
    make_provider_fn=lambda config, system: make_task_potential(config["potential"], system),
    new_bias_fn=lambda cv, config, options, payload=None: _new_shared_bias(
        cv, options, config["beta"], config["sampling"]["replicas"], payload
    ),
    bias_state_field="bias_state",
    serialize_bias_fn=lambda bias: bias.state_dict(),
    bias_records_from_state_fn=lambda payload: payload["records"],
    mpi_deposit_fn=lambda bias, centers, step, time: bias.update_walkers(centers, step=step, time=time),
    mpi_failure_bias_state_fn=lambda bias: {"kernel_count": len(bias.state_dict()["centers"])},
    validate_mpi_bias_fn=_validate_opes_mpi_bias,
    analyze_async_fn=_analyze_opes_async,
    analyze_mpi_fn=_analyze_opes_mpi,
    pass_fixed_atoms_to_dynamics=False,
    store_energies=True,
    store_configurations=False,
    use_sampler=True,
    sampler_factory=fes_sampler,
    record_python_step=True,
    async_mpi_label="MPI",
)
