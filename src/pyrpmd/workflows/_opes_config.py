"""Shared OPES configuration and distributed sampler helpers."""
from __future__ import annotations

from collections.abc import Mapping
import numpy as np

from ..cv.bias import FluxMetricBias
from ..cv.cv import RPMDrateCoordinate
from ..sampling.opes import OPESBias
from ..core.units import parse_quantity
from .common import _dimension, _fingerprint, checked_integer, resolve_cvs
from .sampling import checkpoint_cv_config, fes_sampler, validate_andersen_schedule


def _validate_shared_options(config, options):
    walkers = config.get("sampling", {}).get("replicas", 1)
    if walkers < 2:
        raise ValueError("distributed OPES requires sampling.replicas >= 2")
    if options.get("adaptive_sigma"):
        raise ValueError("distributed OPES requires fixed sigma")
    if options.get("freeze") is not None or options.get("freeze_equilibration_steps"):
        raise ValueError("distributed OPES does not support frozen-bias production")
    if options.get("method") != "kde" or options.get("measure") != "cv_density":
        raise ValueError("distributed OPES currently supports KDE cv_density analysis")
    return walkers


OPES_FIELDS = {"cvs", "sigma", "sigma_au", "barrier", "barrier_au", "bias_factor", "pace",
               "freeze_after_steps", "freeze_equilibration_steps", "mode", "adaptive_sigma", "sigma_min", "sigma_min_au", "walkers_mode"}


def _stream_fingerprint(config, system, replica):
    """Adapt OPES CV identity and replica keys to the shared stream schema."""
    return _fingerprint(checkpoint_cv_config(config), system, {"opes_replica": replica})


def resolve_opes(config, system):
    """Resolve units and reject unsupported combinations before loading a PES."""
    validate_andersen_schedule(config, "opes")
    if any(system.pbc) or system.fixed_atoms:
        raise ValueError("OPES workflow currently requires a nonperiodic system with all atoms mobile")
    table = config.get("opes", {})
    if not isinstance(table, Mapping):
        raise ValueError("opes must be a table")
    if set(table) - OPES_FIELDS:
        raise ValueError("Unknown opes fields: " + ", ".join(sorted(set(table) - OPES_FIELDS)))
    if config.get("umbrella") or config.get("metadynamics") or config.get("plumed") or config.get("replica_exchange", {}).get("enabled"):
        raise ValueError("OPES workflow does not combine another sampling bias or replica exchange")
    checkpoint_cv_config(config)  # Validate direct object identity before loading a potential.
    cv, selected, scales = resolve_cvs(config, system, "opes")
    if "sigma" in table and "sigma_au" in table:
        raise ValueError("specify opes.sigma or sigma_au, not both")
    widths = table.get("sigma_au", table.get("sigma"))
    if cv.dimension == 1 and isinstance(widths, (str, int, float, np.number)):
        widths = [widths]
    if not isinstance(widths, (list, tuple, np.ndarray)) or len(widths) != cv.dimension:
        raise ValueError("opes.sigma needs one width per CV")
    sigma = [parse_quantity(value, _dimension(unit)) *
             (scale if "sigma_au" not in table and isinstance(value, (int, float, np.number)) else 1.0)
             for value, unit, scale in zip(widths, cv.units, scales, strict=False)]
    if "barrier" in table and "barrier_au" in table:
        raise ValueError("specify opes.barrier or barrier_au, not both")
    if "barrier" not in table and "barrier_au" not in table:
        raise ValueError("opes.barrier is required")
    barrier = parse_quantity(table.get("barrier_au", table.get("barrier")), "energy")
    if "sigma_min" in table and "sigma_min_au" in table:
        raise ValueError("specify opes.sigma_min or sigma_min_au, not both")
    minimum = table.get("sigma_min_au", table.get("sigma_min"))
    if minimum is not None:
        if cv.dimension == 1 and isinstance(minimum, (str, int, float, np.number)):
            minimum = [minimum]
        if not isinstance(minimum, (list, tuple, np.ndarray)) or len(minimum) != cv.dimension:
            raise ValueError("opes.sigma_min needs one width per CV")
        minimum = [parse_quantity(value, _dimension(unit)) *
                   (scale if "sigma_min_au" not in table and isinstance(value, (int, float, np.number)) else 1.0)
                   for value, unit, scale in zip(minimum, cv.units, scales, strict=False)]
    bias = OPESBias(cv, sigma, config["beta"], barrier=barrier, bias_factor=table.get("bias_factor", 10),
                    mode=table.get("mode", "metad"), adaptive_sigma=table.get("adaptive_sigma", False), sigma_min=minimum)
    sampling = config.get("sampling", {})
    neq = checked_integer(sampling.get("equilibration_steps", 0), "sampling.equilibration_steps", 0)
    nprod = checked_integer(sampling["production_steps"], "sampling.production_steps")
    interval = checked_integer(sampling.get("sample_interval", sampling.get("interval_steps", 1)), "sampling.sample_interval")
    pace = checked_integer(table.get("pace", 100), "opes.pace")
    freeze = checked_integer(table["freeze_after_steps"], "opes.freeze_after_steps") if "freeze_after_steps" in table else None
    relax = checked_integer(table.get("freeze_equilibration_steps", 0), "opes.freeze_equilibration_steps", 0)
    if freeze is not None and (freeze % pace or freeze < pace or freeze > nprod):
        raise ValueError("opes.freeze_after_steps must be a multiple of pace within production_steps")
    if relax and freeze is None:
        raise ValueError("opes.freeze_equilibration_steps requires freeze_after_steps")
    if min(nprod // interval, nprod // pace) < 1:
        raise ValueError("OPES production must contain at least one sample and one probability update")
    checked_integer(sampling.get("andersen_interval", 10), "sampling.andersen_interval")
    checked_integer(sampling.get("replicas", 1), "sampling.replicas")
    checked_integer(config.get("output", {}).get("checkpoint_steps", 1000), "output.checkpoint_steps")
    fes_sampler(config)
    dt = sampling.get("dt_au", config["dt_au"])
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("OPES timestep must be positive and finite")
    if config.get("dynamics", {}).get("loop_backend", "auto") == "native":
        raise ValueError("OPES requires loop_backend='auto' or 'python'; native free-ring substeps remain available")
    analysis = config.get("analysis", {})
    method = analysis.get("method", "kde")
    if method not in ("kde", "reweighted_histogram"):
        raise ValueError("OPES analysis.method must be kde or reweighted_histogram")
    measure = analysis.get("measure", "cv_density")
    if measure not in ("cv_density", "rate_flux"):
        raise ValueError("OPES analysis.measure must be cv_density or rate_flux")
    if measure == "rate_flux":
        if method != "reweighted_histogram":
            raise ValueError("rate_flux OPES requires frozen-bias reweighted_histogram, not a KDE estimate")
        if (cv.dimension != 1 or len(cv.cvs) != 1
                or not isinstance(cv.cvs[0], RPMDrateCoordinate)):
            raise ValueError("rate_flux OPES requires one centroid RPMDrate coordinate")
        FluxMetricBias(cv.cvs[0], system.masses, config["beta"])
        if config.get("adaptive_umbrella", {}).get("enabled"):
            raise ValueError("rate_flux OPES does not combine adaptive umbrellas")
    for key in ("bootstrap", "bootstrap_replicates", "bootstrap_samples"):
        if checked_integer(analysis.get(key, 0), "analysis." + key, 0) != 0:
            raise ValueError("OPES bootstrap is not implemented; use independent histories and convergence studies")
    if method == "reweighted_histogram" and (freeze is None or (nprod // interval) * interval <= freeze + relax):
        raise ValueError("reweighted_histogram requires saved frozen-bias samples after freeze_after_steps + freeze_equilibration_steps")
    if measure == "rate_flux" and nprod // interval - (freeze + relax) // interval < 2:
        raise ValueError("rate_flux reweighted_histogram requires at least two saved frozen-bias samples")
    bins = analysis.get("bins", 40)
    if np.isscalar(bins):
        bins = [bins] * cv.dimension
    if len(bins) != cv.dimension:
        raise ValueError("analysis.bins must contain one count per OPES CV")
    bins = [checked_integer(b, "analysis.bins", 2) for b in bins]
    if np.prod(bins, dtype=float) > 1_000_000:
        raise ValueError("OPES analysis grid exceeds one million points")
    ranges = None
    if "ranges" in analysis:
        raw = analysis["ranges"]
        if not isinstance(raw, (list, tuple, np.ndarray)) or len(raw) != cv.dimension:
            raise ValueError("analysis.ranges needs one pair per CV")
        ranges = []
        for pair, unit, period in zip(raw, cv.units, cv.periods, strict=False):
            if not isinstance(pair, (list, tuple, np.ndarray)) or len(pair) != 2:
                raise ValueError("analysis.ranges entries must contain [lower,upper]")
            lo, hi = [parse_quantity(value, _dimension(unit)) for value in pair]
            if not hi > lo or (period is not None and not np.isclose(hi - lo, period, rtol=1e-10, atol=1e-12)):
                raise ValueError("analysis.ranges must increase and periodic ranges must span one period")
            ranges.append([lo, hi])
    options = {"sigma": sigma, "barrier": barrier, "bias_factor": bias.bias_factor,
        "bias_mode": bias.mode, "adaptive_sigma": bias.adaptive_sigma, "sigma_min": minimum,
        "pace": pace, "neq": neq, "nprod": nprod, "interval": interval, "freeze": freeze,
        "freeze_equilibration_steps": relax, "method": method, "measure": measure, "bins": bins, "ranges": ranges,
        "min_count": checked_integer(analysis.get("min_count", 1), "analysis.min_count")}
    mode = table.get("walkers_mode", "serial")
    if mode not in ("serial", "mpi-sync", "async-files"):
        raise ValueError("opes.walkers_mode must be serial, mpi-sync or async-files")
    if mode != "serial":
        _validate_shared_options(config, options)
    return cv, selected, options


def validate_opes(config, system):
    resolve_opes(config, system)


def _new_bias(cv, options, beta, state=None):
    return OPESBias(cv, options["sigma"], beta, barrier=options["barrier"],
                    bias_factor=options["bias_factor"], state=state, mode=options.get("bias_mode", "metad"),
                    adaptive_sigma=options.get("adaptive_sigma", False), sigma_min=options.get("sigma_min"))




class _DistributedFESSampler:
    """Preserve the serial history-dependent Andersen refresh clock."""

    def __init__(self, delegate, interval):
        self._delegate = delegate
        self._interval = interval

    def __getattr__(self, name):
        return getattr(self._delegate, name)

    def step(self, dynamics, state, bias):
        if (self._delegate.thermostat == "andersen"
                and state.step % self._interval == 0):
            state.p[:] = dynamics.sample_momenta()
        return self._delegate.step(dynamics, state, bias)


_DistributedFESSampler._ORIG_STEP = _DistributedFESSampler.step


def _distributed_fes_sampler(config):
    return _DistributedFESSampler(
        fes_sampler(config),
        config.get("sampling", {}).get("andersen_interval", 10),
    )


