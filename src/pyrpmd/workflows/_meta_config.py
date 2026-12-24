"""Shared metadynamics configuration and bias-construction helpers."""
from __future__ import annotations

from collections.abc import Mapping
import numpy as np

from ..cv.bias import CompositeBias, FluxMetricBias, GridMetadynamicsBias, MetadynamicsBias, WallBias
from ..cv.cv import RPMDrateCoordinate, make_cvs
from ..potentials import validate_periodic_spec
from ..engine.propagation import loop_options
from ..core.units import parse_quantity
from ..engine.thermostats import nhc_options
from .common import _dimension, checked_integer, resolve_cvs
from .sampling import fes_sampler, legacy_metadynamics_sampling, middle_sampling_method, validate_andersen_schedule
from .warm_start import initial_hills


def validate_shared(config, options):
    validate_andersen_schedule(config, "metadynamics")
    if not isinstance(config["metadynamics"].get("shared_walkers", False), bool):
        raise ValueError("metadynamics.shared_walkers must be boolean")
    if config["metadynamics"].get("multiple_walkers", False):
        raise ValueError("metadynamics.shared_walkers and multiple_walkers are distinct modes; select only one")
    walkers = config["sampling"].get("replicas", 1)
    if walkers < 2:
        raise ValueError("shared metadynamics requires sampling.replicas >= 2")
    parallel = config.get("parallel", {})
    if (parallel.get("backend", "serial") != "serial" or parallel.get("mode", "serial") != "serial"
            or parallel.get("trajectory_workers", 1) != 1 or parallel.get("bead_workers", 1) != 1):
        raise ValueError("synchronous shared walkers currently require a serial coordinator")
    if options["grid"] is not None:
        raise ValueError("shared walkers currently use direct Gaussian hills, without a bias grid")
    if (config["sampling"].get("thermostat", "andersen") not in ("pile-l", "andersen")
            or not legacy_metadynamics_sampling(config["sampling"])):
        raise ValueError("shared walkers support legacy PILE-L or Andersen sampling")
    return walkers


METADYNAMICS_FIELDS = {"cvs", "mode", "sigma", "sigma_au", "height", "height_au", "pace", "bias_factor", "walls", "walls_during_equilibration", "grid", "shared_walkers", "multiple_walkers", "block_steps", "freeze_after_steps", "freeze_equilibration_steps", "walkers_mode"}
NATIVE_PATH_CONTRACT = 1


def resolve_walls(config, system):
    """Build scalar length-CV walls; bare bounds/kappa use atomic units."""
    result = []
    specs = config.get("cvs", [])
    if isinstance(specs, dict):
        specs = [dict(v, name=k) for k, v in specs.items()]
    raw = config.get("metadynamics", {}).get("walls", [])
    if not isinstance(raw, (list, tuple)):
        raise ValueError("metadynamics.walls must be an array of tables")
    for wall in raw:
        if not isinstance(wall, Mapping) or set(wall) - {"cv", "lower", "upper", "kappa"}:
            raise ValueError("wall accepts cv, lower, upper, kappa")
        if not isinstance(wall.get("cv"), str) or "kappa" not in wall:
            raise ValueError("wall requires a named cv and kappa")
        cv = make_cvs(specs, system, [wall["cv"]])
        if cv.units != ("bohr",):
            raise ValueError("workflow walls currently require scalar length CVs")
        result.append(WallBias(cv, parse_quantity(wall["kappa"], "spring"),
                               **{k: parse_quantity(wall[k], "length") for k in ("lower", "upper") if k in wall}))
    return CompositeBias(*result) if result else None


def _grid_options(table, cv, scales, sigma):
    if "grid" not in table:
        return None
    grid = table["grid"]
    if not isinstance(grid, Mapping) or set(grid) - {"ranges", "ranges_au", "bins"}:
        raise ValueError("metadynamics.grid must contain only ranges (or ranges_au) and bins")
    if ("ranges" in grid) == ("ranges_au" in grid):
        raise ValueError("metadynamics.grid requires exactly one of ranges and ranges_au")
    bounds = grid.get("ranges_au", grid.get("ranges"))
    if not isinstance(bounds, (list, tuple, np.ndarray)) or len(bounds) != cv.dimension:
        raise ValueError("metadynamics.grid.ranges needs one [lower,upper] pair per CV")
    ranges = []
    for pair, unit, scale in zip(bounds, cv.units, scales, strict=False):
        if not isinstance(pair, (list, tuple, np.ndarray)) or len(pair) != 2:
            raise ValueError("metadynamics.grid.ranges needs one [lower,upper] pair per CV")
        ranges.append([parse_quantity(v, _dimension(unit)) *
                       (scale if "ranges_au" not in grid and isinstance(v, (int, float, np.number)) else 1.0)
                       for v in pair])
    # All numerical and periodic-domain validation is shared with the API.
    probe = GridMetadynamicsBias(cv, sigma, 1.0, 1.0, mode="standard",
                                grid_ranges=ranges, grid_bins=grid.get("bins"))
    return {"ranges": probe.grid_ranges.tolist(), "bins": probe.grid_bins.tolist()}

def resolve_metadynamics(config, system):
    """Validate algorithm options and convert widths/height to canonical units."""
    if not np.any(system.mobile_mask):
        raise ValueError("metadynamics requires at least one mobile atom")
    validate_periodic_spec(config.get("potential", {}), system)
    validate_andersen_schedule(config, "metadynamics")
    table = config.get("metadynamics", {})
    if not isinstance(table, Mapping):
        raise ValueError("metadynamics must be a table")
    extra = set(table) - METADYNAMICS_FIELDS
    if extra:
        raise ValueError("Unknown metadynamics fields: " + ", ".join(sorted(extra)))
    if not isinstance(table.get("walls_during_equilibration", True), bool):
        raise ValueError("metadynamics.walls_during_equilibration must be boolean")
    cv, selected, scales = resolve_cvs(config, system, "metadynamics")
    resolve_walls(config, system)
    if not isinstance(table.get("multiple_walkers", False), bool):
        raise ValueError("metadynamics.multiple_walkers must be boolean")
    if table.get("multiple_walkers", False) and table.get("shared_walkers", False):
        raise ValueError("metadynamics.shared_walkers and multiple_walkers are distinct modes; select only one")
    if "block_steps" in table and not table.get("multiple_walkers", False):
        raise ValueError("metadynamics.block_steps requires multiple_walkers=true")
    if "sigma" in table and "sigma_au" in table:
        raise ValueError("specify metadynamics.sigma or sigma_au, not both")
    widths = table.get("sigma_au", table.get("sigma"))
    if widths is None:
        raise ValueError("metadynamics.sigma is required")
    if cv.dimension == 1 and isinstance(widths, (str, int, float, np.number)):
        widths = [widths]
    if not isinstance(widths, (list, tuple, np.ndarray)) or len(widths) != cv.dimension:
        raise ValueError("metadynamics.sigma needs one width per CV")
    sigma = [parse_quantity(v, _dimension(unit)) *
             (scale if "sigma_au" not in table and isinstance(v, (int, float, np.number)) else 1.0)
             for v, unit, scale in zip(widths, cv.units, scales, strict=False)]
    if "height" in table and "height_au" in table:
        raise ValueError("specify metadynamics.height or height_au, not both")
    if "height" not in table and "height_au" not in table:
        raise ValueError("metadynamics.height is required")
    height = parse_quantity(table.get("height_au", table.get("height")), "energy")
    options = {
        "sigma": sigma,
        "height": height,
        "mode": table.get("mode", "well_tempered"),
        "bias_factor": table.get("bias_factor"),
        "pace": checked_integer(table.get("pace", 100), "metadynamics.pace"),
    }
    # Constructor validation is shared with the direct Python API.
    bias = MetadynamicsBias(cv, sigma, height, config["beta"], mode=options["mode"],
                            bias_factor=options["bias_factor"])
    options["bias_factor"] = bias.bias_factor
    options["grid"] = _grid_options(table, cv, scales, sigma)
    if options["grid"] is not None:
        initial_bias = _new_bias(cv, options, config["beta"])
        initial_bias.physical_energy(cv.value(np.repeat(system.geometry[None], config["beads"], axis=0)))
    if config.get("umbrella"):
        raise ValueError("the metadynamics workflow does not combine an umbrella bias")
    if config.get("dynamics", {}).get("loop_backend", "auto") == "native":
        raise ValueError("history-dependent metadynamics bias requires loop_backend='auto' or 'python'")
    analysis = config.get("analysis", {})
    method = analysis.get("method", "bias_estimate")
    if method not in ("bias_estimate", "reweighted_histogram"):
        raise ValueError("metadynamics analysis.method must be bias_estimate or reweighted_histogram; evolving hills are not fixed-umbrella MBAR data")
    measure = analysis.get("measure", "cv_density")
    if measure not in ("cv_density", "equilibrium", "rate_flux"):
        raise ValueError("metadynamics analysis.measure must be cv_density or rate_flux")
    if measure == "rate_flux":
        if method != "reweighted_histogram":
            raise ValueError("rate_flux metadynamics requires frozen-bias reweighted_histogram, not a raw bias estimate")
        if (cv.dimension != 1 or len(cv.cvs) != 1
                or not isinstance(cv.cvs[0], RPMDrateCoordinate)):
            raise ValueError("rate_flux metadynamics requires one centroid RPMDrate coordinate")
        if any(system.pbc) or system.fixed_atoms:
            raise ValueError("rate_flux metadynamics requires a nonperiodic system with all atoms mobile")
        if table.get("walls") or table.get("shared_walkers") or table.get("multiple_walkers"):
            raise ValueError("rate_flux metadynamics does not combine static walls or shared walkers")
        FluxMetricBias(cv.cvs[0], system.masses, config["beta"])
    if config.get("replica_exchange", {}).get("enabled") or config.get("adaptive_umbrella", {}).get("enabled"):
        raise ValueError("metadynamics does not combine replica exchange or adaptive umbrellas")
    for key in ("bootstrap", "bootstrap_replicates", "bootstrap_samples"):
        if checked_integer(analysis.get(key, 0), "analysis." + key, 0) != 0:
            raise ValueError("metadynamics bootstrap is not implemented; frozen-bias replica spread is not a standard error")
    sampling = config.get("sampling", {})
    neq = checked_integer(sampling.get("equilibration_steps", 0), "sampling.equilibration_steps", 0)
    nprod = checked_integer(sampling["production_steps"], "sampling.production_steps")
    interval = checked_integer(sampling.get("sample_interval", sampling.get("interval_steps", 1)), "sampling.sample_interval")
    freeze = (checked_integer(table["freeze_after_steps"], "metadynamics.freeze_after_steps")
              if "freeze_after_steps" in table else None)
    relax = checked_integer(table.get("freeze_equilibration_steps", 0), "metadynamics.freeze_equilibration_steps", 0)
    if freeze is not None and (freeze % options["pace"] or freeze < options["pace"] or freeze > nprod):
        raise ValueError("metadynamics.freeze_after_steps must be a multiple of pace within production_steps")
    if relax and freeze is None:
        raise ValueError("metadynamics.freeze_equilibration_steps requires freeze_after_steps")
    if freeze is not None and (table.get("shared_walkers") or table.get("multiple_walkers")):
        raise ValueError("frozen-bias metadynamics currently requires independent histories, not shared walkers")
    if method == "reweighted_histogram":
        if freeze is None or nprod // interval - (freeze + relax) // interval < 2:
            raise ValueError("reweighted_histogram requires at least two saved frozen-bias samples after freeze_after_steps + freeze_equilibration_steps")
    options.update(method=method, measure="rate_flux" if measure == "rate_flux" else "cv_density",
                   freeze=freeze, freeze_equilibration_steps=relax)
    checked_integer(sampling.get("andersen_interval", 10), "sampling.andersen_interval")
    checked_integer(sampling.get("replicas", 1), "sampling.replicas")
    checked_integer(config.get("output", {}).get("checkpoint_steps", 1000), "output.checkpoint_steps")
    thermostat = sampling.get("thermostat", "andersen")
    if not legacy_metadynamics_sampling(sampling):
        fes_sampler(config)
    if thermostat == "nose-hoover-chain":
        nhc_options(sampling)
    if thermostat == "pile-l" and legacy_metadynamics_sampling(sampling):
        if loop_options(config)["integrator"] == "velocity-verlet":
            raise ValueError("PILE-L requires Cayley or normal-mode dynamics")
        middle_sampling_method(loop_options(config)["integrator"], sampling.get("integrator"))
        gamma = parse_quantity(sampling.get("gamma_centroid", "0.01 fs^-1"), "frequency")
        if gamma <= 0:
            raise ValueError("sampling.gamma_centroid must be positive")
    if not np.isfinite(sampling.get("dt_au", config["dt_au"])) or sampling.get("dt_au", config["dt_au"]) <= 0:
        raise ValueError("metadynamics timestep must be positive and finite")
    if min(nprod // interval, nprod // options["pace"]) < 1:
        raise ValueError("production_steps must include at least one sample and one hill deposition")
    bins = analysis.get("bins", 40)
    if np.isscalar(bins):
        bins = [bins] * cv.dimension
    if len(bins) != cv.dimension:
        raise ValueError("analysis.bins must contain one count per metadynamics CV")
    options["bins"] = [checked_integer(b, "analysis.bins", 2) for b in bins]
    options["max_grid_points"] = checked_integer(analysis.get("max_grid_points", 10_000_000), "analysis.max_grid_points")
    if np.prod(options["bins"], dtype=float) > options["max_grid_points"]:
        raise ValueError("metadynamics analysis grid exceeds analysis.max_grid_points")
    options["ranges"] = None
    if "ranges" in analysis:
        bounds = analysis["ranges"]
        if not isinstance(bounds, (list, tuple, np.ndarray)) or len(bounds) != cv.dimension:
            raise ValueError("analysis.ranges must contain one pair per CV")
        ranges = []
        for pair, unit, period in zip(bounds, cv.units, cv.periods, strict=False):
            if len(pair) != 2:
                raise ValueError("analysis.ranges entries must contain [lower,upper]")
            lo, hi = [parse_quantity(v, _dimension(unit)) for v in pair]
            if not hi > lo:
                raise ValueError("analysis.ranges must be increasing")
            if period is not None and not np.isclose(hi - lo, period, rtol=1e-10, atol=1e-12):
                raise ValueError("a periodic metadynamics analysis range must span exactly one period")
            ranges.append([lo, hi])
        options["ranges"] = ranges
    if options["grid"] is not None:
        if options["ranges"] is None:
            options["ranges"] = options["grid"]["ranges"]
        else:
            for bounds, domain, period in zip(options["ranges"], options["grid"]["ranges"], cv.periods, strict=False):
                if period is None and (bounds[0] < domain[0] or bounds[1] > domain[1]):
                    raise ValueError("metadynamics analysis.ranges must lie inside the bias grid")
    store_configurations = config.get("output", {}).get("store_configurations", False)
    if not isinstance(store_configurations, bool):
        raise ValueError("output.store_configurations must be boolean")
    options["multiple_walkers"] = table.get("multiple_walkers", False)
    options["block_steps"] = checked_integer(table.get("block_steps", options["pace"]), "metadynamics.block_steps")
    options.update(store_configurations=store_configurations, neq=neq, nprod=nprod, interval=interval,
                   min_count=checked_integer(analysis.get("min_count", 1), "analysis.min_count"))
    if not isinstance(table.get("shared_walkers", False), bool):
        raise ValueError("metadynamics.shared_walkers must be boolean")
    options["initial_hills"] = initial_hills(config)
    if options["initial_hills"] is not None:
        if (table.get("shared_walkers") or options["multiple_walkers"]
                or options["grid"] is not None):
            raise ValueError("an imported initial bias requires independent direct metadynamics histories")
        for hill in options["initial_hills"]:
            if len(hill["center"]) != cv.dimension:
                raise ValueError("initial bias hill dimension differs from the metadynamics CVs")
    if table.get("shared_walkers", False):
        validate_shared(config, options)
    mode = table.get("walkers_mode", "serial")
    if mode not in ("serial", "mpi-sync", "async-files"):
        raise ValueError(
            "metadynamics.walkers_mode must be serial, mpi-sync or async-files")
    if mode != "serial":
        if table.get("shared_walkers") is not True:
            raise ValueError(
                "distributed metadynamics requires shared_walkers=true")
        if table.get("multiple_walkers", False):
            raise ValueError(
                "distributed shared_walkers cannot combine multiple_walkers")
        if table.get("grid") is not None:
            raise ValueError(
                "distributed shared metadynamics does not support a bias grid")
        replicas = config.get("sampling", {}).get("replicas", 1)
        if isinstance(replicas, bool) or not isinstance(replicas, int) or replicas < 2:
            raise ValueError(
                "distributed metadynamics requires sampling.replicas >= 2")
    return cv, selected, options


def validate_metadynamics(config, system):
    """Read-only early validation for both input frontends and the workflow."""
    resolve_metadynamics(config, system)


def _new_bias(cv, options, beta, hills=None, grid_state=None):
    common = dict(mode=options["mode"], bias_factor=options["bias_factor"], hills=hills)
    if options.get("initial_hills"):
        if options["grid"] is not None:
            raise ValueError("an imported initial bias is not supported with grid metadynamics")
        return MetadynamicsBias(cv, options["sigma"], options["height"], beta,
                                initial_hills=options["initial_hills"], **common)
    if options["grid"] is not None:
        return GridMetadynamicsBias(cv, options["sigma"], options["height"], beta,
                                    grid_ranges=options["grid"]["ranges"],
                                    grid_bins=options["grid"]["bins"], grid_state=grid_state, **common)
    if grid_state is not None:
        raise ValueError("direct metadynamics checkpoint contains an unexpected grid")
    return MetadynamicsBias(cv, options["sigma"], options["height"], beta, **common)


