"""Fixed-cell surface FES and basin-normalized first-order RPMD rates.

Affine and smooth distance centroid coordinates have a constant mobile
mass metric, making constrained-parent and delta-coordinate measures
equivalent up to a cancelling constant. The FES is a *position density*, not
the gas-phase RPMDrate flux-metric PMF. See docs/surface-catalysis.md.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from ..parallel.execution import stage_executor
from ..parallel import root_call, run_tasks
from ..core.units import parse_quantity
from .fes import run_fes
from ._umbrella_core import resolve_umbrellas  # noqa: F401
from .common import write_json, _atomic_npz, jsonable


from ._surface_def import (  # noqa: F401
    _AffineSurface,
    _ORIG_AFFINE_SURFACE_METHODS,
    DistanceSurface,
    DistanceSurfaceCoordinate,
    SurfaceCoordinate,
    surface_definition,
)


def _pmf_and_parents(sampled, config, system, output, options):
    from ..analysis.surface import surface_rate_pmf

    definition = surface_definition(config, system)
    streams = sampled["streams"]
    analysis = config.get("analysis", {})
    ranges = analysis.get("ranges")
    if ranges is not None:
        ranges = [[parse_quantity(x, "length") for x in pair] for pair in ranges]
    bins = analysis.get("bins", 100)
    if not np.isscalar(bins) and len(bins) == 1:
        bins = bins[0]
    pmf = surface_rate_pmf(
        [s["samples"] for s in streams],
        [s["center"] for s in streams],
        [s["stiffness"] for s in streams],
        config["beta"],
        basin=definition["reactant_basin_bohr"],
        dividing_surface=definition["dividing_surface_bohr"],
        mass_metric=definition["mass_metric_au"],
        bins=bins,
        ranges=ranges,
        bootstrap=analysis.get("bootstrap", analysis.get("bootstrap_replicates", analysis.get("bootstrap_samples", 40))),
        seed=analysis.get("seed", config.get("seed", 0)),
        min_count=analysis.get("min_count", 5),
        overlap_threshold=analysis.get("overlap_threshold", 1e-6),
        reweighting=sampled["data"].get("_reweighting"),
    )
    pmf["surface"] = {k: v for k, v in definition.items() if k != "coordinate"}
    pmf["warnings"] = list(dict.fromkeys(sampled["summary"]["warnings"] + pmf.get("warnings", []) + [
        "The finite reactant basin, slab size, bead count, timestep and finite-time plateau require independent convergence studies.",
        "This is a first-order rate through one selected surface; no gas-phase, area, site-degeneracy or coverage prefactor is applied.",
    ]))
    path = Path(output)
    _atomic_npz(
        path / "surface_pmf.npz",
        xi=pmf["xi"], free_energy=pmf["free_energy"], mask=pmf["mask"],
        bootstrap_qtst_s_inv=np.asarray(pmf["pmf_bootstrap_qtst"]),
        weights=pmf["weights"],
    )
    np.savetxt(
        path / "surface_pmf.csv",
        np.column_stack([pmf["xi"], pmf["free_energy"], pmf["mask"]]),
        delimiter=",", comments="", header="coordinate_bohr,free_energy_hartree,masked",
    )
    # The JSON remains compact; full curve arrays live in NPZ/CSV.
    public = {k: v for k, v in pmf.items() if k not in ("xi", "free_energy", "mask", "weights")}
    public["format_version"] = 2
    public["sample_weights_file"] = str(path / "surface_pmf.npz")
    public["sample_weights_key"] = "weights"
    public = jsonable(public)
    write_json(path / "surface_pmf.json", public)
    public["propagation"] = sampled["summary"].get("propagation", {})
    if not pmf["ready"]:
        return public, []
    ordered = sorted(streams, key=lambda s: abs(float(s["center"][0]) - pmf["xi_star"]))
    tasks = [
        {
            "config": config, "system": system, "options": options, "chain": chain,
            "xi_star": pmf["xi_star"], "initial_q": ordered[chain % len(ordered)]["last_q"],
            "output": str(path),
        }
        for chain in range(options["parent_replicas"])
    ]
    return public, tasks


def run_surface_rate(config, system, output, executor=None):
    """Umbrella density -> basin QTST -> constrained parents -> paired flux."""
    with stage_executor(config.get("parallel", {}), executor) as stages:
        return _run_surface_rate(config, system, output, stages)


def _run_surface_rate(config, system, output, executor):
    from . import validate_bond_constraint_workflow
    validate_bond_constraint_workflow(system, "surface_rate")
    from .sampling import validate_andersen_schedule
    validate_andersen_schedule(config, "surface_rate")
    from .rate_options import _recrossing_options
    from .rate_recrossing import _parent_task, _child_tasks, _dispatch_children
    from .rate_analysis import _aggregate, _parent_propagation

    config = copy.deepcopy(config)
    config["task"] = "surface_rate"
    if config.get("surface", {}).get("free_energy"):
        from .surface_source import source_paths
        from ..core.io import file_sha256
        paths = source_paths(config["surface"]["free_energy"])
        config["_surface_source_sha256"] = {k: file_sha256(v) for k, v in paths.items() if k.endswith("_file") or k == "selection"}
    definition = surface_definition(config, system)
    options = _recrossing_options(config)
    sampling_config = copy.deepcopy(config)
    sampling_config.setdefault("analysis", {}).update(measure="cv_density", bootstrap=0)
    from_source = bool(config.get("surface", {}).get("free_energy"))
    if from_source:
        from .surface_source import source_pmf_and_parents
        pmf, parent_tasks = root_call(source_pmf_and_parents, config, system, str(output), options)
    else:
        sampled = run_fes(sampling_config, system, Path(output) / "umbrella", executor=executor, return_data=True)
        pmf, parent_tasks = root_call(_pmf_and_parents, sampled, config, system, str(output), options)

    def dispatch(function, tasks):
        return executor.map(function, tasks) if executor is not None else run_tasks(function, tasks, config.get("parallel", {}))

    children, parents = [], []
    if parent_tasks:
        parents = dispatch(_parent_task, parent_tasks)
        tasks = root_call(_child_tasks, parents, config, system, str(output), options, pmf)
        children = _dispatch_children(tasks, config, dispatch)
    pmf["propagation_parents"] = root_call(_parent_propagation, parents)
    result = root_call(_aggregate, children, pmf, config, str(output), options)
    if result is not None:
        if from_source:
            result["source_parent_sampling"] = root_call(
                lambda rows: [{"chain": p["chain"], "attempted": options["parent_samples"],
                               "accepted": len(p["snapshots"])} for p in rows], parents)
            # A point estimate and a recrossing plateau cannot certify an
            # imported finite-time FES or supply its missing uncertainty.
            result["rate_s_inv"] = None
            if (result.get("rate_estimate_s_inv") is not None
                    and result.get("dynamics") != "trpmd"):
                result["status"] = "projected_pmf_pilot"
        result.update(
            rate_unit="s^-1",
            surface={k: v for k, v in definition.items() if k != "coordinate"},
        )
        from ..analysis.surface import normalize_surface_rates
        result["normalized_rates"] = normalize_surface_rates(result, definition["concentration_normalization"])
        root_call(write_json, Path(output) / "summary.json", result)
    return result
