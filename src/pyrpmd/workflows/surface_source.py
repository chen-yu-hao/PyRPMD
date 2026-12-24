"""Saved multidimensional FES -> consistent, conditional surface reactive flux.

The source defines the CV mapping, grid domain and static-wall ensemble.
Neither MetaD hills nor umbrella springs act on parent/child dynamics. Parents
sample the constrained wall ensemble; snapshots are retained only inside the
same integration domain used by the conditional PMF. Children are unthermostatted
and use that same wall Hamiltonian. The observable is one selected flux-side
exit, not a sum over all chemical channels.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..core.io import file_sha256, write_json
from ..analysis.fes_result import FESResult
from .common import _atomic_npz


from ._surface_context import (  # noqa: F401
    _WallHamiltonian,
    parent_selector,
    source_context,
    source_domain,
    source_hamiltonian,
    source_paths,
    source_walls,
)


def source_pmf_and_parents(config, system, output, options):
    from ..analysis.projection import marginalize_fes
    from ..analysis.surface import basin_statistics as _basin_statistics, UnsupportedPMF as _UnsupportedPMF
    from ._surface_def import surface_definition

    definition = surface_definition(config, system)
    context = source_context(config, system, verify=True)
    edges, domain = source_domain(context)
    paths, axis = context["paths"], context["paths"]["axis"]
    result = FESResult.read(paths["data_file"])
    projected = marginalize_fes(result.free_energy, edges, config["beta"], axes=axis,
                               mask=result.mask, selection=domain)
    grid = (edges[axis][1:] + edges[axis][:-1]) / 2
    norm, reason = None, None
    try:
        norm = _basin_statistics(grid, projected["free_energy"], config["beta"], definition["mass_metric_au"],
                                 definition["reactant_basin_bohr"], definition["dividing_surface_bohr"], projected["mask"])
    except _UnsupportedPMF as error:
        reason = str(error)
    pmf = {"method": "projected_surface_density", "measure": "cv_density", "ready": reason is None,
           "status": "ready" if reason is None else reason, "failure_reason": reason,
           "xi_star": definition["dividing_surface_bohr"],
           "k_qtst_s_inv": None if norm is None else norm["k_qtst_s_inv"],
           "k_qtst_au": None if norm is None else norm["k_qtst_au"],
           "normalization": norm, "surface": {k: v for k, v in definition.items() if k != "coordinate"},
           "source": paths, "source_sha256": {k: file_sha256(v) for k, v in paths.items() if k.endswith("_file") or k == "selection"},
           "pmf_bootstrap_qtst": [],
           "bootstrap": {"block_plan": {"status": "unavailable"}},
           "warnings": ["Projected finite-time FES; no calibrated PMF uncertainty is available.",
                        "Parent snapshots are conditioned on the same source-grid/channel domain as the PMF.",
                        "Static source walls act on parents and NVE children; MetaD hills and umbrella springs do not.",
                        "This is a selected flux-side exit; multiple chemical exits are not automatically added."]}
    out = Path(output)
    _atomic_npz(out / "surface_pmf.npz", xi=grid, free_energy=projected["free_energy"],
                mask=projected["mask"], coverage=projected["coverage"], bootstrap_qtst_s_inv=np.array([]))
    np.savetxt(out / "surface_pmf.csv", np.column_stack([grid, projected["free_energy"], projected["mask"]]),
               delimiter=",", comments="", header="coordinate_bohr,free_energy_hartree,masked")
    pmf["format_version"] = 2
    write_json(out / "surface_pmf.json", pmf)
    tasks = [] if not pmf["ready"] else [
        {"config": config, "system": system, "options": options, "chain": chain,
         "xi_star": pmf["xi_star"], "initial_q": np.repeat(system.geometry[None], config["beads"], axis=0), "output": str(out)}
        for chain in range(options["parent_replicas"])]
    return pmf, tasks
