"""Shared metadynamics walker constants, bias builder, and ensemble analyzer."""
from __future__ import annotations

import csv
from pathlib import Path
import numpy as np

from ..analysis.metadynamics import bias_fes
from ..core.checkpoint import atomic_savez
from ..sampling.shared_metadynamics import SharedMetadynamicsBias
from .common import write_json
from ._meta_config import validate_shared  # noqa: F401

KIND = "PyRPMD.shared-metadynamics.v1"
MPI_KIND = "PyRPMD.shared-metadynamics.mpi.v1"
ASYNC_KIND = "PyRPMD.shared-metadynamics.async-walker.v1"


def _bias(cv, config, options, hills=None):
    return SharedMetadynamicsBias(
        cv, options["sigma"], options["height"], config["beta"],
        walkers=config["sampling"]["replicas"], mode=options["mode"],
        bias_factor=options["bias_factor"], hills=hills,
    )


def _analyze(config, system, output, cv, options, saved, return_data):
    output = Path(output)
    walkers = config["sampling"]["replicas"]
    samples = np.asarray(saved["samples"])
    if not samples.size:
        raise ValueError("shared metadynamics has no saved production samples")
    # A single history: pool only the occupancy histogram. Never report walker
    # spread as if the walkers were independent bias estimates.
    data = bias_fes([saved["bias"]], [samples.reshape(-1, cv.dimension)], bins=options["bins"],
        ranges=options["ranges"], min_count=options["min_count"], max_grid_points=options["max_grid_points"])
    arrays = {key: value for key, value in data.items() if isinstance(value, np.ndarray)}
    arrays.update({f"edges_{i}": edge for i, edge in enumerate(data["edges"])})
    atomic_savez(output / "fes.npz", kind="PyRPMD.shared-metadynamics-fes.v1", **arrays)
    centers = np.meshgrid(*[(x[1:]+x[:-1])/2 for x in data["edges"]], indexing="ij")
    np.savetxt(output / "fes.csv", np.column_stack([x.ravel() for x in centers]+[
        data["free_energy"].ravel(), data["mask"].ravel(), data["raw_count"].ravel()]),
        delimiter=",", comments="", header=",".join([f"cv{i}_{u}" for i,u in enumerate(cv.units)]+[
        "bias_estimated_free_energy_hartree", "masked", "raw_count"]))
    hill_file = output / "shared-hills.csv"
    with hill_file.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "time_au", "walker", "height_hartree", "bias_before_hartree"]+
                        [f"cv{i}_{u}" for i,u in enumerate(cv.units)])
        for hill in saved["bias"].hills:
            writer.writerow([hill[key] for key in ("step", "time", "walker", "height", "bias_before")]+hill["center"])
    complete = saved["elapsed"] == options["neq"]+options["nprod"]
    summary = {"task":"metadynamics", "status":"bias_estimate" if complete else "partial_bias_estimate", "mode":options["mode"],
        "shared_bias":True, "walkers":walkers, "independent_histories":1,
        "samples":int(samples.shape[0]*walkers), "hills":saved["bias"].hill_count,
        "dimension":cv.dimension, "units":cv.units, "measure":"cv_density", "energy_unit":"hartree",
        "estimator":"bias_estimate", "fes_factor":data["fes_factor"], "bias_factor":options["bias_factor"],
        "wall_ensemble":bool(config["metadynamics"].get("walls")),
        "stored_configurations":options["store_configurations"],
        "sample_bias_convention":"physical shared V before all simultaneous hills; FES includes the wall-defined ensemble",
        "converged":False, "uncertainty":None,
        "files":{"data":str(output/"fes.npz"), "table":str(output/"fes.csv"),
                 "hills":str(hill_file), "checkpoint":str(output/"checkpoints"/"shared_metadynamics.npz")},
        "warnings":["One shared history couples walkers; walker spread is not an independent-replica error bar.",
            "Finite-time bias FES only; sampling and CV sufficiency are not established.",
            "Each walker deposits the specified height, all tempered against the same pre-deposition bias."]}
    write_json(output / "summary.json", summary)
    return {"summary":summary, "data":data, "ensemble":saved} if return_data else summary


