"""One fixed-work parallel regression run. See README.md for paired measurements."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

import numpy as np

from benchmarks.h3.drpmd_optimization import (
    _configuration, _digest, _sha256, _workflow_arrays, _workflow_signature,
)
from pyrpmd import _native
from pyrpmd.input import JobSpec
from pyrpmd.workflows.drpmd import run_drpmd
from pyrpmd.workflows.fes import run_fes


def adaptive(directory):
    job = JobSpec.from_file("examples/fes/adaptive_harmonic.inp")
    config, system = job.with_overrides(workers=2).resolve()
    start = time.perf_counter()
    result = run_fes(config, system, directory, return_data=True)
    elapsed = time.perf_counter() - start
    plan = json.loads((directory / "adaptive-plan.json").read_text())
    if plan["status"] != "frozen" or not plan["target_met"] or plan["pilot_samples_used_in_production"]:
        raise RuntimeError("The adaptive pilot did not freeze an independent production ensemble")
    arrays = {}
    files = sorted(directory.rglob("window_*.npz"))
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            for key in ("q", "p", "step", "time", "rng", "elapsed", "values", "energies"):
                arrays[f"{path.relative_to(directory)}/{key}"] = data[key]
    for key in ("free_energy", "density", "mask", "weights", "raw_count", "overlap", "window_free_energies"):
        arrays[key] = result["data"][key]
    work = {
        "count": len(files), "seed": plan["production_seed"],
        "pilot_seeds": [r["seed"] for r in plan["rounds"]], "rounds": len(plan["rounds"]),
        "centers": plan["centers"], "stiffness": plan["stiffness"], "samples": result["summary"]["samples"],
        "native": sum(s["propagation"]["native_steps"] for s in result["streams"]),
    }
    return {"seconds": elapsed, "work": work, "digest": _digest(arrays, work)}


def collisions(directory, library):
    args = SimpleNamespace(trajectories=96, max_time_fs=200., library=library,
                           trajectory_stride=10, checkpoint_steps=500)
    config, system = _configuration(args, check_interval=1)
    config["parallel"].update(backend="process", trajectory_workers=4, scheduling="dynamic")
    start = time.perf_counter()
    result = run_drpmd(config, system, directory)
    elapsed = time.perf_counter() - start
    records = result["records"]
    if len(records) != args.trajectories or any(
        r["status"] == "failed" or r["propagation"]["native_steps"] != r["steps"] for r in records
    ):
        raise RuntimeError("The benchmark requires the full native collision workload")
    arrays = _workflow_arrays(directory, len(records))
    signature = _workflow_signature(result)
    for path in sorted((directory / "checkpoints").glob("parent-*.npz")):
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(data["metadata"].item())
            signature[path.stem] = {k: metadata[k] for k in ("step", "time", "rng", "next_index", "burn_done")}
            for key in ("q", "p"):
                arrays[f"{path.stem}/{key}"] = data[key]
    return {"seconds": elapsed, "steps": sum(r["steps"] for r in records), "counts": result["counts"],
            "digest": _digest(arrays, signature)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True, help="Verified BKMP2 library")
    args = parser.parse_args()
    root = Path.cwd()
    if not Path(_native.__file__).resolve().is_relative_to(root / "src"):
        parser.error("Run from the checkout being measured with PYTHONPATH=src:.")
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps({
            "native_sha256": _sha256(_native.__file__), "pes_sha256": _sha256(args.library),
            "adaptive": adaptive(Path(tmp) / "aus"),
            "bkmp2": collisions(Path(tmp) / "drpmd", args.library.resolve()),
        }, allow_nan=False))
