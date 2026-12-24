"""Inspect PIMD restart records and migrate legacy trajectory storage.

Storage migration preserves the selected engine, all scientific fingerprints,
phase clocks and RNG state. It is not a conversion between NumPy, C++ and Torch
propagators: their random streams and sampling maps are different. Native and
Torch records can be inspected without importing their execution runtimes.

Run ``python -m pyrpmd.pimd_checkpoint --help`` for the offline command line.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..core.checkpoint import CheckpointError, load_checkpoint
from ._pimd_checkpoint_core import (  # noqa: F401
    _DIGEST,
    _LEGACY_KINDS,
    _TORCH_KIND,
    _fingerprint,
    _integer,
    _invalid_constant,
    _json,
    _legacy_info,
    _legacy_rng,
    _native_info,
    _scalar,
    _state_arrays,
)
from .materials import migrate_legacy_checkpoint  # noqa: F401


def _torch_info(data):
    from ..core.trajectory import descriptor
    from ..workflows.torch_materials import CHECKPOINT_FIELDS as _FIELDS, validate_runtime as _validate_runtime

    if set(data.files) != _FIELDS:
        raise CheckpointError("Invalid Torch PIMD checkpoint fields")
    runtime = _json(data, "runtime")
    if runtime.get("normal_mode_layout") not in ("rfft", "rpmdrate"):
        raise CheckpointError("Invalid Torch PIMD normal-mode layout")
    if runtime.get("dtype") not in ("float32", "float64"):
        raise CheckpointError("Invalid Torch PIMD dtype")
    expected_itemsize = 4 if runtime.get("dtype") == "float32" else 8
    shape = _state_arrays(data, 4, expected_itemsize=expected_itemsize)
    step = _integer(_scalar(data, "step", "iu"), "step")
    time = _scalar(data, "time", "fiu")
    if not np.isfinite(time) or time < 0:
        raise CheckpointError("Invalid Torch PIMD checkpoint time")
    _scalar(data, "production_started", "b")
    _json(data, "sources")
    runtime = _validate_runtime(runtime, {"device": runtime.get("device"),
                                         "dtype": runtime.get("dtype"),
                                         "normal_mode_layout": runtime.get("normal_mode_layout")})
    for name in ("rng_sampling", "rng_production"):
        value = data[name]
        if value.dtype != np.uint8 or value.ndim != 1 or not value.size:
            raise CheckpointError(f"Invalid Torch PIMD checkpoint {name}")
    descriptors = [descriptor(value) for value in _json(data, "trajectories", list)]
    if len(descriptors) != shape[0]:
        raise CheckpointError("Torch PIMD trajectory count differs from batch state")
    runtime_summary = {name: runtime[name] for name in ("torch", "device", "normal_mode_layout")}
    if runtime.get("dtype") == "float32":
        runtime_summary["dtype"] = "float32"
    return {"engine": "torch", "storage": "stream", "step": step, "time_au": float(time),
            "replicas": shape[0], "frames_per_replica": [value["frames"] for value in descriptors],
            "fingerprint": _fingerprint(_scalar(data, "fingerprint", "US")),
            "rng": {"algorithm": "torch", "generators": 2},
            "runtime": runtime_summary,
            "external_trajectory_required": True}


def inspect_pimd_checkpoint(path):
    """Read local state metadata, without constructing a PES or execution engine.

    All NPZ members are integrity/CRC checked. The report does not certify a
    resume: checking the original run configuration, model files, runtime ABI
    and any external trajectory prefix remains the workflow reader's job.
    Native pre-envelope files additionally have their original state digest
    verified; unchecksummed legacy containers are explicitly identified.
    """
    with load_checkpoint(path) as data:
        kind = data.envelope.get("kind")
        if kind is None:
            if "metadata" in data:
                kind = _json(data, "metadata").get("format")
            elif {"elapsed", "rng", "q", "p"}.issubset(data.files):
                kind = "PyRPMD.materials-stream.v1" if "trajectory" in data else "PyRPMD.materials.v1"
        if not isinstance(kind, str):
            raise CheckpointError(f"Unsupported PIMD checkpoint kind: {kind!r}")
        if kind in _LEGACY_KINDS:
            info = _legacy_info(data, kind)
        elif kind == "pyrpmd.native-ensemble.v1":
            info = _native_info(data)
        elif kind == _TORCH_KIND:
            info = _torch_info(data)
        else:
            raise CheckpointError(f"Unsupported PIMD checkpoint kind: {kind!r}")
        info.update(path=str(Path(path).resolve()), payload_format=kind,
                    container_integrity=data.envelope["integrity"],
                    resume_validated=False, external_trajectory_verified=False,
                    arrays={name: {"shape": list(data[name].shape), "dtype": data[name].dtype.str}
                            for name in data.files})
        return info


def _saved_run(directory):
    from ..core.io import fingerprint, referenced_files, scoped_sys_path
    from ..engine.propagation import scientific_config
    from .run_state import read_identity as _read_identity, validate_resume_identity as _validate_resume_identity

    path = Path(directory).resolve()
    if path.name == "checkpoints":
        path = path.parent
    config = json.loads((path / "input" / "resolved.json").read_text(encoding="utf-8"))
    system = _read_identity(config, path)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    with scoped_sys_path(config.get("_base_directory")):
        _validate_resume_identity(config, system, path, manifest, referenced_files(config),
                                  fingerprint(scientific_config(config), system))
    return path, config, system


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="read checkpoint metadata without a PES or execution runtime")
    inspect.add_argument("checkpoint", type=Path)
    migrate = commands.add_parser("migrate", help="convert a stopped legacy replica's trajectory storage")
    migrate.add_argument("run", type=Path, help="run directory containing manifest.json and input/")
    migrate.add_argument("--storage", required=True, choices=("memory", "stream"))
    migrate.add_argument("--replica", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            result = inspect_pimd_checkpoint(args.checkpoint)
        else:
            path, config, system = _saved_run(args.run)
            saved = migrate_legacy_checkpoint(config, system, path, args.replica, storage=args.storage)
            result = inspect_pimd_checkpoint(saved["checkpoint"])
            result.update(complete=saved["complete"], frames=saved["frames"],
                          configured_resume_storage=config.get("output", {}).get("trajectory_storage", "stream"))
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

LEGACY_KINDS = _LEGACY_KINDS
TORCH_KIND = _TORCH_KIND
legacy_info = _legacy_info
native_info = _native_info
saved_run = _saved_run
torch_info = _torch_info
