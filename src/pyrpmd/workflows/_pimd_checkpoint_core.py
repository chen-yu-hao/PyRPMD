"""Legacy and native PIMD checkpoint header validation helpers."""

import json
import re

import numpy as np

from ..core.checkpoint import CheckpointError

_LEGACY_KINDS = {"PyRPMD.materials.v1": "memory",
                 "PyRPMD.materials-stream.v1": "stream"}
_TORCH_KIND = "PyRPMD.materials-torch.v1"
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")


def _scalar(data, name, kinds):
    if name not in data:
        raise CheckpointError(f"PIMD checkpoint is missing {name!r}")
    value = np.asarray(data[name])
    if value.shape != () or value.dtype.kind not in kinds:
        raise CheckpointError(f"Invalid PIMD checkpoint scalar {name!r}")
    return value.item()


def _invalid_constant(value):
    raise ValueError(f"Nonfinite JSON constant: {value}")


def _json(data, name, expected=dict):
    try:
        value = json.loads(_scalar(data, name, "US"), parse_constant=_invalid_constant)
    except (ValueError, TypeError) as error:
        raise CheckpointError(f"Invalid PIMD checkpoint JSON {name!r}") from error
    if not isinstance(value, expected):
        raise CheckpointError(f"Invalid PIMD checkpoint JSON {name!r}")
    return value


def _integer(value, name):
    if type(value) is not int or value < 0:
        raise CheckpointError(f"Invalid PIMD checkpoint {name}")
    return value


def _fingerprint(value):
    if not isinstance(value, str) or not _DIGEST.fullmatch(value):
        raise CheckpointError("Invalid PIMD checkpoint fingerprint")
    return value


def _state_arrays(data, dimensions, *, expected_itemsize=8):
    shape = None
    for name in ("q", "p"):
        if name not in data:
            raise CheckpointError(f"PIMD checkpoint is missing {name!r}")
        array = data[name]
        if (array.dtype.kind != "f" or array.dtype.itemsize != expected_itemsize
                or array.ndim != dimensions or array.shape[-1] != 3
                or any(n < 1 for n in array.shape) or not np.isfinite(array).all()
                or (shape is not None and array.shape != shape)):
            raise CheckpointError(f"Invalid PIMD checkpoint {name} state")
        shape = array.shape
    return shape


def _legacy_rng(state):
    """Validate the generator owned by the legacy workflow without drawing."""
    if (not isinstance(state, dict) or set(state) != {"bit_generator", "state", "has_uint32", "uinteger"}
            or state.get("bit_generator") != "PCG64"
            or not isinstance(state.get("state"), dict)
            or set(state["state"]) != {"state", "inc"}):
        raise CheckpointError("Invalid legacy PIMD PCG64 RNG state")
    integers = {**state["state"], "has_uint32": state["has_uint32"], "uinteger": state["uinteger"]}
    limits = {"state": 2**128, "inc": 2**128, "has_uint32": 2, "uinteger": 2**32}
    if (any(type(value) is not int or not 0 <= value < limits[name]
            for name, value in integers.items()) or state["state"]["inc"] % 2 != 1):
        raise CheckpointError("Invalid legacy PIMD PCG64 RNG state")
    try:
        # A separate, explicitly seeded generator cannot consume simulation or
        # global RNG state. The assignment also applies NumPy's format checks.
        generator = np.random.PCG64(0)
        generator.state = state
    except (TypeError, ValueError, OverflowError) as error:
        raise CheckpointError("Invalid legacy PIMD PCG64 RNG state") from error
    return "PCG64"


def _legacy_info(data, kind):
    from ..core.trajectory import descriptor

    shape = _state_arrays(data, 3)
    step = _integer(_scalar(data, "step", "iu"), "step")
    if _integer(_scalar(data, "elapsed", "iu"), "elapsed") != step:
        raise CheckpointError("Legacy PIMD checkpoint phase clocks differ")
    time = _scalar(data, "time", "fiu")
    if not np.isfinite(time) or time < 0:
        raise CheckpointError("Invalid legacy PIMD checkpoint time")
    algorithm = _legacy_rng(_json(data, "rng"))
    _json(data, "propagation")
    storage = _LEGACY_KINDS[kind]
    if storage == "stream":
        frames = descriptor(_json(data, "trajectory"))["frames"]
    else:
        if "sample_steps" not in data:
            raise CheckpointError("Legacy PIMD checkpoint is missing sample_steps")
        steps = data["sample_steps"]
        if (steps.ndim != 1 or steps.dtype.kind not in "iu" or np.any(steps < 0)
                or np.any(steps > step) or (len(steps) > 1 and np.any(steps[1:] <= steps[:-1]))):
            raise CheckpointError("Invalid legacy PIMD sample clock")
        frames, atoms = len(steps), shape[-2]
        for name, tail in (("positions", (atoms, 3)), ("velocities", (atoms, 3)),
                           ("radii_gyration_squared", (atoms,))):
            if name not in data:
                raise CheckpointError(f"Legacy PIMD checkpoint is missing {name}")
            value = data[name]
            if (value.dtype.kind != "f" or value.dtype.itemsize != 8
                    or value.shape != (frames, *tail) or not np.isfinite(value).all()):
                raise CheckpointError(f"Invalid legacy PIMD trajectory {name}")
        if "observables" not in data:
            raise CheckpointError("Legacy PIMD checkpoint is missing observables")
        values = data["observables"]
        if (values.dtype.kind != "f" or values.dtype.itemsize != 8 or values.ndim != 2
                or values.shape[0] != frames or values.shape[1] not in (2, 5)
                or not np.isfinite(values).all()):
            raise CheckpointError("Invalid legacy PIMD observables")
    return {"engine": "legacy", "storage": storage, "step": step,
            "time_au": float(time), "frames": frames,
            "fingerprint": _fingerprint(_scalar(data, "fingerprint", "US")),
            "rng": {"algorithm": algorithm, "generators": 1},
            "external_trajectory_required": storage == "stream"}


def _native_info(data):
    from ..engine.native_ensemble import CHECKPOINT_ARRAYS as _ARRAYS, CHECKPOINT_FORMAT as _FORMAT, state_digest as _state_digest

    metadata = _json(data, "metadata")
    expected = {"step", "force_evaluations", "rng", "format", "fingerprint", "digest"}
    if (set(data.files) != set(_ARRAYS) | {"metadata"} or set(metadata) != expected
            or metadata.get("format") != _FORMAT):
        raise CheckpointError("Invalid native PIMD checkpoint fields")
    shape = _state_arrays(data, 3)
    arrays = {name: data[name] for name in _ARRAYS}
    shapes = {"energy": (shape[0],), "force": shape, "virial": (shape[0], 3, 3),
              "cell": (3, 3), "cell_p": (3, 3)}
    for name, array in arrays.items():
        if (array.dtype.kind != "f" or array.dtype.itemsize != 8 or not np.isfinite(array).all()
                or (name in shapes and array.shape != shapes[name])):
            raise CheckpointError(f"Invalid native PIMD checkpoint {name}")
    _integer(metadata["force_evaluations"], "force_evaluations")
    if not isinstance(metadata["rng"], str) or not metadata["rng"]:
        raise CheckpointError("Invalid native PIMD serialized RNG")
    if metadata["digest"] != _state_digest({**metadata, **arrays}):
        raise CheckpointError("Native PIMD state digest differs")
    return {"engine": "native", "storage": "native-state",
            "step": _integer(metadata["step"], "step"),
            "fingerprint": _fingerprint(metadata["fingerprint"]),
            "rng": {"algorithm": "native-cxx17", "generators": 1},
            "state_digest_verified": True,
            # A workflow run additionally needs its journal and sample chunks;
            # a standalone NativeEnsemble uses only this state and its config.
            "external_trajectory_required": "for native PIMD workflow replay"}


