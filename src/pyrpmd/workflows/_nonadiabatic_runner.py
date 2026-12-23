"""Shared NonadiabaticEnsembleRunner unifying scalar/extended/multistate ensembles."""
from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

from .. import __version__
from ..core.checkpoint import (
    ENVELOPE,
    SCHEMA,
    SCHEMA_VERSION,
    CheckpointError,
)
from ..core.io import (
    atomic_replace,
    atomic_write_text,
    fingerprint,
    fsync_directory,
    jsonable,
    write_json,
)
from ..core.system import System
from ..engine.propagation import scientific_config
from ..parallel import execution_plan, run_tasks

ROLES = ("nuclear", "electronic", "dynamics")


def _array_description(array: Any) -> dict[str, Any]:
    arr = np.asarray(array)
    if arr.dtype.hasobject:
        raise CheckpointError("Checkpoint object arrays are forbidden")
    return {
        "dtype": arr.dtype.str,
        "shape": list(arr.shape),
        "sha256": hashlib.sha256(arr.tobytes(order="C")).hexdigest(),
    }


def atomic_savez_fast(path, *, kind="arrays", sync_file=True, sync_dir=True, **arrays):
    """Write a verified v2 uncompressed NPZ with optional coalesced directory fsync."""
    if ENVELOPE in arrays:
        raise CheckpointError(f"{ENVELOPE} is reserved for the container schema")
    if not isinstance(kind, str) or not kind:
        raise CheckpointError("Checkpoint kind must be a nonempty string")
    payload = {name: np.array(value, copy=True) for name, value in arrays.items()}
    envelope = {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "kind": kind,
        "writer_version": __version__,
        "arrays": {name: _array_description(value) for name, value in payload.items()},
    }
    payload[ENVELOPE] = np.asarray(json.dumps(envelope, sort_keys=True, allow_nan=False))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            np.savez(stream, **payload)
            stream.flush()
            if sync_file:
                os.fsync(stream.fileno())
        atomic_replace(temporary, path)
        if sync_dir:
            fsync_directory(path.parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def streams_for_trajectory(config: dict[str, Any], index: int) -> tuple[np.random.Generator, ...]:
    """Return 3 deterministic RNG streams (nuclear, electronic, dynamics)."""
    return tuple(
        np.random.default_rng(np.random.SeedSequence(config["seed"], spawn_key=(int(index), role)))
        for role in range(3)
    )


def require_typed_array(value: np.ndarray, shape: tuple[int, ...], dtype: Any, label: str) -> None:
    if value.shape != shape or value.dtype != np.dtype(dtype) or not np.isfinite(value).all():
        raise CheckpointError(f"invalid checkpoint {label} shape, dtype or finite values")


def ensemble_sem(values: np.ndarray) -> np.ndarray | None:
    return None if len(values) < 2 else np.std(values, axis=0, ddof=1) / np.sqrt(len(values))


def decode_rng_states(raw_rngs: dict[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(raw_rngs, dict) or set(raw_rngs) != set(ROLES):
        raise CheckpointError("checkpoint random stream inventory mismatch")
    restored = []
    try:
        for role in ROLES:
            temporary = np.random.default_rng()
            temporary.bit_generator.state = raw_rngs[role]
            restored.append(copy.deepcopy(temporary.bit_generator.state))
    except (TypeError, ValueError, KeyError) as error:
        raise CheckpointError("invalid checkpoint random generator state") from error
    return restored


def validate_clock(data: dict[str, Any], config: dict[str, Any], label: str) -> tuple[int, float]:
    require_typed_array(data["step"], (), "int64", "step")
    require_typed_array(data["time"], (), "float64", "time")
    step, time = int(data["step"]), float(data["time"])
    target = config["ensemble"]["steps"]
    if not 0 <= step <= target or not np.isclose(time, step * config["dt_au"], rtol=2e-11, atol=1e-12):
        raise CheckpointError(f"invalid {label} checkpoint clock")
    return step, time


def expected_observation_steps(step: int, target: int, stride: int) -> np.ndarray:
    expected = np.arange(0, step + 1, stride, dtype=np.int64)
    if step == target and target % stride:
        expected = np.append(expected, np.int64(target))
    return expected


def write_populations_csv(
    path: Path, times: np.ndarray, fields: list[tuple[str, np.ndarray]], nstates: int
) -> None:
    text = io.StringIO()
    writer = csv.writer(text)
    writer.writerow(
        ["time_au"] + [f"{name}_{i}" for name, _ in fields for i in range(nstates)]
    )
    for frame, time in enumerate(times):
        writer.writerow(
            [time] + [float(values[frame, i]) for _, values in fields for i in range(nstates)]
        )
    atomic_write_text(path, text.getvalue())


class NonadiabaticEnsembleRunner:
    """Base/helper unifying trajectory execution, checkpointing, and reduction."""

    kind: str = ""
    result_kind: str = ""
    label: str = "nonadiabatic"
    uses_three_rngs: bool = True

    def make_driver(self, config: dict[str, Any], system: System, rng: Any, potential: Any = None) -> Any:
        raise NotImplementedError

    def initialize_state(self, config: dict[str, Any], system: System, dynamics: Any, streams: tuple) -> Any:
        raise NotImplementedError

    def history_names(self, method: str) -> tuple[str, ...]:
        raise NotImplementedError

    def state_names(self, method: str) -> tuple[str, ...]:
        raise NotImplementedError

    def observe(self, dynamics: Any, state: Any, method: str | None = None) -> dict[str, Any]:
        raise NotImplementedError

    def append_observation(
        self, history: dict[str, list[Any]], dynamics: Any, state: Any, method: str | None = None
    ) -> None:
        record = self.observe(dynamics, state, method)
        history["steps"].append(np.int64(state.step))
        for key, value in record.items():
            history[key].append(np.array(value, copy=True))

    def extra_checkpoint_metadata(self, config: dict[str, Any], state: Any) -> dict[str, Any]:
        return {}

    def serialize_state_arrays(self, state: Any, method: str) -> dict[str, np.ndarray]:
        raise NotImplementedError

    def save_checkpoint(
        self,
        path: Path,
        config: dict[str, Any],
        identity: str,
        index: int,
        state: Any,
        rng_source: Any,
        history: dict[str, list[Any]],
        *,
        sync_file: bool = True,
        sync_dir: bool = True,
        write_sidecar: bool = True,
    ) -> None:
        rng_meta = (
            {
                "rngs": {
                    role: copy.deepcopy(rng.bit_generator.state)
                    for role, rng in zip(ROLES, rng_source, strict=False)
                }
            }
            if self.uses_three_rngs
            else {"rng": copy.deepcopy(rng_source.bit_generator.state)}
        )
        metadata = {
            "format": self.kind,
            "physics_fingerprint": identity,
            "trajectory": int(index),
            "method": config["method"],
            **self.extra_checkpoint_metadata(config, state),
            **rng_meta,
        }
        arrays = {
            "metadata": np.asarray(json.dumps(jsonable(metadata), sort_keys=True, allow_nan=False)),
            "q": state.q,
            "p": state.p,
            "step": np.asarray(state.step, dtype=np.int64),
            "time": np.asarray(state.time, dtype=np.float64),
            **{"history_" + key: np.asarray(value) for key, value in history.items()},
            **self.serialize_state_arrays(state, config["method"]),
        }
        atomic_savez_fast(path, kind=self.kind, sync_file=sync_file, sync_dir=sync_dir, **arrays)

    def load_checkpoint(
        self,
        path: Path,
        config: dict[str, Any],
        identity: str,
        index: int,
        dynamics: Any,
        rng_source: Any,
    ) -> tuple[Any, dict[str, list[Any]]]:
        raise NotImplementedError

    def run_trajectory(self, task: tuple[dict[str, Any], dict[str, Any], str | Path, int]) -> str:
        config, system_data, directory, index = task
        system = System.from_dict(system_data)
        streams = streams_for_trajectory(config, index)
        dynamics = None
        state = None
        path = Path(directory) / "checkpoints" / f"nonadiabatic_{index:06d}.npz"
        failure = Path(directory) / "logs" / f"nonadiabatic_{index:06d}_failure.json"
        try:
            dynamics = self.make_driver(config, system, streams[2])
            identity = fingerprint(scientific_config(config), system)
            target = config["ensemble"]["steps"]
            stride = config["ensemble"]["sample_stride"]
            block = config["dynamics"]["block_steps"]
            rng_arg = streams if self.uses_three_rngs else streams[2]
            if path.exists():
                if not config.get("resume", False):
                    raise ValueError("existing trajectory requires resume")
                state, history = self.load_checkpoint(path, config, identity, index, dynamics, rng_arg)
            else:
                state = self.initialize_state(config, system, dynamics, streams)
                history = {key: [] for key in self.history_names(config["method"])}
                self.append_observation(history, dynamics, state, config["method"])
                done = state.step == target
                self.save_checkpoint(
                    path, config, identity, index, state, rng_arg, history, sync_file=done, sync_dir=done
                )
            while state.step < target:
                dynamics.step(state)
                if state.step % stride == 0 or state.step == target:
                    self.append_observation(history, dynamics, state, config["method"])
                if state.step % block == 0 or state.step == target:
                    done = state.step == target
                    self.save_checkpoint(
                        path, config, identity, index, state, rng_arg, history, sync_file=done, sync_dir=done
                    )
            if failure.exists():
                failure.unlink()
            return str(path)
        except BaseException as error:
            write_json(
                failure,
                {
                    "trajectory": int(index),
                    "last_in_memory_step": None if state is None else int(state.step),
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "checkpoint": str(path),
                    "resume_from_last_complete_checkpoint": True,
                },
            )
            raise
        finally:
            if dynamics is not None and hasattr(dynamics, "potential") and hasattr(dynamics.potential, "close"):
                dynamics.potential.close()

    def validate_execution(self, config: dict[str, Any], system: System) -> None:
        from . import validate_bond_constraint_workflow

        validate_bond_constraint_workflow(system, "nonadiabatic")
        plan = execution_plan(config["parallel"])
        if plan.backend not in ("serial", "process") or plan.mode != "serial" or plan.bead_workers != 1:
            raise ValueError(f"{self.label} ensembles support serial or trajectory-process execution")
        if config["dynamics"].get("loop_backend", "auto") not in ("auto", "python"):
            raise ValueError(f"{self.label} methods require loop_backend='auto' or 'python'")

    def prepare(self, config: dict[str, Any], system: System, *, numerical: bool = False) -> dict[str, Any]:
        raise NotImplementedError

    def run(self, config: dict[str, Any], system: System, directory: str | Path) -> dict[str, Any]:
        self.validate_execution(config, system)
        tasks = [
            (config, system.to_dict(), str(directory), index)
            for index in range(config["ensemble"]["trajectories"])
        ]
        run_tasks(self.run_trajectory, tasks, config["parallel"])
        return self.analyze(config, system, directory)

    def analyze(self, config: dict[str, Any], system: System, directory: str | Path) -> dict[str, Any]:
        raise NotImplementedError

    def collect_histories(
        self, config: dict[str, Any], system: System, directory: Path, identity: str
    ) -> list[dict[str, list[Any]]]:
        histories = []
        for index in range(config["ensemble"]["trajectories"]):
            streams = streams_for_trajectory(config, index)
            dynamics = self.make_driver(config, system, streams[2])
            try:
                rng_arg = streams if self.uses_three_rngs else streams[2]
                state, history = self.load_checkpoint(
                    directory / "checkpoints" / f"nonadiabatic_{index:06d}.npz",
                    config,
                    identity,
                    index,
                    dynamics,
                    rng_arg,
                )
                if state.step != config["ensemble"]["steps"]:
                    raise CheckpointError(
                        f"trajectory {index} is incomplete; resume before ensemble reduction"
                    )
                histories.append(history)
            finally:
                if hasattr(dynamics, "potential") and hasattr(dynamics.potential, "close"):
                    dynamics.potential.close()
        return histories
