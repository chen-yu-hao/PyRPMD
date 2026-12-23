"""Shared distributed walker, MPI, and async-I/O engine for MetaD and OPES."""
from __future__ import annotations

import copy
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..workflows.warm_start import initial_ring
from ..core.checkpoint import atomic_savez, load_checkpoint
from ..core.units import parse_quantity
from ..engine.dynamics import Dynamics, State
from ..engine.propagation import loop_options
from ..sampling.walker_exchange import (
    AsyncWalkerStore,
    allgather_centers,
    ensure_manifest,
    make_record,
    mpi_world,
    read_committed_records,
    validate_record,
)
from ._walker_failures import (
    record_async_checkpoint_failure,
    record_walker_failure,
    walker_failure_path,
)
from .abf import _fsal_integrate
from .biased_sampling import (
    SamplingRuntime,
    _copy_propagation_stats,
    _copy_rng_state,
    _make_history_fsal,
    _restore_rollback_token,
    _rollback_token,
    supersede_failure,
)
from .common import fingerprint_matches
from .sampling import checkpoint_cv_config


def async_identity(
    config: dict[str, Any],
    *,
    mpi_world_fn: Callable[[], Any] = mpi_world,
    mpi_label: str = "an MPI launch",
) -> int:
    """Resolve the zero-based walker ID from env vars or MPI communicator."""
    walkers = config["sampling"]["replicas"]
    raw = os.environ.get("PYRPMD_WALKER_ID")
    if raw is not None:
        try:
            walker = int(raw)
        except ValueError as error:
            raise ValueError("PYRPMD_WALKER_ID must be an integer") from error
        if not 0 <= walker < walkers:
            raise ValueError("PYRPMD_WALKER_ID is outside sampling.replicas")
        declared = os.environ.get("PYRPMD_WALKERS")
        if declared is not None and int(declared) != walkers:
            raise ValueError("PYRPMD_WALKERS differs from sampling.replicas")
        return walker
    try:
        comm = mpi_world_fn()
    except RuntimeError as error:
        raise RuntimeError(f"async-files requires PYRPMD_WALKER_ID or {mpi_label}") from error
    if comm.Get_size() != walkers:
        raise ValueError("async-files MPI size must equal sampling.replicas")
    return comm.Get_rank()


def peer_logs_changed(exchange: Any) -> bool:
    """Return True if any peer log size differs from cached reader offsets."""
    offsets = getattr(exchange, "_offsets", None)
    if not isinstance(offsets, dict):
        return True
    for index in range(exchange.walkers):
        path = exchange.log_path(index)
        try:
            size = os.stat(path).st_size
        except FileNotFoundError:
            size = 0
        if size != offsets.get(str(index), 0):
            return True
    return False


def root_collective(comm: Any, operation: Callable[[], Any], label: str) -> Any:
    """Run a root-only operation without stranding peers on an exception."""
    payload = failure = None
    if comm.Get_rank() == 0:
        try:
            payload = operation()
        except BaseException as error:
            failure = f"{type(error).__name__}: {error}"
    failure = comm.bcast(failure, root=0)
    if failure is not None:
        raise RuntimeError(f"{label} failed on MPI root: {failure}")
    return comm.bcast(payload, root=0)


@dataclass(frozen=True)
class DistributedWalkerSpec:
    """Method-specific bias, schema, and step hooks for distributed walkers."""

    method: str
    mpi_kind: str
    async_kind: str
    seed_tag: int
    mpi_checkpoint_name: str
    async_checkpoint_prefix: str
    async_label: str
    mpi_label: str
    mpi_error_prefix: str
    resolve_fn: Callable[[dict[str, Any], Any], tuple[Any, Any, dict[str, Any]]]
    validate_shared_fn: Callable[[dict[str, Any], dict[str, Any]], int]
    shared_fingerprint_fn: Callable[..., str]
    make_provider_fn: Callable[[dict[str, Any], Any], Any]
    new_bias_fn: Callable[..., Any]
    bias_state_field: str  # "records" for MetaD, "bias_state" for OPES
    serialize_bias_fn: Callable[[Any], Any]
    bias_records_from_state_fn: Callable[[Any], list[dict[str, Any]]]
    mpi_deposit_fn: Callable[[Any, np.ndarray, int, float], None]
    mpi_failure_bias_state_fn: Callable[[Any], dict[str, Any]]
    validate_mpi_bias_fn: Callable[[Any, dict[str, Any], int, int, float], None]
    analyze_async_fn: Callable[..., Any]
    analyze_mpi_fn: Callable[..., Any]
    mpi_summary_postprocess_fn: Callable[[Any, Any, bool], Any] | None = None
    pass_fixed_atoms_to_dynamics: bool = False
    store_energies: bool = False
    store_configurations: bool = False
    use_sampler: bool = False
    sampler_factory: Callable[[dict[str, Any]], Any] | None = None
    walls_factory: Callable[[dict[str, Any], Any], Any] | None = None
    active_bias_fn: Callable[[Any, Any, int, dict[str, Any], dict[str, Any]], Any] | None = None
    mpi_rollback_bias_fn: Callable[[Any, int], None] | None = None
    mpi_bias_count_fn: Callable[[Any], int] | None = None
    record_python_step: bool = False
    async_mpi_label: str = "an MPI launch"


def async_path(spec: DistributedWalkerSpec, output: str | Path, walker: int) -> Path:
    return Path(output) / "checkpoints" / f"{spec.async_checkpoint_prefix}_{walker:04d}.npz"


def mpi_path(spec: DistributedWalkerSpec, output: str | Path) -> Path:
    return Path(output) / "checkpoints" / spec.mpi_checkpoint_name


def _validate_rng_state(rng_state: Any, label: str) -> None:
    try:
        np.random.default_rng().bit_generator.state = rng_state
    except (TypeError, ValueError, KeyError) as error:
        raise ValueError(f"invalid {label} RNG state") from error


def _validate_operator_and_propagation(
    data: Any, *, walkers: int | None, label: str
) -> tuple[Any, Any]:
    if "propagation" not in data:
        raise ValueError(f"{label} checkpoint missing propagation statistics")
    try:
        propagation = json.loads(str(data["propagation"]))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} checkpoint has invalid propagation metadata") from error
    op_key = "operator_states" if walkers is not None else "operator_state"
    if op_key not in data:
        raise ValueError(f"{label} checkpoint missing {op_key}")
    try:
        operator_state = json.loads(str(data[op_key]))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} checkpoint has invalid {op_key}") from error
    if walkers is not None:
        if not isinstance(propagation, list) or len(propagation) != walkers:
            raise ValueError(f"{label} per-walker propagation inventory is invalid")
        if not isinstance(operator_state, list) or len(operator_state) != walkers:
            raise ValueError(f"{label} per-walker operator inventory is invalid")
    else:
        if not isinstance(propagation, dict):
            raise ValueError(f"{label} propagation inventory is invalid")
        if operator_state is not None and not isinstance(operator_state, dict):
            raise ValueError(f"{label} operator_state inventory is invalid")
    return propagation, operator_state


def _validate_clock_and_step(
    data: Any,
    config: dict[str, Any],
    options: dict[str, Any],
    *,
    label: str,
) -> tuple[int, float]:
    elapsed_array = np.asarray(data["elapsed"])
    if (
        elapsed_array.shape != ()
        or elapsed_array.dtype.kind not in "iu"
        or not 0 <= int(elapsed_array) <= options["neq"] + options["nprod"]
    ):
        raise ValueError(f"{label} checkpoint has an invalid clock")
    elapsed = int(elapsed_array)
    if "step" not in data:
        raise ValueError(f"{label} checkpoint missing step")
    step_array = np.asarray(data["step"])
    if step_array.shape != () or step_array.dtype.kind not in "iu" or int(step_array) != elapsed:
        raise ValueError(f"{label} state step disagrees with clock")
    dt = config["sampling"].get("dt_au", config["dt_au"])
    if not np.isclose(float(data["time"]), elapsed * dt, rtol=1e-10, atol=1e-12):
        raise ValueError(f"{label} time disagrees with clock")
    return elapsed, dt


def read_async_walker(
    spec: DistributedWalkerSpec,
    config: dict[str, Any],
    system: Any,
    output: str | Path,
    walker: int,
    cv: Any,
    options: dict[str, Any],
) -> dict[str, Any]:
    path = async_path(spec, output, walker)
    label = spec.async_label
    with load_checkpoint(path, expected_kind=spec.async_kind, require_integrity=True) as data:
        fp_extra = (
            {"shared_metadynamics": 2, "walkers_mode": "async-files", "walker": walker}
            if spec.method == "metadynamics"
            else {"opes_shared": 1, "walkers_mode": "async-files", "walker": walker}
        )
        if not fingerprint_matches(data["fingerprint"], checkpoint_cv_config(config), system, fp_extra):
            raise ValueError(f"{label} checkpoint physics differs")
        elapsed, _ = _validate_clock_and_step(data, config, options, label=label)
        shape = (config["beads"], len(system.masses), 3)
        if (
            data["q"].shape != shape
            or data["p"].shape != shape
            or not np.isfinite(data["q"]).all()
            or not np.isfinite(data["p"]).all()
        ):
            raise ValueError(f"{label} state shape or values mismatch")
        expected = max(0, elapsed - options["neq"]) // options["interval"]
        samples = data["samples"].copy()
        steps = data["sample_steps"].copy()
        sampled_bias = data["sample_bias"].copy()
        expected_steps = options["neq"] + np.arange(1, expected + 1) * options["interval"]
        if (
            samples.shape != (expected, cv.dimension)
            or steps.shape != (expected,)
            or not np.array_equal(steps, expected_steps)
            or sampled_bias.shape != (expected,)
            or not np.isfinite(samples).all()
            or not np.isfinite(sampled_bias).all()
        ):
            raise ValueError(f"invalid {label} samples")
        energies = None
        if spec.store_energies:
            energies = data["sample_energies"].copy()
            if energies.shape != (expected,) or not np.isfinite(energies).all():
                raise ValueError(f"{label} samples disagree with clock")
        configurations = None
        if spec.store_configurations:
            configurations = data["configurations"].copy()
            expected_shape = (expected, *shape) if options["store_configurations"] else (0, *shape)
            if configurations.shape != expected_shape or not np.isfinite(configurations).all():
                raise ValueError(f"invalid {label} configurations")
        rng = json.loads(str(data["rng"]))
        _validate_rng_state(rng, label)
        propagation, operator_state = _validate_operator_and_propagation(data, walkers=None, label=label)
        pending = json.loads(str(data["pending_record"])) if "pending_record" in data else None
        if pending is not None:
            pending = validate_record(pending, method=spec.method, walker=walker)
        bias_payload = json.loads(str(data[spec.bias_state_field]))
        spec.new_bias_fn(cv, config, options, bias_payload)
        result: dict[str, Any] = {
            "elapsed": elapsed,
            "q": data["q"].copy(),
            "p": data["p"].copy(),
            "rng": rng,
            spec.bias_state_field: bias_payload,
            "exchange": json.loads(str(data["exchange"])),
            "pending_record": pending,
            "samples": list(samples),
            "sample_steps": list(steps),
            "sample_bias": list(sampled_bias),
            "propagation": propagation,
            "operator_state": operator_state,
            "checkpoint": str(path),
        }
        if energies is not None:
            result["sample_energies"] = list(energies)
        if configurations is not None:
            result["configurations"] = list(configurations)
        return result


def collect_async_walkers(
    spec: DistributedWalkerSpec,
    config: dict[str, Any],
    system: Any,
    output: str | Path,
    cv: Any,
    options: dict[str, Any],
    *,
    return_data: bool,
) -> Any:
    walkers = config["sampling"]["replicas"]
    streams = [read_async_walker(spec, config, system, output, index, cv, options) for index in range(walkers)]
    records: list[dict[str, Any]] = []
    log_dir = Path(output) / "walkers" / spec.method
    ensure_manifest(
        log_dir,
        {
            "schema_version": 1,
            "method": spec.method,
            "walkers": walkers,
            "fingerprint": spec.shared_fingerprint_fn(config, system, "async-files"),
        },
    )
    for index in range(walkers):
        local, _ = read_committed_records(
            log_dir / f"walker-{index:04d}.jsonl", 0, method=spec.method, walker=index
        )
        records.extend(local)
    committed = {(record["event"]["walker"], record["event"]["sequence"]): record for record in records}
    label = spec.async_label
    for index, stream in enumerate(streams):
        expected = max(0, stream["elapsed"] - options["neq"]) // options["pace"]
        owned = [record for record in records if record["event"]["walker"] == index]
        if len(owned) != expected:
            raise ValueError(
                f"{label} log count disagrees with its walker checkpoint; resume that walker"
            )
        for raw in spec.bias_records_from_state_fn(stream[spec.bias_state_field]):
            saved_record = validate_record(raw, method=spec.method)
            identity = (saved_record["event"]["walker"], saved_record["event"]["sequence"])
            if committed.get(identity) != saved_record:
                raise ValueError(
                    f"{label} checkpoint references a missing or conflicting log record"
                )
        pending = stream["pending_record"]
        if pending is not None:
            identity = (pending["event"]["walker"], pending["event"]["sequence"])
            if committed.get(identity) != pending:
                raise ValueError(
                    f"{label} has an unpublished pending record; resume that walker"
                )
    clocks = [np.asarray(stream["sample_steps"]) for stream in streams]
    if any(not np.array_equal(clocks[0], clock) for clock in clocks[1:]):
        raise ValueError(f"{label} sample clocks differ")
    return spec.analyze_async_fn(
        config, system, output, cv, options, streams, records, clocks[0], log_dir, return_data=return_data
    )


def _create_dynamics(
    spec: DistributedWalkerSpec,
    provider: Any,
    config: dict[str, Any],
    system: Any,
    walker_index: int,
) -> Dynamics:
    extra = {}
    if spec.pass_fixed_atoms_to_dynamics:
        extra["fixed_atoms"] = system.fixed_atoms
        extra["fixed_positions"] = system.geometry
    return Dynamics(
        provider,
        system.masses,
        config["beta"],
        config["beads"],
        config["sampling"].get("dt_au", config["dt_au"]),
        seed=np.random.SeedSequence([int(config.get("seed", 0)), spec.seed_tag, walker_index]),
        native=config.get("native", config.get("dynamics", {}).get("native", True)),
        threads=config.get("parallel", {}).get("threads_per_rank", 1),
        **extra,
        **loop_options(config),
    )


def run_async_walker(
    spec: DistributedWalkerSpec,
    config: dict[str, Any],
    system: Any,
    output: str | Path,
    *,
    mpi_world_fn: Callable[[], Any] = mpi_world,
    return_data: bool = False,
) -> Any:
    cv, _, options = spec.resolve_fn(config, system)
    checked = copy.deepcopy(config)
    checked["parallel"] = {}
    walkers = spec.validate_shared_fn(checked, options)
    walker = async_identity(config, mpi_world_fn=mpi_world_fn, mpi_label=spec.async_mpi_label)
    sampler = spec.sampler_factory(config) if spec.use_sampler and spec.sampler_factory else None
    checkpoint = async_path(spec, output, walker)
    restored = (
        read_async_walker(spec, config, system, output, walker, cv, options)
        if checkpoint.exists()
        else None
    )
    provider = spec.make_provider_fn(config, system)
    dynamics = None
    try:
        dynamics = _create_dynamics(spec, provider, config, system, walker)
        if restored is None:
            state = State(initial_ring(config, system), dynamics.sample_momenta())
            bias = spec.new_bias_fn(cv, config, options)
            elapsed = 0
            saved: dict[str, list[Any]] = {
                "samples": [],
                "sample_steps": [],
                "sample_bias": [],
            }
            if spec.store_energies:
                saved["sample_energies"] = []
            if spec.store_configurations:
                saved["configurations"] = []
            exchange_state = None
            pending_record = None
        else:
            elapsed = restored["elapsed"]
            state = State(
                restored["q"],
                restored["p"],
                elapsed,
                elapsed * config["sampling"].get("dt_au", config["dt_au"]),
            )
            if spec.pass_fixed_atoms_to_dynamics:
                dynamics.integrator._check(state.q, state.p)
                dynamics._check_fixed(state.q, state.p)
            dynamics.rng.bit_generator.state = restored["rng"]
            dynamics.propagation_stats = restored["propagation"]
            if (
                sampler is not None
                and sampler.operator_checkpoint
                and restored["operator_state"] is not None
            ):
                dynamics.load_operator_state_dict(restored["operator_state"])
            bias = spec.new_bias_fn(cv, config, options, restored[spec.bias_state_field])
            saved = {
                key: restored[key]
                for key in (
                    "samples",
                    "sample_steps",
                    "sample_bias",
                    *(("sample_energies",) if spec.store_energies else ()),
                    *(("configurations",) if spec.store_configurations else ()),
                )
            }
            exchange_state = restored["exchange"]
            pending_record = restored.get("pending_record")

        walls = spec.walls_factory(config, system) if spec.walls_factory is not None else None
        log_dir = Path(output) / "walkers" / spec.method
        with AsyncWalkerStore(
            log_dir,
            method=spec.method,
            walker=walker,
            walkers=walkers,
            state=exchange_state,
            identity={
                "schema_version": 1,
                "method": spec.method,
                "walkers": walkers,
                "fingerprint": spec.shared_fingerprint_fn(config, system, "async-files"),
            },
        ) as exchange:
            if restored is None and exchange.next_sequence:
                raise ValueError(
                    f"{spec.async_label} log exists without its walker checkpoint"
                )
            bias.merge_records(exchange.poll().records)
            walker_fp = spec.shared_fingerprint_fn(config, system, "async-files", walker=walker)
            shape = (config["beads"], system.natoms, 3)
            has_op = bool(sampler is not None and sampler.operator_checkpoint)

            def save() -> None:
                extra_arrays: dict[str, Any] = {}
                if spec.store_energies:
                    extra_arrays["sample_energies"] = np.asarray(saved["sample_energies"])
                if spec.store_configurations:
                    extra_arrays["configurations"] = np.asarray(saved["configurations"]).reshape(
                        -1, *shape
                    )
                atomic_savez(
                    checkpoint,
                    kind=spec.async_kind,
                    fingerprint=walker_fp,
                    elapsed=elapsed,
                    step=elapsed,
                    time=state.time,
                    q=state.q,
                    p=state.p,
                    rng=json.dumps(dynamics.rng.bit_generator.state),
                    **{spec.bias_state_field: json.dumps(spec.serialize_bias_fn(bias), allow_nan=False)},
                    exchange=json.dumps(exchange.state_dict(), allow_nan=False),
                    pending_record=json.dumps(pending_record, allow_nan=False),
                    sample_steps=np.asarray(saved["sample_steps"], dtype=np.int64),
                    samples=np.asarray(saved["samples"]).reshape(-1, cv.dimension),
                    sample_bias=np.asarray(saved["sample_bias"]),
                    propagation=json.dumps(dynamics.propagation_stats),
                    operator_state=json.dumps(dynamics.operator_state_dict() if has_op else None),
                    **extra_arrays,
                )

            if pending_record is not None:
                exchange.ensure_record(pending_record)
                bias.merge_records(exchange.poll().records)
                pending_record = None
            save()

            sampling = config["sampling"]
            checkpoint_steps = config.get("output", {}).get("checkpoint_steps", 1000)
            total_steps = options["neq"] + options["nprod"]
            neq = options["neq"]
            interval = options["interval"]
            pace = options["pace"]
            poll_stride = max(1, min(pace, 10))

            if sampler is not None:
                from ._opes_config import _DistributedFESSampler
                from ..engine import propagation as _prop_mod

                orig_methods = getattr(_prop_mod, "original_methods", _prop_mod._original_methods)
                thermostat = sampler.thermostat
                pile_gamma = sampler.gamma_centroid if thermostat == "pile-l" else 0.0
                andersen_interval = (
                    sampler._interval
                    if type(sampler) is _DistributedFESSampler
                    else sampling.get("andersen_interval", 10)
                )
                fsal_sampler = (
                    sampler._delegate
                    if (
                        type(sampler) is _DistributedFESSampler
                        and orig_methods(sampler, {"step": _DistributedFESSampler._ORIG_STEP})
                    )
                    else sampler
                )
                runtime = SamplingRuntime(state, operator_checkpoint=sampler.operator_checkpoint)
            else:
                thermostat = sampling.get("thermostat", "andersen")
                pile_gamma = (
                    parse_quantity(sampling.get("gamma_centroid", "0.01 fs^-1"), "frequency")
                    if thermostat == "pile-l"
                    else 0.0
                )
                pile_method = sampling.get("integrator")
                andersen_interval = sampling.get("andersen_interval", 10)
                fsal_sampler = None
                runtime = SamplingRuntime(state)

            fsal = _make_history_fsal(
                runtime,
                dynamics,
                sampling,
                fsal_sampler,
                getattr(dynamics, "plan", None) is not None and dynamics.plan.active,
                pile_gamma,
            )

            while elapsed < total_steps:
                if elapsed % poll_stride == 0 and peer_logs_changed(exchange):
                    if bias.merge_records(exchange.poll().records) and fsal is not None:
                        fsal.bias_valid = False
                if fsal is not None:
                    np.copyto(fsal.backup_q, state.q)
                    np.copyto(fsal.backup_p, state.p)
                    step0, time0 = state.step, state.time
                    old_rng = _copy_rng_state(dynamics.rng)
                    old_stats = None
                    old_operator = None
                else:
                    previous = state.copy()
                    old_rng = _copy_rng_state(dynamics.rng)
                    old_stats = _copy_propagation_stats(dynamics.propagation_stats)
                    old_operator = _rollback_token(dynamics) if has_op else None

                production = elapsed + 1 - neq
                record = production > 0 and production % interval == 0
                deposit = production > 0 and production % pace == 0
                try:
                    active = (
                        spec.active_bias_fn(bias, walls, elapsed, options, config)
                        if spec.active_bias_fn is not None
                        else bias
                    )
                    if fsal is not None:
                        if thermostat == "andersen" and state.step % andersen_interval == 0:
                            state.p[:] = dynamics.sample_momenta()
                        _fsal_integrate(fsal, state, active)
                    elif sampler is not None:
                        sampler.step(dynamics, state, active)
                    elif thermostat == "pile-l":
                        dynamics.sample_step(
                            state, active, gamma_centroid=pile_gamma, method=pile_method
                        )
                    else:
                        if state.step % andersen_interval == 0:
                            state.p[:] = dynamics.sample_momenta()
                        dynamics.step(state, active)

                    value, observed, energy = _measure_async_step(
                        spec, cv, state, bias, dynamics, fsal, record=record, deposit=deposit
                    )
                except BaseException:
                    if fsal is not None:
                        np.copyto(state.q, fsal.backup_q)
                        np.copyto(state.p, fsal.backup_p)
                        state.step, state.time = step0, time0
                        fsal.invalidate()
                    else:
                        state = previous
                        if old_stats is not None:
                            dynamics.propagation_stats = old_stats
                        if old_operator is not None:
                            _restore_rollback_token(dynamics, old_operator)
                    dynamics.rng.bit_generator.state = old_rng
                    save()
                    raise

                elapsed += 1
                if spec.record_python_step:
                    dynamics._record_python_steps(1)
                if record:
                    saved["samples"].append(value.copy())
                    saved["sample_steps"].append(elapsed)
                    saved["sample_bias"].append(observed)
                    if spec.store_energies:
                        saved["sample_energies"].append(energy)
                    if spec.store_configurations and options["store_configurations"]:
                        saved["configurations"].append(state.q.copy())
                if deposit:
                    payload = bias.prepare_local_payload(value)
                    pending_record = make_record(
                        spec.method,
                        walker,
                        exchange.next_sequence,
                        step=state.step,
                        time=state.time,
                        payload=payload,
                    )
                    save()
                    exchange.ensure_record(pending_record)
                    if bias.merge_records(exchange.poll().records) and fsal is not None:
                        fsal.bias_valid = False
                    pending_record = None
                    if elapsed % checkpoint_steps == 0:
                        save()
                elif elapsed % checkpoint_steps == 0:
                    save()
            bias.merge_records(exchange.poll().records)
            save()

        return _finalize_async_walker_run(
            spec, config, system, output, walker, walkers, checkpoint,
            cv, options, elapsed, return_data=return_data,
        )
    except Exception as error:
        record_async_checkpoint_failure(
            output, spec.method, walker, dynamics, cv, error,
            options=options, checkpoint=checkpoint,
        )
        raise
    finally:
        if hasattr(provider, "close"):
            provider.close()


def _finalize_async_walker_run(
    spec, config, system, output, walker, walkers, checkpoint,
    cv, options, elapsed, *, return_data,
):
    supersede_failure(
        walker_failure_path(output, spec.method, "async-files", walker),
        checkpoint=checkpoint,
        elapsed_steps=elapsed,
    )
    if all(async_path(spec, output, index).exists() for index in range(walkers)):
        streams = [
            read_async_walker(spec, config, system, output, index, cv, options)
            for index in range(walkers)
        ]
        if all(stream["elapsed"] == options["neq"] + options["nprod"] for stream in streams):
            return collect_async_walkers(
                spec, config, system, output, cv, options, return_data=return_data
            )
    return {
        "task": spec.method,
        "status": "walker_complete_pending_merge",
        "walkers_mode": "async-files",
        "walker": walker,
        "checkpoint": str(checkpoint),
        "converged": False,
    }


def read_mpi_checkpoint_root(
    spec: DistributedWalkerSpec,
    config: dict[str, Any],
    system: Any,
    output: str | Path,
    cv: Any,
    options: dict[str, Any],
) -> dict[str, Any] | None:
    path = mpi_path(spec, output)
    if not path.exists():
        return None
    label = spec.mpi_label
    with load_checkpoint(path, expected_kind=spec.mpi_kind, require_integrity=True) as data:
        fp_extra = (
            {"shared_metadynamics": 2, "walkers_mode": "mpi-sync"}
            if spec.method == "metadynamics"
            else {"opes_shared": 1, "walkers_mode": "mpi-sync"}
        )
        if not fingerprint_matches(data["fingerprint"], checkpoint_cv_config(config), system, fp_extra):
            raise ValueError(f"{label} checkpoint physics differs")
        walkers = config["sampling"]["replicas"]
        elapsed, dt = _validate_clock_and_step(data, config, options, label=label)
        shape = (walkers, config["beads"], len(system.masses), 3)
        if (
            data["q"].shape != shape
            or data["p"].shape != shape
            or not np.isfinite(data["q"]).all()
            or not np.isfinite(data["p"]).all()
        ):
            raise ValueError(f"{label} state shape or values mismatch")
        expected = max(0, elapsed - options["neq"]) // options["interval"]
        steps = data["sample_steps"].copy()
        expected_steps = options["neq"] + np.arange(1, expected + 1) * options["interval"]
        if not np.array_equal(steps, expected_steps):
            raise ValueError(f"{label} sample clock is inconsistent")
        samples = data["samples"].copy()
        sampled_bias = data["sample_bias"].copy()
        if (
            samples.shape != (expected, walkers, cv.dimension)
            or sampled_bias.shape != (expected, walkers)
            or not np.isfinite(samples).all()
            or not np.isfinite(sampled_bias).all()
        ):
            raise ValueError(f"{label} samples are invalid")
        energies = None
        if spec.store_energies:
            energies = data["sample_energies"].copy()
            if energies.shape != (expected, walkers) or not np.isfinite(energies).all():
                raise ValueError(f"{label} sample energies disagree with clock")
        configurations = None
        if spec.store_configurations:
            configurations = data["configurations"].copy()
            expected_config = (expected, *shape) if options["store_configurations"] else (0, *shape)
            if configurations.shape != expected_config or not np.isfinite(configurations).all():
                raise ValueError(f"{label} configurations are invalid")
        rng = json.loads(str(data["rng"]))
        if not isinstance(rng, list) or len(rng) != walkers:
            raise ValueError(f"{label} RNG inventory is invalid")
        for state in rng:
            _validate_rng_state(state, label)
        propagation, operator_states = _validate_operator_and_propagation(
            data, walkers=walkers, label=label
        )
        bias_key = "hills" if spec.method == "metadynamics" else "bias_state"
        bias_payload = json.loads(str(data[bias_key]))
        bias = spec.new_bias_fn(cv, config, options, bias_payload)
        spec.validate_mpi_bias_fn(bias, options, walkers, elapsed, dt)
        result: dict[str, Any] = {
            "elapsed": elapsed,
            "q": data["q"].copy(),
            "p": data["p"].copy(),
            "rng": rng,
            bias_key: bias_payload,
            "sample_steps": list(steps),
            "samples": list(samples),
            "sample_bias": list(sampled_bias),
            "propagation": propagation,
            "operator_states": operator_states,
        }
        if energies is not None:
            result["sample_energies"] = list(energies)
        if configurations is not None:
            result["configurations"] = list(configurations)
        return result


def run_mpi_walkers(
    spec: DistributedWalkerSpec,
    config: dict[str, Any],
    system: Any,
    output: str | Path,
    *,
    mpi_world_fn: Callable[[], Any] = mpi_world,
    return_data: bool = False,
) -> Any:
    comm = mpi_world_fn()
    cv, _, options = spec.resolve_fn(config, system)
    checked = copy.deepcopy(config)
    checked["parallel"] = {}
    walkers = spec.validate_shared_fn(checked, options)
    if comm.Get_size() != walkers:
        raise ValueError(f"{spec.mpi_label} needs {walkers} MPI ranks, got {comm.Get_size()}")
    rank = comm.Get_rank()
    sampler = spec.sampler_factory(config) if spec.use_sampler and spec.sampler_factory else None
    has_op = bool(sampler is not None and sampler.operator_checkpoint)
    checkpoint = mpi_path(spec, output)
    restored = root_collective(
        comm,
        lambda: read_mpi_checkpoint_root(spec, config, system, output, cv, options),
        f"{spec.mpi_label} checkpoint read",
    )
    provider = spec.make_provider_fn(config, system)
    try:
        dynamics = _create_dynamics(spec, provider, config, system, rank)
        bias_key = "hills" if spec.method == "metadynamics" else "bias_state"
        if restored is None:
            state = State(initial_ring(config, system), dynamics.sample_momenta())
            bias = spec.new_bias_fn(cv, config, options)
            elapsed = 0
            saved: dict[str, list[Any]] = {
                "samples": [],
                "sample_steps": [],
                "sample_bias": [],
            }
            if spec.store_energies:
                saved["sample_energies"] = []
            if spec.store_configurations:
                saved["configurations"] = []
        else:
            elapsed = restored["elapsed"]
            state = State(
                restored["q"][rank],
                restored["p"][rank],
                elapsed,
                elapsed * config["sampling"].get("dt_au", config["dt_au"]),
            )
            if spec.pass_fixed_atoms_to_dynamics:
                dynamics.integrator._check(state.q, state.p)
                dynamics._check_fixed(state.q, state.p)
            dynamics.rng.bit_generator.state = restored["rng"][rank]
            dynamics.propagation_stats = restored["propagation"][rank]
            if has_op and restored["operator_states"][rank] is not None:
                dynamics.load_operator_state_dict(restored["operator_states"][rank])
            bias = spec.new_bias_fn(cv, config, options, restored[bias_key])
            saved = {
                key: restored[key]
                for key in (
                    "samples",
                    "sample_steps",
                    "sample_bias",
                    *(("sample_energies",) if spec.store_energies else ()),
                    *(("configurations",) if spec.store_configurations else ()),
                )
            }
        walls = spec.walls_factory(config, system) if spec.walls_factory is not None else None
        shape = (walkers, config["beads"], system.natoms, 3)

        def save() -> None:
            local = {
                "q": state.q.copy(),
                "p": state.p.copy(),
                "rng": copy.deepcopy(dynamics.rng.bit_generator.state),
                "propagation": copy.deepcopy(dynamics.propagation_stats),
                "operator": dynamics.operator_state_dict() if has_op else None,
            }
            gathered = comm.gather(local, root=0)

            def commit() -> bool:
                extra_arrays: dict[str, Any] = {}
                if spec.store_energies:
                    extra_arrays["sample_energies"] = np.asarray(
                        saved["sample_energies"]
                    ).reshape(-1, walkers)
                if spec.store_configurations:
                    extra_arrays["configurations"] = np.asarray(
                        saved["configurations"]
                    ).reshape(-1, *shape)
                bias_serialized = (
                    bias.hills if spec.method == "metadynamics" else bias.state_dict()
                )
                atomic_savez(
                    checkpoint,
                    kind=spec.mpi_kind,
                    fingerprint=spec.shared_fingerprint_fn(config, system, "mpi-sync"),
                    elapsed=elapsed,
                    step=elapsed,
                    time=state.time,
                    q=np.stack([item["q"] for item in gathered]),
                    p=np.stack([item["p"] for item in gathered]),
                    rng=json.dumps([item["rng"] for item in gathered]),
                    **{bias_key: json.dumps(bias_serialized, allow_nan=False)},
                    sample_steps=np.asarray(saved["sample_steps"], dtype=np.int64),
                    samples=np.asarray(saved["samples"]).reshape(-1, walkers, cv.dimension),
                    sample_bias=np.asarray(saved["sample_bias"]).reshape(-1, walkers),
                    propagation=json.dumps([item["propagation"] for item in gathered]),
                    operator_states=json.dumps([item["operator"] for item in gathered]),
                    **extra_arrays,
                )
                return True

            root_collective(comm, commit, f"{spec.mpi_label} checkpoint write")

        save()
        sampling = config["sampling"]
        while elapsed < options["neq"] + options["nprod"]:
            previous = state.copy()
            old_rng = copy.deepcopy(dynamics.rng.bit_generator.state)
            old_stats = copy.deepcopy(dynamics.propagation_stats)
            old_operator = dynamics.operator_state_dict() if has_op else None
            bias_count = spec.mpi_bias_count_fn(bias) if spec.mpi_bias_count_fn is not None else 0
            local_error = None
            local_value = observed = energy = None
            production = elapsed + 1 - options["neq"]
            record = production > 0 and production % options["interval"] == 0
            deposit = production > 0 and production % options["pace"] == 0
            try:
                active = (
                    spec.active_bias_fn(bias, walls, elapsed, options, config)
                    if spec.active_bias_fn is not None
                    else bias
                )
                if sampler is not None:
                    sampler.step(dynamics, state, active)
                elif sampling.get("thermostat", "andersen") == "pile-l":
                    dynamics.sample_step(
                        state,
                        active,
                        gamma_centroid=parse_quantity(
                            sampling.get("gamma_centroid", "0.01 fs^-1"), "frequency"
                        ),
                        method=sampling.get("integrator"),
                    )
                else:
                    if state.step % sampling.get("andersen_interval", 10) == 0:
                        state.p[:] = dynamics.sample_momenta()
                    dynamics.step(state, active)
                if record or deposit:
                    local_value = np.asarray(cv.value(state.q), dtype=np.float64)
                    if spec.store_energies and (
                        local_value.shape != (cv.dimension,) or not np.isfinite(local_value).all()
                    ):
                        raise ValueError("CV returned invalid OPES observation")
                if record and spec.store_energies:
                    observed = float(bias.physical_energy(local_value))
                    energy = float(dynamics.energy(state, bias))
                    if not np.isfinite([observed, energy]).all():
                        raise ValueError("shared OPES observables must be finite")
            except BaseException as error:
                local_error = f"{type(error).__name__}: {error}"
            errors = comm.allgather(local_error)
            if any(error is not None for error in errors):
                state = previous
                dynamics.rng.bit_generator.state = old_rng
                dynamics.propagation_stats = old_stats
                if old_operator is not None:
                    dynamics.load_operator_state_dict(old_operator)
                if spec.mpi_rollback_bias_fn is not None:
                    spec.mpi_rollback_bias_fn(bias, bias_count)
                save()
                failure = RuntimeError(
                    f"{spec.mpi_error_prefix}: "
                    + "; ".join(error for error in errors if error is not None)
                )
                record_walker_failure(
                    output,
                    spec.method,
                    "mpi-sync",
                    rank,
                    dynamics,
                    cv,
                    failure,
                    state=state,
                    elapsed=elapsed,
                    samples=[row[rank] for row in saved["samples"]] if rank == 0 else [],
                    options=options,
                    checkpoint=checkpoint,
                    bias_state=lambda: spec.mpi_failure_bias_state_fn(bias),
                )
                raise failure
            values = None
            if spec.store_energies:
                if record:
                    values = np.asarray(comm.allgather(local_value), dtype=np.float64)
                    observations = np.asarray(comm.allgather(observed), dtype=np.float64)
                    energies = np.asarray(comm.allgather(energy), dtype=np.float64)
                if deposit:
                    centers = allgather_centers(local_value, walkers=walkers, comm=comm)
                    spec.mpi_deposit_fn(bias, centers, state.step, state.time)
            else:
                if record or deposit:
                    values = allgather_centers(local_value, walkers=walkers, comm=comm)
                if record:
                    observations = np.asarray(bias.physical_energy(values), dtype=np.float64)
                if deposit:
                    spec.mpi_deposit_fn(bias, values, state.step, state.time)
            elapsed += 1
            if spec.record_python_step:
                dynamics._record_python_steps(1)
            if record and rank == 0:
                saved["samples"].append(values.copy())
                saved["sample_steps"].append(elapsed)
                saved["sample_bias"].append(observations.copy())
                if spec.store_energies:
                    saved["sample_energies"].append(energies.copy())
                if spec.store_configurations and options["store_configurations"]:
                    saved["configurations"].append(np.stack(comm.gather(state.q.copy(), root=0)))
            elif record and spec.store_configurations and options["store_configurations"]:
                comm.gather(state.q.copy(), root=0)
            if elapsed % config.get("output", {}).get("checkpoint_steps", 1000) == 0:
                save()
        save()
        root_collective(
            comm,
            lambda: [
                supersede_failure(
                    walker_failure_path(output, spec.method, "mpi-sync", index),
                    checkpoint=checkpoint,
                    elapsed_steps=elapsed,
                )
                for index in range(walkers)
            ],
            f"{spec.method} failure recovery record",
        )
        return root_collective(
            comm,
            lambda: spec.analyze_mpi_fn(
                config, system, output, cv, options, bias, elapsed, saved, checkpoint, return_data=return_data
            ),
            f"{spec.mpi_label} analysis",
        )
    finally:
        if hasattr(provider, "close"):
            provider.close()


def reanalyze_mpi_walkers(
    spec: DistributedWalkerSpec,
    config: dict[str, Any],
    system: Any,
    output: str | Path,
    cv: Any,
    options: dict[str, Any],
    *,
    return_data: bool = False,
) -> Any:
    restored = read_mpi_checkpoint_root(spec, config, system, output, cv, options)
    if restored is None:
        raise ValueError(f"{spec.mpi_label} checkpoint does not exist")
    bias_key = "hills" if spec.method == "metadynamics" else "bias_state"
    bias = spec.new_bias_fn(cv, config, options, restored[bias_key])
    checkpoint = mpi_path(spec, output)
    return spec.analyze_mpi_fn(
        config,
        system,
        output,
        cv,
        options,
        bias,
        restored["elapsed"],
        restored,
        checkpoint,
        return_data=return_data,
        reanalyze=True,
    )


def _measure_async_step(spec, cv, state, bias, dynamics, fsal, *, record, deposit):
    value = np.asarray(cv.value(state.q), dtype=np.float64) if record or deposit else None
    if spec.store_energies and value is not None and (
        value.shape != (cv.dimension,) or not np.isfinite(value).all()
    ):
        raise ValueError("CV returned invalid OPES observation")
    observed, energy = None, None
    if record:
        observed = float(bias.physical_energy(value))
        if spec.store_energies:
            from ..engine import sampling_block as _sb_mod

            ring_energy_fn = getattr(
                _sb_mod, "ring_energy_from_potential", _sb_mod._ring_energy_from_potential
            )
            energy = (
                ring_energy_fn(dynamics, state.q, state.p, fsal.pot_e, fsal.bias_e)
                if fsal is not None
                else float(dynamics.energy(state, bias))
            )
            if not np.isfinite(observed) or not np.isfinite(energy):
                raise ValueError("asynchronous OPES observables must be finite")
    return value, observed, energy
