"""Distributed OPES workflow helpers."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import numpy as np
from ..checkpoint import atomic_savez
from ..dynamics import Dynamics, State
from ..parallel import make_task_potential
from ..propagation import _original_methods, loop_options
from ..sampling_block import _ring_energy_from_potential
from ..walker_exchange import AsyncWalkerStore, make_record
from .opes import (
    _DistributedFESSampler,
    _distributed_fes_sampler as fes_sampler,
    resolve_opes,
)
from ..warm_start import initial_ring
from .biased_sampling import (
    SamplingRuntime,
    _copy_propagation_stats,
    _copy_rng_state,
    _make_history_fsal,
    _restore_rollback_token,
    _rollback_token,
    supersede_failure,
)
from .abf import _fsal_integrate
from ._distributed_meta_async import _peer_logs_changed
from ._walker_failures import walker_failure_path, record_async_checkpoint_failure

_DISTRIBUTED_SAMPLER_METHODS = {"step": _DistributedFESSampler.step}

MPI_KIND = "PyRPMD.shared-opes.mpi.v1"
ASYNC_KIND = "PyRPMD.shared-opes.async-walker.v1"

from ._distributed_opes_common import (
    _analyze_shared, _new_shared_bias, _shared_fingerprint,
    _validate_shared_options)
from ._distributed_opes_async_io import (
    _async_identity, _async_path, _collect_async, _read_async)

def _run_async(config, system, output, *, return_data=False):
    cv, _, options = resolve_opes(config, system)
    walkers = _validate_shared_options(config, options)
    walker = _async_identity(config)
    sampler = fes_sampler(config)
    checkpoint = _async_path(output, walker)
    restored = (_read_async(config, system, output, walker, cv, options)
                if checkpoint.exists() else None)
    provider = make_task_potential(config["potential"], system)
    dynamics = None
    try:
        dynamics = Dynamics(
            provider, system.masses, config["beta"], config["beads"],
            config["sampling"].get("dt_au", config["dt_au"]),
            seed=np.random.SeedSequence([int(config.get("seed", 0)), 811, walker]),
            native=config.get("native", config.get("dynamics", {}).get("native", True)),
            threads=config.get("parallel", {}).get("threads_per_rank", 1),
            **loop_options(config))
        if restored is None:
            state = State(initial_ring(config, system),
                          dynamics.sample_momenta())
            bias = _new_shared_bias(cv, options, config["beta"], walkers)
            elapsed = 0
            saved = {"samples": [], "sample_steps": [], "sample_bias": [],
                     "sample_energies": []}
            exchange_state = None
            pending_record = None
        else:
            elapsed = restored["elapsed"]
            state = State(restored["q"], restored["p"], elapsed,
                          elapsed * config["sampling"].get("dt_au", config["dt_au"]))
            dynamics.rng.bit_generator.state = restored["rng"]
            dynamics.propagation_stats = restored["propagation"]
            if sampler.operator_checkpoint and restored["operator_state"] is not None:
                dynamics.load_operator_state_dict(restored["operator_state"])
            bias = _new_shared_bias(
                cv, options, config["beta"], walkers, restored["bias_state"])
            saved = {key: restored[key] for key in (
                "samples", "sample_steps", "sample_bias", "sample_energies")}
            exchange_state = restored["exchange"]
            pending_record = restored.get("pending_record")
        log_dir = Path(output) / "walkers" / "opes"
        with AsyncWalkerStore(
                log_dir, method="opes", walker=walker,
                walkers=walkers, state=exchange_state,
                identity={"schema_version": 1, "method": "opes",
                          "walkers": walkers,
                          "fingerprint": _shared_fingerprint(
                              config, system, "async-files")}) as exchange:
            if restored is None and exchange.next_sequence:
                raise ValueError(
                    "asynchronous OPES log exists without its walker checkpoint")
            bias.merge_records(exchange.poll().records)

            walker_fp = _shared_fingerprint(
                config, system, "async-files", walker=walker)

            def save():
                atomic_savez(
                    checkpoint, kind=ASYNC_KIND,
                    fingerprint=walker_fp,
                    elapsed=elapsed, step=elapsed, time=state.time,
                    q=state.q, p=state.p,
                    rng=json.dumps(dynamics.rng.bit_generator.state),
                    bias_state=json.dumps(bias.state_dict(), allow_nan=False),
                    exchange=json.dumps(exchange.state_dict(), allow_nan=False),
                    pending_record=json.dumps(pending_record, allow_nan=False),
                    samples=np.asarray(saved["samples"]).reshape(-1, cv.dimension),
                    sample_steps=np.asarray(saved["sample_steps"], dtype=np.int64),
                    sample_bias=np.asarray(saved["sample_bias"]),
                    sample_energies=np.asarray(saved["sample_energies"]),
                    propagation=json.dumps(dynamics.propagation_stats),
                    operator_state=json.dumps(
                        dynamics.operator_state_dict()
                        if sampler.operator_checkpoint else None))

            if pending_record is not None:
                exchange.ensure_record(pending_record)
                bias.merge_records(exchange.poll().records)
                pending_record = None
                save()
            else:
                save()
            sampling = config["sampling"]
            checkpoint_steps = config.get("output", {}).get("checkpoint_steps", 1000)
            total_steps = options["neq"] + options["nprod"]
            neq = options["neq"]
            interval = options["interval"]
            pace = options["pace"]
            poll_stride = max(1, min(pace, 10))
            pile_gamma = sampler.gamma_centroid if sampler.thermostat == "pile-l" else 0.0
            andersen_interval = (
                sampler._interval if type(sampler) is _DistributedFESSampler
                else sampling.get("andersen_interval", 10)
            )
            fsal_sampler = (
                sampler._delegate
                if (type(sampler) is _DistributedFESSampler
                    and _original_methods(sampler, _DISTRIBUTED_SAMPLER_METHODS))
                else sampler
            )
            fsal = _make_history_fsal(
                SamplingRuntime(state, operator_checkpoint=sampler.operator_checkpoint),
                dynamics, sampling, fsal_sampler,
                getattr(dynamics, "plan", None) is not None and dynamics.plan.active,
                pile_gamma,
            )
            while elapsed < total_steps:
                if elapsed % poll_stride == 0 and _peer_logs_changed(exchange):
                    if bias.merge_records(exchange.poll().records) and fsal is not None:
                        fsal.bias_valid = False
                if fsal is not None:
                    np.copyto(fsal.backup_q, state.q)
                    np.copyto(fsal.backup_p, state.p)
                    step0, time0 = state.step, state.time
                    old_rng = _copy_rng_state(dynamics.rng)
                    old_operator = None
                    old_stats = None
                else:
                    previous = state.copy()
                    old_rng = _copy_rng_state(dynamics.rng)
                    old_stats = _copy_propagation_stats(dynamics.propagation_stats)
                    old_operator = (_rollback_token(dynamics)
                                    if sampler.operator_checkpoint else None)
                production = elapsed + 1 - neq
                record = production > 0 and production % interval == 0
                due = production > 0 and production % pace == 0
                try:
                    if fsal is not None:
                        if sampler.thermostat == "andersen" and state.step % andersen_interval == 0:
                            state.p[:] = dynamics.sample_momenta()
                        _fsal_integrate(fsal, state, bias)
                    else:
                        sampler.step(dynamics, state, bias)
                    value = (np.asarray(cv.value(state.q), dtype=np.float64)
                             if record or due else None)
                    if value is not None and (value.shape != (cv.dimension,)
                                              or not np.isfinite(value).all()):
                        raise ValueError("CV returned invalid OPES observation")
                    if record:
                        observed = float(bias.physical_energy(value))
                        if fsal is not None:
                            energy = _ring_energy_from_potential(
                                dynamics, state.q, state.p, fsal.pot_e, fsal.bias_e
                            )
                        else:
                            energy = float(dynamics.energy(state, bias))
                        if not np.isfinite(observed) or not np.isfinite(energy):
                            raise ValueError("asynchronous OPES observables must be finite")
                except BaseException:
                    if fsal is not None:
                        np.copyto(state.q, fsal.backup_q)
                        np.copyto(state.p, fsal.backup_p)
                        state.step, state.time = step0, time0
                        fsal.invalidate()
                    else:
                        state = previous
                        dynamics.propagation_stats = old_stats
                        if old_operator is not None:
                            _restore_rollback_token(dynamics, old_operator)
                    dynamics.rng.bit_generator.state = old_rng
                    save()
                    raise
                elapsed += 1
                dynamics._record_python_steps(1)
                if record:
                    saved["samples"].append(value.copy())
                    saved["sample_steps"].append(elapsed)
                    saved["sample_bias"].append(observed)
                    saved["sample_energies"].append(energy)
                if due:
                    payload = bias.prepare_local_payload(value)
                    pending_record = make_record(
                        "opes", walker, exchange.next_sequence,
                        step=state.step, time=state.time, payload=payload)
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
        supersede_failure(
            walker_failure_path(output, "opes", "async-files", walker),
            checkpoint=checkpoint, elapsed_steps=elapsed)
        if all(_async_path(output, index).exists() for index in range(walkers)):
            streams = [_read_async(config, system, output, index, cv, options)
                       for index in range(walkers)]
            if all(stream["elapsed"] == options["neq"] + options["nprod"]
                   for stream in streams):
                return _collect_async(
                    config, system, output, cv, options, return_data=return_data)
        return {"task": "opes", "status": "walker_complete_pending_merge",
                "walkers_mode": "async-files", "walker": walker,
                "checkpoint": str(checkpoint), "converged": False}
    except Exception as error:
        record_async_checkpoint_failure(
            output, "opes", walker, dynamics, cv, error,
            options=options, checkpoint=checkpoint)
        raise
    finally:
        if hasattr(provider, "close"):
            provider.close()


