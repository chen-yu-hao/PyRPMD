"""One atomic ensemble checkpoint for synchronous shared-bias MetaD."""
from __future__ import annotations

from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
from ..workflows.warm_start import initial_ring

from ..cv.bias import CompositeBias
from ..core.checkpoint import atomic_savez, load_checkpoint
from ..engine.dynamics import Dynamics, State
from ..potentials import make_potential
from ..engine.propagation import loop_options
from ..core.units import parse_quantity
from .common import _fingerprint, fingerprint_matches
from ._meta_config import resolve_metadynamics, resolve_walls
from .biased_sampling import (
    _copy_rng_state,
    _make_history_fsal,
    SamplingRuntime,
    supersede_failure,
)
from .abf import _fsal_integrate
from ._walker_failures import record_walker_failure, walker_failure_path


from ._meta_shared_core import (  # noqa: F401
    ASYNC_KIND,
    KIND,
    MPI_KIND,
    _analyze,
    _bias,
    validate_shared,
)


def _read(config, system, output, cv, options):
    path = Path(output) / "checkpoints" / "shared_metadynamics.npz"
    walkers = validate_shared(config, options)
    with load_checkpoint(path, expected_kind=KIND, require_integrity=True) as saved:
        if not fingerprint_matches(saved["fingerprint"], config, system, {"shared_metadynamics": 1}):
            raise ValueError("shared metadynamics checkpoint physics differs")
        raw_elapsed = np.asarray(saved["elapsed"])
        if raw_elapsed.ndim != 0 or raw_elapsed.dtype.kind not in "iu":
            raise ValueError("shared metadynamics clock must be an integer scalar")
        elapsed = int(raw_elapsed)
        if not 0 <= elapsed <= options["neq"]+options["nprod"]:
            raise ValueError("invalid shared metadynamics clock")
        shape = (walkers, config["beads"], system.natoms, 3)
        if saved["q"].shape != shape or saved["p"].shape != shape:
            raise ValueError("shared metadynamics state shape mismatch")
        dt = config["sampling"].get("dt_au", config["dt_au"])
        time = float(saved["time"])
        if not np.isclose(time, elapsed*dt, rtol=1e-10, atol=1e-10):
            raise ValueError("shared metadynamics time disagrees with step")
        states = [State(saved["q"][i], saved["p"][i], elapsed, time) for i in range(walkers)]
        if system.fixed_atoms:
            fixed = np.asarray(system.fixed_atoms, dtype=int)
            for state in states:
                expected = np.broadcast_to(system.geometry[fixed], state.q[:, fixed].shape)
                if not np.array_equal(state.q[:, fixed], expected) or np.any(state.p[:, fixed] != 0.):
                    raise ValueError("shared checkpoint fixed atoms must retain reference positions and zero momenta")
        hills = json.loads(str(saved["hills"]))
        bias = _bias(cv, config, options, hills)
        production = max(0, elapsed-options["neq"])
        expected_hills = walkers*(production//options["pace"])
        expected_steps = np.arange(options["neq"]+options["interval"], elapsed+1, options["interval"])
        if bias.hill_count != expected_hills:
            raise ValueError("shared metadynamics history disagrees with clock")
        for event, hill in enumerate(hills):
            step = options["neq"]+(event//walkers+1)*options["pace"]
            if hill["step"] != step or not np.isclose(hill["time"], step*dt, rtol=1e-10, atol=1e-10):
                raise ValueError("shared hill clock disagrees with deposition schedule")
        samples = saved["samples"]
        if samples.shape != (len(expected_steps), walkers, cv.dimension) or not np.isfinite(samples).all():
            raise ValueError("invalid shared metadynamics samples")
        if not np.array_equal(saved["sample_steps"], expected_steps):
            raise ValueError("shared sample clock is inconsistent")
        sample_bias = saved["sample_bias"]
        if sample_bias.shape != (len(expected_steps), walkers) or not np.isfinite(sample_bias).all():
            raise ValueError("invalid shared metadynamics sampled bias")
        configurations = saved["configurations"]
        expected_shape = (len(expected_steps), *shape) if options["store_configurations"] else (0, *shape)
        if configurations.shape != expected_shape or not np.isfinite(configurations).all():
            raise ValueError("invalid shared metadynamics configurations")
        rng = json.loads(str(saved["rng"]))
        if not isinstance(rng, list) or len(rng) != walkers:
            raise ValueError("shared checkpoint requires one RNG per walker")
        return dict(states=states, rng=rng, bias=bias, elapsed=elapsed,
            samples=list(samples), sample_steps=list(saved["sample_steps"]),
            sample_bias=list(sample_bias), configurations=list(configurations))


def run_shared_metadynamics(config, system, output, *, return_data=False):
    selected = config.get("metadynamics", {}).get("walkers_mode", "serial")
    if selected == "mpi-sync":
        from ._distributed_meta_mpi import _run_mpi
        return _run_mpi(config, system, output, return_data=return_data)
    if selected == "async-files":
        from ._distributed_meta_async import _run_async
        return _run_async(config, system, output, return_data=return_data)
    if selected != "serial":
        raise ValueError("metadynamics.walkers_mode must be serial, mpi-sync or async-files")
    cv, _, options = resolve_metadynamics(config, system)
    walkers = validate_shared(config, options)
    path = Path(output) / "checkpoints" / "shared_metadynamics.npz"
    with ExitStack() as stack:
        dynamics = []
        for walker in range(walkers):
            provider = make_potential(config["potential"], system)
            if hasattr(provider, "close"):
                stack.callback(provider.close)
            dynamics.append(Dynamics(provider, system.masses, config["beta"], config["beads"],
                config["sampling"].get("dt_au", config["dt_au"]),
                seed=np.random.SeedSequence([config.get("seed",0), 2267, walker]),
                native=config.get("native", config.get("dynamics",{}).get("native",True)),
                threads=config.get("parallel",{}).get("threads_per_rank",1),
                fixed_atoms=system.fixed_atoms, fixed_positions=system.geometry, **loop_options(config)))
        if path.exists():
            saved = _read(config, system, output, cv, options)
            states, bias, elapsed = saved["states"], saved["bias"], saved["elapsed"]
            for dyn, state, rng in zip(dynamics, states, saved["rng"], strict=False):
                dyn.integrator._check(state.q, state.p)
                dyn._check_fixed(state.q, state.p)
                dyn.rng.bit_generator.state = rng
        else:
            states = [State(initial_ring(config, system),dyn.sample_momenta()) for dyn in dynamics]
            bias, elapsed = _bias(cv,config,options), 0
            saved = dict(samples=[],sample_steps=[],sample_bias=[],configurations=[])
        walls = resolve_walls(config,system)
        total_bias = CompositeBias(bias,walls)
        shape = (walkers,config["beads"],system.natoms,3)
        fingerprint = _fingerprint(config,system,{"shared_metadynamics":1})
        def save():
            atomic_savez(path,kind=KIND,fingerprint=fingerprint,
                elapsed=elapsed,time=states[0].time,q=np.stack([s.q for s in states]),p=np.stack([s.p for s in states]),
                rng=json.dumps([d.rng.bit_generator.state for d in dynamics]),hills=json.dumps(bias.hills),
                sample_steps=np.asarray(saved["sample_steps"],dtype=np.int64),
                samples=np.asarray(saved["samples"]).reshape(-1,walkers,cv.dimension),
                sample_bias=np.asarray(saved["sample_bias"]).reshape(-1,walkers),
                configurations=np.asarray(saved["configurations"]).reshape(-1,*shape))
        save()
        sampling = config["sampling"]
        thermostat = sampling.get("thermostat", "andersen")
        pile_gamma = (
            parse_quantity(sampling.get("gamma_centroid", "0.01 fs^-1"), "frequency")
            if thermostat == "pile-l" else 0.0
        )
        pile_method = sampling.get("integrator")
        andersen_interval = sampling.get("andersen_interval", 10)
        walls_during_eq = config["metadynamics"].get("walls_during_equilibration", True)
        checkpoint_steps = config.get("output", {}).get("checkpoint_steps", 1000)
        total_steps = options["neq"] + options["nprod"]
        neq = options["neq"]
        interval = options["interval"]
        pace = options["pace"]
        fsals = [
            _make_history_fsal(
                SamplingRuntime(st), dyn, sampling, None,
                getattr(dyn, "plan", None) is not None and dyn.plan.active,
                pile_gamma,
            )
            for dyn, st in zip(dynamics, states, strict=False)
        ]
        use_fsal = all(f is not None for f in fsals)
        while elapsed < total_steps:
            if use_fsal:
                for f, st in zip(fsals, states, strict=False):
                    np.copyto(f.backup_q, st.q)
                    np.copyto(f.backup_p, st.p)
                prev_clocks = [(st.step, st.time) for st in states]
            else:
                previous = [state.copy() for state in states]
            rng = [_copy_rng_state(dyn.rng) for dyn in dynamics]
            count = bias.hill_count
            try:
                active = total_bias if elapsed >= neq or walls_during_eq else bias
                if use_fsal:
                    for f, dyn, st in zip(fsals, dynamics, states, strict=False):
                        if thermostat == "andersen" and st.step % andersen_interval == 0:
                            st.p[:] = dyn.sample_momenta()
                        _fsal_integrate(f, st, active)
                else:
                    for dyn, state in zip(dynamics, states, strict=False):
                        if thermostat == "pile-l":
                            dyn.sample_step(state, active, gamma_centroid=pile_gamma, method=pile_method)
                        else:
                            if state.step % andersen_interval == 0:
                                state.p[:] = dyn.sample_momenta()
                            dyn.step(state, active)
                production = elapsed + 1 - neq
                record = production > 0 and production % interval == 0
                deposit = production > 0 and production % pace == 0
                values = np.asarray([cv.value(state.q) for state in states]) if record or deposit else None
                before = np.asarray(bias.physical_energy(values)) if record else None
                if deposit:
                    bias.deposit_walkers(values, step=states[0].step, time=states[0].time)
                    if use_fsal:
                        for f in fsals:
                            f.bias_valid = False
            except BaseException as error:
                if use_fsal:
                    for f, st, (st_step, st_time) in zip(fsals, states, prev_clocks, strict=False):
                        np.copyto(st.q, f.backup_q)
                        np.copyto(st.p, f.backup_p)
                        st.step, st.time = st_step, st_time
                        f.invalidate()
                else:
                    states = previous
                for dyn, state_rng in zip(dynamics, rng, strict=False):
                    dyn.rng.bit_generator.state = state_rng
                bias.truncate_history(count)
                save()
                for walker, (dyn, state) in enumerate(zip(dynamics, states, strict=False)):
                    record_walker_failure(
                        output, "metadynamics", "serial", walker, dyn, cv, error,
                        state=state, elapsed=elapsed,
                        samples=[row[walker] for row in saved["samples"]],
                        options=options, checkpoint=path,
                        bias_state=lambda: {"hill_count": bias.hill_count})
                raise
            elapsed += 1
            if record:
                saved["samples"].append(values.copy())
                saved["sample_steps"].append(elapsed)
                saved["sample_bias"].append(before.copy())
                if options["store_configurations"]:
                    saved["configurations"].append(np.stack([state.q for state in states]))
            if elapsed % checkpoint_steps == 0:
                save()
        save()
        for walker in range(walkers):
            supersede_failure(
                walker_failure_path(output, "metadynamics", "serial", walker),
                checkpoint=path, elapsed_steps=elapsed)
    saved=_read(config,system,output,cv,options)
    return _analyze(config,system,output,cv,options,saved,return_data)


def reanalyze_shared_metadynamics(config, system, output, *, return_data=False):
    selected = config.get("metadynamics", {}).get("walkers_mode", "serial")
    if selected != "serial":
        cv, _, options = resolve_metadynamics(config, system)
        if selected == "mpi-sync":
            from ._distributed_meta_mpi import reanalyze_mpi
            return reanalyze_mpi(config, system, output, cv, options, return_data=return_data)
        if selected == "async-files":
            from ._distributed_meta_async_io import _collect_async
            return _collect_async(config, system, output, cv, options, return_data=return_data)
        raise ValueError("metadynamics.walkers_mode must be serial, mpi-sync or async-files")
    cv,_,options=resolve_metadynamics(config,system)
    saved=_read(config,system,output,cv,options)
    return _analyze(config,system,output,cv,options,saved,return_data)
