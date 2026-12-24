"""Explicit tensor PIMD and fixed-cell RPMD transport with atomic batch restart.

All replicas share one device-resident [B,P,N,3] state and one pair of owned
generators. The batch size is scientific input, never a scheduler decision.
A single checkpoint commits state, both RNGs, the launch phase and every
replica's immutable trajectory prefix together. Observations transfer reduced
records; coordinates and momenta leave the device only at checkpoints.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
import copy
import json
import platform
from pathlib import Path
import re

import numpy as np

from ..core.checkpoint import CheckpointError, atomic_savez, load_checkpoint
from ..core.io import referenced_files
from ..parallel import root_call
from ..engine.propagation import loop_options
from ..core.trajectory import TrajectoryStream, descriptor as trajectory_descriptor, walk_reverse
from .common import _fingerprint, checked_integer, write_json


KIND = "PyRPMD.materials-torch.v1"
_DEVICE = re.compile(r"(?:cpu|cuda(?::[0-9]+)?)\Z")
_DTYPES = ("float32", "float64")
_FIELDS = {"fingerprint", "sources", "runtime", "q", "p", "step", "time",
           "production_started", "rng_sampling", "rng_production", "trajectories"}


def _inferred_potential_device(potential):
    """Inspect a potential spec or live provider (including _LivePotentialSpec) for its device."""
    if isinstance(potential, Mapping):
        dev = potential.get("device")
        if dev is not None:
            return str(dev)
        params = potential.get("params")
        if isinstance(params, Mapping) and params.get("device") is not None:
            return str(params["device"])
        return None
    inner = getattr(potential, "potential", potential)
    for obj in (potential, inner):
        dev = getattr(obj, "device", None)
        if dev is not None:
            return str(dev)
    return None


def resolve_torch_materials(config, system):
    """Validate structural choices without importing Torch or loading a model."""
    if config.get("task") not in ("pimd", "diffusion"):
        raise ValueError("sampling.engine='torch' requires pimd or diffusion")
    if system.fixed_atoms or system.bond_constraints:
        raise ValueError("Torch materials currently require all atoms mobile and no bond constraints")
    for name in ("barostat", "path_integral", "active_learning", "electronic_friction"):
        if name in config:
            raise ValueError(f"Torch materials do not support {name}; select a compatible engine explicitly")
    sampling = config.get("sampling", {})
    if sampling.get("thermostat", "pile-l") != "pile-l":
        raise ValueError("Torch materials sampling requires thermostat='pile-l'")
    if sampling.get("integrator", "bcocb") != "bcocb":
        raise ValueError("Torch materials sampling.integrator must be 'bcocb'")
    if sampling.get("thermostat_params") or "andersen_schedule" in sampling:
        raise ValueError("Torch materials PILE-L uses gamma_centroid, not thermostat_params/andersen_schedule")
    dtype = sampling.get("dtype", "float64")
    if not isinstance(dtype, str) or dtype not in _DTYPES:
        raise ValueError("sampling.dtype must be 'float32' or 'float64'")
    loop = loop_options(config)
    if loop["integrator"] not in ("cayley-bcb", "normal-mode-bab"):
        raise ValueError("Torch materials production requires cayley-bcb or normal-mode-bab")
    if loop["loop_backend"] != "auto":
        raise ValueError("Torch materials require dynamics.loop_backend='auto'; sampling.engine selects Torch")
    if config.get("native") == "required" or config.get("dynamics", {}).get("native") == "required":
        raise ValueError("Torch materials cannot satisfy native='required'")
    block = checked_integer(loop["block_steps"], "dynamics.block_steps")
    if block > 65536:
        raise ValueError("dynamics.block_steps must be <= 65536")
    potential = config.get("potential", {})
    if hasattr(potential, "get"):
        provider = potential.get("provider", potential.get("type", "builtin"))
    else:
        from ..core.provenance import LIVE_POTENTIAL_PROVIDER

        meta = getattr(potential, "metadata", {}) or {}
        provider = meta.get("provider", LIVE_POTENTIAL_PROVIDER) if isinstance(meta, Mapping) else LIVE_POTENTIAL_PROVIDER
    from ..potentials.torch_workflow import TENSOR_WORKFLOW_BRIDGE_PROVIDERS

    analytic = ("free", "harmonic", "periodic_cosine")
    bridges = TENSOR_WORKFLOW_BRIDGE_PROVIDERS
    if provider == "builtin" or provider in analytic:
        model = (potential.get("name", potential.get("model", "harmonic" if provider == "builtin" else provider))
                 if hasattr(potential, "get") else provider)
        if model not in analytic:
            raise ValueError("Torch materials builtin potential must be free, harmonic or periodic_cosine")
    elif provider not in (*analytic, *bridges):
        raise ValueError("Torch materials require a supported analytic, Torch or explicit batched tensor potential")
    def _resolve_auto_device(value):
        if isinstance(value, str) and value.strip().lower() == "auto":
            try:
                import torch as _torch

                return "cuda" if _torch.cuda.is_available() else "cpu"
            except ImportError:
                return "cpu"
        return value

    inferred_device = _resolve_auto_device(_inferred_potential_device(potential))
    device = _resolve_auto_device(
        sampling.get("device", inferred_device if inferred_device is not None else "cpu")
    )
    if not isinstance(device, str) or not _DEVICE.fullmatch(device):
        raise ValueError("sampling.device must be cpu, cuda or cuda:<index>")
    if provider in ("cabi", "native") and device == "cpu":
        raise ValueError(
            "Torch materials with C ABI / native potentials require a CUDA device "
            "('cuda' or 'cuda:<index>'); CPU C ABI uses sampling.engine='native'"
        )
    layout = sampling.get("normal_mode_layout", "rfft")
    if layout not in ("rfft", "rpmdrate"):
        raise ValueError("sampling.normal_mode_layout must be rfft or rpmdrate")
    parallel = config.get("parallel", {})
    from ..parallel import execution_plan
    plan = execution_plan(parallel)
    if (plan.backend != "serial" or plan.mode != "serial" or plan.trajectory_workers != 1
            or plan.trajectory_groups != 1 or plan.bead_workers != 1 or plan.devices
            or plan.trajectories_per_gpu != 1 or plan.coordinator_ranks != 0
            or plan.scheduling != "static" or parallel.get("trajectory_batch_size", 1) != 1
            or parallel.get("pes_ranks", 1) != 1):
        raise ValueError("Torch materials use one serial device batch; set sampling.replicas/device, not parallel batching, MPI or workers")
    if config.get("output", {}).get("trajectory_storage", "stream") != "stream":
        raise ValueError("Torch materials require output.trajectory_storage='stream'")
    # Reuse the mature schedule, transport-selection and analysis validation.
    # This local copy only selects compatible validation controls; it never
    # changes the engine or re-enters dispatch. Scientific identity is untouched.
    from ..config.input import copy_job_data as _copy_job_data

    legacy = _copy_job_data(config)
    legacy.setdefault("dynamics", {})["integrator"] = "cayley-bcb"
    from .materials import _resolve_legacy_materials
    options = _resolve_legacy_materials(legacy, system)
    if not np.isclose(options["sample_dt"], float(config["dt_au"]), rtol=1e-14, atol=0):
        raise ValueError("Torch materials sampling and production timesteps must match")
    options.update(device=device, dtype=dtype, normal_mode_layout=layout, block_steps=block,
                   threads=plan.threads, production_integrator=loop["integrator"])
    return options


def _path(output):
    return Path(output) / "checkpoints" / "materials_torch.npz"


def _identity(config, system):
    from ..config.input import copy_job_data as _copy_job_data

    physics = _copy_job_data(config)
    physics.pop("diffusion", None)  # All atom centroids are already recorded.
    return _fingerprint(physics, system, {
        "materials_torch": 1, "rng_policy": "seedsequence-1306-two-owned-generators",
        "diffusion_launch": "independent_real_mass_maxwell",
    })


def _time(step, options):
    return (min(step, options["neq"]) * options["sample_dt"]
            + max(0, step - options["neq"]) * options["production_dt"])


def _scalar(saved, name, kind):
    value = np.asarray(saved[name])
    if value.shape != () or value.dtype.kind not in kind:
        raise CheckpointError(f"invalid Torch materials {name}")
    return value.item()


def _validate_runtime(runtime, options):
    required = {"torch", "device", "dtype", "platform", "machine", "threads", "interop_threads",
                "normal_mode_layout", "deterministic_algorithms", "cuda"}
    if not isinstance(runtime, dict):
        raise CheckpointError("invalid Torch materials runtime identity")
    device = runtime.get("device")
    cuda = isinstance(device, str) and re.fullmatch(r"cuda:[0-9]+", device) is not None
    if (set(runtime) != required | ({"cuda_device"} if cuda else set())
            or runtime.get("dtype") not in _DTYPES
            or ("dtype" in options and runtime.get("dtype") != options["dtype"])
            or (device != "cpu" and not cuda)
            or runtime.get("normal_mode_layout") != options["normal_mode_layout"]
            or runtime.get("deterministic_algorithms") is not True
            or any(not isinstance(runtime.get(key), str) or not runtime[key]
                   for key in ("torch", "platform", "machine"))
            or any(type(runtime.get(key)) is not int or runtime[key] < 1
                   for key in ("threads", "interop_threads"))
            or (runtime.get("cuda") is not None and not isinstance(runtime["cuda"], str))):
        raise CheckpointError("invalid Torch materials runtime identity")
    requested = options["device"]
    if (requested == "cpu" and device != "cpu") or (requested != "cpu" and not cuda) or (
            requested.startswith("cuda:") and requested != device):
        raise CheckpointError("Torch materials saved device differs from the requested device")
    if cuda:
        props = runtime["cuda_device"]
        if (not isinstance(props, dict) or set(props) != {"name", "major", "minor"}
                or not isinstance(props["name"], str) or not props["name"]
                or type(props["major"]) is not int or props["major"] < 1
                or type(props["minor"]) is not int or props["minor"] < 0):
            raise CheckpointError("invalid Torch materials CUDA runtime identity")
    return runtime


def _read_batch(config, system, output, options=None, *, analysis=False,
                materialize=False, only_complete=False):
    """Authenticate the batch, optionally collecting analysis in the same pass.

    ``materialize=True`` retains every recorded field. Otherwise ``analysis``
    retains scalar histories, mean radii and only transport-selected atoms.
    ``only_complete`` limits collection to finished runs, so the run entrypoint
    can replay a completed result in one pass without retaining histories when
    it must instead continue propagation. Every mode validates every field of
    every committed chunk, including fields not retained for analysis. Reading
    a checkpoint or preparing its analysis never imports Torch or opens a PES.
    """
    from .materials import _collect_frames, _trajectory_schema, _stream_directory
    options = resolve_torch_materials(config, system) if options is None else options
    with load_checkpoint(_path(output), expected_kind=KIND, require_integrity=True) as saved:
        if set(saved.files) - {"_pyrpmd_checkpoint"} != _FIELDS:
            raise CheckpointError("Torch materials checkpoint fields differ from its schema")
        if _scalar(saved, "fingerprint", "US") != _identity(config, system):
            raise CheckpointError("Torch materials checkpoint scientific settings differ")
        sources = json.loads(_scalar(saved, "sources", "US"))
        if sources != referenced_files(config):
            raise CheckpointError("Torch materials model/input source changed or is missing")
        step = _scalar(saved, "step", "iu")
        time = _scalar(saved, "time", "f")
        started = _scalar(saved, "production_started", "b")
        total = options["neq"] + options["nprod"]
        if (not 0 <= step <= total or not np.isfinite(time)
                or time != _time(step, options)
                or (started and step < options["neq"])
                or (not started and step > options["neq"])):
            raise CheckpointError("invalid Torch materials phase clock")
        shape = (options["replicas"], config["beads"], system.natoms, 3)
        expected_dtype = np.float32 if options["dtype"] == "float32" else np.float64
        arrays = {}
        for name in ("q", "p"):
            value = saved[name]
            if value.dtype != expected_dtype or value.shape != shape or not np.isfinite(value).all():
                raise CheckpointError(f"invalid Torch materials {name} state")
            arrays[name] = value.copy()
        for name in ("rng_sampling", "rng_production"):
            value = saved[name]
            if value.dtype != np.uint8 or value.ndim != 1 or not value.size:
                raise CheckpointError(f"invalid Torch materials {name}")
            arrays[name] = value.copy()
        runtime = _validate_runtime(json.loads(_scalar(saved, "runtime", "US")), options)
        trajectories = json.loads(_scalar(saved, "trajectories", "US"))
        if not isinstance(trajectories, list) or len(trajectories) != options["replicas"]:
            raise CheckpointError("Torch materials trajectory count differs from the batch")
        schema = _trajectory_schema(system, options)
        count = (step - options["neq"]) // options["interval"] + 1 if started else 0
        collect = (analysis or materialize) and (not only_complete or step == total)
        prepared = []

        def checked_chunks(replica, descriptor):
            seen = 0
            for _, metadata, chunk in walk_reverse(_stream_directory(output, replica), descriptor):
                expected = (options["neq"] + np.arange(metadata["start"], metadata["stop"],
                                                     dtype=np.int64) * options["interval"])
                if not np.array_equal(chunk["sample_steps"], expected):
                    raise CheckpointError("Torch materials trajectory clock differs from the checkpoint")
                seen += len(expected)
                yield metadata["start"], metadata["stop"], chunk
            if seen != count:
                raise CheckpointError("Torch materials trajectory prefix is incomplete")

        for replica, descriptor in enumerate(trajectories):
            descriptor = trajectory_descriptor(descriptor)
            if descriptor["schema"] != schema or descriptor["frames"] != count:
                raise CheckpointError("Torch materials trajectory schema/phase count mismatch")
            chunks = checked_chunks(replica, descriptor)
            if collect:
                prepared.append(_collect_frames(chunks, schema, count, config, system, options,
                                                full=materialize))
            else:
                for _ in chunks:
                    pass
        result = dict(**arrays, step=step, time=time, production_started=started,
                      runtime=runtime, sources=sources, trajectories=trajectories,
                      complete=step == total, frames=count)
        if collect:
            # These histories are derived in memory, never checkpoint fields.
            result.update(analysis_data=prepared, analysis_materialized=materialize)
        return result


@contextmanager
def _execution_context(threads):
    import torch
    old_threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.set_num_threads(threads)
        # Unsupported deterministic model operations fail explicitly. No
        # reduction of precision or change of device is an error recovery path.
        torch.use_deterministic_algorithms(True)
        yield
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        torch.set_num_threads(old_threads)


def _runtime(device, options):
    import torch
    result = {"torch": str(torch.__version__), "device": str(device), "dtype": options["dtype"],
              "platform": platform.system(), "machine": platform.machine(),
              "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
              "normal_mode_layout": options["normal_mode_layout"], "deterministic_algorithms": True,
              "cuda": torch.version.cuda}
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        result["cuda_device"] = {"name": props.name, "major": props.major, "minor": props.minor}
    return result


def _engines(potential, config, system, options):
    import torch
    from ..engine.torch_backend import (
        TorchDynamics,
        TorchPES,
        TorchRPCTerm,
        TorchSplitPotential,
    )

    torch_dtype = torch.float32 if options["dtype"] == "float32" else torch.float64
    seed = checked_integer(config.get("seed", 0), "seed", 0)
    seeds = [int(np.random.SeedSequence([seed, 1306, stream]).generate_state(1, dtype=np.uint64)[0])
             for stream in (0, 1)]
    if isinstance(potential, TorchPES):
        potential = TorchSplitPotential([TorchRPCTerm(potential, config["beads"])])
    common = dict(potential=potential, masses=system.masses, beta=config["beta"],
                  nbeads=config["beads"], normal_mode_layout=options["normal_mode_layout"],
                  reuse_endpoint_forces=True, dtype=torch_dtype)
    sampler = TorchDynamics(**common, dt=options["sample_dt"], integrator="cayley-bcocb",
                            thermostat="pile-l", gamma_centroid=options["gamma_centroid"], seed=seeds[0])
    production = TorchDynamics(**common, dt=options["production_dt"],
                               integrator=options["production_integrator"], thermostat=None, seed=seeds[1])
    return sampler, production


def _tensor_observables_from_result(q, p, result, dynamics):
    import torch
    beads, atoms = q.shape[1:3]
    mass = dynamics._mass
    offsets = q - q.mean(dim=1, keepdim=True)
    dq = q - torch.roll(q, -1, dims=1)
    spring = 0.5 * (beads / dynamics.beta)**2 * (mass * dq.square()).sum(dim=(1, 2, 3))
    potential = result.energy.mean(dim=1)
    primitive = 1.5 * atoms * beads / dynamics.beta - spring / beads
    virial = 1.5 * atoms / dynamics.beta - (offsets * result.forces).sum(dim=(1, 2, 3)) / (2 * beads)
    hamiltonian = result.energy.sum(dim=1) + spring + (p.square() / (2 * mass)).sum(dim=(1, 2, 3))
    values = torch.stack((potential, primitive, virial, potential + virial, hamiltonian), dim=1)
    radii = offsets.square().sum(dim=3).mean(dim=1)
    return dict(positions=q.mean(dim=1), velocities=(p / mass).mean(dim=1),
                observables=values, radii_gyration_squared=radii)


def tensor_observables(state, dynamics):
    """Quantum estimators and reduced transport records, all still on device."""
    cached = state._get_pes_cache(
        potential=dynamics.potential, bias=None, require_bias_match=False
    )
    if cached is not None and cached["physical"] is not None:
        result = cached["physical"]
    else:
        result = dynamics.potential.evaluate_tensor(state.q)
        if not dynamics.potential.slow and dynamics.bias is None:
            cloned = dynamics._clone_result(result)
            state._set_pes_cache(
                potential=dynamics.potential,
                bias=None,
                physical=cloned,
                fast_physical=cloned,
                fast_total=cloned,
                slow=None,
            )
    return _tensor_observables_from_result(state.q, state.p, result, dynamics)


def _pack_observables(values):
    import torch
    names = tuple(values)
    shapes = {name: value.shape[1:] for name, value in values.items()}
    packed = torch.cat([values[name].flatten(start_dim=1) for name in names], dim=1)
    return names, shapes, packed


def _write_packed_frames(steps, packed_np, names, shapes, writers):
    if not np.isfinite(packed_np).all():
        raise FloatingPointError("nonfinite Torch materials observable")
    for frame_idx, step_value in enumerate(steps):
        frame = packed_np[frame_idx]
        start = 0
        records = {"sample_steps": np.full(len(writers), step_value, dtype=np.int64)}
        for name in names:
            size = int(np.prod(shapes[name]))
            records[name] = frame[:, start:start + size].reshape(len(writers), *shapes[name])
            start += size
        for replica, writer in enumerate(writers):
            writer.append({name: value[replica] for name, value in records.items()})


def _record(state, dynamics, writers):
    import torch
    values = tensor_observables(state, dynamics)
    # One transfer of the reduced batch per observation, not B*P transfers of
    # atomic positions/forces. Full q,p stay on the selected device.
    names, shapes, packed = _pack_observables(values)
    packed_np = packed.detach().to(dtype=torch.float64).cpu().numpy()[None]
    _write_packed_frames((state.step,), packed_np, names, shapes, writers)


def _save(config, system, output, state, sampler, production, started, writers, runtime, sources):
    descriptors = [writer.prepare_commit() for writer in writers]
    snapshot = state.snapshot()
    # This single replace is the commit point for every replica and the
    # Maxwell refresh. Chunks prepared above remain uncommitted if it fails.
    atomic_savez(_path(output), kind=KIND, fingerprint=_identity(config, system),
                 sources=json.dumps(sources, sort_keys=True), runtime=json.dumps(runtime, sort_keys=True),
                 **snapshot, production_started=started,
                 rng_sampling=sampler.generator.get_state().cpu().numpy(),
                 rng_production=production.generator.get_state().cpu().numpy(),
                 trajectories=json.dumps(descriptors, sort_keys=True))


def _run_batch(config, system, output, options, *, saved=None, materialize=False):
    from .materials import _trajectory_schema, _stream_directory
    if saved is not None and saved["complete"]:
        return saved  # No provider construction or RNG consumption on replay.
    import torch
    from ..engine.torch_backend import TorchState
    from ..potentials import make_potential
    from ..potentials.torch_workflow import make_workflow_torch_pes
    provider = make_potential(config["potential"], system)
    try:
        torch_dtype = torch.float32 if options["dtype"] == "float32" else torch.float64
        potential = make_workflow_torch_pes(
            provider, device=options["device"], dtype=torch_dtype
        )
        sampler, production = _engines(potential, config, system, options)
        runtime = _runtime(potential.device, options)
        if saved is not None and saved["runtime"] != runtime:
            raise CheckpointError("Torch materials exact resume requires the saved Torch/device/runtime configuration")
        sources = referenced_files(config)
        if saved is None:
            q = torch.as_tensor(system.geometry, dtype=torch_dtype, device=potential.device)
            q = q.expand(options["replicas"], config["beads"], system.natoms, 3)
            state = TorchState(q, sampler.sample_momenta(options["replicas"]))
            started = False
        else:
            state = TorchState.from_arrays(saved["q"], saved["p"], device=potential.device,
                                           dtype=torch_dtype, step=saved["step"], time=saved["time"])
            sampler.generator.set_state(torch.from_numpy(saved["rng_sampling"]))
            production.generator.set_state(torch.from_numpy(saved["rng_production"]))
            started = saved["production_started"]
        writers = [TrajectoryStream(_stream_directory(output, replica),
                    schema=_trajectory_schema(system, options), chunk_frames=options["chunk_frames"],
                    descriptor=None if saved is None else saved["trajectories"][replica], validate=False)
                   for replica in range(options["replicas"])]
        def commit():
            _save(config, system, output, state, sampler, production, started, writers, runtime, sources)
        if saved is None:
            commit()
        total = options["neq"] + options["nprod"]
        while state.step < total:
            if state.step == options["neq"] and not started:
                if config["task"] == "diffusion":
                    # Endpoint BCOCB momenta have finite-step bias. A separate
                    # generator draws real-mass Maxwell momenta exactly once.
                    state.p.copy_(production.sample_momenta(options["replicas"]))
                _record(state, sampler, writers)
                started = True
                commit()
            equilibrating = state.step < options["neq"]
            engine = sampler if equilibrating or config["task"] == "pimd" else production
            stop = min(total, state.step + options["block_steps"],
                       (state.step // options["checkpoint_steps"] + 1) * options["checkpoint_steps"])
            if equilibrating:
                stop = min(stop, options["neq"])
                engine.propagate(state, stop - state.step)
                state.time = _time(state.step, options)  # Independent of block partition.
            else:
                max_span = 256 * options["interval"]
                stop = min(stop, state.step + max_span)
                block_start = state.step
                steps = stop - block_start
                interval = options["interval"]
                first_offset = interval - ((block_start - options["neq"]) % interval)
                observe_offsets = set(range(first_offset, steps + 1, interval)) if started else set()
                buffered_steps = []
                buffered_tensors = []
                meta = [None, None]

                def _observe_step(local_step, q_now, p_now, phys_res, _tot_res, *, observe_offsets=observe_offsets, meta=meta, buffered_steps=buffered_steps, block_start=block_start, buffered_tensors=buffered_tensors):
                    if local_step not in observe_offsets:
                        return None
                    vals = _tensor_observables_from_result(q_now, p_now, phys_res, sampler)
                    names, shapes, packed = _pack_observables(vals)
                    meta[0], meta[1] = names, shapes
                    buffered_steps.append(block_start + local_step)
                    buffered_tensors.append(packed)
                    return torch.isfinite(packed).all()

                if observe_offsets:
                    engine._step_observer = _observe_step
                try:
                    engine.propagate(state, steps)
                finally:
                    engine._step_observer = None
                state.time = _time(state.step, options)  # Independent of block partition.
                if buffered_tensors:
                    packed_np = torch.stack(buffered_tensors, dim=0).detach().to(dtype=torch.float64).cpu().numpy()
                    _write_packed_frames(buffered_steps, packed_np, meta[0], meta[1], writers)
            if state.step == total or state.step % options["checkpoint_steps"] == 0:
                commit()
        return _read_batch(config, system, output, options, analysis=True, materialize=materialize)
    finally:
        close = getattr(provider, "close", None)
        if callable(close):
            close()


def _streams(saved, config, system, output, options):
    from ..engine.dynamics import State
    from .materials import _stream_directory
    sampling_steps = saved["step"] if config["task"] == "pimd" else min(saved["step"], options["neq"])
    propagation = {"backend": "torch", "device": saved["runtime"]["device"], "dtype": saved["runtime"]["dtype"],
                   "batch_replicas": options["replicas"], "sampling_integrator": "bcocb",
                   "normal_mode_layout": options["normal_mode_layout"],
                   "sampling": {"torch_steps": sampling_steps},
                   "production": {"torch_steps": saved["step"] - sampling_steps},
                   "production_integrator": options["production_integrator"] if config["task"] == "diffusion" else "bcocb",
                   "momentum_refresh": "independent_real_mass_maxwell" if config["task"] == "diffusion" else None}
    streams = [dict(replica=replica, state=State(saved["q"][replica], saved["p"][replica],
                                            saved["step"], saved["time"]),
                 elapsed=saved["step"], complete=saved["complete"], frames=saved["frames"],
                 storage="stream", trajectory=descriptor,
                 trajectory_directory=str(_stream_directory(output, replica)),
                 checkpoint=str(_path(output)), propagation=copy.deepcopy(propagation), barostat=None)
            for replica, descriptor in enumerate(saved["trajectories"])]
    if "analysis_data" in saved:
        for stream, data in zip(streams, saved["analysis_data"], strict=False):
            stream.update(data)
            stream["times"] = (stream["sample_steps"] - options["neq"]) * options["production_dt"]
    return streams


def analyze_torch_materials(config, system, output, return_data=False, *, saved=None):
    from .materials import _analyze
    options = resolve_torch_materials(config, system)
    if saved is None or "analysis_data" not in saved or (
            return_data and not saved.get("analysis_materialized", False)):
        saved = _read_batch(config, system, output, options, analysis=True, materialize=return_data)
    result = _analyze(_streams(saved, config, system, output, options), config, system, output,
                      return_data, stream_data_prepared=True)
    summary = result["summary"] if return_data else result
    summary.update(engine="torch", tensor_runtime=saved["runtime"],
                   batch_checkpoint=str(_path(output)), sampling_integrator="bcocb")
    if config["task"] == "pimd":
        summary["integrator"] = "cayley-bcocb"
    else:
        summary["production_momenta"] = "independent_real_mass_maxwell"
    write_json(Path(output) / "summary.json", summary)
    return result


def run_torch_materials(config, system, output, executor=None, return_data=False):
    options = resolve_torch_materials(config, system)
    if executor is not None:
        raise ValueError("Torch materials own one device batch; external trajectory executors are unsupported")
    def run():
        # A complete replay remains usable for analysis without importing
        # Torch or constructing the model (the file hashes are still checked).
        saved = (_read_batch(config, system, output, options, analysis=True,
                             materialize=return_data, only_complete=True)
                 if _path(output).exists() else None)
        if saved is None or not saved["complete"]:
            with _execution_context(options["threads"]):
                saved = _run_batch(config, system, output, options, saved=saved,
                                   materialize=return_data)
        return analyze_torch_materials(config, system, output, return_data, saved=saved)
    return root_call(run)


def check_torch_materials(config, system, provider):
    """Numerical preparation checks the same tensor contract, with no output."""
    options = resolve_torch_materials(config, system)
    import torch
    from ..engine import torch_backend as _torch_backend  # noqa: F401
    from ..potentials.torch_workflow import make_workflow_torch_pes
    with _execution_context(options["threads"]):
        torch_dtype = torch.float32 if options["dtype"] == "float32" else torch.float64
        potential = make_workflow_torch_pes(
            provider, device=options["device"], dtype=torch_dtype
        )
        frames = options["replicas"] * config["beads"]
        q = torch.as_tensor(system.geometry, dtype=torch_dtype, device=potential.device)
        result = potential.evaluate_tensor(q.expand(frames, system.natoms, 3).contiguous())
        energy, forces = result.energy.detach().cpu().numpy(), result.forces.detach().cpu().numpy()
        if not np.isfinite(energy).all() or not np.isfinite(forces).all():
            raise FloatingPointError("nonfinite Torch materials preflight energy/force")
        return {"engine": "torch", "device": str(potential.device), "dtype": options["dtype"],
                "energy_hartree": energy.tolist(), "status": [0] * frames,
                "force_max_au": float(np.max(np.abs(forces))), "frames": frames, "step": 0}


CHECKPOINT_FIELDS = _FIELDS
validate_runtime = _validate_runtime
