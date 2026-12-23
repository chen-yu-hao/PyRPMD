"""GPU execution pieces for gas-phase US/AUS and RPMD recrossing.

The workflow keeps its existing NumPy files, MBAR/UI analysis and checkpoint
identities.  Only live q/p, physical forces, CV forces and ring propagation
remain on the selected device.  Host transfers are limited to checkpoints,
block-buffered reduced CV/energy observations and the final recrossing arrays.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from ..core.checkpoint import atomic_savez as _atomic_npz, load_checkpoint
from ..core.io import fingerprint as _fingerprint
from ..potentials import make_potential
from ..potentials.torch_workflow import make_workflow_torch_pes
from .common import checked_integer
from .rate_constraints import _normal, rate_coordinate
from .rate_options import _pmf_method, _recrossing_options, _recrossing_spec
from .sampling import AndersenSchedule, validate_andersen_schedule


_MAX_OBS_BLOCK_STEPS = 256


def enabled(config):
    return config.get("sampling", {}).get("engine") == "torch"


def _seed(config, *parts):
    return int(np.random.SeedSequence([int(config.get("seed", 0)), *parts]).generate_state(1, dtype=np.uint64)[0])


def _engine(provider, config, system, *, seed, bias=None, warmup_frames=None):
    import torch
    from ..engine.torch_backend import TorchDynamics
    if getattr(system, "fixed_atoms", ()):
        raise ValueError(
            "sampling.engine='torch' rate workflow currently requires all atoms mobile (fixed_atoms is unsupported)"
        )
    sampling = config.get("sampling", {})
    pot_spec = config.get("potential", {})
    default_device = (
        pot_spec.get("device", getattr(provider, "device", "cpu"))
        if isinstance(pot_spec, dict)
        else getattr(provider, "device", "cpu")
    )
    device = sampling.get("device", default_device)
    if isinstance(device, str) and device.strip().lower() == "auto":
        inferred = getattr(provider, "device", None)
        device = (
            str(inferred)
            if inferred is not None and str(inferred).strip().lower() != "auto"
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
    layout = sampling.get("normal_mode_layout", "rfft")
    potential = make_workflow_torch_pes(provider, device=device)
    scheme = config.get("dynamics", {}).get("integrator", "cayley-bcb")
    if scheme == "velocity-verlet":
        raise ValueError("GPU rate workflow requires cayley-bcb or normal-mode-bab")
    engine = TorchDynamics(
        potential, system.masses, config["beta"], config["beads"], config["dt_au"],
        integrator=scheme, thermostat=None, seed=seed, bias=bias,
        normal_mode_layout=layout, reuse_endpoint_forces=True,
    )
    warmup = getattr(provider, "warmup_torch", None)
    if callable(warmup):
        warmup(int(warmup_frames or config["beads"]), system.natoms)
    return potential, engine


def _torch_rng(engine):
    return engine.generator.get_state().cpu().numpy()


def _restore_torch_rng(engine, value):
    import torch
    engine.generator.set_state(torch.as_tensor(np.asarray(value), dtype=torch.uint8))


def _read_checkpoint(path, identity):
    if not path.exists():
        return None
    with load_checkpoint(path) as saved:
        if str(saved["fingerprint"]) != identity:
            raise ValueError(f"GPU rate checkpoint physics differs: {path}")
        return {name: saved[name].copy() for name in saved.files if name != "_pyrpmd_checkpoint"}


def _sampling_bias(config, cv, center, stiffness, system):
    from ..engine.torch_rate import (
        TorchBiasStack,
        TorchCVStack,
        TorchFluxMetricBias,
        TorchUmbrellaBias,
        torch_cv_from_cpu,
    )
    tensor_cv = torch_cv_from_cpu(cv)
    biases = [TorchUmbrellaBias(tensor_cv, center, stiffness, cv.periods)]
    from ._umbrella_core import _flux_coordinate
    flux = _flux_coordinate(config, cv)
    if flux is not None:
        if (isinstance(tensor_cv, TorchCVStack) and len(tensor_cv.cvs) == 1
                and flux is cv.cvs[0]):
            flux_cv = tensor_cv.cvs[0]
        else:
            flux_cv = torch_cv_from_cpu(flux)
        biases.append(TorchFluxMetricBias(flux_cv, system.masses, config["beta"]))
    return TorchBiasStack(biases), tensor_cv


def _hamiltonian_from_potential_energy(q, p, potential_energy, engine):
    import torch
    kinetic = (p.square() / (2 * engine._mass)).sum(dim=(1, 2, 3))
    dq = q - torch.roll(q, -1, dims=1)
    spring = 0.5 * (engine.nbeads / engine.beta) ** 2 * (engine._mass * dq.square()).sum(dim=(1, 2, 3))
    return potential_energy.sum(dim=1) + kinetic + spring


def _eval_cv_values_with_valid(tensor_cv, q):
    import torch
    if hasattr(tensor_cv, "_evaluate_value_centroid_with_valid"):
        values, valid = tensor_cv._evaluate_value_centroid_with_valid(q.mean(dim=1))
        if values.ndim == 1:
            values = values[:, None]
        return values, valid
    values = tensor_cv.evaluate_tensor(q)[0]
    return values, torch.isfinite(values).all(dim=1)


def _collect_collision_offsets(clock, start_step, count, rng):
    offsets = set()
    cursor = start_step
    end_step = start_step + count
    while cursor < end_step:
        if clock.due(cursor):
            offsets.add(cursor - start_step)
            clock.refreshed(cursor, rng)
        cursor += min(end_step - cursor, clock.steps_until_collision(cursor))
    return offsets


def _initial_window_ring(task, config, system, cv, center):
    from ._umbrella_core import separate_reactants_to_xi, steer_to_center
    from ..cv.cv import RPMDrateCoordinate

    geometry = system.geometry
    initialization = task.get("initialization", {})
    if "q" in initialization:
        q = np.array(initialization["q"], dtype=np.float64, copy=True)
    elif config.get("warm_start"):
        from ..workflows.warm_start import initial_ring
        q = initial_ring(config, system)
    elif isinstance(cv.cvs[0], RPMDrateCoordinate) and not system.fixed_atoms:
        geometry = separate_reactants_to_xi(geometry, cv.cvs[0], center[0], system.masses)
        q = np.repeat(geometry[None], config["beads"], axis=0)
    else:
        q = np.repeat(geometry[None], config["beads"], axis=0)
    return steer_to_center(q, cv, center, system.masses, fixed_atoms=system.fixed_atoms)


def sample_window(task):
    """GPU replacement for the scalar fixed-window sampler."""
    import torch
    from ..engine.torch_backend import TorchState
    from ._umbrella_core import _window_checkpoint, _window_fingerprint
    from ..cv.cv import make_cvs, RPMDrateCoordinate
    config, system = task["config"], task["system"]
    cv = make_cvs(task["specs"], system)
    for component in cv.cvs:
        if isinstance(component, RPMDrateCoordinate):
            component.regular_branch_only = True
    center, stiffness = np.asarray(task["center"]), np.asarray(task["stiffness"])
    sampling = config["sampling"]
    if sampling.get("thermostat", "andersen") != "andersen":
        raise ValueError("GPU rate US/AUS currently requires Andersen sampling")
    neq = checked_integer(sampling["equilibration_steps"], "sampling.equilibration_steps", 0)
    nprod = checked_integer(task.get("production_steps", sampling["production_steps"]), "sampling.production_steps")
    interval = checked_integer(sampling.get("sample_interval", sampling.get("interval_steps", 1)), "sampling.sample_interval")
    checkpoint_steps = checked_integer(config.get("output", {}).get("checkpoint_steps", 1000), "output.checkpoint_steps")
    checkpoint = _window_checkpoint(task)
    identity = _window_fingerprint(task)
    saved = _read_checkpoint(checkpoint, identity)
    bias, tensor_cv = _sampling_bias(config, cv, center, stiffness, system)
    provider = make_potential(config["potential"], system)
    try:
        _, engine = _engine(provider, config, system,
                            seed=_seed(config, 101, task["window"], task["replica"]),
                            bias=bias, warmup_frames=config["beads"])
        rng = np.random.default_rng(_seed(config, 101, task["window"], task["replica"], 991))
        if saved is None:
            q = _initial_window_ring(task, config, system, cv, center)
            state = TorchState.from_arrays(q[None], engine.sample_momenta(), device=engine.device)
            elapsed, values, energies = 0, [], []
        else:
            state = TorchState.from_arrays(saved["q"], saved["p"], device=engine.device,
                                           step=int(saved["step"]), time=float(saved["time"]))
            elapsed = int(saved["elapsed"])
            values = [row.copy() for row in np.asarray(saved["values"])]
            energies = [float(x) for x in np.asarray(saved["energies"])]
            rng.bit_generator.state = json.loads(str(saved["rng"]))
            _restore_torch_rng(engine, saved["torch_rng"])

        clock = AndersenSchedule(
            checked_integer(sampling.get("andersen_interval", 10), "sampling.andersen_interval"),
            validate_andersen_schedule(config, "rate"),
        )
        if saved is not None:
            clock.restore(saved, elapsed)

        def save():
            _atomic_npz(
                checkpoint, q=state.q.cpu().numpy(), p=state.p.cpu().numpy(),
                step=np.asarray(state.step, dtype=np.int64), time=np.asarray(state.time),
                elapsed=np.asarray(elapsed, dtype=np.int64), values=np.asarray(values),
                energies=np.asarray(energies), rng=json.dumps(rng.bit_generator.state),
                torch_rng=_torch_rng(engine), fingerprint=identity,
                window_id=task.get("window_id", ""), center=center, stiffness=stiffness,
                **clock.checkpoint_fields(),
                propagation=json.dumps({"backend": "torch", "device": str(engine.device),
                                        "dtype": "float64", "torch_steps": elapsed}),
            )

        save()
        total = neq + nprod
        while elapsed < total:
            chunk = min(total - elapsed, checkpoint_steps - elapsed % checkpoint_steps,
                        _MAX_OBS_BLOCK_STEPS)
            clock_deadline = clock.next_collision_step
            np_rng_state = copy.deepcopy(rng.bit_generator.state)
            collision_offsets = _collect_collision_offsets(clock, state.step, chunk, rng)
            observe_offsets = {
                s for s in range(1, chunk + 1)
                if (elapsed + s - neq) > 0 and (elapsed + s - neq) % interval == 0
            }
            obs_frames = []

            def _observe(local_step, q_now, p_now, _phys_res, tot_res, *, observe_offsets=observe_offsets, obs_frames=obs_frames):
                if local_step not in observe_offsets:
                    return None
                cv_val, cv_valid = _eval_cv_values_with_valid(tensor_cv, q_now)
                energy = _hamiltonian_from_potential_energy(q_now, p_now, tot_res.energy, engine)
                packed = torch.cat((cv_val, energy[:, None]), dim=1)
                obs_frames.append(packed)
                return cv_valid.all() & torch.isfinite(packed).all()

            try:
                engine.propagate_andersen(
                    state,
                    chunk,
                    collision_offsets=collision_offsets,
                    observer=_observe if observe_offsets else None,
                )
            except BaseException:
                clock.next_collision_step = clock_deadline
                rng.bit_generator.state = np_rng_state
                raise

            elapsed += chunk
            if obs_frames:
                packed_np = torch.cat(obs_frames, dim=0).detach().cpu().numpy()
                if not np.isfinite(packed_np).all():
                    raise FloatingPointError("nonfinite GPU umbrella observable")
                for row in packed_np:
                    values.append(row[:-1].copy())
                    energies.append(float(row[-1]))
            if elapsed % checkpoint_steps == 0:
                save()
        save()
        if len(values) < 2:
            raise ValueError("at least two samples per umbrella stream required")
        return {
            "window": task["window"], **({"window_id": task["window_id"]} if "window_id" in task else {}),
            "replica": task["replica"], "samples": np.asarray(values), "center": center,
            "stiffness": stiffness, "last_q": state.q.cpu().numpy()[0],
            "last_p": state.p.cpu().numpy()[0], "energies": np.asarray(energies),
            "checkpoint": str(checkpoint), "native": False, "engine": "torch",
            "propagation": {"backend": "torch", "device": str(engine.device),
                            "dtype": "float64", "torch_steps": elapsed},
            "centroid_moments": None,
        }
    finally:
        provider.close()


def _window_batch_key(task):
    cfg = task["config"]
    samp = cfg.get("sampling", {})
    analysis = cfg.get("analysis", {})
    return (
        cfg.get("task"),
        cfg.get("seed", 0),
        cfg.get("beta"),
        cfg.get("beads"),
        cfg.get("dt_au"),
        cfg.get("dynamics", {}).get("integrator", "cayley-bcb"),
        samp.get("thermostat", "andersen"),
        samp.get("device"),
        samp.get("normal_mode_layout", "rfft"),
        samp.get("equilibration_steps"),
        task.get("production_steps", samp.get("production_steps")),
        samp.get("sample_interval", samp.get("interval_steps", 1)),
        samp.get("andersen_interval", 10),
        samp.get("andersen_schedule"),
        cfg.get("output", {}).get("checkpoint_steps", 1000),
        analysis.get("measure"),
        analysis.get("flux_axis"),
        json.dumps(cfg.get("warm_start"), sort_keys=True, default=str),
        json.dumps(task["specs"], sort_keys=True),
        json.dumps(cfg.get("potential"), sort_keys=True, default=str),
    )


def _systems_match(a, b):
    if (a.symbols != b.symbols
            or a.fixed_atoms != b.fixed_atoms
            or not np.array_equal(a.masses, b.masses)
            or not np.array_equal(a.geometry, b.geometry)
            or not np.array_equal(a.pbc, b.pbc)):
        return False
    if (a.cell is None) != (b.cell is None):
        return False
    if a.cell is not None and not np.array_equal(a.cell, b.cell):
        return False
    return True


def _can_batch_windows(tasks):
    if len(tasks) <= 1:
        return False
    first = tasks[0]
    if first["config"].get("sampling", {}).get("thermostat", "andersen") != "andersen":
        return False
    key0 = _window_batch_key(first)
    sys0 = first["system"]
    for task in tasks[1:]:
        if not _systems_match(task["system"], sys0) or _window_batch_key(task) != key0:
            return False
    return True


def sample_window_batch(tasks):
    """Vectorize multiple homogeneous GPU umbrella windows in one device batch.

    Preserves each window's deterministic seed, Andersen schedule, individual
    checkpoint identity, and exact per-window numerical results. Falls back to
    sequential :func:`sample_window` for singleton or heterogeneous task lists.
    """
    if not tasks:
        return []
    if not _can_batch_windows(tasks):
        return [sample_window(task) for task in tasks]

    import torch
    from ..engine.torch_backend import TorchState
    from ._umbrella_core import _window_checkpoint, _window_fingerprint
    from ..cv.cv import make_cvs, RPMDrateCoordinate

    first = tasks[0]
    config, system = first["config"], first["system"]
    cv = make_cvs(first["specs"], system)
    for component in cv.cvs:
        if isinstance(component, RPMDrateCoordinate):
            component.regular_branch_only = True
    sampling = config["sampling"]
    neq = checked_integer(sampling["equilibration_steps"], "sampling.equilibration_steps", 0)
    nprod = checked_integer(first.get("production_steps", sampling["production_steps"]), "sampling.production_steps")
    interval = checked_integer(sampling.get("sample_interval", sampling.get("interval_steps", 1)), "sampling.sample_interval")
    checkpoint_steps = checked_integer(config.get("output", {}).get("checkpoint_steps", 1000), "output.checkpoint_steps")
    andersen_interval = checked_integer(sampling.get("andersen_interval", 10), "sampling.andersen_interval")
    andersen_schedule = validate_andersen_schedule(config, "rate")
    total = neq + nprod

    prepared = []
    cached_done = {}
    for idx, task in enumerate(tasks):
        checkpoint = _window_checkpoint(task)
        identity = _window_fingerprint(task)
        saved = _read_checkpoint(checkpoint, identity)
        center = np.asarray(task["center"], dtype=np.float64)
        stiffness = np.asarray(task["stiffness"], dtype=np.float64)
        if saved is not None and int(saved["elapsed"]) >= total:
            vals = np.asarray(saved["values"])
            if len(vals) < 2:
                raise ValueError("at least two samples per umbrella stream required")
            cached_done[idx] = {
                "window": task["window"],
                **({"window_id": task["window_id"]} if "window_id" in task else {}),
                "replica": task["replica"], "samples": vals, "center": center,
                "stiffness": stiffness, "last_q": np.asarray(saved["q"])[0],
                "last_p": np.asarray(saved["p"])[0], "energies": np.asarray(saved["energies"]),
                "checkpoint": str(checkpoint), "native": False, "engine": "torch",
                "propagation": json.loads(str(saved["propagation"])),
                "centroid_moments": None,
            }
            continue
        prepared.append({
            "index": idx, "task": task, "checkpoint": checkpoint,
            "identity": identity, "saved": saved,
            "center": center, "stiffness": stiffness,
            "elapsed": 0 if saved is None else int(saved["elapsed"]),
        })

    if not prepared:
        return [cached_done[i] for i in range(len(tasks))]

    # If partially resumed windows sit at different elapsed steps/clocks,
    # fall back cleanly so each window keeps its exact step alignment.
    if len({item["elapsed"] for item in prepared}) > 1 or len({
        0 if item["saved"] is None else int(item["saved"]["step"]) for item in prepared
    }) > 1:
        return [sample_window(task) for task in tasks]

    centers_batch = np.stack([item["center"] for item in prepared], axis=0)
    stiff_list = []
    dim = centers_batch.shape[-1]
    for item in prepared:
        mat = np.asarray(item["stiffness"], dtype=np.float64)
        if mat.ndim == 0:
            mat = np.eye(dim) * mat
        elif mat.ndim == 1:
            mat = np.diag(mat)
        stiff_list.append(mat)
    stiff_batch = np.stack(stiff_list, axis=0)

    bias, tensor_cv = _sampling_bias(config, cv, centers_batch, stiff_batch, system)
    provider = make_potential(config["potential"], system)
    try:
        n_batch = len(prepared)
        _, engine = _engine(
            provider, config, system,
            seed=_seed(config, 101, prepared[0]["task"]["window"], prepared[0]["task"]["replica"]),
            bias=bias, warmup_frames=n_batch * config["beads"],
        )
        q_list, p_list = [], []
        for item in prepared:
            task = item["task"]
            gen = torch.Generator(device=engine.device).manual_seed(
                _seed(config, 101, task["window"], task["replica"])
            )
            rng = np.random.default_rng(_seed(config, 101, task["window"], task["replica"], 991))
            clock = AndersenSchedule(andersen_interval, andersen_schedule)
            saved = item["saved"]
            if saved is None:
                q_np = _initial_window_ring(task, config, system, cv, item["center"])
                p_t = (torch.randn((1, config["beads"], system.natoms, 3), dtype=torch.float64,
                                   device=engine.device, generator=gen) * engine._sigma)[0]
                q_list.append(torch.as_tensor(q_np, dtype=torch.float64, device=engine.device))
                p_list.append(p_t)
                item["values"], item["energies"] = [], []
            else:
                q_list.append(torch.as_tensor(saved["q"][0], dtype=torch.float64, device=engine.device))
                p_list.append(torch.as_tensor(saved["p"][0], dtype=torch.float64, device=engine.device))
                item["values"] = [row.copy() for row in np.asarray(saved["values"])]
                item["energies"] = [float(x) for x in np.asarray(saved["energies"])]
                rng.bit_generator.state = json.loads(str(saved["rng"]))
                gen.set_state(torch.as_tensor(np.asarray(saved["torch_rng"]), dtype=torch.uint8))
                clock.restore(saved, item["elapsed"])
            item["gen"] = gen
            item["rng"] = rng
            item["clock"] = clock

        elapsed = prepared[0]["elapsed"]
        init_step = 0 if prepared[0]["saved"] is None else int(prepared[0]["saved"]["step"])
        init_time = 0.0 if prepared[0]["saved"] is None else float(prepared[0]["saved"]["time"])
        state = TorchState(torch.stack(q_list, dim=0), torch.stack(p_list, dim=0),
                           step=init_step, time=init_time)

        def save_all():
            q_cpu = state.q.cpu().numpy()
            p_cpu = state.p.cpu().numpy()
            for b_idx, item in enumerate(prepared):
                task = item["task"]
                _atomic_npz(
                    item["checkpoint"],
                    q=q_cpu[b_idx:b_idx + 1], p=p_cpu[b_idx:b_idx + 1],
                    step=np.asarray(state.step, dtype=np.int64), time=np.asarray(state.time),
                    elapsed=np.asarray(elapsed, dtype=np.int64),
                    values=np.asarray(item["values"]),
                    energies=np.asarray(item["energies"]),
                    rng=json.dumps(item["rng"].bit_generator.state),
                    torch_rng=item["gen"].get_state().cpu().numpy(),
                    fingerprint=item["identity"],
                    window_id=task.get("window_id", ""),
                    center=item["center"], stiffness=item["stiffness"],
                    **item["clock"].checkpoint_fields(),
                    propagation=json.dumps({"backend": "torch", "device": str(engine.device),
                                            "dtype": "float64", "torch_steps": elapsed}),
                )

        save_all()
        shape_one = (1, config["beads"], system.natoms, 3)
        while elapsed < total:
            chunk = min(total - elapsed, checkpoint_steps - elapsed % checkpoint_steps,
                        _MAX_OBS_BLOCK_STEPS)
            saved_clocks = [item["clock"].next_collision_step for item in prepared]
            saved_np_rngs = [copy.deepcopy(item["rng"].bit_generator.state) for item in prepared]
            saved_gens = [item["gen"].get_state() for item in prepared]
            step_to_windows: dict[int, list[int]] = {}
            for b_idx, item in enumerate(prepared):
                offsets = _collect_collision_offsets(item["clock"], state.step, chunk, item["rng"])
                for off in offsets:
                    step_to_windows.setdefault(off, []).append(b_idx)

            def _sample_for_step(step_idx, p_cur, *, step_to_windows=step_to_windows):
                targets = step_to_windows[step_idx]
                if len(targets) == n_batch:
                    draws = [
                        (torch.randn(shape_one, dtype=torch.float64, device=engine.device,
                                     generator=item["gen"]) * engine._sigma)[0]
                        for item in prepared
                    ]
                    return torch.stack(draws, dim=0)
                out = p_cur.clone()
                for b_idx in targets:
                    out[b_idx] = (torch.randn(shape_one, dtype=torch.float64, device=engine.device,
                                              generator=prepared[b_idx]["gen"]) * engine._sigma)[0]
                return out

            observe_offsets = {
                s for s in range(1, chunk + 1)
                if (elapsed + s - neq) > 0 and (elapsed + s - neq) % interval == 0
            }
            obs_frames = []

            def _observe(local_step, q_now, p_now, _phys_res, tot_res, *, observe_offsets=observe_offsets, obs_frames=obs_frames):
                if local_step not in observe_offsets:
                    return None
                cv_val, cv_valid = _eval_cv_values_with_valid(tensor_cv, q_now)
                energy = _hamiltonian_from_potential_energy(q_now, p_now, tot_res.energy, engine)
                packed = torch.cat((cv_val, energy[:, None]), dim=1)
                obs_frames.append(packed)
                return cv_valid.all() & torch.isfinite(packed).all()

            try:
                engine.propagate_andersen(
                    state,
                    chunk,
                    collision_offsets=step_to_windows,
                    sample_momenta_fn=_sample_for_step,
                    observer=_observe if observe_offsets else None,
                )
            except BaseException:
                for item, deadline, np_st, g_st in zip(prepared, saved_clocks, saved_np_rngs, saved_gens, strict=False):
                    item["clock"].next_collision_step = deadline
                    item["rng"].bit_generator.state = np_st
                    item["gen"].set_state(g_st)
                raise

            elapsed += chunk
            if obs_frames:
                packed_np = torch.stack(obs_frames, dim=0).detach().cpu().numpy()  # [F, B, D+1]
                if not np.isfinite(packed_np).all():
                    raise FloatingPointError("nonfinite GPU umbrella observable")
                for b_idx, item in enumerate(prepared):
                    for row in packed_np[:, b_idx]:
                        item["values"].append(row[:-1].copy())
                        item["energies"].append(float(row[-1]))
            if elapsed % checkpoint_steps == 0:
                save_all()

        save_all()
        q_final = state.q.cpu().numpy()
        p_final = state.p.cpu().numpy()
        for b_idx, item in enumerate(prepared):
            task = item["task"]
            if len(item["values"]) < 2:
                raise ValueError("at least two samples per umbrella stream required")
            cached_done[item["index"]] = {
                "window": task["window"],
                **({"window_id": task["window_id"]} if "window_id" in task else {}),
                "replica": task["replica"], "samples": np.asarray(item["values"]),
                "center": item["center"], "stiffness": item["stiffness"],
                "last_q": q_final[b_idx], "last_p": p_final[b_idx],
                "energies": np.asarray(item["energies"]),
                "checkpoint": str(item["checkpoint"]), "native": False, "engine": "torch",
                "propagation": {"backend": "torch", "device": str(engine.device),
                                "dtype": "float64", "torch_steps": elapsed},
                "centroid_moments": None,
            }
        return [cached_done[i] for i in range(len(tasks))]
    finally:
        provider.close()


def _surface_engine(task, *, seed, warmup_frames=None):
    from ..engine.torch_rate import torch_cv_from_cpu
    surface = rate_coordinate(task["config"], task["system"]).dividing_surface(task["xi_star"])
    tensor_surface = torch_cv_from_cpu(surface)
    provider = make_potential(task["config"]["potential"], task["system"])
    _, engine = _engine(provider, task["config"], task["system"], seed=seed,
                        warmup_frames=warmup_frames)
    return provider, engine, tensor_surface, surface


def _constrained_step(state, engine, surface, *, cached_force=None, cached_grad=None, tolerance=1e-10):
    import torch
    with torch.no_grad():
        q, p = state.q.clone(), state.p.clone()
        mass = engine._masses[None, :, None]
        dt = engine.dt
        if cached_grad is not None:
            g0 = cached_grad
        else:
            _, g0 = surface.evaluate_centroid(q.mean(dim=1))
        if cached_force is None:
            res0 = engine.potential.evaluate_tensor(q)
            force = res0.forces
            if not (torch.isfinite(res0.energy).all() & torch.isfinite(force).all()).item():
                raise FloatingPointError("nonfinite GPU constrained parent PES force")
        else:
            force = cached_force
        if not (torch.isfinite(q).all() & torch.isfinite(p).all() & torch.isfinite(g0).all()).item():
            raise FloatingPointError("nonfinite GPU constrained parent state")
        p = p + 0.5 * dt * force
        q, p = engine._free(q, p)
        free = q.clone()
        direction = g0 / mass
        lam = torch.zeros(q.shape[0], dtype=q.dtype, device=q.device)
        for _ in range(50):
            value, grad = surface.evaluate_centroid(q.mean(dim=1))
            derivative = (direction * grad).sum(dim=(1, 2))
            if not (torch.isfinite(value).all() & torch.isfinite(grad).all()
                    & torch.isfinite(derivative).all() & (torch.abs(derivative) > 1e-30).all()).item():
                raise FloatingPointError("nonfinite GPU centroid RATTLE derivative or residual")
            active = torch.abs(value) >= tolerance
            if not bool(active.any().item()):
                break
            delta = torch.where(active, -value / derivative, torch.zeros_like(value))
            lam = lam + delta
            q = free + lam[:, None, None, None] * direction[:, None]
        else:
            raise RuntimeError("GPU centroid RATTLE failed to converge")
        p = p + lam[:, None, None, None] / dt * g0[:, None]
        res = engine.potential.evaluate_tensor(q)
        force = res.forces
        p = p + 0.5 * dt * force
        _, gradient = surface.evaluate_centroid(q.mean(dim=1))
        z = (gradient.square() / mass).sum(dim=(1, 2))
        if not (torch.isfinite(res.energy).all() & torch.isfinite(force).all()
                & torch.isfinite(gradient).all() & torch.isfinite(z).all()
                & (z > 1e-30).all() & torch.isfinite(q).all() & torch.isfinite(p).all()).item():
            raise FloatingPointError("nonfinite GPU constrained parent state")
        velocity = (gradient * p.mean(dim=1) / mass).sum(dim=(1, 2))
        p = p - (velocity / z)[:, None, None, None] * gradient[:, None]
        if not torch.isfinite(p).all().item():
            raise FloatingPointError("nonfinite GPU constrained parent momentum")
        state.q.copy_(q)
        state.p.copy_(p)
        state.step += 1
        state.time += dt
        return state, force, gradient


def _constrained_block(state, engine, surface, steps, *, observe_offsets=(),
                       cached_force=None, cached_grad=None, max_newton_iters=3,
                       refresh_momenta=None, return_batch=False, tolerance=1e-10):
    """Device-resident multi-step centroid RATTLE block with FSAL force reuse.

    Supports arbitrary batch size ``B`` (``state.q[B,P,N,3]``), centroid-only
    Newton solves (3 iterations default + atomic 50-iter fallback on rare
    non-convergence), and optional pre-planned Andersen momentum refreshes
    inside the block so zero per-collision host syncs occur.
    """
    import torch
    with torch.no_grad():
        return _constrained_block_impl(
            state, engine, surface, steps,
            observe_offsets=observe_offsets,
            cached_force=cached_force,
            cached_grad=cached_grad,
            max_newton_iters=max_newton_iters,
            refresh_momenta=refresh_momenta,
            return_batch=return_batch,
            tolerance=tolerance,
        )


def _constrained_block_impl(state, engine, surface, steps, *, observe_offsets=(),
                            cached_force=None, cached_grad=None, max_newton_iters=3,
                            refresh_momenta=None, return_batch=False, tolerance=1e-10):
    import torch
    q, p = state.q.clone(), state.p.clone()
    mass = engine._masses[None, :, None]
    dt = engine.dt
    valid = torch.isfinite(q).all() & torch.isfinite(p).all()
    converged = torch.tensor(True, device=q.device)
    saw_finite_nonconv = torch.tensor(False, device=q.device)

    if cached_grad is not None:
        g0 = cached_grad
    else:
        _, g0, g0_ok = surface._evaluate_centroid_with_valid(q.mean(dim=1))
        valid = valid & g0_ok.all()
    if cached_force is not None:
        force = cached_force
    else:
        res0 = engine.potential.evaluate_tensor(q)
        force = res0.forces
        valid = valid & torch.isfinite(res0.energy).all() & torch.isfinite(force).all()

    obs_q = []
    for local_step in range(1, steps + 1):
        if refresh_momenta is not None and (local_step - 1) in refresh_momenta:
            m_new, lane_mask = refresh_momenta[local_step - 1]
            z_r = (g0.square() / mass).sum(dim=(1, 2))
            z_r_ok = torch.isfinite(z_r) & (z_r > 1e-30)
            safe_zr = torch.where(z_r_ok, z_r, 1.0)
            v_r = (g0 * m_new.mean(dim=1) / mass).sum(dim=(1, 2))
            p_ref = m_new - (v_r / safe_zr)[:, None, None, None] * g0[:, None]
            valid = valid & z_r_ok.all()
            if lane_mask is None:
                p = p_ref
            else:
                p = torch.where(lane_mask[:, None, None, None], p_ref, p)
        p = p + 0.5 * dt * force
        q, p = engine._free(q, p)
        # Centroid-only Newton solve: mean_b(q_b + lam*dir) == mean_b(q_b) + lam*dir.
        # 3 iterations cover >99.9% of RATTLE steps with zero host syncs; rare
        # non-converged blocks roll back cleanly to the 50-iter scalar fallback.
        free_c = q.mean(dim=1)
        direction = g0 / mass
        lam = torch.zeros(q.shape[0], dtype=q.dtype, device=q.device)
        c_cur = free_c
        for _ in range(max_newton_iters):
            val, grad, val_ok = surface._evaluate_centroid_with_valid(c_cur)
            deriv = (direction * grad).sum(dim=(1, 2))
            active = torch.abs(val) >= 1e-12
            deriv_ok = torch.isfinite(deriv) & (torch.abs(deriv) > 1e-30)
            safe_deriv = torch.where(deriv_ok, deriv, 1.0)
            delta = torch.where(active, -val / safe_deriv, 0.0)
            lam = lam + delta
            c_cur = free_c + lam[:, None, None] * direction
            valid = valid & val_ok.all() & (~active | deriv_ok).all()

        q = q + lam[:, None, None, None] * direction[:, None]
        val_end, grad_end, end_ok = surface._evaluate_centroid_with_valid(q.mean(dim=1))
        step_conv = end_ok.all() & (torch.abs(val_end) < tolerance).all()
        # Distinguish finite >max_newton_iters non-convergence (which should
        # trigger the 50-iter retry even if later fast steps drift off-surface)
        # from a PES/state NaN while still on the surface.
        saw_finite_nonconv = saw_finite_nonconv | (valid & ~step_conv)
        converged = converged & step_conv
        valid = valid & end_ok.all()

        p = p + lam[:, None, None, None] / dt * g0[:, None]
        res = engine.potential.evaluate_tensor(q)
        force = res.forces
        valid = valid & torch.isfinite(res.energy).all() & torch.isfinite(force).all()
        p = p + 0.5 * dt * force

        z = (grad_end.square() / mass).sum(dim=(1, 2))
        z_ok = torch.isfinite(z) & (z > 1e-30)
        safe_z = torch.where(z_ok, z, 1.0)
        velocity = (grad_end * p.mean(dim=1) / mass).sum(dim=(1, 2))
        p = p - (velocity / safe_z)[:, None, None, None] * grad_end[:, None]
        valid = valid & z_ok.all() & torch.isfinite(q).all() & torch.isfinite(p).all()
        g0 = grad_end
        if local_step in observe_offsets:
            obs_q.append(q.clone() if return_batch else q[0].clone())

    ok_valid, ok_conv, need_50iter = torch.stack((valid, converged, saw_finite_nonconv)).cpu().tolist()
    if not need_50iter and not ok_valid:
        raise FloatingPointError("nonfinite GPU constrained parent state; block rolled back")
    if need_50iter or not ok_conv:
        # Roll back block and retry with 50-iteration scalar Newton solver atomically.
        orig_q, orig_p = state.q.clone(), state.p.clone()
        orig_step, orig_time = state.step, state.time
        obs_q = []
        f_cur, g_cur = cached_force, cached_grad
        try:
            for local_step in range(1, steps + 1):
                if refresh_momenta is not None and (local_step - 1) in refresh_momenta:
                    m_new, lane_mask = refresh_momenta[local_step - 1]
                    if g_cur is None:
                        _, g_cur = surface.evaluate_centroid(state.q.mean(dim=1))
                    if not (torch.isfinite(m_new).all() & torch.isfinite(g_cur).all()).item():
                        raise FloatingPointError("nonfinite GPU constrained parent state")
                    z_r = (g_cur.square() / mass).sum(dim=(1, 2))
                    if not (torch.isfinite(z_r).all() and (z_r > 1e-30).all()):
                        raise FloatingPointError("singular constrained dividing surface")
                    v_r = (g_cur * m_new.mean(dim=1) / mass).sum(dim=(1, 2))
                    p_ref = m_new - (v_r / z_r)[:, None, None, None] * g_cur[:, None]
                    if lane_mask is None:
                        state.p.copy_(p_ref)
                    else:
                        state.p.copy_(torch.where(lane_mask[:, None, None, None], p_ref, state.p))
                _, f_cur, g_cur = _constrained_step(
                    state, engine, surface, cached_force=f_cur, cached_grad=g_cur,
                    tolerance=tolerance,
                )
                if local_step in observe_offsets:
                    obs_q.append(state.q.clone() if return_batch else state.q[0].clone())
        except BaseException:
            state.q.copy_(orig_q)
            state.p.copy_(orig_p)
            state.step = orig_step
            state.time = orig_time
            state.invalidate_cache()
            raise
        return obs_q, f_cur, g_cur

    state.q.copy_(q)
    state.p.copy_(p)
    state.step += steps
    state.time += steps * dt
    return obs_q, force, g0


def _parent_identity(task):
    config, system, options = task["config"], task["system"], task["options"]
    chain = int(task["chain"])
    return _fingerprint(config, system, {
        "stage": "parent", "chain": chain,
        "xi": task["xi_star"], "options": options,
        **({"generation_identity": task["generation_identity"],
            "initial_q": task["initial_q"]} if "generation_identity" in task else {}),
    })


def parent_task(task):
    """GPU constrained parent chain used by the rate recrossing stage."""
    import torch
    from ..engine.torch_backend import TorchState
    from .rate_constraints import project_momenta, project_positions
    from .rate_options import _parent_thermostat
    config, system = task["config"], task["system"]
    options = task["options"]
    tol = float(options.get("constraint_tolerance", 1e-10))
    chain = int(task["chain"])
    checkpoint = Path(task["output"]) / "checkpoints" / f"parent_{chain:04d}.npz"
    identity = _parent_identity(task)
    provider, engine, surface, cpu_surface = _surface_engine(task, seed=_seed(config, 211, chain),
                                                             warmup_frames=config["beads"])
    try:
        saved = _read_checkpoint(checkpoint, identity)
        rng = np.random.default_rng(_seed(config, 211, chain, 991))
        if saved is None:
            q = project_positions(
                np.asarray(task["initial_q"], dtype=np.float64),
                cpu_surface,
                system.masses,
                tolerance=tol,
            )
            state = TorchState.from_arrays(q[None], engine.sample_momenta(), device=engine.device)
            p0_np = project_momenta(state.p[0].detach().cpu().numpy().copy(), q, cpu_surface, system.masses)
            state.p.copy_(torch.as_tensor(p0_np[None], dtype=state.p.dtype, device=state.p.device))
            snapshots, elapsed = [], 0
        else:
            state = TorchState.from_arrays(saved["q"], saved["p"], device=engine.device,
                                           step=int(saved["step"]), time=float(saved["time"]))
            snapshots, elapsed = [x.copy() for x in np.asarray(saved["snapshots"])], int(saved["elapsed"])
            rng.bit_generator.state = json.loads(str(saved["rng"]))
            _restore_torch_rng(engine, saved["torch_rng"])
        clock = AndersenSchedule(*_parent_thermostat(config))
        if saved is not None:
            clock.restore(saved, elapsed)
        target = options["equilibration_steps"] + options["parent_samples"] * options["parent_interval_steps"]
        cached_force = None
        cached_grad = None
        while elapsed < target:
            count = min(target - elapsed, _MAX_OBS_BLOCK_STEPS)
            # Pre-plan all Andersen refreshes inside this block so the GPU runs
            # up to _MAX_OBS_BLOCK_STEPS steps with a single host sync.
            rng_state0 = rng.bit_generator.state
            torch_rng_state0 = engine.generator.get_state().clone()
            deadline0 = clock.next_collision_step
            refresh_momenta = {}
            s_offset = 0
            while s_offset < count:
                cur_step = state.step + s_offset
                if clock.due(cur_step):
                    refresh_momenta[s_offset] = (engine.sample_momenta(), None)
                    clock.refreshed(cur_step, rng)
                jump = clock.steps_until_collision(cur_step)
                s_offset += max(1, int(jump))
            observe_offsets = {
                s for s in range(1, count + 1)
                if (elapsed + s - options["equilibration_steps"]) > 0
                and (elapsed + s - options["equilibration_steps"]) % options["parent_interval_steps"] == 0
            }
            try:
                obs_q, cached_force, cached_grad = _constrained_block(
                    state, engine, surface, count,
                    observe_offsets=observe_offsets,
                    cached_force=cached_force,
                    cached_grad=cached_grad,
                    refresh_momenta=refresh_momenta or None,
                    tolerance=tol,
                )
            except BaseException:
                rng.bit_generator.state = rng_state0
                engine.generator.set_state(torch_rng_state0)
                clock.next_collision_step = deadline0
                raise
            elapsed += count
            if obs_q:
                snaps_np = torch.stack(obs_q, dim=0).detach().cpu().numpy()
                snapshots.extend(snap.copy() for snap in snaps_np)
        _atomic_npz(checkpoint, q=state.q.cpu().numpy()[0], p=state.p.cpu().numpy()[0],
                    step=np.asarray(state.step), time=np.asarray(state.time), elapsed=np.asarray(elapsed),
                    snapshots=np.asarray(snapshots), rng=json.dumps(rng.bit_generator.state),
                    torch_rng=_torch_rng(engine), fingerprint=identity, xi_star=task["xi_star"],
                    pmf_method=_pmf_method(config), **clock.checkpoint_fields(),
                    propagation=json.dumps({"backend": "torch", "torch_steps": elapsed}))
        return {"chain": chain, "snapshots": np.asarray(snapshots), "propagation": {"backend": "torch", "torch_steps": elapsed},
                "propagation_this_call": {"torch_steps": elapsed}, "checkpoint": str(checkpoint),
                "xi_star": task["xi_star"], "pmf_method": _pmf_method(config)}
    finally:
        provider.close()


def _safe_equal(a, b):
    """Array-safe structural equality for config/option mappings."""
    if a is b:
        return True
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)
                and a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return len(a) == len(b) and a.keys() == b.keys() and all(_safe_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_safe_equal(x, y) for x, y in zip(a, b, strict=False))
    try:
        eq = (a == b)
        if isinstance(eq, np.ndarray):
            return bool(eq.all())
        return bool(eq)
    except Exception:
        return False


def _can_batch_parents(tasks):
    if len(tasks) < 2:
        return False
    first = tasks[0]
    for other in tasks[1:]:
        if (not _safe_equal(other["config"], first["config"])
                or not _safe_equal(other["xi_star"], first["xi_star"])
                or not _safe_equal(other["options"], first["options"])
                or not _systems_match(other["system"], first["system"])):
            return False
    return True


def parent_task_batch(tasks):
    """Execute multiple GPU constrained parent chains in one batched GPU kernel.

    Each chain preserves its own deterministic per-chain Torch & NumPy RNG
    stream, Andersen collision schedule, and checkpoint file, yielding exact
    parity with running :func:`parent_task` per chain.
    """
    if not tasks:
        return []
    if len(tasks) == 1 or not _can_batch_parents(tasks):
        return [parent_task(t) for t in tasks]

    import torch
    from ..engine.torch_backend import TorchState
    from .rate_options import _parent_thermostat
    config, system = tasks[0]["config"], tasks[0]["system"]
    options = tasks[0]["options"]
    target = options["equilibration_steps"] + options["parent_samples"] * options["parent_interval_steps"]
    provider, engine, surface, cpu_surface = _surface_engine(
        tasks[0], seed=_seed(config, 211, int(tasks[0]["chain"])),
        warmup_frames=len(tasks) * config["beads"],
    )
    try:
        results = [None] * len(tasks)
        buckets = {}
        for idx, task in enumerate(tasks):
            chain = int(task["chain"])
            checkpoint = Path(task["output"]) / "checkpoints" / f"parent_{chain:04d}.npz"
            identity = _parent_identity(task)
            saved = _read_checkpoint(checkpoint, identity)
            rng = np.random.default_rng(_seed(config, 211, chain, 991))
            gen = torch.Generator(device=engine.device).manual_seed(_seed(config, 211, chain))
            clock = AndersenSchedule(*_parent_thermostat(config))
            if saved is None:
                from .rate_constraints import project_momenta, project_positions

                tol_chain = float(options.get("constraint_tolerance", 1e-10))
                q_arr = project_positions(
                    np.asarray(task["initial_q"], dtype=np.float64),
                    cpu_surface,
                    system.masses,
                    tolerance=tol_chain,
                )
                p_t = torch.randn((1, config["beads"], system.natoms, 3), dtype=torch.float64,
                                  device=engine.device, generator=gen) * engine._sigma
                p_proj = project_momenta(p_t[0].detach().cpu().numpy().copy(), q_arr, cpu_surface, system.masses)
                p_t = torch.as_tensor(p_proj[None], dtype=torch.float64, device=engine.device)
                q_t = torch.as_tensor(q_arr[None], dtype=torch.float64, device=engine.device)
                step0, time0, elapsed = 0, 0.0, 0
                snapshots = []
            else:
                q_t = torch.as_tensor(np.asarray(saved["q"], dtype=np.float64)[None],
                                      dtype=torch.float64, device=engine.device)
                p_t = torch.as_tensor(np.asarray(saved["p"], dtype=np.float64)[None],
                                      dtype=torch.float64, device=engine.device)
                step0, time0, elapsed = int(saved["step"]), float(saved["time"]), int(saved["elapsed"])
                snapshots = [x.copy() for x in np.asarray(saved["snapshots"])]
                rng.bit_generator.state = json.loads(str(saved["rng"]))
                gen.set_state(torch.as_tensor(np.asarray(saved["torch_rng"], dtype=np.uint8)))
                clock.restore(saved, elapsed)
            entry = {
                "idx": idx, "task": task, "chain": chain, "checkpoint": checkpoint,
                "identity": identity, "rng": rng, "gen": gen, "clock": clock,
                "q": q_t, "p": p_t, "step": step0, "time": time0,
                "elapsed": elapsed, "snapshots": snapshots,
            }
            if elapsed >= target:
                results[idx] = {
                    "chain": chain, "snapshots": np.asarray(snapshots),
                    "propagation": {"backend": "torch", "torch_steps": elapsed},
                    "propagation_this_call": {"torch_steps": 0},
                    "checkpoint": str(checkpoint),
                    "xi_star": task["xi_star"], "pmf_method": _pmf_method(config),
                }
            else:
                key = (elapsed, step0, time0)
                buckets.setdefault(key, []).append(entry)

        for (elapsed0, step0, time0), group in buckets.items():
            B = len(group)
            q_batch = torch.cat([e["q"] for e in group], dim=0)
            p_batch = torch.cat([e["p"] for e in group], dim=0)
            state = TorchState(q_batch, p_batch, step=step0, time=time0)
            elapsed = elapsed0
            cached_force = None
            cached_grad = None
            shape_single = (1, config["beads"], system.natoms, 3)
            while elapsed < target:
                count = min(target - elapsed, _MAX_OBS_BLOCK_STEPS)
                # Collect per-chain Andersen refreshes across all B lanes.
                saved_states = [
                    (e["rng"].bit_generator.state, e["gen"].get_state().clone(), e["clock"].next_collision_step)
                    for e in group
                ]
                per_offset = {}
                for b_idx, e in enumerate(group):
                    s_off = 0
                    clk, r_np, g_th = e["clock"], e["rng"], e["gen"]
                    while s_off < count:
                        cur_step = state.step + s_off
                        if clk.due(cur_step):
                            m_b = torch.randn(shape_single, dtype=torch.float64,
                                              device=engine.device, generator=g_th) * engine._sigma
                            per_offset.setdefault(s_off, {})[b_idx] = m_b[0]
                            clk.refreshed(cur_step, r_np)
                        jump = clk.steps_until_collision(cur_step)
                        s_off += max(1, int(jump))
                refresh_momenta = {}
                for s_off, lane_map in per_offset.items():
                    if len(lane_map) == B:
                        m_all = torch.stack([lane_map[b] for b in range(B)], dim=0)
                        refresh_momenta[s_off] = (m_all, None)
                    else:
                        m_all = torch.zeros_like(state.p)
                        mask_b = torch.zeros(B, dtype=torch.bool, device=engine.device)
                        for b, m_b in lane_map.items():
                            m_all[b] = m_b
                            mask_b[b] = True
                        refresh_momenta[s_off] = (m_all, mask_b)
                observe_offsets = {
                    s for s in range(1, count + 1)
                    if (elapsed + s - options["equilibration_steps"]) > 0
                    and (elapsed + s - options["equilibration_steps"]) % options["parent_interval_steps"] == 0
                }
                try:
                    obs_q, cached_force, cached_grad = _constrained_block(
                        state, engine, surface, count,
                        observe_offsets=observe_offsets,
                        cached_force=cached_force,
                        cached_grad=cached_grad,
                        refresh_momenta=refresh_momenta or None,
                        return_batch=True,
                        tolerance=float(options.get("constraint_tolerance", 1e-10)),
                    )
                except BaseException:
                    for e, (r_s, g_s, d_s) in zip(group, saved_states, strict=False):
                        e["rng"].bit_generator.state = r_s
                        e["gen"].set_state(g_s)
                        e["clock"].next_collision_step = d_s
                    raise
                elapsed += count
                if obs_q:
                    # [n_obs, B, P, N, 3] -> one host transfer per chunk
                    snaps_np = torch.stack(obs_q, dim=0).detach().cpu().numpy()
                    for b_idx, e in enumerate(group):
                        e["snapshots"].extend(snap.copy() for snap in snaps_np[:, b_idx])

            q_final = state.q.detach().cpu().numpy()
            p_final = state.p.detach().cpu().numpy()
            for b_idx, e in enumerate(group):
                t_rng_np = e["gen"].get_state().detach().cpu().numpy().astype(np.uint8)
                _atomic_npz(
                    e["checkpoint"], q=q_final[b_idx], p=p_final[b_idx],
                    step=np.asarray(state.step), time=np.asarray(state.time),
                    elapsed=np.asarray(elapsed),
                    snapshots=np.asarray(e["snapshots"]),
                    rng=json.dumps(e["rng"].bit_generator.state),
                    torch_rng=t_rng_np, fingerprint=e["identity"],
                    xi_star=e["task"]["xi_star"], pmf_method=_pmf_method(config),
                    **e["clock"].checkpoint_fields(),
                    propagation=json.dumps({"backend": "torch", "torch_steps": elapsed}),
                )
                results[e["idx"]] = {
                    "chain": e["chain"], "snapshots": np.asarray(e["snapshots"]),
                    "propagation": {"backend": "torch", "torch_steps": elapsed},
                    "propagation_this_call": {"torch_steps": elapsed - e["elapsed"]},
                    "checkpoint": str(e["checkpoint"]),
                    "xi_star": e["task"]["xi_star"], "pmf_method": _pmf_method(config),
                }
        return results
    finally:
        provider.close()


def dispatch_parents(tasks, config, dispatch):
    if not tasks:
        return []
    raw = _recrossing_spec(config).get("parent_batch_size")
    size = 16 if raw is None else checked_integer(raw, "recrossing.parent_batch_size")
    if size <= 1 or len(tasks) == 1:
        return dispatch(parent_task, tasks)
    groups = [tasks[i:i + size] for i in range(0, len(tasks), size)]
    grouped = dispatch(parent_task_batch, groups)
    return None if grouped is None else [item for group in grouped for item in group]


def _child_batch(tasks):
    """Vectorize opposite-momentum child pairs on one device."""
    import torch
    from ..engine.torch_backend import TorchState
    if not tasks:
        return []
    config, system = tasks[0]["config"], tasks[0]["system"]
    options = _recrossing_options(config)
    provider, engine, surface, cpu_surface = _surface_engine(
        tasks[0], seed=_seed(config, 307, len(tasks)),
        warmup_frames=2 * len(tasks) * config["beads"])
    try:
        pending, cached_results = [], {}
        for original_index, task in enumerate(tasks):
            checkpoint = Path(task["output"]) / "checkpoints" / f"child_{task['chain']:04d}_{task['parent']:05d}_{task['pair']:04d}.npz"
            identity = _fingerprint(config, system, {"stage": "child", "chain": task["chain"],
                                                     "parent": task["parent"], "pair": task["pair"],
                                                     "xi": task["xi_star"], "child_steps": task["child_steps"], "q": task["q"]})
            cached = _read_checkpoint(checkpoint, identity)
            if cached is not None:
                cached_results[original_index] = (task, cached, checkpoint, identity)
                continue
            q = np.asarray(task["q"], dtype=np.float64)
            value, gradient, metric = _normal(cpu_surface, q, system.masses)
            if abs(value) > max(1e-8, 10 * options["constraint_tolerance"]):
                raise ValueError("child starting configuration is not on the dividing surface")
            fs = np.sqrt(metric / (2 * np.pi * config["beta"]))
            generator = torch.Generator(device=engine.device).manual_seed(_seed(config, 307, task["chain"], task["parent"], task["pair"]))
            momentum = torch.randn((1, config["beads"], system.natoms, 3), dtype=torch.float64,
                                   device=engine.device, generator=generator) * engine._sigma
            velocity = float(np.sum(gradient * momentum[0].mean(dim=0).cpu().numpy() / system.masses[:, None]))
            pending.append({"index": original_index, "task": task, "checkpoint": checkpoint,
                            "identity": identity,
                            "q": torch.as_tensor(q, dtype=torch.float64, device=engine.device),
                            "p": momentum[0].detach(),
                            "weights": (velocity / fs, -velocity / fs),
                            "numerator": np.zeros(task["child_steps"], dtype=np.float64),
                            "initial_energy": None})
        if pending:
            q = torch.stack([item["q"] for item in pending for _ in (0, 1)])
            p = torch.stack([item["p"] if sign == 0 else -item["p"]
                             for item in pending for sign in (0, 1)])
            state = TorchState(q, p)
            # Evaluates initial PES once and caches endpoint forces on state for
            # the immediately following propagation block.
            initial_energy = engine.energy(state).detach().cpu().numpy()
            for item, pair_energy in zip(pending, initial_energy.reshape(-1, 2), strict=False):
                item["initial_energy"] = pair_energy

            max_steps = max(len(item["numerator"]) for item in pending)
            n_pairs = len(pending)
            done = 0
            while done < max_steps:
                chunk = min(max_steps - done, _MAX_OBS_BLOCK_STEPS)
                hits_buf = torch.empty((chunk, 2 * n_pairs), dtype=torch.bool, device=engine.device)

                def _observe_children(local_step, q_now, _p_now, _phys_res, _tot_res, *, hits_buf=hits_buf):
                    vals, vals_ok = surface._evaluate_value_centroid_with_valid(q_now.mean(dim=1))
                    hits_buf[local_step - 1] = vals > 0
                    return vals_ok.all() & torch.isfinite(vals).all()

                engine._step_observer = _observe_children
                try:
                    engine.propagate(state, chunk)
                finally:
                    engine._step_observer = None

                hits_np = hits_buf.detach().cpu().numpy().reshape(chunk, n_pairs, 2)
                for local, item in enumerate(pending):
                    n_rem = len(item["numerator"]) - done
                    if n_rem <= 0:
                        continue
                    take = min(chunk, n_rem)
                    w0, w1 = item["weights"]
                    item["numerator"][done:done + take] = (
                        w0 * hits_np[:take, local, 0] + w1 * hits_np[:take, local, 1]
                    )
                done += chunk

            # Reuses the cached end-of-block PES evaluation (zero extra PES call).
            finals = engine.energy(state).detach().cpu().numpy().reshape(-1, 2)
            for item, final_energy in zip(pending, finals, strict=False):
                delta = np.abs(final_energy - item["initial_energy"])
                item["energy_drift"] = float(np.max(delta / np.maximum(
                    np.abs(item["initial_energy"]), config["beads"] / config["beta"])))
                item["endpoint_error"] = float(np.max(delta) / config["beads"])
        results = []
        for original_index, task in enumerate(tasks):
            if original_index in cached_results:
                _task, cached, checkpoint, identity = cached_results[original_index]
                result = {"chain": task["chain"], "parent": task["parent"], "pair": task["pair"],
                          "xi_star": task["xi_star"], "pmf_method": _pmf_method(config),
                          "numerator": cached["numerator"], "denominator": float(cached["denominator"]),
                          "energy_drift": float(cached["energy_drift"]),
                          "endpoint_energy_error_hartree_per_bead": float(cached["endpoint_energy_error_hartree_per_bead"]) if "endpoint_energy_error_hartree_per_bead" in cached else None,
                          "endpoint_energy_error_kbt": float(cached["endpoint_energy_error_kbt"]) if "endpoint_energy_error_kbt" in cached else None,
                          "propagation": json.loads(str(cached["propagation"]))}
            else:
                item = next(value for value in pending if value["index"] == original_index)
                denominator = abs(item["weights"][0])
                _atomic_npz(checkpoint, numerator=item["numerator"], denominator=denominator,
                            energy_drift=item["energy_drift"],
                            endpoint_energy_error_hartree_per_bead=item["endpoint_error"],
                            endpoint_energy_error_kbt=item["endpoint_error"] * config["beta"],
                            fingerprint=item["identity"], xi_star=task["xi_star"],
                            pmf_method=_pmf_method(config), propagation=json.dumps({"backend": "torch"}))
                result = {"chain": task["chain"], "parent": task["parent"], "pair": task["pair"],
                          "xi_star": task["xi_star"], "pmf_method": _pmf_method(config),
                          "numerator": item["numerator"], "denominator": denominator,
                          "energy_drift": item["energy_drift"],
                          "endpoint_energy_error_hartree_per_bead": item["endpoint_error"],
                          "endpoint_energy_error_kbt": item["endpoint_error"] * config["beta"],
                          "propagation": {"backend": "torch"}}
            results.append(result)
        return results
    finally:
        provider.close()


def child_task(task):
    return _child_batch([task])[0]


def dispatch_children(tasks, config, dispatch):
    raw = _recrossing_spec(config).get("child_batch_pairs")
    size = 16 if raw is None else checked_integer(raw, "recrossing.child_batch_pairs")
    groups = [tasks[i:i + size] for i in range(0, len(tasks), size)]
    grouped = dispatch(_child_batch, groups)
    return None if grouped is None else [item for group in grouped for item in group]


__all__ = [
    "enabled", "sample_window", "sample_window_batch",
    "parent_task", "parent_task_batch", "dispatch_parents",
    "child_task", "dispatch_children",
]
