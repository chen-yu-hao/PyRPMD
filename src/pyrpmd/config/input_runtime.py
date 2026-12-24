"""Normalize thermodynamics, propagation, sampling and execution controls."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
import math

import numpy as np

from ..core.constants import KB_AU
from .input_paths import _path
from .input_fes import fes_method
from .input_schema import InputError, _integer, _positive
from ..core.units import parse_quantity, time_steps


@dataclass
class RuntimeOptions:
    """Resolved thermodynamic and integration values used during normalization."""

    preset: str
    notes: list[str]
    temperature: float
    beta: float
    beads: int
    seed: int
    dynamics: dict
    dt: float
    integrator: str


def _steps(table, key, duration_key, default, dt, *, allow_zero=False,
           section="sampling", timestep=None):
    # Do not evaluate a duration which the caller has replaced with exact steps.
    if key in table:
        return _integer(table[key], key, 0 if allow_zero else 1)
    value = table.get(duration_key, default)
    try:
        return time_steps(value, dt, allow_zero=allow_zero)
    except ValueError as error:
        origin = repr(value) if duration_key in table else f"default {value!r}"
        source = timestep or f"dynamics.timestep = {dt:g} autime"
        raise InputError(f"{section}.{duration_key} ({origin}); {source} ({dt:g} autime): {error}") from error


def _timestep_source(d):
    table = d.get("dynamics", {})
    value = table.get("timestep", "0.1 fs")
    return f"dynamics.timestep = {value!r}" + (" (default)" if "timestep" not in table else "")



def resolve_dynamics(d, *, selected, initial_ensemble):
    preset = d.get("preset", "pilot")
    if preset not in ("pilot", "production"):
        raise InputError("preset must be pilot or production")
    notes = []
    if preset == "production":
        required = ("beads", "dynamics") if selected else ("temperature", "beads", "dynamics", "sampling")
        for k in required:
            if k not in d:
                raise InputError(f"production requires explicit {k}")
    if selected:
        # beta controls the NE-RPMD reference rings. At P=1 it is only a
        # required positive integrator parameter and does not thermalize QCT.
        beta = initial_ensemble.get("beta", 1.0)
        temperature = _positive(1 / KB_AU / beta, "auxiliary inverse-beta scale")
        notes.append("State-selected initial ensemble: temperature_K is an internal inverse-beta compatibility scale, not a thermal temperature")
        if initial_ensemble["method"] == "qct" and "beta" not in initial_ensemble:
            notes.append("QCT P=1 uses beta=1 hartree^-1 as an unused integrator compatibility parameter")
    else:
        if "temperature" not in d:
            notes.append("Pilot default temperature: 300 K")
        temperature = _positive(
            parse_quantity(d.get("temperature", "300 K"), "temperature"), "temperature"
        )
        beta = 1 / (KB_AU * temperature)
    beads = d.get("beads", 1 if selected and initial_ensemble["method"] == "qct" else 32)
    if beads == "auto":
        if preset == "production":
            raise InputError(
                "Resolve auto beads with convergence checks before production"
            )
        beads = 32
        notes.append(
            "Auto bead pilot uses P=32; bead convergence has not been established"
        )
    beads = _integer(beads, "beads")
    if selected and initial_ensemble["method"] == "qct" and beads != 1:
        raise InputError("qct initial ensembles require beads=1")
    if selected and initial_ensemble["method"] == "ne_rpmd" and beads < 2:
        raise InputError("ne_rpmd initial ensembles require beads>=2; use qct for a classical quantum-number ensemble")
    seed = _integer(d.get("seed", 0), "seed", 0)
    dyn = dict(d.get("dynamics", {}))
    if dyn.get("loop_backend", "auto") not in ("auto", "native", "python"):
        raise InputError("dynamics.loop_backend must be auto/native/python")
    block_steps = _integer(dyn.get("block_steps", 256), "dynamics.block_steps")
    if block_steps > 65536:
        raise InputError("dynamics.block_steps must be <= 65536")
    dt = _positive(
        parse_quantity(dyn.get("timestep", "0.1 fs"), "time"), "dynamics.timestep"
    )
    from ..core.dynamics_options import normalize_integrator

    try:
        integrator = normalize_integrator(dyn.get("integrator", "cayley-bcb"))
    except ValueError as error:
        raise InputError(str(error)) from error
    # Preserve the identity of legacy inputs with an implicit default.
    if "integrator" in dyn:
        d["dynamics"]["integrator"] = integrator
    return RuntimeOptions(preset, notes, temperature, beta, beads, seed, dyn, dt, integrator)


def resolve_sampling(d, runtime, *, selected, materials, native_pimd):
    task = d["task"]
    method = fes_method(d) if task in ("fes", "metadynamics", "opes") else None
    dt, integrator, dyn, notes = runtime.dt, runtime.integrator, runtime.dynamics, runtime.notes
    sampling = deepcopy(d.get("sampling", {}))
    if "monitor_pair_distances" in sampling:
        if not isinstance(sampling["monitor_pair_distances"], (bool, np.bool_)):
            raise InputError("sampling.monitor_pair_distances must be boolean")
        if sampling["monitor_pair_distances"] and method not in ("metadynamics", "opes"):
            raise InputError("sampling.monitor_pair_distances requires metadynamics or opes")
        bias = d.get(method, {})
        if sampling["monitor_pair_distances"] and (
            bias.get("shared_walkers") or bias.get("multiple_walkers")
            or bias.get("walkers_mode", "serial") != "serial"
        ):
            raise InputError("sampling.monitor_pair_distances currently requires independent histories")
        sampling["monitor_pair_distances"] = bool(sampling["monitor_pair_distances"])
    if selected:
        if set(sampling) - {"parents"}:
            raise InputError("State-selected initial_ensemble allows only sampling.parents; thermal equilibration and thermostat settings do not apply")
    else:
        sampling_dt = _positive(
            parse_quantity(sampling.get("timestep", dt), "time"), "sampling.timestep"
        )
        sampling["dt_au"] = sampling_dt
        default_thermostat = "pile-l" if materials and integrator != "velocity-verlet" else "andersen"
        if method == "steered":
            default_thermostat = d.get("steered", {}).get("thermostat", "langevin")
        sampling["thermostat"] = sampling.get("thermostat", default_thermostat)
        if not isinstance(sampling["thermostat"], str):
            raise InputError("sampling.thermostat must be a name such as 'andersen', 'pile-l' or 'nose-hoover-chain'")
        sampler = {"cayley-bcb": "bcocb", "normal-mode-bab": "baoab"}.get(integrator)
        if sampling.get("engine") == "torch":
            # The Torch workflow's equilibration map is explicitly BCOCB,
            # independently of the selected deterministic production map.
            sampler = "bcocb"
            potential_spec = d.get("potential", {})
            default_device = "cpu"
            if isinstance(potential_spec, Mapping):
                kind = potential_spec.get("provider", potential_spec.get("type"))
                fallback = "cuda" if kind in ("torch", "jaxpip") else "cpu"
                params = potential_spec.get("params")
                param_device = params.get("device", fallback) if isinstance(params, Mapping) else fallback
                raw_dev = potential_spec.get("device", param_device)
                default_device = str(raw_dev) if raw_dev is not None else "cpu"
            else:
                inner = getattr(potential_spec, "potential", potential_spec)
                live_dev = getattr(potential_spec, "device", None)
                if live_dev is None:
                    live_dev = getattr(inner, "device", None)
                if live_dev is not None:
                    default_device = str(live_dev)
            if isinstance(default_device, str) and default_device.strip().lower() == "auto":
                try:
                    import torch as _torch

                    default_device = "cuda" if _torch.cuda.is_available() else "cpu"
                except ImportError:
                    default_device = "cpu"
            resolved_samp_dev = sampling.get("device", default_device if isinstance(default_device, str) else "cpu")
            if isinstance(resolved_samp_dev, str) and resolved_samp_dev.strip().lower() == "auto":
                try:
                    import torch as _torch

                    resolved_samp_dev = "cuda" if _torch.cuda.is_available() else "cpu"
                except ImportError:
                    resolved_samp_dev = "cpu"
            sampling["device"] = resolved_samp_dev
            if (
                isinstance(potential_spec, dict)
                and potential_spec.get("provider", potential_spec.get("type")) == "torch"
                and (
                    "device" not in potential_spec
                    or (isinstance(potential_spec.get("device"), str) and potential_spec["device"].strip().lower() == "auto")
                )
            ):
                potential_spec["device"] = sampling["device"]
            sampling.setdefault("normal_mode_layout", "rfft")
        if native_pimd and sampling["thermostat"] == "nhc" and sampler is not None:
            from ..core.dynamics_options import sampling_splitting
            baro = d.get("barostat") if isinstance(d.get("barostat"), Mapping) else {}
            bmode = baro.get("mode", baro.get("method", "none"))
            sampler = sampling_splitting(integrator, "nhc", bmode)
        expected_sampler = sampler if native_pimd or sampling["thermostat"] == "pile-l" else integrator + "-" + sampling["thermostat"]
        if method == "steered":
            expected_sampler = "steered-symmetric"
        from ..core.dynamics_options import legacy_metadynamics_sampling
        common_sampler = method in ("umbrella", "opes", "abf", "eabf", "ves") or (
            method == "metadynamics" and not legacy_metadynamics_sampling(sampling))
        if native_pimd or not common_sampler:
            sampling["integrator"] = sampling.get("integrator", expected_sampler)
        if method == "steered":
            from .input_schema import get_config_hook
            validate_steered_sampling = get_config_hook('validate_steered_sampling')
            validate_steered_sampling(d, sampling)
        elif native_pimd:
            _native_thermostats = (
                "none", "andersen", "langevin", "pile-l", "pile-g", "svr", "gle",
                "nm-gle", "nm-gle-g", "piglet", "trpmd", "ffl", "nhc",
            )
            if sampling["thermostat"] not in _native_thermostats or sampling["thermostat"] in ("none", "trpmd"):
                raise InputError("native PIMD requires an equilibrium sampling thermostat")
            from ..core.dynamics_options import global_thermostat_warning
            bath_warning = global_thermostat_warning(sampling["thermostat"], runtime.beads)
            if bath_warning is not None:
                notes.append(bath_warning)
            if sampling["thermostat"] == "pile-l":
                from ..core.dynamics_options import middle_sampling_method
                try:
                    sampling["integrator"] = middle_sampling_method(integrator, sampling["integrator"])
                except ValueError as error:
                    raise InputError(str(error)) from error
            elif sampler is None or sampling["integrator"] != sampler:
                raise InputError("Native PIMD sampling.integrator must match its selected thermostat splitting")
            if "gamma_centroid" in sampling:
                if sampling["thermostat"] != "pile-l":
                    raise InputError("sampling.gamma_centroid requires PILE-L")
                sampling["gamma_centroid"] = _positive(parse_quantity(sampling["gamma_centroid"], "frequency"), "gamma_centroid")
        elif common_sampler:
            from .input_schema import get_config_hook
            fes_sampler = get_config_hook('fes_sampler')
            try:
                resolved_sampler = fes_sampler({
                    **d, "sampling": sampling,
                    "dynamics": {**dyn, "integrator": integrator},
                    "beta": runtime.beta, "beads": runtime.beads, "dt_au": dt,
                })
            except (ValueError, TypeError, KeyError) as error:
                raise InputError(str(error)) from error
            sampling.setdefault("integrator", resolved_sampler.integrator)
            if resolved_sampler.gamma_centroid is not None:
                sampling["gamma_centroid"] = resolved_sampler.gamma_centroid
        elif method == "metadynamics" and sampling["thermostat"] == "nose-hoover-chain":
            from ..core.dynamics_options import nhc_options
            try:
                nhc_options(sampling)
            except (ValueError, TypeError) as error:
                raise InputError(str(error)) from error
            if sampling["integrator"] != expected_sampler:
                raise InputError("NHC sampling.integrator must match dynamics.integrator + '-nose-hoover-chain'")
            if "gamma_centroid" in sampling:
                raise InputError("sampling.gamma_centroid requires PILE-L sampling")
        elif sampling.get("engine") == "torch" and task == "rate":
            if sampling["thermostat"] != "andersen":
                raise InputError("Torch rate sampling currently requires thermostat='andersen'")
            from ..core.potential_spec import normalize_device_request
            if not isinstance(sampling.get("device"), str):
                raise InputError("sampling.device must be cpu, cuda or cuda:<index>")
            try:
                normalize_device_request(sampling["device"])
            except ValueError as error:
                raise InputError("sampling.device must be cpu, cuda or cuda:<index>") from error
            if sampling.get("normal_mode_layout", "rfft") not in ("rfft", "rpmdrate"):
                raise InputError("sampling.normal_mode_layout must be rfft or rpmdrate")
            if integrator == "velocity-verlet":
                raise InputError("Torch rate workflow requires cayley-bcb or normal-mode-bab")
            expected_torch_sampler = integrator + "-andersen"
            if sampling.get("integrator", expected_torch_sampler) not in (expected_torch_sampler, "torch"):
                raise InputError(f"Torch rate sampling.integrator must be '{expected_torch_sampler}' or 'torch'")
            sampling["integrator"] = expected_torch_sampler
        elif (materials or task == "drpmd" or (task == "fes" and method in ("umbrella", "metadynamics"))) and sampling["thermostat"] == "pile-l":
            from ..core.dynamics_options import middle_sampling_method
            try:
                sampling["integrator"] = middle_sampling_method(integrator, sampling["integrator"])
            except ValueError as error:
                raise InputError(str(error)) from error
            if task == "drpmd" and (sampling.get("thermostat_params") or dyn.get("loop_backend") == "native"):
                raise InputError("dRPMD fragment PILE uses gamma_centroid and loop_backend='auto' or 'python'; thermostat_params are not supported")
            sampling["gamma_centroid"] = _positive(
                parse_quantity(sampling.get("gamma_centroid", "0.01 fs^-1"), "frequency"),
                "sampling.gamma_centroid",
            )
        elif sampling["integrator"] != integrator + "-andersen" or sampling["thermostat"] != "andersen":
            raise InputError(
                "Workflow sampling requires sampling.integrator='"
                + integrator + "-andersen' and thermostat='andersen'; "
                "sampling and production use the same selected ring-polymer integrator"
            )
        elif "gamma_centroid" in sampling:
            raise InputError("sampling.gamma_centroid requires PILE-L sampling")
        if not math.isclose(sampling_dt, dt, rel_tol=1e-14):
            raise InputError(
                "Workflow sampling and production time steps must match"
            )
        sampling["equilibration_steps"] = _steps(
            sampling,
            "equilibration_steps",
            "equilibration",
            "100 fs",
            dt,
            allow_zero=True, timestep=_timestep_source(d),
        )
        adaptive_table = d.get("adaptive_umbrella", {})
        enhanced_sampling = method == "metadynamics" or (
            isinstance(adaptive_table, Mapping)
            and adaptive_table.get("enabled", bool(adaptive_table))
        )
        default_production = "1000 fs" if enhanced_sampling else "200 fs"
        if enhanced_sampling and not any(k in sampling for k in ("production_steps", "production")):
            notes.append("Enhanced-sampling default production: 1000 fs; inspect production ESS and CV coverage before increasing the budget or interpreting the FES.")
        sampling["production_steps"] = _steps(
            sampling, "production_steps", "production", default_production, dt, timestep=_timestep_source(d)
        )
        interval = sampling.get("interval_steps", sampling.get("sample_interval"))
        if interval is None:
            duration_key = "interval" if "interval" in sampling else "save_interval"
            interval = _steps(sampling, "interval_steps", duration_key, "1 fs", dt,
                              timestep=_timestep_source(d))
        sampling["interval_steps"] = sampling["sample_interval"] = _integer(
            interval, "sampling.interval_steps"
        )
        if method != "steered":
            raw_andersen = sampling.get(
                "andersen_interval",
                sampling.get("thermostat_params", {}).get("interval_steps", 10),
            )
            if isinstance(raw_andersen, str):
                raw_andersen = _steps(
                    {"andersen_interval_duration": raw_andersen},
                    "andersen_interval_steps",
                    "andersen_interval_duration",
                    "20 fs",
                    dt,
                    timestep=_timestep_source(d),
                )
            sampling["andersen_interval"] = _integer(
                raw_andersen,
                "sampling.andersen_interval",
            )
        sampling["replicas"] = _integer(
            sampling.get("replicas", 4 if task == "diffusion" else 1), "sampling.replicas"
        )
    if "parents" in sampling:
        sampling["parents"] = _integer(sampling["parents"], "sampling.parents")
    return sampling


def resolve_parallel(d, potential):
    parallel = deepcopy(d.get("parallel", {}))
    if (
        "trajectory_workers" in parallel
        and "trajectory_groups" in parallel
        and parallel["trajectory_workers"] != parallel["trajectory_groups"]
    ):
        raise InputError("trajectory_workers and trajectory_groups disagree")
    from .input_schema import get_config_hook
    LivePotentialSpec = get_config_hook('LivePotentialSpec')

    # 'mode' names per-trajectory work; backend names task transport.
    parallel.setdefault("bead_workers", 1)
    parallel.setdefault(
        "mode",
        (
            "gpu"
            if (str(potential.get("device", "")).startswith("cuda")
                and d.get("sampling", {}).get("engine") != "torch"
                and not isinstance(potential, LivePotentialSpec))
            else ("bead" if parallel["bead_workers"] > 1 else "serial")
        ),
    )
    default_workers = 1
    if parallel["mode"] == "gpu":
        devices = parallel.get("devices", [0])
        if isinstance(devices, (str, int)):
            devices = [devices]
        default_workers = len(devices) * _integer(
            parallel.get("trajectories_per_gpu", 1), "parallel.trajectories_per_gpu"
        )
    parallel.setdefault(
        "trajectory_workers",
        parallel.get("trajectory_groups", parallel.get("workers", default_workers)),
    )
    parallel.setdefault(
        "backend", "process" if parallel["trajectory_workers"] > 1 else "serial"
    )
    parallel.setdefault("threads_per_rank", 1)
    if "trajectory_batch_size" in parallel:
        parallel["trajectory_batch_size"] = _integer(
            parallel["trajectory_batch_size"], "parallel.trajectory_batch_size")
    parallel.setdefault("pes_ranks", 1)
    parallel.setdefault("scheduling", "static")
    parallel.setdefault(
        "coordinator_ranks",
        int(parallel["scheduling"] == "dynamic" and parallel["backend"] == "mpi"),
    )
    for k in (
        "trajectory_workers",
        "bead_workers",
        "threads_per_rank",
        "pes_ranks",
    ):
        parallel[k] = _integer(parallel[k], f"parallel.{k}")
    from ..core.execution_plan import execution_plan

    try:
        execution_plan(parallel)
        from ..core.dynamics_options import trajectory_batch_size
        trajectory_batch_size({**d, "parallel": parallel})
    except ValueError as e:
        raise InputError(str(e)) from e
    return parallel


def resolve_output(d, base, dt, *, selected, original_task=None):
    task = d["task"] if original_task is None else original_task
    output = deepcopy(d.get("output", {}))
    output["directory"] = _path(base, output.get("directory", f"runs/{task}"))
    output["checkpoint_steps"] = _steps(
        output, "checkpoint_steps", "checkpoint_interval", "10 fs", dt,
        section="output", timestep=_timestep_source(d)
    )
    if "trajectory_stride" in output:
        output["trajectory_stride"] = _integer(
            output["trajectory_stride"], "output.trajectory_stride"
        )
    if selected or "diagnostics" in output:
        if task != "drpmd":
            raise InputError("output.diagnostics currently requires task='drpmd'")
        diagnostics = output.get("diagnostics", {})
        if not isinstance(diagnostics, Mapping) or set(diagnostics) - {"energy_parts", "ring_radii"}:
            raise InputError("output.diagnostics must be a table containing only energy_parts and ring_radii")
        if any(not isinstance(value, (bool, np.bool_)) for value in diagnostics.values()):
            raise InputError("output.diagnostics flags must be boolean")
        output["diagnostics"] = {
            name: bool(diagnostics.get(name, selected))
            for name in ("energy_parts", "ring_radii")
        }
    return output
