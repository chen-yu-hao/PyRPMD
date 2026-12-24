"""Declarative WorkflowHandler registry replacing task switchboards across config, runner, and CLI."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..config.input import InputError, fes_method, register_task_resolver


@dataclass(frozen=True)
class WorkflowHandler:
    """Registered lifecycle hooks for a PyRPMD workflow task."""

    task: str
    resolve: Callable[..., tuple[dict[str, Any], Any]] | None = None
    prepare: Callable[..., dict[str, Any]] | None = None
    backend_plan: Callable[..., list[dict[str, Any]]] | None = None
    run: Callable[..., Any] | None = None
    analyze: Callable[..., Any] | None = None
    validate_cli: Callable[..., dict[str, Any]] | None = None


WorkflowSpec = WorkflowHandler
WORKFLOW_HANDLERS: dict[str, WorkflowHandler] = {}


def register_workflow(handler: WorkflowHandler) -> WorkflowHandler:
    WORKFLOW_HANDLERS[handler.task] = handler
    return handler


def get_workflow_handler(task: str) -> WorkflowHandler:
    handler = WORKFLOW_HANDLERS.get(task)
    if handler is None:
        raise InputError(f"Unknown workflow {task!r}")
    return handler


def select_workflow_key(config: dict[str, Any]) -> str:
    """Map resolved config to its canonical workflow handler key."""
    task = config.get("task")
    if "tempering" in config and task != "path_sampling":
        return "tempering"
    if task == "pimd" and "path_integral" in config:
        return "path_integral"
    return str(task)


# ---------------------------------------------------------------------------
# Task resolvers (decoupled from config/input.py)
# ---------------------------------------------------------------------------


def _resolve_plumed(data, *, base_directory, input_path):
    from .plumed import resolve_plumed_job

    return resolve_plumed_job(data, base_directory=base_directory, input_path=input_path)


def _resolve_path_sampling(data, *, base_directory, input_path):
    from ..config.path_sampling_input import resolve_path_sampling_job

    return resolve_path_sampling_job(data, base_directory=base_directory, input_path=input_path)


def _resolve_nonadiabatic(data, *, base_directory, input_path):
    from ..config.nonadiabatic_input import resolve_nonadiabatic_job

    return resolve_nonadiabatic_job(data, base_directory=base_directory, input_path=input_path)


def _resolve_spectroscopy(data, *, base_directory, input_path):
    from ..config.spectroscopy_input import resolve_spectroscopy_job

    return resolve_spectroscopy_job(data, base_directory=base_directory, input_path=input_path)


def _resolve_pcet(data, *, base_directory, input_path):
    from ..config.pcet_input import resolve_pcet_job
    from .sampling import validate_andersen_schedule

    try:
        validate_andersen_schedule(data, "pcet")
    except (ValueError, TypeError) as error:
        raise InputError(str(error)) from error
    return resolve_pcet_job(data, base_directory=base_directory, input_path=input_path)


def _resolve_network(data, *, base_directory, input_path):
    from ..nonadiabatic.reactions import resolve_network_job
    from .sampling import validate_andersen_schedule

    try:
        validate_andersen_schedule(data, "network")
    except (ValueError, TypeError) as error:
        raise InputError(str(error)) from error
    try:
        resolved, system = resolve_network_job(
            data, base_directory=base_directory, input_path=input_path
        )
    except (ValueError, TypeError, KeyError) as error:
        raise InputError(str(error)) from error
    if any(system.pbc) or system.fixed_atoms:
        raise InputError(
            "Gas-phase network normalization does not apply to periodic or fixed-atom systems; "
            "use fes or surface_rate for a slab"
        )
    return resolved, system


def _rate_pre_resolve(stage: str, **kwargs: Any) -> Any:
    if stage == "pmf_source":
        from .rate_source import source_paths

        return source_paths(kwargs["source"], kwargs["base"])
    if stage == "torch_preflight":
        from ..potentials.torch_workflow import validate_workflow_torch_provider_spec

        try:
            validate_workflow_torch_provider_spec(
                kwargs["potential"],
                context="sampling.engine='torch' rate workflow",
                device=kwargs.get("device"),
            )
        except ValueError as error:
            raise InputError(str(error)) from error
    return None


register_task_resolver("plumed", _resolve_plumed)
register_task_resolver("path_sampling", _resolve_path_sampling)
register_task_resolver("nonadiabatic", _resolve_nonadiabatic)
register_task_resolver("spectroscopy", _resolve_spectroscopy)
register_task_resolver("pcet", _resolve_pcet)
register_task_resolver("network", _resolve_network)
register_task_resolver("rate", None, pre_resolve=_rate_pre_resolve)


# ---------------------------------------------------------------------------
# Preparation helpers
# ---------------------------------------------------------------------------


def _prepare_rate_task(config, system, *, numerical=False, **_):
    from .prepare import prepare_rate, prepared_system
    from .rate_plan import rate_pmf_plan

    extra: dict[str, Any] = {"pmf_plan": rate_pmf_plan(config)}
    reaction_prep = prepare_rate(config, system, numerical=numerical)
    extra["reaction_preparation"] = reaction_prep
    ready = bool(reaction_prep.get("ready", False))
    system = prepared_system(system, reaction_prep)
    if numerical and ready and "pmf" in config.get("rate", {}):
        from .rate import prepare_rate_pmf

        prepare_rate_pmf(config, system, ".", _preparation=reaction_prep, _write=False)
    reaction = reaction_prep["reaction"]
    if config.get("reaction", {}).get("definition"):
        from .rate_options import parent_thermostat, recrossing_options

        options = recrossing_options(config)
        interval, schedule = parent_thermostat(config)
        configurations = options["parent_replicas"] * options["parent_samples"]
        pairs = configurations * options["child_pairs"]
        extra["recrossing_preparation"] = {
            **options,
            "parent_refresh_interval_steps": interval,
            "parent_refresh_schedule": schedule,
            "planned_configurations": configurations,
            "planned_pairs": pairs,
            "planned_trajectories": 2 * pairs,
        }
        if all(reaction.get(key) for key in ("fragments", "forming_bonds", "breaking_bonds")):
            from ..config.input_options import rate_pmf_options
            from ..config.input_rate_pmf import rate_pmf_stage
            from .fes import validate_fes_request
            from .rate_pmf import configure_rate_umbrella
            from .umbrella_plan import plan_preview

            planned = configure_rate_umbrella(config, system, reaction)
            pmf_options = rate_pmf_options(planned)
            if pmf_options["source"] is None and pmf_options.get("sampler", "umbrella") == "umbrella":
                stage = rate_pmf_stage(planned, system)
                sampling_config = planned if stage is None else stage
                validate_fes_request(sampling_config, system)
                preview = plan_preview(sampling_config, system)
                if preview["dimension"] == 1:
                    locations = np.asarray(
                        [w["center_au"][0] for w in preview["windows"]], float
                    )
                    for window in preview["windows"]:
                        spring = float(window["stiffness_au"][0][0])
                        gaps = np.abs(locations - window["center_au"][0])
                        gaps = gaps[gaps > 1e-12]
                        window["thermal_sigma_xi"] = float(np.sqrt(1.0 / (config["beta"] * spring)))
                        window["nearest_center_spacing_xi"] = float(gaps.min()) if len(gaps) else None
                extra["umbrella_preparation"] = {
                    "dimension": preview["dimension"],
                    "cv_units": preview["cv_units"],
                    "windows": len(preview["windows"]),
                    "window_plan": preview["windows"],
                }
    return {"extra": extra, "ready": ready, "system": system}


def _prepare_umbrella_or_surface(config, system, *, numerical=False, **_):
    from .fes import resolve_umbrellas

    extra: dict[str, Any] = {}
    if config.get("surface", {}).get("free_energy"):
        from .surface_source import source_context

        context = source_context(config, system, verify=True)
        extra["source_preparation"] = context["paths"]
    else:
        cv, _, centers, stiffness = resolve_umbrellas(config, system)
        from .umbrella_plan import plan_preview

        extra["umbrella_preparation"] = {
            "dimension": cv.dimension,
            "windows": len(centers),
            "cv_units": cv.units,
            "centers_au": centers,
            "stiffness_au": stiffness,
            "window_plan": plan_preview(config, system)["windows"],
        }
    if config["task"] == "surface_rate":
        from .surface import surface_definition

        definition = surface_definition(config, system)
        extra["surface_preparation"] = {
            key: value for key, value in definition.items() if key != "coordinate"
        }
    return {"extra": extra, "ready": True, "system": system}


def _prepare_fes_task(config, system, *, numerical=False, **_):
    method = fes_method(config)
    if method == "umbrella":
        out = _prepare_umbrella_or_surface(config, system, numerical=numerical)
        out["extra"] = {"method": method, **out["extra"]}
        return out
    if method == "metadynamics":
        from .metadynamics import validate_metadynamics

        validate_metadynamics(config, system)
        return {"extra": {"method": method, "metadynamics_preparation": config["metadynamics"]}, "ready": True, "system": system}
    if method == "opes":
        from .opes import validate_opes

        validate_opes(config, system)
        return {"extra": {"method": method, "opes_preparation": config["opes"]}, "ready": True, "system": system}
    from .fes_dispatch import validate_fes

    validate_fes(config, system)
    return {"extra": {"method": method, method + "_preparation": config[method]}, "ready": True, "system": system}


def _prepare_drpmd_task(config, system, **_):
    ready = not (
        config["collision"].get("bmax_unvalidated", False)
        or config["outcomes"].get("classifier_unvalidated", False)
    )
    diagnostics = (
        []
        if ready
        else [
            "Pilot simulations are available; production estimation requires a converged bmax and an explicit validated outcome classifier"
        ]
    )
    return {"extra": {}, "ready": ready, "system": system, "diagnostics": diagnostics}


def _prepare_path_integral_task(config, system, **_):
    from .path_integral import resolve_path_integral

    method, options = resolve_path_integral(config, system)
    pi_prep = {
        "method": method,
        "equilibrium_only": True,
        "ensemble": "npt" if options["barostat"] is not None else "fixed_cell",
        "trajectory_storage": options["storage"],
        "sampling_thermostat": options["thermostat"],
        "replicas": options["replicas"],
        "temperature_interpretation": (
            "auxiliary_only_projection_sets_distribution" if method == "pigs" else "physical_temperature"
        ),
        "observable": (
            "projected_midpoint_potential"
            if method == "pigs"
            else "fermionic_sign_reweighted_thermodynamics"
            if method == "fermionic"
            else "even_bead_potential_alpha_zero_only"
            if method == "suzuki_chin"
            else "symmetric_bead_potential"
        ),
    }
    if method in ("bosonic", "fermionic") and options["barostat"] is not None:
        pi_prep["barostat_coordinate_scaling"] = "all_beads"
    return {
        "extra": {"path_integral_preparation": pi_prep},
        "ready": True,
        "system": system,
        "path_integral_options": options,
    }


def _prepare_materials_task(config, system, **_):
    from .materials import resolve_materials

    materials_options = resolve_materials(config, system)
    native_pimd = config.get("sampling", {}).get("engine", "legacy") == "native"
    if native_pimd:
        barostat = copy.deepcopy(config.get("barostat", {"mode": "none"}))
        if barostat.get("mode", "none") == "none":
            barostat = None
        storage = "native_pimd_journal"
    else:
        barostat = materials_options["barostat"]
        storage = materials_options["storage"]
    prep = {
        "cell_bohr": system.to_dict().get("cell"),
        "pbc": list(getattr(system, "pbc", (False, False, False))),
        "ensemble": "npt" if barostat is not None else "fixed_cell",
        "barostat": barostat,
        "fixed_atoms": list(system.fixed_atoms),
        "trajectory_storage": storage,
        "sampling_thermostat": config["sampling"]["thermostat"],
        "production_method": (
            "centroid_ef_rpmd"
            if "electronic_friction" in config
            else "unthermostatted_rpmd" if config["task"] == "diffusion" else "pimd_sampling"
        ),
        "sampling": config["sampling"],
        "analysis": config.get("diffusion", {}),
    }
    if native_pimd:
        prep["engine"] = "native"
    elif config.get("sampling", {}).get("engine") == "torch":
        prep.update(
            engine="torch",
            device=materials_options["device"],
            dtype="float64",
            normal_mode_layout=materials_options["normal_mode_layout"],
            sampling_integrator="bcocb",
            batch_replicas=materials_options["replicas"],
            checkpoint="atomic_tensor_batch_with_owned_rng_states",
        )
    return {
        "extra": {"materials_preparation": prep},
        "ready": True,
        "system": system,
        "materials_options": materials_options,
    }


def _prepare_nonadiabatic_task(config, system, *, numerical=False, **_):
    from .nonadiabatic import prepare_nonadiabatic

    return {
        "extra": {"nonadiabatic_preparation": prepare_nonadiabatic(config, system, numerical=numerical)},
        "ready": True,
        "system": system,
        "skip_numerical_pes": True,
    }


def _prepare_pcet_task(config, system, *, numerical=False, **_):
    from .pcet import prepare_pcet

    return {
        "extra": {"pcet_preparation": prepare_pcet(config, system, numerical=numerical)},
        "ready": True,
        "system": system,
        "system_key": "model",
        "skip_backend_plan": True,
        "skip_numerical_pes": True,
    }


def _prepare_network_task(config, system, *, numerical=False, **_):
    from .network import prepare_network

    prep = prepare_network(config, system, numerical=numerical)
    return {
        "extra": {"network_preparation": prep},
        "ready": bool(prep.get("ready", False)),
        "system": system,
        "skip_numerical_pes": True,
    }


def _prepare_spectroscopy_task(config, system, **_):
    from .spectroscopy import prepare_spectroscopy

    return {
        "extra": {"spectroscopy_preparation": prepare_spectroscopy(config, system)},
        "ready": True,
        "system": system,
    }


def _prepare_site_rate_task(config, system, **_):
    from .site_rate import validate_site_rate

    return {
        "extra": {"site_rate_preparation": validate_site_rate(config, system)},
        "ready": True,
        "system": system,
    }


# ---------------------------------------------------------------------------
# CLI validate extras
# ---------------------------------------------------------------------------


def _validate_cli_rate(config, _system, result):
    from .rate_plan import rate_pmf_plan

    result["pmf_plan"] = rate_pmf_plan(config)


def _validate_cli_fes(config, _system, result):
    result["method"] = fes_method(config)


def _validate_cli_pcet(config, system, result):
    from .pcet import prepare_pcet

    result.update(
        valid=True,
        task="pcet",
        model=prepare_pcet(config, system, numerical=False),
        temperature_K=config["temperature_K"],
        warnings=config["_warnings"],
    )


def _validate_cli_tempering(config, system, result):
    from .tempering import resolve_tempering

    tempering = resolve_tempering(config, system)
    result["tempering"] = {
        "mode": tempering.mode,
        "replicas": tempering.nstates,
        "temperatures_K": tempering.temperatures.tolist(),
        "lambdas": tempering.lambdas.tolist(),
        "target": tempering.target,
        "exchange_interval_steps": tempering.exchange_interval,
        "pairing": tempering.pairing,
    }


# ---------------------------------------------------------------------------
# Reanalysis helpers
# ---------------------------------------------------------------------------


def _analyze_tempering(config, system, path, *, bins=None, bootstrap=None, diffusion=None, **kw):
    from .tempering import reanalyze_tempering

    if bins is not None or bootstrap is not None or diffusion is not None:
        raise InputError("Tempering reanalysis does not accept FES/diffusion overrides")
    result = reanalyze_tempering(config, system, path)
    return None if result is None else {"result": result, "root_write": True}


def _analyze_nonadiabatic(config, system, path, *, bins=None, bootstrap=None, diffusion=None, **kw):
    from .nonadiabatic import analyze_nonadiabatic

    if bins is not None or bootstrap is not None or diffusion is not None:
        raise InputError("Nonadiabatic time-series analysis does not accept FES/diffusion overrides")
    return {"result": analyze_nonadiabatic(config, system, path), "root_write": False}


def _analyze_spectroscopy(config, system, path, *, bins=None, bootstrap=None, diffusion=None, **kw):
    from .spectroscopy import reanalyze_spectroscopy

    if bins is not None or bootstrap is not None or diffusion is not None:
        raise InputError("spectroscopy reanalysis does not use FES/diffusion overrides")
    return {"result": reanalyze_spectroscopy(config, system, path), "root_write": False, "raw_summary": True}


def _analyze_diffusion(config, system, path, *, bins=None, bootstrap=None, diffusion=None, **kw):
    from ..config.input import SECTIONS
    from ..core.units import parse_quantity
    from .materials import reanalyze_diffusion, validate_materials

    if bins is not None:
        raise InputError("Diffusion analysis does not use histogram bins")
    if diffusion is not None:
        if not isinstance(diffusion, dict) or set(diffusion) - SECTIONS["diffusion"]:
            raise InputError("diffusion overrides must contain documented diffusion analysis options")
        config.setdefault("diffusion", {}).update(copy.deepcopy(diffusion))
    if bootstrap is not None:
        config.setdefault("diffusion", {})["bootstrap"] = bootstrap
    options = config.setdefault("diffusion", {})
    if "fit_range" in options:
        if not isinstance(options["fit_range"], (list, tuple)) or len(options["fit_range"]) != 2:
            raise InputError("diffusion.fit_range must be [start, stop] times")
        options["fit_range"] = [
            None if v is None else parse_quantity(v, "time") for v in options["fit_range"]
        ]
    validate_materials(config, system)
    result = reanalyze_diffusion(config, system, path)
    return None if result is None else {"result": result, "root_write": True}


def _analyze_fes(config, system, path, *, bins=None, bootstrap=None, diffusion=None, **kw):
    from ..analysis.fes_result import FESResult
    from .fes_dispatch import reanalyze_fes

    if diffusion is not None:
        raise InputError("Diffusion analysis overrides require a diffusion run")
    analysis = config.setdefault("analysis", {})
    if bins is not None:
        if not bins or any(not isinstance(v, int) or isinstance(v, bool) or v < 2 for v in bins):
            raise InputError("Analysis bins must be integers >= 2")
        analysis["bins"] = bins[0] if len(bins) == 1 else bins
    if bootstrap is not None:
        if not isinstance(bootstrap, int) or isinstance(bootstrap, bool) or bootstrap < 0:
            raise InputError("Bootstrap replicate count must be an integer >= 0")
        analysis["bootstrap"] = bootstrap
    result = reanalyze_fes(config, system, path)
    if result is None:
        return None
    if fes_method(config) != "steered":
        result = FESResult.read(path, summary=result).summary()
    return {"result": result, "root_write": True, "analysis_settings": analysis}


# ---------------------------------------------------------------------------
# Runner bindings
# ---------------------------------------------------------------------------


def _run_path_sampling(config, system, target):
    from .path_sampling import run_path_sampling

    return run_path_sampling(config, system, Path(target))


def _run_tempering(config, system, target):
    from .tempering import run_tempering

    return run_tempering(config, system, Path(target))


def _run_spectroscopy(config, system, target):
    from .spectroscopy import run_spectroscopy

    return run_spectroscopy(config, system, Path(target))


def _run_plumed(config, system, target):
    from .plumed import run_plumed

    return run_plumed(config, system, Path(target))


def _run_pcet(config, system, target):
    from .pcet import run_pcet

    return run_pcet(config, system, Path(target))


def _run_nonadiabatic(config, system, target):
    from .nonadiabatic import run_nonadiabatic

    return run_nonadiabatic(config, system, Path(target))


def _run_drpmd(config, system, target):
    from .drpmd import run_drpmd

    return run_drpmd(config, system, Path(target))


def _run_fes(config, system, target):
    from .fes_dispatch import run_fes

    return run_fes(config, system, Path(target))


def _run_rate(config, system, target):
    from .rate import run_rate

    return run_rate(config, system, Path(target))


def _run_surface_rate(config, system, target):
    from .surface import run_surface_rate

    return run_surface_rate(config, system, Path(target))


def _run_network(config, system, target):
    from .network import run_network

    return run_network(config, system, Path(target))


def _run_path_integral(config, system, target):
    from .path_integral import run_path_integral

    return run_path_integral(config, system, Path(target))


def _run_materials(config, system, target):
    from .materials import run_materials

    return run_materials(config, system, Path(target))


def _run_site_rate(config, system, target):
    from .site_rate import run_site_rate

    return run_site_rate(config, system, Path(target))


for _spec in (
    WorkflowHandler(
        task="pimd",
        prepare=_prepare_materials_task,
        run=_run_materials,
    ),
    WorkflowHandler(
        task="path_integral",
        prepare=_prepare_path_integral_task,
        run=_run_path_integral,
    ),
    WorkflowHandler(
        task="diffusion",
        prepare=_prepare_materials_task,
        run=_run_materials,
        analyze=_analyze_diffusion,
    ),
    WorkflowHandler(
        task="rate",
        prepare=_prepare_rate_task,
        run=_run_rate,
        validate_cli=_validate_cli_rate,
    ),
    WorkflowHandler(
        task="surface_rate",
        prepare=_prepare_umbrella_or_surface,
        run=_run_surface_rate,
    ),
    WorkflowHandler(
        task="site_rate",
        prepare=_prepare_site_rate_task,
        run=_run_site_rate,
    ),
    WorkflowHandler(
        task="fes",
        prepare=_prepare_fes_task,
        run=_run_fes,
        analyze=_analyze_fes,
        validate_cli=_validate_cli_fes,
    ),
    WorkflowHandler(
        task="metadynamics",
        prepare=_prepare_fes_task,
        run=_run_fes,
        analyze=_analyze_fes,
        validate_cli=_validate_cli_fes,
    ),
    WorkflowHandler(
        task="opes",
        prepare=_prepare_fes_task,
        run=_run_fes,
        analyze=_analyze_fes,
        validate_cli=_validate_cli_fes,
    ),
    WorkflowHandler(
        task="tempering",
        run=_run_tempering,
        analyze=_analyze_tempering,
        validate_cli=_validate_cli_tempering,
    ),
    WorkflowHandler(
        task="drpmd",
        prepare=_prepare_drpmd_task,
        run=_run_drpmd,
    ),
    WorkflowHandler(
        task="plumed",
        resolve=_resolve_plumed,
        run=_run_plumed,
    ),
    WorkflowHandler(
        task="spectroscopy",
        prepare=_prepare_spectroscopy_task,
        run=_run_spectroscopy,
        analyze=_analyze_spectroscopy,
    ),
    WorkflowHandler(
        task="nonadiabatic",
        resolve=_resolve_nonadiabatic,
        prepare=_prepare_nonadiabatic_task,
        run=_run_nonadiabatic,
        analyze=_analyze_nonadiabatic,
    ),
    WorkflowHandler(
        task="path_sampling",
        resolve=_resolve_path_sampling,
        run=_run_path_sampling,
    ),
    WorkflowHandler(
        task="pcet",
        resolve=_resolve_pcet,
        prepare=_prepare_pcet_task,
        run=_run_pcet,
        validate_cli=_validate_cli_pcet,
    ),
    WorkflowHandler(
        task="network",
        resolve=_resolve_network,
        prepare=_prepare_network_task,
        run=_run_network,
    ),
):
    register_workflow(_spec)


__all__ = [
    "WORKFLOW_HANDLERS",
    "WorkflowHandler",
    "WorkflowSpec",
    "get_workflow_handler",
    "register_workflow",
    "select_workflow_key",
]


from ..config.input import register_config_hook


def _register_config_hooks() -> None:
    def _live_potential_spec():
        from ..potentials import LivePotentialSpec
        return LivePotentialSpec

    def _potential_cls():
        from ..potentials.base import Potential
        return Potential

    def _import_object(ref):
        from ..potentials.python import import_object
        return import_object(ref)

    def _as_potential(*args, **kwargs):
        from ..potentials import as_potential
        return as_potential(*args, **kwargs)

    def _validate_periodic_spec(*args, **kwargs):
        from ..potentials import validate_periodic_spec
        return validate_periodic_spec(*args, **kwargs)

    def _validate_torch_provider(*args, **kwargs):
        from ..potentials.torch_workflow import validate_workflow_torch_provider_spec
        return validate_workflow_torch_provider_spec(*args, **kwargs)

    def _validate_steered(*args, **kwargs):
        from .steered import validate_steered_sampling
        return validate_steered_sampling(*args, **kwargs)

    def _fes_sampler(*args, **kwargs):
        from .sampling import fes_sampler
        return fes_sampler(*args, **kwargs)

    def _validate_andersen(*args, **kwargs):
        from .sampling import validate_andersen_schedule
        return validate_andersen_schedule(*args, **kwargs)

    def _rate_source_paths(*args, **kwargs):
        from .rate_source import source_paths
        return source_paths(*args, **kwargs)

    def _adaptive_options(*args, **kwargs):
        from .adaptive_umbrella import adaptive_options
        return adaptive_options(*args, **kwargs)

    def _validate_adaptive_umbrella(*args, **kwargs):
        from .adaptive_umbrella import validate_adaptive_umbrella
        return validate_adaptive_umbrella(*args, **kwargs)

    def _prepare_initial_ensemble(*args, **kwargs):
        from ..engine.initial_states import prepare_initial_ensemble
        return prepare_initial_ensemble(*args, **kwargs)

    def _surface_definition(*args, **kwargs):
        from .surface import surface_definition
        return surface_definition(*args, **kwargs)

    def _surface_source_paths(*args, **kwargs):
        from .surface_source import source_paths
        return source_paths(*args, **kwargs)

    def _source_context(*args, **kwargs):
        from .surface_source import source_context
        return source_context(*args, **kwargs)

    def _electronic_model():
        from ..nonadiabatic.electronic_partition import ElectronicModel
        return ElectronicModel

    def _preparation_options(*args, **kwargs):
        from .prepare import preparation_options
        return preparation_options(*args, **kwargs)

    def _prepare_rate(*args, **kwargs):
        from .prepare import prepare_rate
        return prepare_rate(*args, **kwargs)

    def _resolve_pilot_outcomes(*args, **kwargs):
        from .drpmd import resolve_pilot_outcomes
        return resolve_pilot_outcomes(*args, **kwargs)

    def _validate_fes(*args, **kwargs):
        from .fes_dispatch import validate_fes
        return validate_fes(*args, **kwargs)

    def _validate_fes_request(*args, **kwargs):
        from .fes import validate_fes_request
        return validate_fes_request(*args, **kwargs)

    def _configure_rate_umbrella(*args, **kwargs):
        from .rate_pmf import configure_rate_umbrella
        return configure_rate_umbrella(*args, **kwargs)

    def _recrossing_options(*args, **kwargs):
        from .rate_options import recrossing_options
        return recrossing_options(*args, **kwargs)

    def _validate_materials(*args, **kwargs):
        from .materials import validate_materials
        return validate_materials(*args, **kwargs)

    def _resolve_path_integral(*args, **kwargs):
        from .path_integral import resolve_path_integral
        return resolve_path_integral(*args, **kwargs)

    def _validate_site_rate(*args, **kwargs):
        from .site_rate import validate_site_rate
        return validate_site_rate(*args, **kwargs)

    def _exchange_options(*args, **kwargs):
        from .replica_exchange import exchange_options
        return exchange_options(*args, **kwargs)

    def _validate_tempering(*args, **kwargs):
        from .tempering import validate_tempering
        return validate_tempering(*args, **kwargs)

    def _resolve_path_sampling(*args, **kwargs):
        from .path_sampling import resolve_path_sampling
        return resolve_path_sampling(*args, **kwargs)

    def _spectroscopy_hooks():
        from .spectroscopy import PROPERTY_FIELDS, SPECTROSCOPY_FIELDS, resolve_spectroscopy
        return PROPERTY_FIELDS, SPECTROSCOPY_FIELDS, resolve_spectroscopy

    def _nonadiabatic_models_registry():
        from ..potentials.nonadiabatic_models import (
            TullyModelOne, TullyModelTwo, TullyModelThree,
            LinearVibronicCoupling, DiscreteSpinBoson,
        )
        from ..potentials.nah2_leps import NaH2LEPS5G
        from ..nonadiabatic.iesh import NewnsAndersonModel
        return {
            "newns_anderson": (NewnsAndersonModel, {
                "nband", "band_min", "band_max", "chemical_potential", "discretization",
                "level_energy", "level_slope", "hybridization", "hybridization_slope",
                "bare_force_constant", "center", "coordinate", "natoms",
            }),
            "nah2_leps_5g_1992": (NaH2LEPS5G, {"symbols"}),
            "tully1": (TullyModelOne, {"a", "b", "c", "d", "natoms", "coordinate"}),
            "tully2": (TullyModelTwo, {"a", "b", "c", "d", "e0", "natoms", "coordinate"}),
            "tully3": (TullyModelThree, {"a", "b", "c", "natoms", "coordinate"}),
            "lvc": (LinearVibronicCoupling, {
                "h0", "linear", "harmonic", "reference", "coordinates", "natoms",
            }),
            "spin_boson": (DiscreteSpinBoson, {
                "frequencies", "couplings", "masses", "bias", "tunnelling",
                "coordinates", "natoms", "reference",
            }),
        }

    def _validate_diabatic_result(*args, **kwargs):
        from ..nonadiabatic.nonadiabatic import validate_diabatic_result
        return validate_diabatic_result(*args, **kwargs)

    def _diabatic_python_from_dict(*args, **kwargs):
        from ..nonadiabatic.nonadiabatic_registry import diabatic_python_from_dict
        return diabatic_python_from_dict(*args, **kwargs)

    def _prepare_preview(job, *, numerical=False):
        config, system = job.resolve()
        key = select_workflow_key(config)
        handler = WORKFLOW_HANDLERS.get(key) or WORKFLOW_HANDLERS.get(config.get("task"))
        prep_meta = (
            handler.prepare(config, system, numerical=numerical)
            if handler is not None and handler.prepare is not None
            else {"extra": {}}
        )
        return {"task": config["task"], "resolved": config, **prep_meta.get("extra", {})}

    def _rate_coordinate(*args, **kwargs):
        from .rate_constraints import rate_coordinate
        return rate_coordinate(*args, **kwargs)

    register_config_hook("LivePotentialSpec", _live_potential_spec())
    register_config_hook("Potential", _potential_cls())
    register_config_hook("import_object", _import_object)
    register_config_hook("as_potential", _as_potential)
    register_config_hook("validate_periodic_spec", _validate_periodic_spec)
    register_config_hook("validate_workflow_torch_provider_spec", _validate_torch_provider)
    register_config_hook("validate_steered_sampling", _validate_steered)
    register_config_hook("fes_sampler", _fes_sampler)
    register_config_hook("validate_andersen_schedule", _validate_andersen)
    register_config_hook("rate_source_paths", _rate_source_paths)
    register_config_hook("adaptive_options", _adaptive_options)
    register_config_hook("validate_adaptive_umbrella", _validate_adaptive_umbrella)
    register_config_hook("prepare_initial_ensemble", _prepare_initial_ensemble)
    register_config_hook("surface_definition", _surface_definition)
    register_config_hook("surface_source_paths", _surface_source_paths)
    register_config_hook("source_context", _source_context)
    register_config_hook("ElectronicModel", _electronic_model())
    register_config_hook("preparation_options", _preparation_options)
    register_config_hook("prepare_rate", _prepare_rate)
    register_config_hook("resolve_pilot_outcomes", _resolve_pilot_outcomes)
    register_config_hook("validate_fes", _validate_fes)
    register_config_hook("validate_fes_request", _validate_fes_request)
    register_config_hook("configure_rate_umbrella", _configure_rate_umbrella)
    register_config_hook("recrossing_options", _recrossing_options)
    register_config_hook("validate_materials", _validate_materials)
    register_config_hook("resolve_path_integral", _resolve_path_integral)
    register_config_hook("validate_site_rate", _validate_site_rate)
    register_config_hook("exchange_options", _exchange_options)
    register_config_hook("validate_tempering", _validate_tempering)
    register_config_hook("resolve_path_sampling", _resolve_path_sampling)
    register_config_hook("spectroscopy_hooks", _spectroscopy_hooks)
    register_config_hook("nonadiabatic_models_registry", _nonadiabatic_models_registry)
    register_config_hook("validate_diabatic_result", _validate_diabatic_result)
    register_config_hook("diabatic_python_from_dict", _diabatic_python_from_dict)
    register_config_hook("prepare_preview", _prepare_preview)
    register_config_hook("rate_coordinate", _rate_coordinate)


_register_config_hooks()
