"""Public run/prepare/resume entry points shared by Python and the CLI."""

from __future__ import annotations

import numpy as np
import copy
import json
from collections.abc import Mapping
from pathlib import Path
from .. import __version__
from ..config.input import (
    SECTIONS,
    InputError,
    copy_job_data,
    normalize_fes_task,
    unknown_fields,
)
from ..core.execution_plan import saved_parallel_options
from ..core.io import (
    scoped_sys_path,
    write_json,
)
from ..core.system import System
from .stability import classify_stability


def _planned_propagation_steps(config):
    """Conservatively estimate the declared propagation work budget."""
    sampling = config.get("sampling", {})
    total = 0
    if isinstance(sampling, Mapping):
        total += int(sampling.get("equilibration_steps", 0) or 0)
        total += int(sampling.get("production_steps", 0) or 0)
        total *= max(1, int(sampling.get("replicas", 1) or 1))
    collision = config.get("collision", {})
    if isinstance(collision, Mapping):
        total += int(collision.get("max_steps", 0) or 0) * max(
            1, int(collision.get("trajectories", 1) or 1))
    recrossing = config.get("recrossing", {})
    if isinstance(recrossing, Mapping):
        parents = int(recrossing.get("parent_replicas", 1) or 1) * int(
            recrossing.get("parent_samples", 1) or 1)
        total += parents * int(recrossing.get("child_pairs", 1) or 1) * int(
            recrossing.get("child_steps", 0) or 0)
        total += int(recrossing.get("parent_replicas", 1) or 1) * int(
            recrossing.get("parent_samples", 1) or 1) * int(
            recrossing.get("parent_interval_steps", 0) or 0)
    return max(0, total)


def _base_backend_dynamics(config, system, options, potential):
    from ..engine.dynamics import Dynamics
    from ..engine.propagation import native_support_reason
    from ..potentials import make_potential
    from ..potentials.registry import BUILTIN_MODELS

    provider = potential
    provider_owned = potential is None and isinstance(config.get("potential"), Mapping)
    dynamics = None
    try:
        potential_spec = config["potential"]
        kind = (
            potential_spec.get("provider", potential_spec.get("type", "builtin"))
            if isinstance(potential_spec, Mapping)
            else None
        )
        cheap_kinds = {"builtin", *BUILTIN_MODELS}
        if options.get("loop_backend") == "python" or not config.get("native", options.get("native", True)):
            return provider, False, None, "explicit Python loop backend or native=False", "python"
        if config.get("parallel", {}).get("bead_workers", 1) > 1:
            return provider, False, None, "distributed bead PES callbacks require Python scheduling", "python"
        if kind is not None and kind not in cheap_kinds:
            return None, False, None, f"PES provider '{kind}' binding is checked at runtime", "unknown"
        provider = potential if potential is not None else make_potential(potential_spec, system)
        dynamics = Dynamics(
            provider,
            system.masses,
            config["beta"],
            config["beads"],
            config["dt_au"],
            native=config.get("native", options.get("native", True)),
            threads=config.get("parallel", {}).get("threads_per_rank", 1),
            fixed_atoms=getattr(system, "fixed_atoms", ()),
            fixed_positions=system.geometry if getattr(system, "fixed_atoms", ()) else None,
            **{key: options[key] for key in ("loop_backend", "block_steps", "integrator") if key in options},
        )
        reason = native_support_reason(dynamics)
        return provider, provider_owned, dynamics, reason, ("python" if reason else "native")
    except Exception as exc:
        return provider, provider_owned, None, f"validation could not construct native plan: {exc}", "unknown"


def _plan_umbrella_stage(config, system, options, dynamics, provider, inferred_rate_cv, add, stages):
    from ..config.input import rate_pmf_options, rate_pmf_stage
    from ..cv.bias import UmbrellaBias
    from ..engine.propagation import native_support_reason
    from ..workflows.fes import resolve_window_plan
    from ..workflows.sampling import fes_sampler
    from ..workflows.umbrella_plan import window_sampling

    task = config.get("task")
    try:
        stage_config = (rate_pmf_stage(config, system) if task == "rate" else None) or config
        external = task == "rate" and rate_pmf_options(config)["source"] is not None
        if inferred_rate_cv and not external:
            add(
                "umbrella",
                "umbrella plan unavailable until numerical TS preparation infers reaction coordinate xi",
                backend="unknown",
            )
        elif stage_config is not config:
            stages.extend(propagation_backend_plan(stage_config, system, potential=provider))
        elif not external:
            cv, _, windows = resolve_window_plan(stage_config, system)
            steps = replicas = 0
            for window in windows:
                sampling = window_sampling(stage_config, window)
                count = int(sampling.get("replicas", 1))
                replicas += count
                steps += count * (int(sampling.get("equilibration_steps", 0)) + int(sampling.get("production_steps", 0)))
            reason = backend = None
            sampler = fes_sampler(stage_config)
            if (
                sampler.thermostat == "pile-l"
                and sampler.thermostat_spec is None
                and options.get("loop_backend", "auto") != "native"
            ):
                reason = "PILE-L umbrella force steps use Python scheduling"
            elif sampler.thermostat != "andersen":
                reason = "sampling operator backend is checked at runtime"
                backend = "unknown"
            elif dynamics is not None:
                reason = native_support_reason(
                    dynamics,
                    bias=UmbrellaBias(cv, windows[0].center, windows[0].stiffness),
                    observe=cv,
                )
            add("umbrella", reason, steps=steps, backend=backend)
            if not stage_config.get("adaptive_umbrella") and not stage_config.get("replica_exchange"):
                from ..parallel import execution_plan
                plan = execution_plan(stage_config.get("parallel"))
                size = plan.trajectory_batch_size
                tasks = (replicas + size - 1) // size
                stages[-1].update(planned_tasks=tasks, max_concurrent=min(plan.trajectory_workers, tasks))
    except Exception as exc:
        add("umbrella", f"CV/bias plan unavailable: {exc}", backend="unknown")


def _plan_friction_stage(config, system, options, provider, dynamics, base_backend, add):
    provider_kind = config.get("electronic_friction", {}).get("provider", "constant")
    if provider_kind != "constant":
        add("production", "electronic friction provider callbacks require the Python loop")
        return
    if dynamics is None or base_backend != "native":
        add("production")
        return
    friction = None
    try:
        from ..engine.electronic_friction import ElectronicFrictionDynamics, make_electronic_friction
        from ..engine.friction_block import native_friction_plan
        from ..engine.propagation import NativeUnavailableError

        friction = make_electronic_friction(config, system)
        driver = ElectronicFrictionDynamics(
            provider,
            system.masses,
            config["beta"],
            config["beads"],
            config["dt_au"],
            friction,
            native=config.get("native", options.get("native", True)),
            threads=config.get("parallel", {}).get("threads_per_rank", 1),
            fixed_atoms=getattr(system, "fixed_atoms", ()),
            fixed_positions=system.geometry if getattr(system, "fixed_atoms", ()) else None,
            **{key: options[key] for key in ("loop_backend", "block_steps", "integrator") if key in options},
        )
        try:
            native_friction_plan(driver)
            add("production")
        except NativeUnavailableError as exc:
            add("production", str(exc))
    except Exception as exc:
        add("production", f"electronic-friction plan could not be inspected: {exc}", backend="unknown")
    finally:
        if callable(getattr(friction, "close", None)):
            friction.close()


def _plan_recrossing_stages(config, system, dynamics, base_backend, inferred_rate_cv, add):
    from ..engine.propagation import native_support_reason
    from ..workflows.rate_options import recrossing_options, recrossing_spec

    task = config.get("task")
    recrossing = recrossing_options(config)
    parent_steps = recrossing["parent_replicas"] * (
        recrossing["equilibration_steps"] + recrossing["parent_samples"] * recrossing["parent_interval_steps"]
    )
    child_steps = (
        2 * recrossing["parent_replicas"] * recrossing["parent_samples"]
        * recrossing["child_pairs"] * recrossing["child_steps"]
    )
    if task == "site_rate":
        add("site parent", "centroid RATTLE parent sampling uses the Python loop", steps=parent_steps)
        add("site child", "checkpointed child classification uses the Python loop", steps=child_steps)
        return
    parent_reason = child_reason = None
    parent_backend = child_backend = base_backend
    if dynamics is not None:
        if inferred_rate_cv:
            parent_reason = child_reason = (
                "rate surface plan unavailable until numerical TS preparation infers reaction coordinate xi"
            )
            parent_backend = child_backend = "unknown"
        else:
            try:
                from ..engine import block_propagation as _bp_mod
                from ..engine.propagation import NativeUnavailableError
                from ..workflows.rate_constraints import rate_coordinate

                native_plan_fn = getattr(_bp_mod, "native_plan", _bp_mod._native_plan)
                if task == "surface_rate":
                    from ..workflows.surface import surface_definition

                    definition = surface_definition(config, system)
                    surface = definition["coordinate"].dividing_surface(definition["dividing_surface_bohr"])
                else:
                    surface = rate_coordinate(config, system).dividing_surface(1.0)
                child_reason = native_support_reason(dynamics, observe=surface)
                child_backend = "python" if child_reason else "native"
                if dynamics.loop_backend == "python":
                    parent_reason = "explicit Python loop backend"
                else:
                    try:
                        native_plan_fn(dynamics, None, None, surface, (), 1e-10, False, 0.0)
                    except (_bp_mod.NotNative, NativeUnavailableError) as exc:
                        parent_reason = str(exc)
                parent_backend = "python" if parent_reason else "native"
            except Exception as exc:
                parent_reason = child_reason = f"rate surface plan unavailable: {exc}"
                parent_backend = child_backend = "unknown"
    raw = recrossing_spec(config)
    if raw.get("dynamics", "rpmd") == "trpmd" or raw.get("child_batch_pairs", 1) > 1:
        child_reason = "TRPMD or batched child propagation uses Python scheduling"
        child_backend = "python"
    add("recrossing parent", parent_reason, steps=parent_steps, backend=parent_backend)
    add("recrossing child", child_reason, steps=child_steps, backend=child_backend)


def propagation_backend_plan(config, system, *, potential=None):
    """Describe the backend selected for each planned workflow stage.

    This constructs provider/CV descriptors but never evaluates a PES or
    advances a state, making it safe for ``pyrpmd validate``. An optional live
    potential is borrowed from preparation and remains owned by its caller.
    """
    if (
        config.get("task") in ("pimd", "diffusion", "rate")
        and config.get("sampling", {}).get("engine") == "torch"
    ):
        return [{
            "stage": (
                "production" if config["task"] == "diffusion"
                else "rate_gpu" if config["task"] == "rate"
                else "propagation"
            ),
            "backend": "unknown",
            "reason": (
                "Torch/JAX device-resident rate workflow; device and execution backend are confirmed at runtime"
                if config["task"] == "rate"
                else "Torch tensor workflow; device and execution backend are confirmed at runtime"
            ),
            "planned_steps": _planned_propagation_steps(config),
        }]

    inferred_rate_cv = False
    if config.get("task") == "rate":
        from ..workflows.prepare import prepare_rate
        from ..workflows.rate_pmf import configure_rate_umbrella

        try:
            preparation = prepare_rate(config, system, numerical=False)
            config = configure_rate_umbrella(config, system, preparation["reaction"])
        except (KeyError, ValueError):
            inferred_rate_cv = not config.get("cvs")

    options = config.get("dynamics", {})
    if not isinstance(options, Mapping):
        options = {}
    provider, provider_owned, dynamics, base_reason, base_backend = _base_backend_dynamics(
        config, system, options, potential
    )
    planned = _planned_propagation_steps(config)
    stages = []

    def add(stage, reason=None, *, steps=planned, backend=None):
        selected = base_reason if reason is None else reason
        selected_backend = base_backend if reason is None else "python"
        stages.append({
            "stage": stage,
            "backend": backend or selected_backend,
            "reason": selected,
            "planned_steps": steps,
        })

    task = config.get("task")
    if task in ("fes", "rate", "surface_rate", "site_rate"):
        _plan_umbrella_stage(config, system, options, dynamics, provider, inferred_rate_cv, add, stages)
    elif task == "diffusion" and config.get("electronic_friction") is not None:
        _plan_friction_stage(config, system, options, provider, dynamics, base_backend, add)
    elif task != "diffusion":
        add("propagation")

    if task in ("rate", "surface_rate", "site_rate"):
        _plan_recrossing_stages(config, system, dynamics, base_backend, inferred_rate_cv, add)
    elif task == "diffusion" and config.get("electronic_friction") is None:
        add("production")

    if provider_owned and provider is not None:
        close = getattr(provider, "close", None)
        if callable(close):
            close()
    return stages


def _append_backend_warnings(config, plan):
    """Warn once when a large declared stage resolves to Python."""
    warnings = config.setdefault("_warnings", [])
    for item in plan:
        if item.get("backend") == "python" and item.get("planned_steps", 0) > 10_000:
            message = (f"{item['stage']}: Python propagation loop selected for "
                       f"{item['planned_steps']:,} planned steps ({item.get('reason')}); "
                       "this may be substantially slower than the native loop.")
            if message not in warnings:
                warnings.append(message)


def _summary_propagation(result):
    """Expose propagation totals while preserving each workflow's public shape."""
    if not isinstance(result, Mapping):
        return result
    existing = result.get("propagation")
    if (isinstance(existing, Mapping)
            and {"native_steps", "python_steps", "fallback_reasons"}.issubset(existing)):
        return result
    records = []

    def visit(value):
        if isinstance(value, Mapping):
            if {"native_steps", "python_steps"}.issubset(value):
                records.append(value)
                return  # This node already aggregates any nested stage details.
            for key, child in value.items():
                if key != "propagation_totals":
                    visit(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                visit(child)

    visit(result)
    from ..engine.propagation import combine_propagation_stats
    combined = combine_propagation_stats(records)
    if isinstance(existing, Mapping):
        # Preserve stage-specific detail while making the aggregate counters
        # available at the stable top level expected by result consumers.
        return {**result, "propagation": {**existing, **combined}}
    if isinstance(existing, (list, tuple)):
        return {**result, "propagation_totals": combined}
    return {**result, "propagation": combined}


from ..workflows.run_state import (  # noqa: F401
    check_extension_provenance,
    initialize_output,
    job_spec as _spec,
    read_identity,
    validate_resume_identity,
)
_check_extension_provenance = check_extension_provenance
_initialize_output = initialize_output
_read_identity = read_identity
_validate_resume_identity = validate_resume_identity


def run(job, *, output=None, resume=False, init_from=None, init_index=None, init_bias=False, stage="all"):
    """Execute a JobSpec, mapping, .inp or .py file and return the root summary.

    ``init_from`` warm-starts a *new* run from a configuration saved by an
    earlier run (a run directory or one of its checkpoint files). The new run
    keeps its own scientific settings and fingerprint; see
    :mod:`pyrpmd.warm_start`. ``init_index`` selects one configuration from a
    checkpoint holding several, and ``init_bias=True`` additionally imports
    the parent's metadynamics hills as an initial bias.
    ``stage="subspace"`` validates an existing rate run and executes only its
    configured subspace postprocessing, without preparation or new dynamics.
    """
    spec = _spec(job)
    if output is not None:
        spec = spec.with_overrides(output=output)
    config, system = spec.resolve()
    return run_resolved(config, system, output=output, resume=resume, init_from=init_from,
                        init_index=init_index, init_bias=init_bias, stage=stage)


def run_resolved(config, system, *, output=None, resume=False, init_from=None, init_index=None,
                 init_bias=False, stage="all"):
    config = normalize_fes_task(copy_job_data(config))
    if stage not in ("all", "subspace"):
        raise InputError("stage must be all or subspace")
    if stage == "subspace":
        if config.get("task") != "rate":
            raise InputError("--stage subspace requires task='rate'")
        if resume or init_from is not None or init_index is not None or init_bias:
            raise InputError("--stage subspace cannot be combined with resume or warm-start options")
        from ..parallel import root_call
        from ..workflows.rate_subspace import run_subspace_stage

        return root_call(run_subspace_stage, config, system, output or config["output"]["directory"])
    if config.get("task") == "rate":
        from ..config.input_subspace import normalize_rate_subspace

        normalize_rate_subspace(config)
    parent_run = None
    if init_from is None and (init_index is not None or init_bias):
        raise InputError("init_index and init_bias require init_from")
    if init_from is not None:
        if resume:
            raise InputError("A warm start creates a new run; it cannot be combined with resume. "
                             "Resume the warm-started run without init_from.")
        from . import warm_start

        config, parent_run = warm_start.prepare(config, system, init_from, index=init_index,
                                                import_bias_history=init_bias)
    from ..workflows import validate_bond_constraint_workflow
    from ..workflows.sampling import validate_andersen_schedule

    validate_bond_constraint_workflow(system, config.get("task"))
    validate_andersen_schedule(config, config.get("task"))
    is_materials_task = config.get("task") in ("pimd", "diffusion")
    is_torch_engine = (
        isinstance(config.get("sampling"), Mapping)
        and config["sampling"].get("engine") == "torch"
    )
    parallel = config.get("parallel", {})
    threads = parallel.get("threads_per_rank", 1)
    if (threads > 1 and not is_torch_engine and parallel.get("backend") != "mpi"
            and config["task"] in ("pimd", "diffusion", "fes", "rate", "surface_rate", "site_rate", "drpmd")):
        from .resources import openmp_report

        check = openmp_report(config, threads)
        if not check["available"]:
            raise RuntimeError(check["hint"])
    if ((is_materials_task and ("path_integral" not in config or is_torch_engine))
            or (is_torch_engine and config.get("task") != "rate")
            or getattr(system, "bond_constraints", ())):
        # All materials backends share preflight, including direct resolved
        # calls, before creating or migrating an output directory.
        from ..workflows.materials import resolve_materials
        resolve_materials(config, system)
    elif config.get("task") == "rate" and is_torch_engine:
        from ..potentials.torch_workflow import validate_workflow_torch_provider_spec
        try:
            validate_workflow_torch_provider_spec(
                config.get("potential"),
                context="sampling.engine='torch' rate workflow",
                device=config["sampling"].get("device"),
            )
        except ValueError as error:
            raise InputError(str(error)) from error
    if (config.get("task") == "plumed" and resume
            and config.get("plumed", {}).get("restart") != "files"):
        raise InputError("PLUMED automatic resume is unsupported because its opaque kernel history is not in the MD checkpoint")
    if config.get("task") == "rate" and config.get("rate", {}).get("pmf_source") not in (None, "umbrella"):
        from ..workflows.rate_source import source_paths

        config["rate"]["pmf_source"] = source_paths(config["rate"]["pmf_source"], config.get("_base_directory"))
    if "electronic_friction" in config:
        from ..engine.electronic_friction import validate_electronic_friction
        validate_electronic_friction(config, system)
    if ("nonadiabatic" in config
            or config.get("potential", {}).get("provider", config.get("potential", {}).get("type")) == "diabatic_python"):
        from ..config.input import validate_nonadiabatic
        validate_nonadiabatic(config, system=system)
    target = str(Path(output or config["output"]["directory"]).resolve())
    config["output"]["directory"] = target
    config["resume"] = bool(resume)
    from ..parallel import root_call, is_root

    maturity = classify_stability(config)
    if is_root() and maturity["level"] == "research":
        import warnings

        warnings.warn(f"Research-level workflow: {maturity['scope']}", UserWarning, stacklevel=2)
    # Reject before initialization can migrate a legacy manifest bound by the ledger.
    if (resume and config["task"] == "rate"
            and (Path(target) / "results" / "extensions.json").is_file()):
        raise InputError("This rate run has an authorized extension budget; use resume_run or pyrpmd resume")
    if "tempering" in config:
        from ..workflows.tempering import validate_tempering

        root_call(validate_tempering, config, system)
    if config["task"] == "fes":
        from ..workflows.fes_dispatch import validate_fes

        root_call(validate_fes, config, system)
    if config["task"] == "path_sampling":
        from ..workflows.path_sampling import resolve_path_sampling

        root_call(resolve_path_sampling, config, system)
    if (parent_run is not None and Path(parent_run).resolve() == Path(target).resolve()):
        raise InputError("A warm start needs a new output directory, not the parent run directory")
    backend_plan = [] if config.get("task") == "pcet" else propagation_backend_plan(config, system)
    _append_backend_warnings(config, backend_plan)

    if (config["task"] == "drpmd" and not config.get("initial_ensemble")
            and "parents" not in config.get("sampling", {})):
        from ..workflows.drpmd import resolve_parent_count

        # Re-resolving the same input for run --resume must match the saved
        # fingerprint. Legacy runs omitted the field from both fingerprints.
        saved = Path(target) / "input" / "resolved.json"
        if not resume or (saved.is_file() and "parents" in json.loads(saved.read_text()).get("sampling", {})):
            config.setdefault("sampling", {})["parents"] = resolve_parent_count(config)

    root_call(_initialize_output, config, system, target, resume, parent_run)
    from .progress import RunProgress

    from ..workflows.registry import get_workflow_handler, select_workflow_key

    handler = get_workflow_handler(select_workflow_key(config))
    with RunProgress(target, config, backend_plan) as progress:
        if handler.run is None:
            raise InputError("Unknown workflow")
        result = handler.run(config, system, Path(target))
        if is_root() and result is not None:
            result = _summary_propagation(result)
            result = {
                **result,
                "software": "PyRPMD",
                "version": __version__,
                "output": target,
                "preset": config.get("preset", "pilot"),
                "input_warnings": config.get("_warnings", []),
                "stability": classify_stability(config),
                "propagation_plan": backend_plan,
            }
            if config.get("warm_start"):
                from .warm_start import report

                result["warm_start"] = report(config)
            # dRPMD returns records for API compatibility, but persists the full
            # table separately so the run's summary stays bounded in size.
            stored = ({key: value for key, value in result.items() if key != "records"}
                      if config["task"] == "drpmd" else result)
            write_json(Path(target) / "results" / "summary.json", stored)
        progress.result = result
        return result


def _resume_parallel(current, overrides):
    """Apply execution-only overrides without silently retaining old aliases."""
    from ..parallel import execution_plan

    if not isinstance(overrides, Mapping) or any(not isinstance(key, str) for key in overrides):
        raise InputError("Resume parallel overrides must be a mapping with string field names")
    unknown = set(overrides) - SECTIONS["parallel"]
    if unknown:
        raise unknown_fields(unknown, SECTIONS["parallel"], "parallel")
    aliases = ("workers", "trajectory_workers", "trajectory_groups")
    counts = []
    for key in aliases:
        if key in overrides:
            value = overrides[key]
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
                    or value < 1):
                raise InputError(f"parallel.{key} must be an integer >= 1")
            counts.append(int(value))
    if counts and any(value != counts[0] for value in counts):
        raise InputError("Resume workers, trajectory_workers and trajectory_groups overrides disagree")
    merged = copy.deepcopy(saved_parallel_options(current))
    merged.update(overrides)
    if counts:
        merged.pop("workers", None)
        merged["trajectory_workers"] = merged["trajectory_groups"] = counts[0]
    if ("scheduling" in overrides or "backend" in overrides) and "coordinator_ranks" not in overrides:
        merged["coordinator_ranks"] = int(
            merged.get("scheduling", "static") == "dynamic"
            and merged.get("backend", "serial") == "mpi"
        )
    try:
        plan = execution_plan(merged)
        merged.update(backend=plan.backend, mode=plan.mode)
    except (ValueError, TypeError) as error:
        raise InputError(str(error)) from error
    return merged


def resume_run(directory, *, parallel=None, execution=None, adaptive_budget=None,
               auto_max_rounds=None):
    path = Path(directory).resolve()
    if path.name == "checkpoints":
        path = path.parent
    if not (path / "manifest.json").is_file():
        raise InputError(
            f"No run manifest in {path}; pass the run directory containing manifest.json "
            "or its checkpoints subdirectory"
        )
    resolved_path = path / "input" / "resolved.json"
    if not resolved_path.is_file():
        raise InputError(f"Cannot resume {path}: saved input/resolved.json is missing")
    config = json.loads(resolved_path.read_text())
    system = _read_identity(config, path)
    if config["task"] == "pcet" and (parallel is not None or execution is not None):
        raise InputError("PCET resume does not accept trajectory parallelism or propagation overrides")
    with scoped_sys_path(config.get("_base_directory")):
        return _resume_with_path_scoped(
            path, config, system,
            parallel=parallel, execution=execution,
            adaptive_budget=adaptive_budget, auto_max_rounds=auto_max_rounds,
        )


def _resume_with_path_scoped(path, config, system, *, parallel, execution, adaptive_budget, auto_max_rounds):
    extension_path = path / "results" / "extensions.json"
    if config["task"] == "rate" and extension_path.is_file():
        ledger = json.loads(extension_path.read_text())
        if not isinstance(ledger, dict) or ledger.get("format") != "PyRPMD.rate.extensions.v1":
            raise InputError("Unknown rate production extension ledger")
        if parallel is not None or execution is not None or adaptive_budget is not None or auto_max_rounds is not None:
            raise InputError("Resume the rate extension without execution or adaptive-budget overrides")
        requests = ledger.get("requests")
        if not isinstance(requests, list) or not requests or not isinstance(requests[-1], dict):
            raise InputError("Invalid rate production extension requests")
        # Completed requests also retain their effective total budget. Falling
        # through to the original short configuration would publish stale rates.
        return extend_run(path, production_steps=requests[-1].get("production_steps"))
    if config["task"] == "drpmd" and extension_path.is_file():
        ledger = json.loads(extension_path.read_text())
        if ledger.get("format") != "PyRPMD.drpmd.extensions.v1":
            raise InputError("Unknown unresolved-trajectory extension ledger")
        requests = ledger.get("requests", [])
        if requests and requests[-1].get("status") == "running":
            if parallel is not None or execution is not None or adaptive_budget is not None or auto_max_rounds is not None:
                raise InputError("Resume the pending extension without execution or adaptive-budget overrides")
            target = requests[-1].get("max_steps")
            if type(target) is not int or target <= config["collision"]["max_steps"]:
                raise InputError("Invalid pending extension budget")
            # extend_run authenticates the original input/manifest and every
            # selected checkpoint before continuing the already authorized work.
            return extend_run(path, max_time=target * config["dt_au"])
    if parallel is not None:
        config["parallel"] = _resume_parallel(config.get("parallel", {}), parallel)
    elif "parallel" in config:
        config["parallel"] = saved_parallel_options(config["parallel"])
    if execution is not None:
        allowed = {"loop_backend", "block_steps"}
        mapping = config["task"] == "nonadiabatic" and config["method"] in {"nrpmd", "sm-nrpmd"}
        if mapping:
            allowed |= {"electronic_backend", "electronic_device"}
        if not isinstance(execution, dict) or set(execution) - allowed:
            names = ("loop_backend, block_steps, electronic_backend and electronic_device"
                     if mapping else "loop_backend and block_steps")
            raise InputError("Resume execution overrides accept only " + names)
        if "loop_backend" in execution and execution["loop_backend"] not in ("auto", "native", "python"):
            raise InputError("loop_backend must be auto/native/python")
        if "block_steps" in execution:
            value = execution["block_steps"]
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 65536:
                raise InputError("block_steps must be an integer in 1..65536")
        config.setdefault("dynamics", {}).update(execution)
        if mapping:
            from ..config.nonadiabatic_input import choice as _choice
            import re
            options = config["dynamics"]
            backend = _choice(options.get("electronic_backend", "numpy"),
                              "electronic_backend", {"numpy", "native", "torch"})
            device = options.get("electronic_device", "cpu")
            if not isinstance(device, str) or re.fullmatch(r"cpu|cuda(?::[0-9]+)?", device) is None:
                raise InputError("electronic_device must be cpu or cuda[:index]")
            if backend != "torch" and device != "cpu":
                raise InputError("a CUDA electronic_device requires electronic_backend='torch'")
    if adaptive_budget is not None:
        from ..parallel import root_call
        from ..workflows.adaptive_umbrella import extend_adaptive_budget

        adaptive = config.get("adaptive_umbrella")
        if config["task"] == "rate" and "pmf" in config.get("rate", {}):
            adaptive = config.get("rate", {}).get("pmf_stage", {}).get("config", {}).get("adaptive_umbrella")
        if config["task"] not in ("fes", "rate") or not adaptive:
            raise InputError("adaptive budget overrides require an adaptive FES or rate run")
        # Authenticate saved inputs/model files before modifying the plan.
        root_call(_initialize_output, config, system, path, True)
        pilot_output = path / "umbrella" if config["task"] == "rate" else path
        if config["task"] == "rate":
            state_path = path / "auto-rate" / "state.json"
            if state_path.is_file():
                try:
                    saved_state = json.loads(state_path.read_text(encoding="utf-8"))
                    candidate = saved_state.get("sampling_directory")
                    if isinstance(candidate, str) and candidate:
                        resolved_dir = (
                            Path(candidate).resolve()
                            if Path(candidate).is_absolute()
                            else (path / candidate).resolve()
                        )
                        if (resolved_dir == path or path in resolved_dir.parents) and resolved_dir.is_dir():
                            pilot_output = resolved_dir
                        elif (path / Path(candidate).name).is_dir():
                            pilot_output = path / Path(candidate).name
                except (OSError, ValueError):
                    pass
        root_call(extend_adaptive_budget, pilot_output, adaptive_budget)
    if auto_max_rounds is not None:
        from ..parallel import root_call
        from ..workflows.auto_rate import extend_auto_rate_budget

        auto_cfg = config.get("rate", {}).get("auto")
        if config["task"] != "rate" or not auto_cfg:
            raise InputError("auto_max_rounds requires an automatic rate run")
        if isinstance(auto_max_rounds, bool) or not isinstance(auto_max_rounds, int) or auto_max_rounds < 1:
            raise InputError("auto_max_rounds must be a positive integer")
        root_call(_initialize_output, config, system, path, True)
        try:
            root_call(extend_auto_rate_budget, path, auto_max_rounds)
        except ValueError as error:
            message = getattr(error, "root_exception_message", None)
            if message is None:
                prefix = "Root stage failed: ValueError: "
                text = str(error)
                message = text[len(prefix):] if text.startswith(prefix) else text
            raise InputError(message) from error
        except RuntimeError as error:
            prefix = "Root stage failed: ValueError: "
            message = str(error)
            if message.startswith(prefix):
                raise InputError(message[len(prefix):]) from error
            raise
    return run_resolved(config, system, output=path, resume=True)


def extend_run(directory, *, max_time=None, production_steps=None):
    """Continue a saved run to one explicitly increased total budget.

    ``max_time`` extends unresolved dRPMD launches. ``production_steps`` extends
    every existing fixed-window gas-rate umbrella stream, excluding equilibration,
    and generates fresh recrossing trajectories for the resulting PMF. Supply
    exactly one budget. Repeating its total recovers or returns the same result.
    Original input and manifest stay unchanged; a separate ledger authorizes work.
    """
    if (max_time is None) == (production_steps is None):
        raise InputError("Specify exactly one of max_time or production_steps")
    from ..parallel import root_call

    root_call(_check_extension_provenance, directory)
    if production_steps is not None:
        from ..workflows.rate_extend import extend_rate

        return extend_rate(directory, production_steps=production_steps)
    from ..workflows.extend import extend_drpmd

    return extend_drpmd(directory, max_time=max_time)


def _attach_subspace_analysis(path: Path, result: dict) -> dict:
    """Attach post-hoc subspace correction status and corrected rate without mutating saved summaries."""
    def _load_dict(candidate: Path):
        if not candidate.is_file():
            return None, -1
        try:
            data = json.loads(candidate.read_text(encoding="utf-8"))
            mtime = candidate.stat().st_mtime_ns
        except (OSError, ValueError):
            return None, -1
        return (data, mtime) if isinstance(data, dict) else (None, -1)

    status_path = path / "subspace" / "status.json"
    pipeline_path = path / "subspace" / "subspace_pipeline.json"
    status_data, status_mtime = _load_dict(status_path)
    if status_data is not None and status_data.get("schema") != "pyrpmd.rate_subspace":
        status_data, status_mtime = None, -1
    pipeline_data, pipeline_mtime = _load_dict(pipeline_path)
    if pipeline_data is not None and pipeline_data.get("schema") != "pyrpmd.subspace_pipeline":
        pipeline_data, pipeline_mtime = None, -1

    subspace_summary = None
    subspace_mtime = -1
    if status_data is not None and (pipeline_data is None or status_mtime >= pipeline_mtime):
        subspace_summary = status_data
        subspace_mtime = status_mtime
    elif pipeline_data is not None:
        subspace_mtime = pipeline_mtime
        corrections = pipeline_data.get("corrections")
        factors = ({str(d): c.get("factor") for d, c in corrections.items() if isinstance(c, dict)}
                   if isinstance(corrections, dict) else {})
        subspace_summary = {
            "schema": "pyrpmd.subspace_pipeline",
            "schema_version": pipeline_data.get("schema_version", 1),
            "status": pipeline_data.get("status"),
            "mode": pipeline_data.get("mode"),
            "directory": str(pipeline_path.parent),
            "validity": pipeline_data.get("validity"),
            "dimensions_computed": pipeline_data.get("dimensions_computed", []),
            "selected_dimension": pipeline_data.get("applied_dimension"),
            "correction_factors": factors,
            "solver_plans": pipeline_data.get("solver_plans", {}),
            "solve_failures": pipeline_data.get("solve_failures", {}),
            "warnings": pipeline_data.get("warnings", []),
            "report": str(pipeline_path),
        }
        pipe_corr = pipeline_data.get("corrected_rate")
        if isinstance(pipe_corr, dict):
            unit = "s_inv" if pipe_corr.get("task") == "surface_rate" else "cm3_s"
            subspace_summary.update({
                "corrected_rate_file": str(pipeline_path.parent / "rate_quantum_corrected.json"),
                f"corrected_rate_{unit}": pipe_corr.get(f"corrected_rate_{unit}"),
                f"corrected_rate_estimate_{unit}": pipe_corr.get(f"corrected_rate_estimate_{unit}"),
                f"corrected_rate_standard_error_{unit}": pipe_corr.get(f"corrected_rate_standard_error_{unit}"),
            })

    corrected_records = []
    for candidate in (path / "subspace" / "rate_quantum_corrected.json", path / "rate_quantum_corrected.json"):
        corr_data, corr_mtime = _load_dict(candidate)
        if corr_data is not None and corr_data.get("schema") == "pyrpmd.rate_quantum_corrected":
            corrected_records.append((candidate, corr_data, corr_mtime))

    chosen_corrected = None
    if corrected_records:
        preferred = subspace_summary.get("corrected_rate_file") if isinstance(subspace_summary, dict) else None
        if isinstance(subspace_summary, dict) and (
            subspace_summary.get("status") != "complete" or subspace_summary.get("mode") == "factor_only"
        ):
            newer = [item for item in corrected_records if item[2] > subspace_mtime]
            if newer:
                chosen_corrected = max(newer, key=lambda item: item[2])
        else:
            if preferred:
                for item in corrected_records:
                    if item[0].resolve() == Path(preferred).resolve():
                        chosen_corrected = item
                        break
            if chosen_corrected is None:
                chosen_corrected = max(corrected_records, key=lambda item: item[2])

    if subspace_summary is None and chosen_corrected is None:
        return result

    out = dict(result)
    if chosen_corrected is not None:
        corr_path, corr_data, _ = chosen_corrected
        unit = "s_inv" if corr_data.get("task") == "surface_rate" else "cm3_s"
        corr_obj = corr_data.get("correction") if isinstance(corr_data.get("correction"), dict) else {}
        qc_summary = {
            "file": str(corr_path),
            "rate_unit": corr_data.get("rate_unit"),
            "source_rate_publishable": corr_data.get("source_rate_publishable"),
            f"rpmd_rate_estimate_{unit}": corr_data.get(f"rpmd_rate_estimate_{unit}"),
            f"corrected_rate_{unit}": corr_data.get(f"corrected_rate_{unit}"),
            f"corrected_rate_estimate_{unit}": corr_data.get(f"corrected_rate_estimate_{unit}"),
            f"corrected_rate_standard_error_{unit}": corr_data.get(f"corrected_rate_standard_error_{unit}"),
            "dimension": corr_obj.get("dimension"),
            "correction_factor": corr_obj.get("factor"),
            "log_standard_error": corr_obj.get("log_standard_error"),
            "valid": corr_obj.get("valid"),
            "approximation": corr_data.get("approximation"),
        }
        out["quantum_corrected_rate"] = qc_summary
        if subspace_summary is None:
            dim = corr_obj.get("dimension")
            subspace_summary = {
                "schema": "pyrpmd.rate_quantum_corrected",
                "status": "complete",
                "mode": "apply",
                "selected_dimension": dim,
                "correction_factors": {str(dim): corr_obj.get("factor")} if dim is not None else {},
                "corrected_rate_file": str(corr_path),
                f"corrected_rate_{unit}": corr_data.get(f"corrected_rate_{unit}"),
                f"corrected_rate_estimate_{unit}": corr_data.get(f"corrected_rate_estimate_{unit}"),
                f"corrected_rate_standard_error_{unit}": corr_data.get(f"corrected_rate_standard_error_{unit}"),
            }
    if subspace_summary is not None:
        out["subspace_correction"] = subspace_summary
    return out


def analyze_run(directory, *, recompute=False, bins=None, bootstrap=None, diffusion=None):
    """Read results or reanalyze saved FES/transport data without new trajectories."""
    path = Path(directory).resolve()
    if not path.is_dir():
        raise InputError(
            f"No run directory at {path}; pass the --output directory of a finished 'pyrpmd run'"
        )
    if not recompute and bins is None and bootstrap is None and diffusion is None:
        summary = path / "results" / "summary.json"
        if not summary.is_file():
            summary = path / "summary.json"
        if not summary.is_file():
            raise InputError(
                f"No saved summary in {path}; the run has not finished. Continue it with "
                f"'pyrpmd resume {path}', or pass the directory of a completed run"
            )
        result = json.loads(summary.read_text())
        if "rate_extension" in result:
            from .rate_artifacts import active_rate_directory

            active_rate_directory(path, result)
        if result.get("task") in ("fes", "metadynamics", "opes"):
            from ..analysis.fes_result import FESResult

            if (path / "fes.npz").is_file():
                return FESResult.read(path, summary=result).summary()
        return _attach_subspace_analysis(path, result)
    if not (path / "input" / "resolved.json").is_file():
        raise InputError(
            f"No saved input in {path}; reanalysis needs the run directory written by "
            "'pyrpmd run' (it contains manifest.json and input/resolved.json)"
        )
    config = json.loads((path / "input" / "resolved.json").read_text())
    if "parallel" in config:
        config["parallel"] = saved_parallel_options(config["parallel"])
    from ..parallel import root_call
    from ..workflows.registry import get_workflow_handler, select_workflow_key

    key = select_workflow_key(config)
    handler = get_workflow_handler(key)
    if handler.analyze is None:
        raise InputError(
            "Recomputing analysis supports FES, metadynamics, OPES, diffusion, spectroscopy and nonadiabatic populations; omit --recompute to read other results"
        )
    if key in ("tempering", "nonadiabatic"):
        system = _read_identity(config, path)
        _initialize_output(config, system, path, resume=True)
    else:
        system = System.from_dict(json.loads((path / "input" / "system.json").read_text()))
    with scoped_sys_path(config.get("_base_directory")):
        outcome = handler.analyze(
            config, system, path, bins=bins, bootstrap=bootstrap, diffusion=diffusion
        )
    if outcome is None:
        return None
    result = outcome["result"]
    if not outcome.get("raw_summary"):
        result = {
            **result,
            "software": "PyRPMD",
            "version": __version__,
            "output": str(path),
            "preset": config.get("preset", "pilot"),
            "input_warnings": config.get("_warnings", []),
            "stability": classify_stability(config),
        }
        if "analysis_settings" in outcome:
            result["analysis_settings"] = outcome["analysis_settings"]
    if outcome.get("root_write"):
        root_call(write_json, path / "results" / "summary.json", result)
    else:
        write_json(path / "results" / "summary.json", result)
    return result


def prepare(job, *, numerical=False):
    from .resources import resource_report

    spec = _spec(job)
    config, system = spec.resolve()
    resources = resource_report(config)
    result = _prepare(spec, numerical=numerical and resources["available"], _resolved=(config, system))
    result.update(resources=resources, ready=bool(result.get("ready", True) and resources["available"]),
                  stability=classify_stability(config))
    return result


def _numerical_pes_check(config, system, result, prep_meta):
    from ..potentials import evaluate_checked, make_potential, validate_result

    options = prep_meta.get("path_integral_options")
    materials_options = prep_meta.get("materials_options")
    provider = make_potential(config["potential"], system)
    try:
        x = system.geometry[None, :, :]
        if (
            config["task"] == "spectroscopy"
            or (getattr(provider, "metadata", {}) or {}).get("ring_polymer_coupled")
        ):
            x = np.repeat(x, config["beads"], axis=0)
        specialized_check = None
        if config["task"] in ("pimd", "diffusion") and "path_integral" not in config:
            from ..workflows.pimd import select_engine

            specialized_check = select_engine(config).check(config, system, provider)
        if specialized_check is not None:
            result["pes_check"] = specialized_check
        elif config["task"] == "pimd" and "path_integral" in config:
            from ..workflows.path_integral import make_path_integral_action, make_path_integral_barostat

            action = make_path_integral_action(config, system, provider)
            q = np.repeat(system.geometry[None], config["beads"], axis=0)
            checked = evaluate_checked(action, q)
            result["pes_check"] = {
                "energy_hartree": checked.energy.tolist(),
                "status": checked.status.tolist(),
                "sampling_action_potential": True,
                "auxiliary_beta_au": action.beta,
                "force_max_au": float(np.max(np.abs(checked.forces))),
            }
            if config["path_integral"].get("method", "suzuki_chin") == "suzuki_chin":
                volume = None if system.cell is None else float(abs(np.linalg.det(system.cell)))
                result["pes_check"]["initial_sc_estimators"] = action.estimators(
                    q,
                    volume=volume,
                    finite_difference_step=config["path_integral"].get("beta_fd_step", 1e-3),
                    require_pressure=options["barostat"] is not None,
                )
                if options["barostat"] is not None:
                    from ..engine.barostat import BZPBarostat
                    from ..engine.dynamics import State

                    piston = BZPBarostat(action, system, action.beta, config["beads"], **options["barostat"])
                    result["pes_check"]["initial_action_virial_hartree"] = checked.virial.tolist()
                    result["pes_check"]["initial_configurational_pressure_au"] = piston.pressure(
                        State(q, np.zeros_like(q))
                    )
            elif config["path_integral"].get("method") in ("bosonic", "fermionic"):
                volume = float(abs(np.linalg.det(system.cell))) if all(system.pbc) else None
                result["pes_check"]["initial_exchange_estimators"] = action.estimators(
                    q, volume=volume, require_pressure=options["barostat"] is not None
                )
                if action.periodic_mode == "full_winding":
                    result["pes_check"]["winding_kernel_plans"] = copy.deepcopy(action.metadata["winding_kernels"])
                if options["barostat"] is not None:
                    from ..engine.dynamics import State

                    piston = make_path_integral_barostat(action, system, config["beads"], options["barostat"])
                    result["pes_check"]["initial_configurational_pressure_au"] = piston.pressure(
                        State(q, np.zeros_like(q))
                    )
        elif "nonadiabatic" in config:
            evaluated = provider.evaluate(x)
            from ..nonadiabatic.nonadiabatic import validate_diabatic_result
            from ..potentials.diabatic import check_diabatic_potential

            checked = validate_diabatic_result(evaluated, x.shape, config["nonadiabatic"]["nstates"])
            result["pes_check"] = {
                "matrix_hartree": checked.matrix.real.tolist(),
                **check_diabatic_potential(provider, x, config["nonadiabatic"]["nstates"]),
            }
            if checked.matrix.dtype.kind == "c":
                result["pes_check"]["matrix_imag_hartree"] = checked.matrix.imag.tolist()
        else:
            evaluated = provider.evaluate(x)
            validate_result(evaluated, x.shape)
            result["pes_check"] = {
                "energy_hartree": evaluated.energy.tolist(),
                "status": evaluated.status.tolist(),
            }
            if config["task"] == "spectroscopy":
                from ..workflows.spectroscopy import prepare_spectroscopy

                result["spectroscopy_preparation"] = prepare_spectroscopy(config, system, potential=provider)
            if (
                config["task"] == "pimd"
                and "path_integral" not in config
                and materials_options["barostat"] is not None
            ):
                from ..engine.barostat import BZPBarostat
                from ..engine.dynamics import State

                piston = BZPBarostat(
                    provider, system, config["beta"], config["beads"], **materials_options["barostat"]
                )
                q = np.repeat(x, config["beads"], axis=0)
                result["pes_check"]["initial_configurational_pressure_au"] = piston.pressure(
                    State(q, np.zeros_like(q))
                )
        backend_plan = propagation_backend_plan(config, system, potential=provider)
    finally:
        close = getattr(provider, "close", None)
        if callable(close):
            close()
    if "electronic_friction" in config:
        from ..engine.electronic_friction import make_electronic_friction, validate_friction_result

        friction = make_electronic_friction(config, system)
        try:
            checked = validate_friction_result(friction.evaluate(x), x.shape)
            result["friction_check"] = {
                "tensor_atomic_units": checked.tensor.tolist(),
                "method": "markovian_centroid_ef_rpmd",
            }
        finally:
            close = getattr(friction, "close", None)
            if callable(close):
                close()
    return backend_plan


def _prepare(job, *, numerical=False, _resolved=None):
    from ..workflows.registry import WORKFLOW_HANDLERS, select_workflow_key

    spec = _spec(job)
    config, system = spec.resolve() if _resolved is None else _resolved
    key = select_workflow_key(config)
    handler = WORKFLOW_HANDLERS.get(key)
    if handler is None or handler.prepare is None:
        handler = WORKFLOW_HANDLERS.get(config.get("task"))
    prep_meta = (
        handler.prepare(config, system, numerical=numerical)
        if handler is not None and handler.prepare is not None
        else {"extra": {}, "ready": True, "system": system}
    )
    system = prep_meta.get("system", system)
    system_key = prep_meta.get("system_key", "system")
    diagnostics = list(config.get("_warnings", []))
    diagnostics.extend(prep_meta.get("diagnostics", ()))
    result = {
        "task": config["task"],
        "resolved": config,
        system_key: system.to_dict(),
        "diagnostics": diagnostics,
        "propagation_plan": [],
        "ready": bool(prep_meta.get("ready", True)),
        **prep_meta.get("extra", {}),
    }
    if prep_meta.get("skip_backend_plan"):
        return result
    if numerical and not prep_meta.get("skip_numerical_pes"):
        backend_plan = _numerical_pes_check(config, system, result, prep_meta)
    else:
        backend_plan = propagation_backend_plan(config, system)
    result["propagation_plan"] = backend_plan
    _append_backend_warnings(config, backend_plan)
    return result

read_identity = _read_identity
validate_resume_identity = _validate_resume_identity
initialize_output = _initialize_output

from ..pesgen.runner_hook import register_job_runner as _register_pesgen_runner
_register_pesgen_runner(lambda *args, **kwargs: run(*args, **kwargs))

from ..workflows.precision import register_run_resolved_handler as _register_prec_runner
_register_prec_runner(lambda *args, **kwargs: run_resolved(*args, **kwargs))
