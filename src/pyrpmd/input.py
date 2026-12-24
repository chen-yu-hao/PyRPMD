"""TOML/Python frontends with one checked, unit-resolved configuration.

JobSpec owns loading, overrides and normalization order. Schema, scientific
options, runtime controls and task-specific sections live in focused modules.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tomllib

from .system import System
from .input_schema import (
    InputError, TASKS, _ROOT, _SECTIONS, _integer, _positive, _unknown_fields, _unknown_task,
)
from .input_options import validate_nonadiabatic, rate_pmf_options
from .input_fes import fes_method, normalize_fes_task, _normalize_fes_input
from .input_rate_pmf import (
    normalize_rate_pmf_input, normalize_rate_pmf_stages, resolve_rate_pmf_stage, rate_pmf_stage, rate_pmf_spec,
    implicit_rate_kappa,
)
from .input_subspace import normalize_rate_subspace
from .input_auto_rate import normalize_auto_rate_input
from .input_reaction import normalize_reaction_input
from .input_stages import normalize_stage_input
from .input_paths import (
    _path, _plugin_paths, _initial_ensemble_spec, _nested_potential_paths,
    _cv_model_paths,
)
from .input_runtime import (
    _steps, resolve_dynamics, resolve_sampling, resolve_parallel, resolve_output,
)
from .input_system import resolve_system, resolve_potential
from .input_tasks import (
    validate_input_preflight, validate_task_sections, resolve_reaction,
    resolve_collision, validate_workflow,
)


_CLI_PES_PREFIXES = {
    "builtin": ("builtin", False),
    "cabi": ("cabi", False),
    "native": ("cabi", False),
    "python": ("python", False),
    "python-factory": ("python", True),
    "torch": ("torch", False),
    "torch-factory": ("torch", True),
    "jax-dlpack": ("jax-dlpack", False),
    "jax-dlpack-factory": ("jax-dlpack", True),
    "jaxpip": ("jaxpip", False),
    "mace": ("mace", False),
    "mace-batched": ("mace-batched", False),
    "nequip": ("nequip", False),
    "nequip-batched": ("nequip-batched", False),
    "allegro-batched": ("allegro-batched", False),
    "deepmd": ("deepmd", False),
    "deepmd-batched": ("deepmd-batched", False),
    "fairchem": ("fairchem", False),
    "fairchem-batched": ("fairchem-batched", False),
    "metatomic-batched": ("metatomic-batched", False),
    "openmm": ("openmm", False),
    "lammps": ("lammps", False),
    "ase": ("ase", True),
    "ipi": ("ipi", False),
    "tblite": ("tblite", False),
    "pyscf": ("pyscf", False),
    "rpmdrate": ("rpmdrate", False),
    "f2py": ("f2py", False),
}

_BUILTIN_MODELS = frozenset(
    {"free", "harmonic", "morse_pair", "double_well", "periodic_cosine"}
)

_MODEL_PATH_PROVIDERS = frozenset(
    {
        "mace", "mace-batched", "nequip", "nequip-batched",
        "allegro-batched", "deepmd", "deepmd-batched",
        "fairchem", "fairchem-batched", "metatomic-batched",
        "openmm", "lammps",
    }
)


def _resolve_cli_plugin_ref(target):
    from .io import _PLUGIN_FILE_SUFFIXES, split_plugin_reference

    module, sep, attr = split_plugin_reference(target)
    if sep and module.lower().endswith(_PLUGIN_FILE_SUFFIXES):
        return f"{Path(module).resolve()}{sep}{attr}"
    return target


def _parse_cli_units(units):
    if units is None or isinstance(units, Mapping):
        return None if units is None else dict(units)
    text = str(units).strip()
    if not text:
        raise InputError("--units must not be empty")
    if text.startswith("{"):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as error:
            raise InputError(f"Invalid --units JSON: {error}") from error
        if not isinstance(parsed, Mapping):
            raise InputError("--units JSON must be an object")
        return dict(parsed)
    if "/" in text:
        # Accept either "angstrom/eV" (length/energy) or "eV/angstrom" (energy/length)
        left, _, right = text.partition("/")
        left, right = left.strip(), right.strip()
        if not left or not right:
            raise InputError(f"Invalid --units shorthand {units!r}; use e.g. 'angstrom/eV'")
        length_names = {"bohr", "angstrom", "ang", "a", "nm", "nanometer"}
        if left.lower() in length_names:
            return {"positions": left, "energy": right}
        if right.lower() in length_names:
            return {"positions": right, "energy": left}
        return {"positions": left, "energy": right}
    raise InputError(
        f"Invalid --units {units!r}; pass 'length/energy' (e.g. 'angstrom/eV') or a JSON object"
    )


def _parse_cli_json_object(raw, name):
    if raw is None or isinstance(raw, Mapping):
        return None if raw is None else dict(raw)
    try:
        parsed = json.loads(str(raw))
    except json.JSONDecodeError as error:
        raise InputError(f"Invalid {name} JSON: {error}") from error
    if not isinstance(parsed, Mapping):
        raise InputError(f"{name} must be a JSON object")
    return dict(parsed)


def parse_pes_cli_spec(
    target,
    *,
    existing=None,
    provider=None,
    manifest=None,
    device=None,
    units=None,
    derivative=None,
    params=None,
    factory=False,
    periodic=False,
    batched=None,
    finite_diff_step=None,
):
    """Parse a CLI PES target into a standard ``[potential]`` specification dict."""
    if isinstance(target, Mapping):
        spec = deepcopy(dict(target))
    else:
        raw = str(target).strip()
        if not raw:
            raise InputError("PES target must not be empty")
        parsed_params = _parse_cli_json_object(params, "--params")
        use_factory = bool(factory)
        resolved_provider = provider.strip().lower() if isinstance(provider, str) else None

        if raw.startswith("{"):
            spec = _parse_cli_json_object(raw, "PES specification")
            if resolved_provider is not None:
                spec["provider"] = resolved_provider
        elif resolved_provider is None and Path(raw).suffix.lower() in (".toml", ".inp", ".json"):
            path = Path(raw).resolve()
            if not path.is_file():
                raise InputError(f"PES specification file not found: {path}")
            try:
                loaded = (
                    tomllib.loads(path.read_text(encoding="utf-8"))
                    if path.suffix.lower() in (".toml", ".inp")
                    else json.loads(path.read_text(encoding="utf-8"))
                )
            except (tomllib.TOMLDecodeError, json.JSONDecodeError) as error:
                raise InputError(f"{path}: {error}") from error
            if not isinstance(loaded, Mapping):
                raise InputError(f"{path}: PES specification must be a table/object")
            if isinstance(loaded.get("potential"), Mapping):
                spec = deepcopy(dict(loaded["potential"]))
            else:
                spec = deepcopy(dict(loaded))
            from .input_paths import _resolve_potential_files

            _plugin_paths(spec, path.parent)
            kind = spec.get("provider", spec.get("type", "builtin"))
            _resolve_potential_files(spec, kind, path.parent)
        else:
            if resolved_provider is None and ":" in raw:
                prefix, _, rest = raw.partition(":")
                prefix_info = _CLI_PES_PREFIXES.get(prefix.lower())
                if prefix_info is not None and rest:
                    resolved_provider, prefix_factory = prefix_info
                    use_factory = use_factory or prefix_factory
                    raw = rest

            from .io import split_plugin_reference

            _, plugin_sep, _ = split_plugin_reference(raw)
            if resolved_provider is None:
                suffix = Path(raw).suffix.lower()
                if raw in _BUILTIN_MODELS:
                    resolved_provider = "builtin"
                elif suffix in (".pt", ".pth", ".ts") and not plugin_sep:
                    resolved_provider = "torch"
                elif plugin_sep:
                    resolved_provider = "python"
                elif Path(raw).is_dir() and (Path(raw) / "model.json").is_file():
                    resolved_provider = "jaxpip"
                else:
                    existing_provider = (
                        existing.get("provider") if isinstance(existing, Mapping) else None
                    )
                    resolved_provider = (
                        existing_provider
                        if existing_provider in ("rpmdrate", "f2py")
                        else "cabi"
                    )

            if resolved_provider in ("cabi", "native", "rpmdrate", "f2py"):
                if (
                    isinstance(existing, Mapping)
                    and existing.get("provider") in ("cabi", "native", "rpmdrate", "f2py")
                    and resolved_provider == existing.get("provider", "cabi")
                ):
                    spec = deepcopy(dict(existing))
                else:
                    spec = {"provider": "cabi" if resolved_provider == "native" else resolved_provider}
                spec["library"] = str(Path(raw).resolve())
            elif resolved_provider == "builtin":
                spec = {"provider": "builtin", "model": raw}
            elif resolved_provider == "python":
                ref = _resolve_cli_plugin_ref(raw)
                use_as_factory = bool(use_factory or parsed_params)
                if not use_as_factory:
                    try:
                        import inspect as _inspect
                        from .potentials.python import import_object as _import_obj

                        _target_obj = _import_obj(ref)
                        if callable(_target_obj) and not isinstance(_target_obj, type):
                            _sig = _inspect.signature(_target_obj)
                            if not any(
                                p.default is _inspect.Parameter.empty
                                and p.kind in (
                                    _inspect.Parameter.POSITIONAL_ONLY,
                                    _inspect.Parameter.POSITIONAL_OR_KEYWORD,
                                )
                                for p in _sig.parameters.values()
                            ) and not any(
                                p.kind is _inspect.Parameter.VAR_POSITIONAL
                                for p in _sig.parameters.values()
                            ):
                                use_as_factory = True
                    except Exception:
                        pass
                key = "factory" if use_as_factory else "function"
                spec = {"provider": "python", key: ref}
            elif resolved_provider == "torch":
                if use_factory or (plugin_sep and not Path(raw).is_file()):
                    spec = {"provider": "torch", "factory": _resolve_cli_plugin_ref(raw)}
                else:
                    spec = {"provider": "torch", "model": str(Path(raw).resolve())}
            elif resolved_provider == "jax-dlpack":
                ref = _resolve_cli_plugin_ref(raw)
                if use_factory:
                    spec = {"provider": "jax-dlpack", "factory": ref}
                elif plugin_sep:
                    spec = {"provider": "jax-dlpack", "function": ref}
                else:
                    spec = {"provider": "jax-dlpack", "model": str(Path(raw).resolve())}
            elif resolved_provider == "jaxpip":
                path = Path(raw).resolve()
                if path.is_dir():
                    spec = {"provider": "jaxpip", "model_directory": str(path)}
                else:
                    spec = {"provider": "jaxpip", "model": str(path)}
            elif resolved_provider == "ase":
                spec = {"provider": "ase", "factory": _resolve_cli_plugin_ref(raw)}
            elif resolved_provider in _MODEL_PATH_PROVIDERS:
                if use_factory:
                    spec = {"provider": resolved_provider, "factory": _resolve_cli_plugin_ref(raw)}
                else:
                    model_val = (
                        raw
                        if resolved_provider == "fairchem" and not Path(raw).exists()
                        else str(Path(raw).resolve())
                    )
                    spec = {"provider": resolved_provider, "model": model_val}
            elif resolved_provider == "ipi":
                import ntpath as _ntpath

                _, _ipi_tail = _ntpath.splitdrive(raw)
                if ":" in _ipi_tail and not Path(raw).exists():
                    host, _, port = raw.rpartition(":")
                    try:
                        port_num = int(port)
                    except ValueError as error:
                        raise InputError(f"Invalid i-PI TCP port in {raw!r}") from error
                    spec = {"provider": "ipi", "params": {"host": host or "127.0.0.1", "port": port_num}}
                else:
                    spec = {"provider": "ipi", "params": {"unix": raw}}
            else:
                spec = {"provider": resolved_provider, "model": raw}

        if parsed_params:
            merged_params = dict(spec.get("params", {})) if isinstance(spec.get("params"), Mapping) else {}
            merged_params.update(parsed_params)
            spec["params"] = merged_params

    if manifest is not None:
        spec["manifest"] = str(Path(manifest).resolve())
    if device is not None:
        spec["device"] = device
    parsed_units = _parse_cli_units(units)
    if parsed_units is not None:
        spec["units"] = parsed_units
    if derivative is not None:
        spec["derivative"] = derivative
    if periodic:
        spec["periodic"] = True
    if batched is not None:
        if isinstance(batched, str):
            low = batched.lower()
            if low == "true":
                spec["batched"] = True
            elif low == "false":
                spec["batched"] = False
            elif low == "auto":
                spec["batched"] = "auto"
            else:
                raise InputError("--batched must be auto, true, or false")
        else:
            spec["batched"] = batched
    if finite_diff_step is not None:
        spec["finite_diff_step"] = float(finite_diff_step)
    return spec


def _copy_job_data(mapping):
    from .potentials import _is_live_potential

    copied = {}
    for key, value in mapping.items():
        if key == "potential" and _is_live_potential(value):
            copied[key] = value
        else:
            copied[key] = deepcopy(value)
    return copied


@dataclass
class JobSpec:
    data: dict
    base_directory: Path = Path(".")
    input_path: str | None = None

    @classmethod
    def from_mapping(cls, mapping, *, base_directory=None):
        if not isinstance(mapping, Mapping):
            raise InputError("build() must return JobSpec or a mapping")
        return cls(_copy_job_data(mapping), Path(base_directory or ".").resolve())

    @classmethod
    def from_file(cls, path):
        path = Path(path).resolve()
        if not path.is_file():
            raise InputError(f"Input file not found: {path}")
        if path.suffix.lower() in (".inp", ".toml"):
            try:
                data = tomllib.loads(path.read_text(encoding="utf-8"))
            except tomllib.TOMLDecodeError as e:
                raise InputError(f"{path}: {e}") from e
            result = cls.from_mapping(data, base_directory=path.parent)
        elif path.suffix.lower() == ".py":
            # Python inputs are ordinary trusted code, not a sandbox.
            if str(path.parent) not in sys.path:
                sys.path.insert(0, str(path.parent))
            name = (
                "_pyrpmd_input_" + hashlib.sha256(str(path).encode()).hexdigest()[:12]
            )
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            try:
                spec.loader.exec_module(module)
            except SyntaxError as error:
                raise InputError(
                    f"{error.filename or path}:{error.lineno}:{error.offset}: {error.msg}"
                ) from error
            if not callable(getattr(module, "build", None)):
                raise InputError(
                    "Python input must define build() returning JobSpec or dict"
                )
            result = module.build()
            if isinstance(result, Mapping):
                result = cls.from_mapping(result, base_directory=path.parent)
            if not isinstance(result, cls):
                raise InputError("build() must return JobSpec or dict")
            result.base_directory = path.parent
        else:
            raise InputError("Input must be .inp/.toml or .py")
        result.input_path = str(path)
        return result

    def with_overrides(self, **overrides):
        d = _copy_job_data(self.data)

        def table(name):
            value = d.setdefault(name, {})
            if not isinstance(value, Mapping):
                raise InputError(f"{name} must be a table")
            return value

        for key, value in overrides.items():
            if value is None:
                continue
            if d.get("task") == "pcet" and key not in ("temperature", "output"):
                raise InputError(
                    f"PCET supports only temperature/output overrides; {key} is not applicable to this serial model"
                )
            if key == "pes":
                from .potentials.base import Potential

                raw_existing = d.get("potential")
                if raw_existing is not None and not isinstance(raw_existing, (Mapping, Potential)):
                    raise InputError("potential must be a table")
                existing = raw_existing if isinstance(raw_existing, Mapping) else {}
                parsed = parse_pes_cli_spec(value, existing=existing)
                if (
                    parsed.get("provider") == "cabi"
                    and "manifest" in existing
                    and "manifest" not in parsed
                ):
                    parsed["manifest"] = existing["manifest"]
                d["potential"] = parsed
            elif key == "pes_manifest":
                table("potential")["manifest"] = str(Path(value).resolve())
            elif key == "output":
                table("output")["directory"] = str(Path(value).resolve())
            elif key == "workers":
                p = table("parallel")
                if "trajectory_groups" in p and p["trajectory_groups"] != value:
                    p.pop("trajectory_groups")
                p["trajectory_workers"] = value
                if p.get("backend", "serial") != "mpi":
                    p["backend"] = "process" if value > 1 else "serial"
            else:
                d[key] = value
        return JobSpec(d, self.base_directory, self.input_path)

    def resolve(self):
        resolved, system = self._resolve()
        from .input_diagnostics import input_diagnostics

        notes = resolved.setdefault("_warnings", [])
        notes.extend(note for note in input_diagnostics(self.data, resolved, system) if note not in notes)
        return resolved, system

    def _resolve(self):
        task = self.data.get("task")
        if not isinstance(task, str) or task not in TASKS:
            raise _unknown_task(task)
        if self.data.get("task") == "path_sampling":
            from .path_sampling_input import resolve_path_sampling_job

            return resolve_path_sampling_job(
                self.data, base_directory=self.base_directory, input_path=self.input_path
            )
        if self.data.get("task") == "nonadiabatic":
            from .nonadiabatic_input import resolve_nonadiabatic_job

            return resolve_nonadiabatic_job(
                self.data, base_directory=self.base_directory, input_path=self.input_path
            )
        if self.data.get("task") == "plumed":
            from .workflows.plumed import resolve_plumed_job
            return resolve_plumed_job(self.data, base_directory=self.base_directory, input_path=self.input_path)
        if self.data.get("task") == "spectroscopy":
            from .spectroscopy_input import resolve_spectroscopy_job
            return resolve_spectroscopy_job(self.data, base_directory=self.base_directory, input_path=self.input_path)
        # Network and PCET have dedicated early-return resolvers; do not let
        # those routes silently ignore native PIMD-only ensemble controls.
        if "fes" in self.data and self.data.get("task") not in ("fes", "metadynamics", "opes"):
            raise InputError("[fes] requires task='fes'")
        raw_sampling = self.data.get("sampling", {})
        if not isinstance(raw_sampling, Mapping):
            raise InputError("sampling must be a table")
        if self.data.get("task") in ("network", "pcet"):
            from .workflows.sampling import validate_andersen_schedule
            try:
                validate_andersen_schedule(self.data, self.data["task"])
            except (ValueError, TypeError) as error:
                raise InputError(str(error)) from error
        raw_system = self.data.get("system", {})
        raw_bonds = (raw_system.bond_constraints if isinstance(raw_system, System)
                     else raw_system.get("bond_constraints", ()) if isinstance(raw_system, Mapping) else ())
        if raw_bonds and self.data.get("task") not in ("pimd", "diffusion"):
            raise InputError("bond constraints currently require task='pimd' or 'diffusion'")
        if self.data.get("task") not in ("pimd", "diffusion") and (
            "barostat" in self.data or raw_sampling.get("engine") == "native"
        ):
            raise InputError("native sampling/barostat controls require task='pimd' or task='diffusion'")
        if "initial_ensemble" in self.data and self.data.get("task") != "drpmd":
            raise InputError("initial_ensemble requires task='drpmd'")
        if self.data.get("task") == "pcet":
            from .pcet_input import resolve_pcet_job

            return resolve_pcet_job(
                self.data, base_directory=self.base_directory, input_path=self.input_path
            )
        if self.data.get("task") == "network":
            from .reactions import resolve_network_job

            try:
                resolved, system = resolve_network_job(
                    self.data, base_directory=self.base_directory, input_path=self.input_path
                )
            except (ValueError, TypeError, KeyError) as error:
                raise InputError(str(error)) from error
            if any(system.pbc) or system.fixed_atoms:
                raise InputError(
                    "Gas-phase network normalization does not apply to periodic or fixed-atom systems; "
                    "use fes or surface_rate for a slab"
                )
            return resolved, system
        d = _copy_job_data(self.data)
        schema_version = _integer(d.get("schema_version", 1), "schema_version")
        if schema_version not in (1, 2):
            raise InputError("Supported schema_version values are 1 and 2")
        original_task = d.get("task")
        method, fes_notes = _normalize_fes_input(d)
        pmf_stage_input = normalize_rate_pmf_stages(d)
        normalize_stage_input(d, independent_rate_parent=bool(pmf_stage_input))
        normalize_auto_rate_input(d, original=self.data)
        normalize_reaction_input(d)
        unknown = set(d) - _ROOT
        if unknown:
            raise _unknown_fields(unknown, _ROOT, "top-level")
        from .potentials import _LivePotentialSpec, _is_live_potential

        for section, allowed in _SECTIONS.items():
            if section in d:
                if section == "system" and isinstance(d[section], System):
                    continue
                if section == "potential" and _is_live_potential(d[section]):
                    continue
                if not isinstance(d[section], Mapping):
                    raise InputError(f"{section} must be a table")
                unknown = set(d[section]) - allowed
                if unknown:
                    raise _unknown_fields(unknown, allowed, section)
        if _is_live_potential(d.get("potential")) and not isinstance(d["potential"], _LivePotentialSpec):
            d["potential"] = _LivePotentialSpec(d["potential"])
        normalize_rate_pmf_input(d, self.base_directory)
        normalize_rate_subspace(d)
        validate_input_preflight(d)
        task = d.get("task")
        if task not in ("rate", "drpmd", "fes", "metadynamics", "opes", "pimd", "diffusion", "site_rate", "surface_rate"):
            raise _unknown_task(task)
        selected = "initial_ensemble" in d
        initial_ensemble = None
        base = Path(self.base_directory).resolve()
        if task == "rate" and d.get("rate", {}).get("pmf_source") not in (None, "umbrella"):
            from .workflows.rate_source import source_paths

            d["rate"]["pmf_source"] = source_paths(d["rate"]["pmf_source"], base)
        if selected:
            if "temperature" in d:
                raise InputError("State-selected initial_ensemble does not accept temperature; specify initial_ensemble.beta for NE-RPMD")
            if "nonadiabatic" in d or d.get("potential", {}).get(
                "provider", d.get("potential", {}).get("type")
            ) == "diabatic_python":
                raise InputError("initial_ensemble currently requires a single-surface potential; combining it with NRPMD is not implemented")
            initial_ensemble = _initial_ensemble_spec(d["initial_ensemble"], base)
            d["initial_ensemble"] = initial_ensemble
        materials, native_pimd, source_pmf = validate_task_sections(d)
        runtime = resolve_dynamics(d, selected=selected, initial_ensemble=initial_ensemble)
        runtime.notes[:0] = fes_notes
        _plugin_paths(d, base)
        _cv_model_paths(d, base)
        system, sys_spec = resolve_system(
            d, base, runtime, initial_ensemble=initial_ensemble, source_pmf=source_pmf,
        )
        potential = resolve_potential(d, base, system, beads=runtime.beads)
        sampling = resolve_sampling(
            d, runtime, selected=selected, materials=materials, native_pimd=native_pimd,
        )
        if task == "rate" and sampling.get("engine") == "torch":
            from .potentials.torch_workflow import validate_workflow_torch_provider_spec

            try:
                validate_workflow_torch_provider_spec(
                    potential,
                    context="sampling.engine='torch' rate workflow",
                    device=sampling.get("device"),
                )
            except ValueError as error:
                raise InputError(str(error)) from error
        parallel = resolve_parallel(d, potential)
        if isinstance(potential, _LivePotentialSpec):
            if (
                parallel.get("backend", "serial") != "serial"
                or parallel.get("mode", "serial") != "serial"
                or parallel.get("trajectory_workers", 1) > 1
                or parallel.get("bead_workers", 1) > 1
                or parallel.get("pes_ranks", 1) > 1
            ):
                raise InputError(
                    "Live in-memory Potential instances and Python callables are supported only "
                    "for serial Python runs (parallel.backend='serial', parallel.mode='serial'); "
                    "for process/MPI/worker execution use an importable factory or [potential] table"
                )
        if "nonadiabatic" in d or potential.get("provider", potential.get("type")) == "diabatic_python":
            validate_nonadiabatic(d, potential=potential, parallel=parallel, system=system)
            runtime.notes.append("Experimental NRPMD: state-selected scattering, not electronic thermal-equilibrium RPMD rate; real-chemistry validation is pending")
        reaction = resolve_reaction(d, system, None if selected else runtime.temperature)
        collision, outcomes = resolve_collision(d, system, sys_spec, runtime, selected=selected)
        output = resolve_output(d, base, runtime.dt, selected=selected, original_task=original_task)
        if "store_configurations" in output and method != "metadynamics":
            raise InputError("output.store_configurations is supported only for metadynamics")
        resolved = {
            **d,
            "schema_version": schema_version,
            "preset": runtime.preset,
            "temperature_K": runtime.temperature,
            "beta": runtime.beta,
            "beads": runtime.beads,
            "seed": runtime.seed,
            "dt_au": runtime.dt,
            "system": sys_spec,
            "potential": potential,
            "sampling": sampling,
            "parallel": parallel,
            "reaction": reaction,
            "collision": collision,
            "outcomes": outcomes,
            "output": output,
            "_input_path": self.input_path,
            "_base_directory": str(base),
            "_warnings": runtime.notes,
            "hamiltonian_convention": "sum_beads_beta_over_P",
        }
        if selected:
            resolved["temperature_interpretation"] = (
                "auxiliary_ring_parameter_not_thermal_temperature"
                if initial_ensemble["method"] == "ne_rpmd"
                else "unused_classical_compatibility_parameter_not_thermal_temperature"
            )
        if str(base) not in sys.path:
            sys.path.insert(0, str(base))
        resolve_rate_pmf_stage(d, resolved, system)
        if task == "rate" and rate_pmf_spec(resolved) is None:
            umbrella = resolved.setdefault("umbrella", {})
            if not any(key in umbrella for key in
                       ("stiffness", "stiffness_au", "kappa", "force_constant", "force_matrix")):
                umbrella["kappa"] = implicit_rate_kappa(
                    resolved["beta"], resolved.get("schema_version", 1)
                )
        validate_workflow(resolved, system, materials=materials, source_pmf=source_pmf)
        return resolved, system


def load_input(path):
    return JobSpec.from_file(path)
