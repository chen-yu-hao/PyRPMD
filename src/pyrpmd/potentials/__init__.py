"""Physical PES providers and their uniform batch interface."""

from collections.abc import Mapping
import importlib

import numpy as np

from ..core.geometry import validate_cell_pbc
from ..core.provenance import (
    LIVE_POTENTIAL_PROVIDER as _LIVE_POTENTIAL_PROVIDER,
    energy_convention_identity,
    is_live_potential,
)
from .base import (
    BackendUnavailableError,
    PESResult,
    Potential,
    PotentialError,
    TensorPESResult,
    TensorPotential,
    check_potential,
    close_all,
    evaluate_checked,
    validate_result,
)
from .builtin import (
    DoubleWellPotential,
    FreePotential,
    HarmonicPotential,
    MorsePairPotential,
    PeriodicCosinePotential,
    _parse_builtin_quantity,
)
from .registry import (
    BUILTIN_MODELS,
    LIFECYCLE_SPEC_FIELDS,
    PHYSICAL_SPEC_FIELDS,
    POTENTIAL_SPEC_FIELDS,
    ProviderSpec,
    batched_ml_providers,
    get_provider_spec,
    potential_spec_fields,
)

_is_live_potential = is_live_potential
_PHYSICAL_SPEC_FIELDS = PHYSICAL_SPEC_FIELDS
_LIFECYCLE_SPEC_FIELDS = LIFECYCLE_SPEC_FIELDS
_POTENTIAL_SPEC_FIELDS = POTENTIAL_SPEC_FIELDS
_potential_spec_fields = potential_spec_fields
_BATCHED_ML_PROVIDERS = batched_ml_providers()

_BUILTIN_QUANTITY_FIELDS = {
    "harmonic": {
        "k": ("spring", True),
        "center": ("length", True),
    },
    "periodic_cosine": {
        "height": ("energy", True),
        "confinement": ("spring", False),
    },
    "morse_pair": {
        "depth": ("energy", False),
        "alpha": ((-1, 0, 0, 0, 0, 0), False),
        "equilibrium": ("length", False),
    },
    "double_well": {
        "height": ("energy", False),
        "width": ("length", False),
        "confinement": ("spring", False),
    },
}


from .base import LivePotentialSpec
_LivePotentialSpec = LivePotentialSpec


def _system_attr(system, key, default=None):
    if isinstance(system, dict):
        return system.get(key, default)
    return getattr(system, key, default)


def _needs_periodic_python_wrap(potential, cell, pbc):
    from .python import PythonPotential

    if isinstance(potential, PythonPotential) or (
        type(potential) is FreePotential and "evaluate" not in potential.__dict__
    ):
        return False
    meta = getattr(potential, "metadata", {}) or {}
    cfg_cell = getattr(potential, "cell", None)
    cfg_pbc = getattr(potential, "pbc", None)
    if meta.get("supports_pbc") is True:
        return False
    if (
        cfg_cell is not None
        and cfg_pbc is not None
        and np.array_equal(cfg_cell, cell)
        and np.array_equal(cfg_pbc, pbc)
    ):
        return False
    return True


def as_potential(
    potential,
    *,
    cell=None,
    pbc=None,
    units=None,
    position_unit=None,
    energy_unit=None,
    derivative="force",
    batched="auto",
    finite_diff_step=None,
):
    """Return a Potential-like object with ``.evaluate(q)`` from a provider or callable."""
    from .python import PythonPotential

    if isinstance(potential, LivePotentialSpec):
        potential = potential.potential
    if isinstance(potential, type):
        raise TypeError(
            f"Expected a Potential instance or callable fn(q), got class {potential.__name__!r}"
        )
    needs_periodic_wrap = False
    if (cell is not None or pbc is not None) and callable(getattr(potential, "evaluate", None)):
        val_cell, val_pbc = validate_cell_pbc(cell, pbc)
        if bool(val_pbc.any()):
            needs_periodic_wrap = _needs_periodic_python_wrap(potential, val_cell, val_pbc)
    has_wrapper_options = (
        units is not None
        or position_unit is not None
        or energy_unit is not None
        or derivative != "force"
        or batched != "auto"
        or finite_diff_step is not None
        or needs_periodic_wrap
    )
    if callable(getattr(potential, "evaluate", None)) and not has_wrapper_options:
        return potential
    if callable(getattr(potential, "evaluate", None)) or callable(potential):
        return PythonPotential(
            potential,
            units=units,
            position_unit=position_unit,
            energy_unit=energy_unit,
            derivative=derivative,
            cell=cell,
            pbc=pbc,
            batched=batched,
            finite_diff_step=finite_diff_step,
        )
    raise TypeError("potential must implement evaluate(q) or be callable")


def _resolve_builtin_params(model, spec):
    raw_params = spec.get("params", {})
    if not isinstance(raw_params, Mapping):
        raise ValueError("builtin potential params must be a mapping")
    params = dict(raw_params)
    if model == "harmonic":
        for key in ("k", "center"):
            if key in spec:
                if key in params:
                    raise ValueError(
                        f"Specify {key} in potential.{key} or potential.params.{key}, not both"
                    )
                params[key] = spec[key]
    for key, (dimension, allow_array) in _BUILTIN_QUANTITY_FIELDS.get(model, {}).items():
        if key in params and params[key] is not None:
            params[key] = _parse_builtin_quantity(
                params[key], dimension, allow_array=allow_array
            )
    return params


def _validate_live_periodic(provider, cell, pbc):
    from .python import PythonPotential

    periodic = bool(pbc.any())
    if isinstance(provider, (HarmonicPotential, MorsePairPotential, DoubleWellPotential)):
        if periodic:
            name = getattr(provider, "metadata", {}).get("provider", type(provider).__name__)
            raise PotentialError(
                f"Builtin {name!r} is nonperiodic; periodic cells require a cell-aware PES"
            )
        return
    if isinstance(provider, PeriodicCosinePotential):
        if not periodic:
            raise PotentialError("periodic_cosine requires a periodic cell")
        if not np.array_equal(provider.cell, cell) or not np.array_equal(provider.pbc, pbc):
            raise PotentialError("PES cell/PBC do not match System")
        return
    if not periodic or isinstance(provider, PythonPotential):
        return
    metadata = getattr(provider, "metadata", {}) or {}
    if metadata.get("supports_pbc") is True:
        if not callable(getattr(provider, "bind_system", None)):
            raise PotentialError("Periodic PES must implement bind_system(system)")
        return
    configured_cell = getattr(provider, "cell", None)
    configured_pbc = getattr(provider, "pbc", None)
    if configured_cell is not None and configured_pbc is not None:
        if not np.array_equal(configured_cell, cell) or not np.array_equal(configured_pbc, pbc):
            raise PotentialError("PES cell/PBC do not match System")
        if not metadata.get("periodic", False):
            raise PotentialError("Configured PES does not declare periodic capability")
        return
    if not (metadata.get("periodic") is True or metadata.get("boundary_conditions") == "periodic"):
        raise PotentialError(
            "Periodic live Potential must declare metadata['periodic']=True or "
            "metadata['supports_pbc']=True with bind_system(system)"
        )


def _validate_common_spec(config, kind, _nested):
    if kind == _LIVE_POTENTIAL_PROVIDER:
        raise PotentialError(
            "Non-serializable live Potential/callable specifications cannot be reconstructed "
            "or resumed from saved JSON; use an importable factory or [potential] table"
        )
    if "batch_independent" in config:
        if kind != "torch":
            raise PotentialError("potential.batch_independent is supported only for provider='torch'")
        if not isinstance(config["batch_independent"], (bool, np.bool_)):
            raise PotentialError("Torch batch_independent must be a boolean")
    if any(key in config for key in ("k", "center")):
        is_harmonic = kind == "harmonic" or (
            kind == "builtin" and config.get("name", config.get("model", "harmonic")) == "harmonic"
        )
        if not is_harmonic:
            raise PotentialError("potential.k and potential.center are supported only for harmonic potentials")
    if kind in ("python", "diabatic_python") and "batched" in config:
        batched = config["batched"]
        if not (isinstance(batched, (bool, np.bool_)) or batched == "auto"):
            raise PotentialError(f"{kind} batched must be a boolean or 'auto'")
    if "finite_diff_step" in config:
        if kind != "python":
            raise PotentialError("potential.finite_diff_step is supported only for provider='python'")
        from .python import _parse_finite_diff_step

        try:
            _parse_finite_diff_step(config["finite_diff_step"])
        except ValueError as error:
            raise PotentialError(str(error)) from error
    if "trajectory_batch_safe" in config:
        if kind not in ("ase", "mace", "nequip", "fairchem", "diabatic_python"):
            raise PotentialError(
                "potential.trajectory_batch_safe is an explicit ASE-calculator contract; "
                "other providers must declare their capabilities in provider metadata"
            )
        if not isinstance(config["trajectory_batch_safe"], (bool, np.bool_)):
            raise PotentialError("potential.trajectory_batch_safe must be a boolean")
    if _nested or kind in LIFECYCLE_SPEC_FIELDS:
        unknown = set(config) - potential_spec_fields(kind)
        if unknown:
            raise PotentialError(f"Unknown {kind} potential fields: {', '.join(sorted(map(str, unknown)))}")
    if "max_batch_frames" in config and kind not in _BATCHED_ML_PROVIDERS:
        raise PotentialError("potential.max_batch_frames is supported only for batched ML providers")


def _validate_lifecycle_spec(config, kind, system, periodic, pbc):
    children = (
        config.get("members")
        if kind == "committee"
        else [config.get("reference"), config.get("correction")]
    )
    if (
        not isinstance(children, (list, tuple))
        or len(children) < 2
        or any(not isinstance(child, dict) for child in children)
    ):
        raise PotentialError(f"{kind} requires complete nested potential specifications")
    for child in children:
        validate_periodic_spec(child, system, _nested=True)


def _validate_cabi_spec(config, kind, system, periodic, pbc):
    version = config.get("abi_version")
    if version is not None and (
        isinstance(version, (bool, np.bool_))
        or not isinstance(version, (int, np.integer))
        or version not in (1, 2)
    ):
        raise PotentialError("C ABI abi_version must be 1 or 2")
    if periodic and version == 1:
        raise PotentialError("C ABI v1 is nonperiodic; use a cell-aware C ABI v2 library")


def _validate_torch_spec(config, kind, system, periodic, pbc):
    if not isinstance(config.get("periodic", False), (bool, np.bool_)):
        raise PotentialError("Torch periodic must be a boolean")
    if config.get("virial", "auto") not in ("auto", "autograd", "provided", "none"):
        raise PotentialError("Torch virial must be auto, autograd, provided, or none")
    if periodic and config.get("periodic") is not True:
        raise PotentialError("Periodic Torch models require potential.periodic=true and a cell/PBC contract")


def _validate_batched_ml_spec(config, kind, system, periodic, pbc):
    params = config.get("params", {})
    if not isinstance(params, dict):
        raise PotentialError("batched ML params must be a mapping")
    for key in ("dtype", "virial", "max_batch_frames"):
        if key in config and key in params:
            raise PotentialError(f"Specify {key} in potential.{key} or params.{key}, not both")
    if config.get("dtype", params.get("dtype", "float64")) not in ("float32", "float64"):
        raise PotentialError("batched ML dtype must be float32 or float64")
    if not isinstance(config.get("virial", params.get("virial", False)), (bool, np.bool_)):
        raise PotentialError("batched ML virial must be a boolean")
    max_batch_frames = config.get("max_batch_frames", params.get("max_batch_frames"))
    if (
        max_batch_frames is not None
        and not (isinstance(max_batch_frames, str) and max_batch_frames == "auto")
        and (
            isinstance(max_batch_frames, (bool, np.bool_))
            or not isinstance(max_batch_frames, (int, np.integer))
            or int(max_batch_frames) < 1
        )
    ):
        raise PotentialError("batched ML max_batch_frames must be a positive integer or 'auto'")
    if periodic and kind == "deepmd-batched" and not pbc.all():
        raise PotentialError("DeePMD requires all or no periodic axes; partial PBC is unsupported")


def _validate_jax_dlpack_spec(config, kind, system, periodic, pbc):
    from .jax_dlpack import normalize_device_request
    from .python import unit_factors

    if not any(config.get(key) is not None for key in ("model", "factory", "function")):
        raise PotentialError("jax-dlpack requires potential.model, potential.factory, or potential.function")
    if config.get("factory") is not None and config.get("function") is not None:
        raise PotentialError("Specify either potential.factory or potential.function, not both")
    params = config.get("params", {})
    if not isinstance(params, dict):
        raise PotentialError("jax-dlpack params must be a mapping")
    if "dtype" in config and "dtype" in params:
        raise PotentialError("Specify dtype in potential.dtype or params.dtype, not both")
    if config.get("dtype", params.get("dtype", "float64")) != "float64":
        raise PotentialError("jax-dlpack requires float64 precision")
    if "device" in config:
        try:
            normalize_device_request(config["device"])
        except ValueError as error:
            raise PotentialError(str(error)) from error
    if not isinstance(config.get("periodic", False), (bool, np.bool_)):
        raise PotentialError("jax-dlpack periodic must be a boolean")
    if periodic and config.get("periodic") is not True:
        raise PotentialError(
            "Periodic jax-dlpack models require potential.periodic=true and a cell/PBC contract"
        )
    if config.get("virial", "auto") not in ("auto", "autograd", "provided", "none"):
        raise PotentialError("jax-dlpack virial must be auto, autograd, provided, or none")
    if config.get("derivative", "force") not in ("force", "gradient"):
        raise PotentialError("jax-dlpack derivative must be force or gradient")
    batched = config.get("batched", "auto")
    if not (isinstance(batched, (bool, np.bool_)) or batched == "auto"):
        raise PotentialError("jax-dlpack batched must be a boolean or 'auto'")
    chunk = config.get("max_frames_per_call")
    if chunk is not None and (
        isinstance(chunk, (bool, np.bool_)) or not isinstance(chunk, (int, np.integer)) or chunk < 1
    ):
        raise PotentialError("jax-dlpack max_frames_per_call must be a positive integer")
    if config.get("units") is not None and (
        config.get("position_unit") is not None or config.get("energy_unit") is not None
    ):
        raise PotentialError("Specify either potential.units or position_unit/energy_unit, not both")
    units = config.get("units")
    if units is None and (config.get("position_unit") is not None or config.get("energy_unit") is not None):
        units = {
            "positions": config.get("position_unit", "bohr"),
            "energy": config.get("energy_unit", "hartree"),
        }
    try:
        unit_factors(units)
    except (ValueError, TypeError, AttributeError) as error:
        raise PotentialError(str(error)) from error


def _validate_jaxpip_spec(config, kind, system, periodic, pbc):
    if periodic:
        raise PotentialError("JaxPIP production binding is nonperiodic")
    if not (config.get("model_directory") or config.get("basis")):
        raise PotentialError("JaxPIP requires potential.basis or potential.model_directory")
    if not (config.get("model") or config.get("checkpoint") or config.get("model_directory")):
        raise PotentialError("JaxPIP requires potential.model/checkpoint or model_directory")
    if config.get("kind", "linear") not in ("linear", "nn"):
        raise PotentialError("JaxPIP kind must be linear or nn")
    if not isinstance(config.get("allow_unvalidated", False), (bool, np.bool_)):
        raise PotentialError("JaxPIP allow_unvalidated must be boolean")
    chunk = config.get("max_frames_per_call")
    if chunk is not None and (
        isinstance(chunk, (bool, np.bool_)) or not isinstance(chunk, (int, np.integer)) or chunk < 1
    ):
        raise PotentialError("JaxPIP max_frames_per_call must be a positive integer")


def _validate_builtin_spec(config, kind, system, periodic, pbc):
    model = config.get("name", config.get("model", kind if kind != "builtin" else "harmonic"))
    if periodic and model not in ("free", "periodic_cosine"):
        raise PotentialError(f"Builtin {model!r} is nonperiodic; periodic cells require a cell-aware PES")
    if model == "periodic_cosine" and not periodic:
        raise PotentialError("periodic_cosine requires a periodic cell")
    try:
        _resolve_builtin_params(model, config)
    except ValueError as error:
        raise PotentialError(str(error)) from error


def _validate_periodic_registry_rules(config, kind, periodic, pbc):
    spec_info = get_provider_spec(kind)
    if spec_info is None:
        return
    if periodic and spec_info.supports_pbc is False and spec_info.name not in ("jaxpip",):
        raise PotentialError(f"Provider {kind!r} has no periodic cell/PBC contract")
    if periodic and spec_info.supports_pbc == "full_only" and not pbc.all():
        label = "DeePMD" if kind.startswith("deepmd") else "OpenMM"
        raise PotentialError(f"{label} requires all or no periodic axes; partial PBC is unsupported")
    if kind in ("openmm", "lammps") and "units" in config:
        raise PotentialError(f"{kind} reads fixed engine units; potential.units is unsupported")


_SPEC_VALIDATORS = {
    "committee": _validate_lifecycle_spec,
    "delta": _validate_lifecycle_spec,
    "cabi": _validate_cabi_spec,
    "torch": _validate_torch_spec,
    "jax-dlpack": _validate_jax_dlpack_spec,
    "jaxpip": _validate_jaxpip_spec,
    "builtin": _validate_builtin_spec,
}


def validate_periodic_spec(config, system=None, *, _nested=False):
    """Reject statically incompatible cell/provider choices without loading PESs."""
    if not isinstance(config, dict):
        if isinstance(config, LivePotentialSpec) and system is not None:
            cell, pbc = validate_cell_pbc(_system_attr(system, "cell"), _system_attr(system, "pbc"))
            _validate_live_periodic(config.potential, cell, pbc)
        return
    _, pbc = validate_cell_pbc(_system_attr(system, "cell"), _system_attr(system, "pbc"))
    periodic = bool(pbc.any())
    kind = config.get("provider", config.get("type", "builtin"))
    _validate_common_spec(config, kind, _nested)
    _validate_periodic_registry_rules(config, kind, periodic, pbc)
    spec_info = get_provider_spec(kind)
    canonical = spec_info.name if spec_info is not None else kind
    if canonical in _SPEC_VALIDATORS:
        _SPEC_VALIDATORS[canonical](config, kind, system, periodic, pbc)
    elif spec_info is not None and spec_info.is_batched_ml:
        _validate_batched_ml_spec(config, kind, system, periodic, pbc)


def make_potential(config, system=None):
    """Construct and bind a provider with an explicit fixed-cell contract."""
    validate_periodic_spec(config, system)
    provider = _make_potential(config, system)
    try:
        if (
            isinstance(config, dict)
            and "trajectory_batch_safe" in config
            and hasattr(provider, "_declare_trajectory_batch_safe")
        ):
            provider._declare_trajectory_batch_safe(config["trajectory_batch_safe"])
        bind = getattr(provider, "bind_system", None)
        if callable(bind) and system is not None:
            bind(system)
    except BaseException:
        if provider is not config and callable(getattr(provider, "close", None)):
            provider.close()
        raise
    return provider


def _wrap_live_potential(config, cell, pbc):
    from .python import PythonPotential

    periodic = bool(pbc.any())
    if isinstance(config, LivePotentialSpec):
        _validate_live_periodic(config.potential, cell, pbc)
        inner = config.potential
        if hasattr(inner, "evaluate") and periodic and _needs_periodic_python_wrap(inner, cell, pbc):
            return PythonPotential(inner, cell=cell, pbc=pbc)
        return config
    if hasattr(config, "evaluate"):
        if (
            not periodic
            or isinstance(config, PythonPotential)
            or (type(config) is FreePotential and "evaluate" not in config.__dict__)
        ):
            return config
        metadata = getattr(config, "metadata", {})
        if metadata.get("supports_pbc") is True:
            if not callable(getattr(config, "bind_system", None)):
                raise PotentialError("Periodic PES must implement bind_system(system)")
            return config
        configured_cell = getattr(config, "cell", None)
        configured_pbc = getattr(config, "pbc", None)
        if configured_cell is not None and configured_pbc is not None:
            if not np.array_equal(configured_cell, cell) or not np.array_equal(configured_pbc, pbc):
                raise PotentialError("PES cell/PBC do not match System")
            if not getattr(config, "metadata", {}).get("periodic", False):
                raise PotentialError("Configured PES does not declare periodic capability")
            return config
        return PythonPotential(config, cell=cell, pbc=pbc)
    if callable(config):
        if isinstance(config, type):
            raise TypeError(
                f"Expected a Potential instance or callable fn(q), got class {config.__name__!r}"
            )
        return PythonPotential(config, cell=cell, pbc=pbc, batched="auto")
    raise ValueError("potential must be a provider, callable, or mapping")


def _build_composite(spec, kind, params, system, cell, pbc):
    from .lifecycle import CommitteePotential, DeltaLearningPotential

    providers = []
    try:
        children = spec["members"] if kind == "committee" else [spec["reference"], spec["correction"]]
        for child in children:
            providers.append(make_potential(child, system))
        if kind == "committee":
            return CommitteePotential(providers, owns_members=True)
        combined = DeltaLearningPotential(*providers, owns_members=True)
        if "contracted_beads" not in spec:
            return combined
        split = combined.split(spec["nbeads"], spec["contracted_beads"], owns_members=True)
        combined.owns_members = False
        return split
    except BaseException:
        try:
            close_all(providers)
        except BaseException:
            pass
        raise


def _build_builtin(spec, kind, params, system, cell, pbc):
    model = spec.get("name", spec.get("model", kind if kind != "builtin" else "harmonic"))
    resolved_params = _resolve_builtin_params(model, spec)
    if model == "free":
        return FreePotential()
    if model == "periodic_cosine":
        if "cell" in resolved_params or "pbc" in resolved_params:
            raise ValueError("periodic_cosine obtains cell/PBC from System")
        return PeriodicCosinePotential(cell=cell, pbc=pbc, **resolved_params)
    if model == "harmonic":
        return HarmonicPotential(**resolved_params)
    if model == "morse_pair":
        return MorsePairPotential(**resolved_params)
    if model == "double_well":
        return DoubleWellPotential(**resolved_params)
    raise ValueError(f"unknown builtin PES {model}")


def _build_native_periodic(spec, kind, params, system, cell, pbc):
    from .native import make_native_periodic_pes

    if params:
        raise ValueError("native_periodic input does not accept opaque context parameters")
    return make_native_periodic_pes(
        spec["library"], spec.get("function", "evaluate"), len(_system_attr(system, "masses"))
    )


def _build_diabatic_python(spec, kind, params, system, cell, pbc):
    from .diabatic import DiabaticPythonPotential

    importer = globals().get("import_object")
    if importer is None:
        from .python import import_object as importer
    if "factory" in spec:
        obj = importer(spec["factory"])(**params)
    elif "function" in spec:
        obj = importer(spec["function"])
    else:
        raise ValueError("Diabatic Python PES requires factory or function")
    try:
        return DiabaticPythonPotential(
            obj,
            units=spec.get("units"),
            derivative=spec.get("derivative", "gradient"),
            batched=spec.get("batched", "auto"),
            trajectory_batch_safe=spec.get("trajectory_batch_safe"),
        )
    except BaseException:
        if "factory" in spec and callable(getattr(obj, "close", None)):
            obj.close()
        raise


def _build_python(spec, kind, params, system, cell, pbc):
    importer = globals().get("import_object")
    if importer is None:
        from .python import import_object as importer
    py_cls = globals().get("PythonPotential")
    if py_cls is None:
        from .python import PythonPotential as py_cls

    if "factory" in spec:
        obj = importer(spec["factory"])(**params)
    elif "function" in spec:
        obj = importer(spec["function"])
    else:
        raise ValueError("Python PES requires factory or function")
    try:
        return py_cls(
            obj,
            units=spec.get("units"),
            position_unit=spec.get("position_unit"),
            energy_unit=spec.get("energy_unit"),
            derivative=spec.get("derivative", "force"),
            cell=cell,
            pbc=pbc,
            batched=spec.get("batched", "auto"),
            finite_diff_step=spec.get("finite_diff_step"),
        )
    except BaseException:
        if "factory" in spec and callable(getattr(obj, "close", None)):
            obj.close()
        raise


def _build_rpmdrate(spec, kind, params, system, cell, pbc):
    from .python import RPMDratePotential

    return RPMDratePotential(
        spec.get("module", spec.get("library")),
        function=spec.get("function", "get_potential"),
        initializer=spec.get("initializer", "initialize_potential"),
        with_dimensions=spec.get("with_dimensions", False),
        kwargs=params,
        initializer_kwargs=spec.get("initializer_params"),
        units=spec.get("units"),
    )


def _build_cabi(spec, kind, params, system, cell, pbc):
    from .cabi import CABIPotential

    return CABIPotential(
        spec["library"],
        config=params,
        system=system,
        manifest=spec.get("manifest"),
        abi_version=spec.get("abi_version"),
    )


def _build_ase(spec, kind, params, system, cell, pbc):
    from .optional import ASEPotential
    from .python import import_object

    if "factory" not in spec:
        raise ValueError("ASE PES requires factory")
    calc = import_object(spec["factory"])(**params)
    try:
        return ASEPotential(
            _system_attr(system, "symbols"),
            calc,
            cell=cell,
            pbc=pbc,
        )
    except BaseException:
        if callable(getattr(calc, "close", None)):
            calc.close()
        raise


def _build_openmm(spec, kind, params, system, cell, pbc):
    from .openmm import OpenMMPotential

    return OpenMMPotential(
        spec.get("model"),
        _system_attr(system, "symbols"),
        factory=spec.get("factory"),
        device=spec.get("device", "cpu"),
        cell=cell,
        pbc=pbc,
        **params,
    )


def _build_lammps(spec, kind, params, system, cell, pbc):
    from .lammps import LAMMPSPotential

    return LAMMPSPotential(
        _system_attr(system, "symbols"),
        spec.get("model"),
        factory=spec.get("factory"),
        device=spec.get("device", "cpu"),
        cell=cell,
        pbc=pbc,
        **params,
    )


def _build_torch(spec, kind, params, system, cell, pbc):
    from .optional import TorchPotential

    return TorchPotential(
        spec.get("model"),
        factory=spec.get("factory"),
        params=params,
        device=spec.get("device", "auto"),
        units=spec.get("units"),
        position_unit=spec.get("position_unit"),
        energy_unit=spec.get("energy_unit"),
        dtype=spec.get("dtype", params.get("dtype", "float64")),
        cell=cell,
        pbc=pbc,
        periodic=spec.get("periodic", False),
        virial=spec.get("virial", "auto"),
        batch_independent=spec.get("batch_independent"),
    )


def _build_jax_dlpack(spec, kind, params, system, cell, pbc):
    from .jax_dlpack import JAXDLPackPotential

    return JAXDLPackPotential.from_spec(spec, system=system)


def _build_jaxpip(spec, kind, params, system, cell, pbc):
    from .jaxpip import JaxPIPPotential

    return JaxPIPPotential.from_spec(spec, system=system)


def _build_named_ml(spec, kind, params, system, cell, pbc):
    from .adapters import make_named_potential

    if "units" in spec:
        if kind not in ("deepmd", "deepmd-batched"):
            raise ValueError(f"{kind} has fixed backend units; potential.units is unsupported")
        if "units" in params:
            raise ValueError("Specify DeePMD units in potential.units or params.units, not both")
        params["units"] = spec["units"]
    if kind in _BATCHED_ML_PROVIDERS:
        for key in ("dtype", "virial", "max_batch_frames"):
            if key in spec:
                params[key] = spec[key]
    return make_named_potential(
        kind,
        symbols=_system_attr(system, "symbols"),
        model=spec.get("model"),
        device=spec.get("device", "cpu"),
        params=params,
        cell=cell,
        pbc=pbc,
        charge=_system_attr(system, "charge", 0),
        multiplicity=_system_attr(system, "multiplicity", 1),
    )


def _build_ipi(spec, kind, params, system, cell, pbc):
    from .socket import IPIPotential

    if "cell" in params or "pbc" in params:
        raise ValueError("i-PI cell/PBC are supplied by System, not potential.params")
    return IPIPotential(**params, cell=cell, pbc=pbc)


_POTENTIAL_BUILDERS = {
    "committee": _build_composite,
    "delta": _build_composite,
    "builtin": _build_builtin,
    "native_periodic": _build_native_periodic,
    "diabatic_python": _build_diabatic_python,
    "python": _build_python,
    "rpmdrate": _build_rpmdrate,
    "cabi": _build_cabi,
    "ase": _build_ase,
    "openmm": _build_openmm,
    "lammps": _build_lammps,
    "torch": _build_torch,
    "jax-dlpack": _build_jax_dlpack,
    "jaxpip": _build_jaxpip,
    "mace": _build_named_ml,
    "mace-batched": _build_named_ml,
    "nequip": _build_named_ml,
    "nequip-batched": _build_named_ml,
    "allegro-batched": _build_named_ml,
    "deepmd": _build_named_ml,
    "deepmd-batched": _build_named_ml,
    "fairchem": _build_named_ml,
    "fairchem-batched": _build_named_ml,
    "metatomic": _build_named_ml,
    "metatomic-batched": _build_named_ml,
    "tblite": _build_named_ml,
    "pyscf": _build_named_ml,
    "ipi": _build_ipi,
}


def _make_potential(config, system=None):
    """Create one process-local provider from a serializable specification."""
    cell, pbc = validate_cell_pbc(_system_attr(system, "cell"), _system_attr(system, "pbc"))
    if not isinstance(config, dict):
        return _wrap_live_potential(config, cell, pbc)
    spec = dict(config)
    kind = spec.get("provider", spec.get("type", "builtin"))
    params = dict(spec.get("params", {}))
    spec_info = get_provider_spec(kind)
    canonical = spec_info.name if spec_info is not None else kind
    builder = _POTENTIAL_BUILDERS.get(canonical)
    if builder is None:
        raise ValueError(f"unknown PES provider {kind!r}")
    return builder(spec, kind, params, system, cell, pbc)


def from_ase(
    atoms=None,
    calculator=None,
    *,
    symbols=None,
    cell=None,
    pbc=None,
    trajectory_batch_safe=None,
):
    """Construct an :class:`ASEPotential` from ASE ``Atoms`` or ``(calculator, symbols=...)``."""
    from ..core.system import System
    from .optional import ASEPotential

    if symbols is not None:
        if atoms is not None and callable(getattr(atoms, "get_chemical_symbols", None)):
            if calculator is not None:
                raise ValueError("specify either atoms or symbols, not both")
            system = System.from_ase(atoms)
            calc = getattr(atoms, "calc", None)
            if calc is None:
                raise ValueError(
                    "from_ase requires a calculator argument or an ASE Atoms object with atoms.calc attached"
                )
            return ASEPotential(
                symbols,
                calc,
                cell=system.cell if cell is None else cell,
                pbc=system.pbc if pbc is None else pbc,
                trajectory_batch_safe=trajectory_batch_safe,
            )
        calc = calculator if calculator is not None else atoms
        if calc is None:
            raise ValueError(
                "from_ase requires a calculator argument or an ASE Atoms object with atoms.calc attached"
            )
        return ASEPotential(
            symbols,
            calc,
            cell=cell,
            pbc=pbc,
            trajectory_batch_safe=trajectory_batch_safe,
        )

    if atoms is None:
        raise ValueError("from_ase requires an ASE Atoms object or symbols=... with a calculator")
    calc = calculator if calculator is not None else getattr(atoms, "calc", None)
    if calc is None:
        raise ValueError(
            "from_ase requires a calculator argument or an ASE Atoms object with atoms.calc attached"
        )
    system = System.from_ase(atoms)
    return ASEPotential(
        system.symbols,
        calc,
        cell=system.cell if cell is None else cell,
        pbc=system.pbc if pbc is None else pbc,
        trajectory_batch_safe=trajectory_batch_safe,
    )


_LAZY_EXPORTS = {
    "PythonPotential": ".python",
    "RPMDratePotential": ".python",
    "import_object": ".python",
    "unit_factors": ".python",
    "_parse_finite_diff_step": ".python",
    "CABIPotential": ".cabi",
    "build_object": ".cabi",
    "JAXDLPackPotential": ".jax_dlpack",
    "JAXDLPackConfig": ".jax_dlpack",
    "normalize_device_request": ".jax_dlpack",
    "_normalize_device_request": ".jax_dlpack",
    "JaxPIPPotential": ".jaxpip",
    "ASEPotential": ".optional",
    "TorchPotential": ".optional",
    "make_workflow_torch_pes": ".torch_workflow",
    "DeePMDPotential": ".adapters",
    "TBLitePotential": ".adapters",
    "PySCFPotential": ".adapters",
    "OpenMMPotential": ".openmm",
    "LAMMPSPotential": ".lammps",
    "IPIPotential": ".socket",
    "DiabaticPythonPotential": ".diabatic",
}


__all__ = [
    "PESResult",
    "TensorPESResult",
    "TensorPotential",
    "Potential",
    "PotentialError",
    "BackendUnavailableError",
    "ProviderSpec",
    "BUILTIN_MODELS",
    "LIFECYCLE_SPEC_FIELDS",
    "PHYSICAL_SPEC_FIELDS",
    "POTENTIAL_SPEC_FIELDS",
    "LivePotentialSpec",
    "is_live_potential",
    "potential_spec_fields",
    "energy_convention_identity",
    "evaluate_checked",
    "validate_result",
    "check_potential",
    "close_all",
    "make_potential",
    "as_potential",
    "from_ase",
    "make_workflow_torch_pes",
    "FreePotential",
    "HarmonicPotential",
    "MorsePairPotential",
    "DoubleWellPotential",
    "PeriodicCosinePotential",
    "PythonPotential",
    "RPMDratePotential",
    "CABIPotential",
    "build_object",
    "MACEBatchedPotential",
    "NequIPBatchedPotential",
    "FairchemBatchedPotential",
    "DeepMDBatchedPotential",
    "MetatomicBatchedPotential",
    "JAXDLPackPotential",
    "JaxPIPPotential",
    "ASEPotential",
    "TorchPotential",
    "DeePMDPotential",
    "TBLitePotential",
    "PySCFPotential",
    "OpenMMPotential",
    "LAMMPSPotential",
    "IPIPotential",
    "DiabaticPythonPotential",
]


def __getattr__(name):
    if name in _LAZY_EXPORTS:
        module = importlib.import_module(_LAZY_EXPORTS[name], __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    batched_ml = importlib.import_module(".batched_ml", __name__)
    if name == "batched_ml":
        globals()[name] = batched_ml
        return batched_ml
    if name in batched_ml.__all__:
        value = getattr(batched_ml, name)
        globals()[name] = value
        return value
    raise AttributeError(name)
