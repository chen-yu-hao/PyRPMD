"""Physical PES providers and their uniform batch interface."""

from collections.abc import Mapping
import importlib
import uuid

from .base import (
    PESResult,
    Potential,
    PotentialError,
    BackendUnavailableError,
    evaluate_checked,
    validate_result,
    check_potential,
)
from .builtin import (
    FreePotential,
    HarmonicPotential,
    MorsePairPotential,
    DoubleWellPotential,
    PeriodicCosinePotential,
    _parse_builtin_quantity,
)
from .python import (
    PythonPotential,
    RPMDratePotential,
    _parse_finite_diff_step,
    import_object,
    unit_factors,
)
from .cabi import CABIPotential, build_object
from .jax_dlpack import JAXDLPackPotential, _normalize_device_request
from .jaxpip import JaxPIPPotential
from .batched_ml import BATCHED_ML_PROVIDERS as _BATCHED_ML_PROVIDERS
from ..geometry import validate_cell_pbc
import numpy as np


_LIVE_POTENTIAL_PROVIDER = "live_python"

_PHYSICAL_SPEC_FIELDS = frozenset(
    "provider type name library manifest factory module function initializer initializer_params "
    "with_dimensions model weights device dtype units derivative params abi_version periodic virial "
    "trajectory_batch_safe max_batch_frames model_directory basis checkpoint kind alpha position_unit energy_unit "
    "atomic_numbers charge multiplicity max_frames_per_call allow_unvalidated batched finite_diff_step "
    "k center batch_independent".split()
)
_LIFECYCLE_SPEC_FIELDS = {
    "committee": frozenset({"provider", "type", "members"}),
    "delta": frozenset({"provider", "type", "reference", "correction", "contracted_beads", "nbeads"}),
}
_POTENTIAL_SPEC_FIELDS = _PHYSICAL_SPEC_FIELDS.union(*_LIFECYCLE_SPEC_FIELDS.values())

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


class _LivePotentialSpec(Potential):
    """Non-serializable wrapper for a live Potential or Python callable in serial JobSpecs."""

    def __init__(self, potential, *, runtime_id=None):
        inner = potential.potential if isinstance(potential, _LivePotentialSpec) else potential
        self.potential = inner
        self.metadata = dict(getattr(inner, "metadata", {}) or {})
        self._runtime_id = runtime_id or ("runtime:" + uuid.uuid4().hex)
        target = getattr(inner, "obj", inner)
        module = getattr(target, "__module__", type(target).__module__)
        qualname = getattr(target, "__qualname__", type(target).__qualname__)
        self._description = f"{module}:{qualname}"

    def evaluate(self, x):
        return self.potential.evaluate(x)

    def close(self):
        # The caller owns the live Potential's lifetime; workflows borrow it.
        pass

    def get(self, key, default=None):
        if key == "provider":
            return self.metadata.get("provider", _LIVE_POTENTIAL_PROVIDER)
        if key == "device":
            dev = getattr(self.potential, "device", None)
            if dev is not None:
                return str(dev)
            exec_dev = self.metadata.get("execution_device")
            if isinstance(exec_dev, str) and (exec_dev == "cpu" or exec_dev.startswith("cuda")):
                return exec_dev
            return default
        return default

    def __contains__(self, key):
        return False

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        raise TypeError(
            "Live in-memory Potential objects cannot be serialized across process/MPI workers; "
            "use an importable factory or [potential] table"
        )

    def to_dict(self):
        return {
            "provider": _LIVE_POTENTIAL_PROVIDER,
            "non_serializable": True,
            "target": self._description,
            "runtime_id": self._runtime_id,
        }

    def __getattr__(self, name):
        return getattr(self.potential, name)


def _is_live_potential(obj):
    """Return True for a live Potential instance or Python callable (not a mapping or class)."""
    if isinstance(obj, (Mapping, type)):
        return False
    return callable(getattr(obj, "evaluate", None)) or callable(obj)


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
    if isinstance(potential, _LivePotentialSpec):
        potential = potential.potential
    if isinstance(potential, type):
        raise TypeError(
            f"Expected a Potential instance or callable fn(q), got class {potential.__name__!r}"
        )
    needs_periodic_wrap = False
    if (cell is not None or pbc is not None) and callable(getattr(potential, "evaluate", None)):
        val_cell, val_pbc = validate_cell_pbc(cell, pbc)
        if bool(val_pbc.any()) and not isinstance(potential, PythonPotential) and not (
            type(potential) is FreePotential and "evaluate" not in potential.__dict__
        ):
            meta = getattr(potential, "metadata", {}) or {}
            cfg_cell = getattr(potential, "cell", None)
            cfg_pbc = getattr(potential, "pbc", None)
            if not (
                meta.get("supports_pbc") is True
                or (
                    cfg_cell is not None
                    and cfg_pbc is not None
                    and np.array_equal(cfg_cell, val_cell)
                    and np.array_equal(cfg_pbc, val_pbc)
                )
            ):
                needs_periodic_wrap = True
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


def _potential_spec_fields(kind):
    """One input schema for nested providers; model-specific params stay opaque."""
    return _LIFECYCLE_SPEC_FIELDS.get(kind, _PHYSICAL_SPEC_FIELDS)


def energy_convention_identity(config):
    """Identify the ASE energy convention without constructing a calculator.

    All named ASE-backed adapters now request force-consistent free energy.
    Conservatively distinguish every such run from older default-energy runs,
    even if a particular calculator returns the same value for both. Opaque
    Python factories remain responsible for declaring their own provenance.
    """
    potential = config.get("potential", {})
    if config.get("resume") and (
        isinstance(potential, _LivePotentialSpec)
        or (isinstance(potential, dict) and potential.get("provider") == _LIVE_POTENTIAL_PROVIDER)
    ):
        from ..input_schema import InputError

        raise InputError(
            "Checkpoint resume is unsupported for non-serializable live Potential instances "
            "or Python callables; use an importable factory or [potential] table for resumable runs"
        )
    if isinstance(potential, _LivePotentialSpec):
        if potential.metadata.get("provider") in ("ase", "mace", "nequip", "fairchem"):
            return "ase-force-consistent-v1"
        return None
    if isinstance(potential, dict) and potential.get(
        "provider", potential.get("type")
    ) in ("ase", "mace", "nequip", "fairchem"):
        return "ase-force-consistent-v1"
    if config.get("task") == "network":
        # Resolved networks store effective PES specifications in path jobs;
        # arbitrary plugin parameters are not potential declarations.
        for job in config.get("network", {}).get("jobs", []):
            if energy_convention_identity(job["config"]) is not None:
                return "ase-force-consistent-v1"
    return None


def validate_periodic_spec(config, system=None, *, _nested=False):
    """Reject statically incompatible cell/provider choices without loading PESs.

    A Python factory's declared capability still needs provider construction;
    this preflight never imports factories, opens sockets, or loads model data.
    """
    if not isinstance(config, dict):
        if isinstance(config, _LivePotentialSpec) and system is not None:
            get = system.get if isinstance(system, dict) else lambda key, default=None: getattr(system, key, default)
            cell, pbc = validate_cell_pbc(get("cell"), get("pbc"))
            _validate_live_periodic(config.potential, cell, pbc)
        return
    get = system.get if isinstance(system, dict) else lambda key, default=None: getattr(system, key, default)
    _, pbc = validate_cell_pbc(get("cell"), get("pbc"))
    periodic = bool(pbc.any())
    kind = config.get("provider", config.get("type", "builtin"))
    if kind == _LIVE_POTENTIAL_PROVIDER:
        raise PotentialError(
            "Non-serializable live Potential/callable specifications cannot be reconstructed "
            "or resumed from saved JSON; use an importable factory or [potential] table"
        )
    if "batch_independent" in config:
        if kind != "torch":
            raise PotentialError(
                "potential.batch_independent is supported only for provider='torch'"
            )
        if not isinstance(config["batch_independent"], (bool, np.bool_)):
            raise PotentialError("Torch batch_independent must be a boolean")
    if any(key in config for key in ("k", "center")):
        is_harmonic = kind == "harmonic" or (
            kind == "builtin" and config.get("name", config.get("model", "harmonic")) == "harmonic"
        )
        if not is_harmonic:
            raise PotentialError(
                "potential.k and potential.center are supported only for harmonic potentials"
            )
    if kind == "python" and "batched" in config:
        batched = config["batched"]
        if not (isinstance(batched, (bool, np.bool_)) or batched == "auto"):
            raise PotentialError("python batched must be a boolean or 'auto'")
    if "finite_diff_step" in config:
        if kind != "python":
            raise PotentialError(
                "potential.finite_diff_step is supported only for provider='python'"
            )
        try:
            _parse_finite_diff_step(config["finite_diff_step"])
        except ValueError as error:
            raise PotentialError(str(error)) from error
    if "trajectory_batch_safe" in config:
        if kind not in ("ase", "mace", "nequip", "fairchem"):
            raise PotentialError(
                "potential.trajectory_batch_safe is an explicit ASE-calculator contract; "
                "other providers must declare their capabilities in provider metadata"
            )
        if not isinstance(config["trajectory_batch_safe"], (bool, np.bool_)):
            raise PotentialError("potential.trajectory_batch_safe must be a boolean")
    if _nested or kind in _LIFECYCLE_SPEC_FIELDS:
        unknown = set(config) - _potential_spec_fields(kind)
        if unknown:
            raise PotentialError(f"Unknown {kind} potential fields: {', '.join(sorted(map(str, unknown)))}")
    if kind in ("committee", "delta"):
        children = config.get("members") if kind == "committee" else [config.get("reference"), config.get("correction")]
        if not isinstance(children, (list, tuple)) or len(children) < 2 or any(not isinstance(child, dict) for child in children):
            raise PotentialError(f"{kind} requires complete nested potential specifications")
        for child in children:
            validate_periodic_spec(child, system, _nested=True)
    if kind in ("cabi", "native") and config.get("abi_version") is not None:
        version = config["abi_version"]
        if isinstance(version, (bool, np.bool_)) or not isinstance(version, (int, np.integer)) or version not in (1, 2):
            raise PotentialError("C ABI abi_version must be 1 or 2")
    if kind == "torch":
        if not isinstance(config.get("periodic", False), (bool, np.bool_)):
            raise PotentialError("Torch periodic must be a boolean")
        if config.get("virial", "auto") not in ("auto", "autograd", "provided", "none"):
            raise PotentialError("Torch virial must be auto, autograd, provided, or none")
    if "max_batch_frames" in config and kind not in _BATCHED_ML_PROVIDERS:
        raise PotentialError(
            "potential.max_batch_frames is supported only for batched ML providers"
        )
    if kind in _BATCHED_ML_PROVIDERS:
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
        if max_batch_frames is not None and not (
            isinstance(max_batch_frames, str) and max_batch_frames == "auto"
        ) and (
            isinstance(max_batch_frames, (bool, np.bool_))
            or not isinstance(max_batch_frames, (int, np.integer))
            or int(max_batch_frames) < 1
        ):
            raise PotentialError(
                "batched ML max_batch_frames must be a positive integer or 'auto'"
            )
    if periodic and kind in ("rpmdrate", "f2py", "diabatic_python", "pyscf"):
        raise PotentialError(
            f"Provider {kind!r} has no periodic cell/PBC contract"
        )
    if periodic and kind in ("cabi", "native") and config.get("abi_version") == 1:
        raise PotentialError("C ABI v1 is nonperiodic; use a cell-aware C ABI v2 library")
    if periodic and kind == "torch" and config.get("periodic") is not True:
        raise PotentialError("Periodic Torch models require potential.periodic=true and a cell/PBC contract")
    if kind == "jax-dlpack":
        if not any(config.get(key) is not None for key in ("model", "factory", "function")):
            raise PotentialError(
                "jax-dlpack requires potential.model, potential.factory, or potential.function"
            )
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
                _normalize_device_request(config["device"])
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
        if (chunk is not None and (isinstance(chunk, (bool, np.bool_))
                                   or not isinstance(chunk, (int, np.integer)) or chunk < 1)):
            raise PotentialError("jax-dlpack max_frames_per_call must be a positive integer")
        if config.get("units") is not None and (
            config.get("position_unit") is not None or config.get("energy_unit") is not None
        ):
            raise PotentialError("Specify either potential.units or position_unit/energy_unit, not both")
        units = config.get("units")
        if units is None and (
            config.get("position_unit") is not None or config.get("energy_unit") is not None
        ):
            units = {
                "positions": config.get("position_unit", "bohr"),
                "energy": config.get("energy_unit", "hartree"),
            }
        try:
            unit_factors(units)
        except (ValueError, TypeError, AttributeError) as error:
            raise PotentialError(str(error)) from error
    if kind == "jaxpip":
        if periodic:
            raise PotentialError("JaxPIP production binding is nonperiodic")
        if not (config.get("model_directory") or config.get("basis")):
            raise PotentialError("JaxPIP requires potential.basis or potential.model_directory")
        if not (config.get("model") or config.get("checkpoint")
                or config.get("model_directory")):
            raise PotentialError("JaxPIP requires potential.model/checkpoint or model_directory")
        if config.get("kind", "linear") not in ("linear", "nn"):
            raise PotentialError("JaxPIP kind must be linear or nn")
        if not isinstance(config.get("allow_unvalidated", False), (bool, np.bool_)):
            raise PotentialError("JaxPIP allow_unvalidated must be boolean")
        chunk = config.get("max_frames_per_call")
        if (chunk is not None and (isinstance(chunk, (bool, np.bool_))
                                   or not isinstance(chunk, (int, np.integer)) or chunk < 1)):
            raise PotentialError("JaxPIP max_frames_per_call must be a positive integer")
    if periodic and kind in ("deepmd", "deepmd-batched") and not pbc.all():
        raise PotentialError("DeePMD requires all or no periodic axes; partial PBC is unsupported")
    if periodic and kind == "openmm" and not pbc.all():
        raise PotentialError("OpenMM requires all or no periodic axes; partial PBC is unsupported")
    if kind in ("openmm", "lammps") and "units" in config:
        raise PotentialError(f"{kind} reads fixed engine units; potential.units is unsupported")
    if kind in ("builtin", "free", "harmonic", "morse_pair", "double_well", "periodic_cosine"):
        model = config.get("name", config.get("model", kind if kind != "builtin" else "harmonic"))
        if periodic and model not in ("free", "periodic_cosine"):
            raise PotentialError(f"Builtin {model!r} is nonperiodic; periodic cells require a cell-aware PES")
        if model == "periodic_cosine" and not periodic:
            raise PotentialError("periodic_cosine requires a periodic cell")
        try:
            _resolve_builtin_params(model, config)
        except ValueError as error:
            raise PotentialError(str(error)) from error


def make_potential(config, system=None):
    """Construct and bind a provider with an explicit fixed-cell contract.

    Python plugins may use provider-unit ``evaluate(q, *, cell, pbc)`` with
    ``metadata['periodic']=True``, or a canonical-AU ``bind_system(system)``
    callback with ``metadata['supports_pbc']=True``. Builtin periodic models,
    ASE and i-PI preserve their own validated cell-aware interfaces.
    """
    validate_periodic_spec(config, system)
    provider = _make_potential(config, system)
    try:
        if isinstance(config, dict) and "trajectory_batch_safe" in config:
            provider._declare_trajectory_batch_safe(config["trajectory_batch_safe"])
        bind = getattr(provider, "bind_system", None)
        if callable(bind) and system is not None:
            bind(system)
    except BaseException:
        if provider is not config and callable(getattr(provider, "close", None)):
            provider.close()
        raise
    return provider


def _make_potential(config, system=None):
    """Create one process-local provider from a serializable specification.

    An already constructed provider/callable is accepted for serial Python jobs.
    MPI/process workers should use importable factories or a native manifest.
    """
    def get(key, default=None):
        return (
            system.get(key, default)
            if isinstance(system, dict)
            else getattr(system, key, default)
        )

    cell, pbc = validate_cell_pbc(get("cell"), get("pbc"))
    periodic = bool(pbc.any())
    if isinstance(config, _LivePotentialSpec):
        _validate_live_periodic(config.potential, cell, pbc)
        inner = config.potential
        if hasattr(inner, "evaluate") and periodic and not isinstance(inner, PythonPotential) and not (
            type(inner) is FreePotential and "evaluate" not in inner.__dict__
        ):
            metadata = getattr(inner, "metadata", {}) or {}
            cfg_cell = getattr(inner, "cell", None)
            cfg_pbc = getattr(inner, "pbc", None)
            if not (metadata.get("supports_pbc") is True or (cfg_cell is not None and cfg_pbc is not None)):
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
    if not isinstance(config, dict):
        raise ValueError("potential must be a provider, callable, or mapping")
    spec = dict(config)
    kind = spec.get("provider", spec.get("type", "builtin"))
    params = dict(spec.get("params", {}))

    if kind in ("committee", "delta"):
        from .lifecycle import CommitteePotential, DeltaLearningPotential, _close_all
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
            split = combined.split(spec["nbeads"], spec["contracted_beads"])
            # The factory owns children while the generic SplitPotential API
            # deliberately borrows them. Transfer close ownership explicitly.
            split.close = combined.close
            return split
        except BaseException:
            try:
                _close_all(providers)
            except BaseException:
                # Preserve the construction failure while still attempting
                # every provider's cleanup, including after a failed close.
                pass
            raise

    if kind in ("builtin", "free", "harmonic", "morse_pair", "double_well", "periodic_cosine"):
        model = spec.get(
            "name", spec.get("model", kind if kind != "builtin" else "harmonic")
        )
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
    if kind == "native_periodic":
        from ..native_ensemble import NativePeriodicPES
        if params:
            raise ValueError("native_periodic input does not accept opaque context parameters")
        return NativePeriodicPES(spec["library"], spec.get("function", "evaluate"), len(get("masses")))
    if kind == "diabatic_python":
        from .diabatic import DiabaticPythonPotential

        obj = import_object(spec["factory"])(**params) if "factory" in spec else import_object(spec["function"])
        return DiabaticPythonPotential(obj, units=spec.get("units"), derivative=spec.get("derivative", "gradient"))
    if kind == "python":
        if "factory" in spec:
            obj = import_object(spec["factory"])(**params)
        elif "function" in spec:
            obj = import_object(spec["function"])
        else:
            raise ValueError("Python PES requires factory or function")
        try:
            return PythonPotential(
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
            # A constructed model may own a socket, accelerator or calculator.
            # Constructor-level contract errors happen before make_potential's
            # binding cleanup, so release factory-owned providers here too.
            if "factory" in spec and callable(getattr(obj, "close", None)):
                obj.close()
            raise
    if kind in ("rpmdrate", "f2py"):
        return RPMDratePotential(
            spec.get("module", spec.get("library")),
            function=spec.get("function", "get_potential"),
            initializer=spec.get("initializer", "initialize_potential"),
            with_dimensions=spec.get("with_dimensions", False),
            kwargs=params,
            initializer_kwargs=spec.get("initializer_params"),
            units=spec.get("units"),
        )
    if kind in ("cabi", "native"):
        return CABIPotential(
            spec["library"], config=params, system=system, manifest=spec.get("manifest"),
            abi_version=spec.get("abi_version"),
        )
    if kind == "ase":
        from .optional import ASEPotential

        return ASEPotential(
            get("symbols"), import_object(spec["factory"])(**params), cell=cell, pbc=pbc
        )
    if kind == "openmm":
        from .openmm import OpenMMPotential

        return OpenMMPotential(
            spec.get("model"), get("symbols"), factory=spec.get("factory"),
            device=spec.get("device", "cpu"), cell=cell, pbc=pbc, **params,
        )
    if kind == "lammps":
        from .lammps import LAMMPSPotential

        return LAMMPSPotential(
            get("symbols"), spec.get("model"), factory=spec.get("factory"),
            device=spec.get("device", "cpu"), cell=cell, pbc=pbc, **params,
        )
    if kind == "torch":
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
            cell=cell, pbc=pbc, periodic=spec.get("periodic", False),
            virial=spec.get("virial", "auto"),
            batch_independent=spec.get("batch_independent"),
        )
    if kind == "jax-dlpack":
        return JAXDLPackPotential.from_spec(spec, system=system)
    if kind == "jaxpip":
        return JaxPIPPotential.from_spec(spec, system=system)
    if kind in ("mace", "nequip", "deepmd", "fairchem", "tblite", "xtb", "pyscf") or kind in _BATCHED_ML_PROVIDERS:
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
            kind, symbols=get("symbols"), model=spec.get("model"),
            device=spec.get("device", "cpu"), params=params, cell=cell, pbc=pbc,
            charge=get("charge", 0), multiplicity=get("multiplicity", 1),
        )
    if kind in ("ipi", "socket"):
        from .socket import IPIPotential

        if "cell" in params or "pbc" in params:
            raise ValueError("i-PI cell/PBC are supplied by System, not potential.params")
        return IPIPotential(**params, cell=cell, pbc=pbc)
    raise ValueError(f"unknown PES provider {kind!r}")


def from_ase(
    atoms=None,
    calculator=None,
    *,
    symbols=None,
    cell=None,
    pbc=None,
    trajectory_batch_safe=None,
):
    """Construct an :class:`ASEPotential` from ASE ``Atoms`` or ``(calculator, symbols=...)``.

    Supports both:
    - ``from_ase(atoms, calculator=None)``: reads symbols, cell (angstrom -> bohr)
      and PBC via :meth:`System.from_ase`, using ``calculator`` or ``atoms.calc``.
    - ``from_ase(calculator, symbols=[...], cell=..., pbc=...)`` or
      ``from_ase(calculator=calc, symbols=[...], cell=..., pbc=...)``: constructs
      an :class:`ASEPotential` directly from chemical symbols and a calculator.
    """
    from ..system import System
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
    "Potential",
    "PotentialError",
    "BackendUnavailableError",
    "evaluate_checked",
    "validate_result",
    "check_potential",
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
    from . import batched_ml

    if name in batched_ml.__all__:
        value = getattr(batched_ml, name)
        globals()[name] = value
        return value
    raise AttributeError(name)
