"""Strict input resolution for model and molecular nonadiabatic trajectories.

This task chooses a fixed diabatic model and an explicit nonequilibrium
initial ensemble.  ``point`` repeats the supplied nuclear phase point on every
bead.  ``harmonic_ring`` samples an independent harmonic reference Hamiltonian
only in the listed Cartesian coordinates, with all other initial q and p zero.
Neither choice samples the coupled electronic/nuclear thermal distribution.

Model parameters, positions, momenta and harmonic-reference arrays use atomic
units without mass weighting.  Temperature, beta, time and atom masses also
accept the package's explicit quantity syntax.  Resolution is read-only: no
files, trajectory states, random draws or native libraries are created here.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .constants import KB_AU
from .dynamics import normalize_integrator
from .potentials.nonadiabatic_models import (
    TullyModelOne, TullyModelTwo, TullyModelThree,
    LinearVibronicCoupling, DiscreteSpinBoson,
)
from .system import System
from .potentials.nah2_leps import NaH2LEPS5G
from .nonadiabatic_registry import METHODS
from .iesh import NewnsAndersonModel
from .units import parse_quantity


_ROOT = set("schema_version task method beta temperature beads seed model system "
            "initial ensemble dynamics parallel output native description".split())
_MODELS = {
    "newns_anderson": (NewnsAndersonModel,
                       {"nband", "band_min", "band_max", "chemical_potential", "discretization",
                        "level_energy", "level_slope", "hybridization", "hybridization_slope",
                        "bare_force_constant", "center", "coordinate", "natoms"}),
    "nah2_leps_5g_1992": (NaH2LEPS5G, {"symbols"}),
    "tully1": (TullyModelOne, {"a", "b", "c", "d", "natoms", "coordinate"}),
    "tully2": (TullyModelTwo, {"a", "b", "c", "d", "e0", "natoms", "coordinate"}),
    "tully3": (TullyModelThree, {"a", "b", "c", "natoms", "coordinate"}),
    "lvc": (LinearVibronicCoupling,
            {"h0", "linear", "harmonic", "reference", "coordinates", "natoms"}),
    "spin_boson": (DiscreteSpinBoson,
                   {"frequencies", "couplings", "masses", "bias", "tunnelling",
                    "coordinates", "natoms", "reference"}),
}
_RPSH = set("electronic_substeps rescaling frustrated_hops gap_tolerance "
            "decoherence decoherence_constant".split())
_MISSING = object()
_MAPPING = {"nrpmd", "sm-nrpmd"}
_ADVANCED_SH = {"rpsh-ca", "rpsh-ba", "rpsh-dm", "soc-rpsh"}


def _boolean(value, name):
    if not isinstance(value, (bool, np.bool_)):
        raise _error(f"{name} must be boolean")
    return bool(value)


def _error(message):
    # JobSpec imports this resolver at dispatch time.  Keep this dependency
    # local so importing either module first cannot create an import cycle.
    from .input import InputError
    return InputError(message)


def _table(value, name, allowed):
    if not isinstance(value, Mapping):
        raise _error(f"{name} must be a table")
    unknown = set(value) - allowed
    if unknown:
        raise _error(f"Unknown {name} fields: {', '.join(sorted(map(str, unknown)))}")
    return dict(value)


def _integer(value, name, minimum=1):
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer)) or value < minimum):
        raise _error(f"{name} must be an integer >= {minimum}")
    return int(value)


def _no_booleans(value, name):
    """Reject bools before heterogeneous Python arrays can coerce them to 0/1."""
    if isinstance(value, (bool, np.bool_)):
        raise _error(f"{name} must contain numerical values, not booleans")
    if isinstance(value, Mapping):
        for item in value.values():
            _no_booleans(item, name)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _no_booleans(item, name)
    elif isinstance(value, np.ndarray):
        if value.dtype.kind == "b":
            raise _error(f"{name} must contain numerical values, not booleans")
        if value.dtype.kind == "O":
            for item in value.flat:
                _no_booleans(item, name)


def _real_array(value, name, shape=None, positive=False):
    _no_booleans(value, name)
    try:
        raw = np.asarray(value)
        if raw.dtype.kind not in "fiu" or shape is not None and raw.shape != shape:
            raise ValueError
        with np.errstate(over="ignore", invalid="ignore"):
            result = np.array(raw, dtype=float, copy=True)
        if not np.isfinite(result).all() or positive and np.any(result <= 0):
            raise ValueError
    except (TypeError, ValueError, OverflowError) as exc:
        qualifier = "positive finite" if positive else "finite real"
        expected = "" if shape is None else f" with shape {shape}"
        raise _error(f"{name} must be a {qualifier} numeric array{expected}") from exc
    return result


def _quantity(value, name, dimension):
    _no_booleans(value, name)
    try:
        result = float(parse_quantity(value, dimension))
    except (TypeError, ValueError, OverflowError) as exc:
        raise _error(f"{name}: {exc}") from exc
    if not np.isfinite(result) or result <= 0:
        raise _error(f"{name} must be positive and finite")
    return result


def _choice(value, name, allowed):
    if not isinstance(value, str) or value not in allowed:
        raise _error(f"{name} must be one of {', '.join(sorted(allowed))}")
    return value


def _native(value, name):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None or isinstance(value, str) and value == "required":
        return value
    raise _error(f"{name} must be a boolean, None or 'required'")


def _complex_array(value, name):
    """TOML can encode complex model parameters as {real=..., imag=...}."""
    if not isinstance(value, Mapping):
        return value
    if set(value) != {"real", "imag"}:
        raise _error(f"{name} complex encoding must contain exactly real and imag")
    real = _real_array(value["real"], name + ".real")
    imag = _real_array(value["imag"], name + ".imag", shape=real.shape)
    return real + 1j * imag if np.any(imag != 0) else real


_DIABATIC_PYTHON_FIELDS = frozenset((
    "factory", "function", "params", "units", "derivative", "batched",
    "trajectory_batch_safe", "natoms", "nstates", "coordinates",
))


def _diabatic_python_model(raw, base_directory, system_spec):
    from .io import file_sha256, jsonable, split_plugin_reference
    from .nonadiabatic import validate_diabatic_result
    from .nonadiabatic_registry import _diabatic_python_from_dict
    from .potentials.base import PotentialError

    if not isinstance(raw, Mapping):
        raise _error("model must be a table")
    # Accept either nested model={name="diabatic_python", params={factory=...}}
    # or flat model={name|provider="diabatic_python", factory=..., params={...}}.
    if "factory" in raw or "function" in raw:
        allowed_outer = {"name", "provider"} | _DIABATIC_PYTHON_FIELDS
        spec = _table(raw, "model", allowed_outer)
        cfg = {k: spec[k] for k in spec if k not in ("name", "provider")}
    else:
        spec = _table(raw, "model", {"name", "provider", "params"})
        cfg = _table(spec.get("params", {}), "model.params", _DIABATIC_PYTHON_FIELDS)
    if ("factory" in cfg) == ("function" in cfg):
        raise _error("diabatic_python model requires exactly one of factory or function")
    key = "factory" if "factory" in cfg else "function"
    target = cfg[key]
    if not isinstance(target, str):
        raise _error(f"diabatic_python {key} must be module:callable or file.py:callable")
    module, sep, attr = split_plugin_reference(target)
    if sep != ":" or not module.strip() or not attr.strip():
        raise _error(f"diabatic_python {key} must be module:callable or file.py:callable")
    file_hash = None
    if module.lower().endswith(".py"):
        path = Path(module).expanduser()
        path = (Path(base_directory) / path).resolve() if not path.is_absolute() else path.resolve()
        if not path.is_file():
            raise _error(f"diabatic_python {key} file does not exist: {path}")
        target = f"{path}:{attr}"
        file_hash = file_sha256(path)
    factory_params = cfg.get("params", {})
    if not isinstance(factory_params, Mapping):
        raise _error("diabatic_python params must be a table")
    if key == "function" and factory_params:
        raise _error("diabatic_python params require factory, not function")
    units = cfg.get("units")
    if units is not None and not isinstance(units, Mapping):
        raise _error("diabatic_python units must be a table")
    derivative = _choice(cfg.get("derivative", "gradient"), "model.derivative", {"gradient", "force"})
    batched = cfg.get("batched", "auto")
    if batched not in ("auto", True, False) or (isinstance(batched, (int, np.integer)) and not isinstance(batched, (bool, np.bool_))):
        raise _error("diabatic_python batched must be 'auto', true, or false")
    if isinstance(batched, np.bool_):
        batched = bool(batched)
    tbs = cfg.get("trajectory_batch_safe")
    if tbs is not None:
        tbs = _boolean(tbs, "diabatic_python.trajectory_batch_safe")
    natoms = _integer(cfg["natoms"], "diabatic_python.natoms") if "natoms" in cfg else None
    nstates = _integer(cfg["nstates"], "diabatic_python.nstates") if "nstates" in cfg else None
    identity = {
        "schema": "pyrpmd.diabatic_python_model",
        "version": 1,
        "model": "diabatic_python",
        "provider": "diabatic_python",
        key: target,
        "params": jsonable(dict(factory_params)),
        "units": None if units is None else jsonable(dict(units)),
        "derivative": derivative,
        "batched": batched,
        "trajectory_batch_safe": tbs,
    }
    if file_hash is not None:
        identity["factory_sha256"] = file_hash
    if natoms is not None:
        identity["natoms"] = natoms
    if nstates is not None:
        identity["nstates"] = nstates
    try:
        pot = _diabatic_python_from_dict(identity)
    except (ImportError, AttributeError, TypeError, ValueError, OverflowError, PotentialError) as exc:
        raise _error(f"diabatic_python model: {exc}") from exc
    try:
        if not hasattr(pot, "natoms"):
            inferred = None
            if isinstance(system_spec, Mapping):
                if "masses" in system_spec and isinstance(system_spec["masses"], (list, tuple, np.ndarray)):
                    inferred = len(system_spec["masses"])
                elif "positions" in system_spec and isinstance(system_spec["positions"], (list, tuple, np.ndarray)):
                    inferred = len(system_spec["positions"])
            if not inferred or inferred < 1:
                raise _error("diabatic_python model requires natoms or system.masses")
            pot.natoms = int(inferred)
        elif natoms is not None and pot.natoms != natoms:
            raise _error("diabatic_python natoms disagrees with model")
        if "coordinates" in cfg:
            coords_raw = cfg["coordinates"]
            _no_booleans(coords_raw, "diabatic_python.coordinates")
            coords_arr = np.asarray(coords_raw)
            if (coords_arr.ndim != 1 or coords_arr.dtype.kind not in "iu"
                    or np.any(coords_arr < 0) or np.any(coords_arr >= 3 * pot.natoms)
                    or len(np.unique(coords_arr)) != len(coords_arr)):
                raise _error("diabatic_python.coordinates must be distinct integers in [0, 3*natoms)")
            pot.coordinates = tuple(int(c) for c in coords_arr)
        elif not hasattr(pot, "coordinates"):
            pot.coordinates = tuple(range(3 * pot.natoms))
        if not hasattr(pot, "nstates"):
            probe_q = np.zeros((1, pot.natoms, 3), dtype=float)
            if pot.natoms > 1:
                probe_q[0, :, 0] = np.arange(pot.natoms, dtype=float) * 2.0
            if isinstance(system_spec, Mapping) and "positions" in system_spec:
                try:
                    pos = np.asarray(system_spec["positions"], dtype=float)
                    if pos.shape == (pot.natoms, 3) and np.isfinite(pos).all():
                        factor = 1.0
                        if "unit" in system_spec and system_spec["unit"] in ("bohr", "angstrom"):
                            factor = parse_quantity("1 " + system_spec["unit"], "length")
                        probe_q = (pos * factor)[None]
                except Exception:
                    pass
            res = validate_diabatic_result(pot.evaluate(probe_q), probe_q.shape)
            pot.nstates = int(res.matrix.shape[1])
        pot._identity["natoms"] = int(pot.natoms)
        pot._identity["nstates"] = int(pot.nstates)
        pot._identity["coordinates"] = list(pot.coordinates)
        return pot
    except BaseException:
        pot.close()
        raise


def _model(raw, *, base_directory=".", system_spec=None):
    if isinstance(raw, Mapping) and (
            raw.get("name") == "diabatic_python" or raw.get("provider") == "diabatic_python"):
        return _diabatic_python_model(raw, base_directory, system_spec)
    spec = _table(raw, "model", {"name", "params"})
    name = _choice(spec.get("name"), "model.name", _MODELS)
    factory, allowed = _MODELS[name]
    params = _table(spec.get("params", {}), "model.params", allowed)
    _no_booleans(params, "model.params")
    complex_fields = ("h0", "linear") if name == "lvc" else ("tunnelling",) if name == "spin_boson" else ()
    for key in complex_fields:
        if key in params:
            params[key] = _complex_array(params[key], "model.params." + key)
    try:
        return factory(**params)
    except (TypeError, ValueError, OverflowError) as exc:
        raise _error(f"model.params ({name}): {exc}") from exc


def _masses(raw, model):
    if raw is _MISSING:
        if isinstance(model, NaH2LEPS5G):
            from .system import _masses_for_symbols
            return _masses_for_symbols(model.symbols)
        if isinstance(model, DiscreteSpinBoson):
            return np.array(model.nuclear_masses, copy=True)
        raise _error("system.masses is required, with one positive atom mass per model atom")
    if (not isinstance(raw, (list, tuple, np.ndarray))
            or isinstance(raw, np.ndarray) and raw.ndim != 1
            or len(raw) != model.natoms):
        raise _error(f"system.masses must contain {model.natoms} atom masses")
    result = np.array([_quantity(value, f"system.masses[{i}]", "mass")
                       for i, value in enumerate(raw)])
    if (isinstance(model, DiscreteSpinBoson)
            and not np.allclose(result, model.nuclear_masses, rtol=1e-12, atol=0)):
        raise _error("system.masses must match the spin_boson nuclear_masses; "
                     "its force constants already contain the model mode masses")
    return result


def _coordinates(value, count, natoms):
    _no_booleans(value, "initial.coordinates")
    try:
        raw = np.asarray(value)
        if (raw.shape != (count,) or raw.dtype.kind not in "iu"
                or np.any(raw < 0) or np.any(raw >= 3*natoms)
                or len(np.unique(raw)) != count):
            raise ValueError
    except (TypeError, ValueError, OverflowError) as exc:
        raise _error("initial.coordinates must be distinct integer Cartesian indices "
                     "in [0, 3*natoms), one per frequency") from exc
    return [int(index) for index in raw]


def _initial(raw, method, model, system_spec, *, nelectrons=None):
    electronic_key = "initial_state" if method in _MAPPING else "active_surface"
    if method in {"iesh", "rp-iesh"}:
        electronic_key = "occupied"
    common = {"kind", electronic_key}
    if not isinstance(raw, Mapping):
        raise _error("initial must be a table")
    kind = _choice(raw.get("kind", "point"), "initial.kind", {"point", "harmonic_ring"})
    fields = {"momenta"} if kind == "point" else {
        "frequencies", "coordinates", "centers", "centroid_momenta"}
    spec = _table(raw, "initial", common | fields)
    if method in {"iesh", "rp-iesh"}:
        electronic = spec.get("occupied", list(range(nelectrons)))
        _no_booleans(electronic, "initial.occupied")
        try:
            value = np.asarray(electronic)
            if (value.shape != (nelectrons,) or value.dtype.kind not in "iu"
                    or np.any(value < 0) or np.any(value >= model.nstates)
                    or len(np.unique(value)) != nelectrons):
                raise ValueError
        except (TypeError, ValueError, OverflowError) as exc:
            raise _error("initial.occupied must contain dynamics.nelectrons distinct integer "
                         "adiabatic orbital indices in [0, model.nstates)") from exc
        electronic = value.astype(int).tolist()
    else:
        electronic = _integer(spec.get(electronic_key, 0), f"initial.{electronic_key}", 0)
        if electronic >= model.nstates:
            raise _error(f"initial.{electronic_key} must be < model.nstates ({model.nstates})")
    initial = {"kind": kind, electronic_key: electronic}
    shape = (model.natoms, 3)
    if kind == "point":
        geometry = _real_array(system_spec.get("positions", np.zeros(shape)),
                               "system.positions", shape)
        initial["momenta"] = _real_array(spec.get("momenta", np.zeros(shape)),
                                          "initial.momenta", shape).tolist()
        warning = ("point initialization repeats one nuclear phase point on every bead; "
                   "it is not a thermal nuclear ensemble")
    else:
        if "frequencies" not in spec:
            raise _error("initial.frequencies is required for harmonic_ring")
        frequencies = _real_array(spec["frequencies"], "initial.frequencies", positive=True)
        if frequencies.ndim != 1 or not len(frequencies):
            raise _error("initial.frequencies must be a nonempty vector of positive angular frequencies")
        count = len(frequencies)
        indices = _coordinates(spec.get("coordinates", model.coordinates), count, model.natoms)
        centers = _real_array(spec.get("centers", np.zeros(count)), "initial.centers", (count,))
        momenta = _real_array(spec.get("centroid_momenta", np.zeros(count)),
                              "initial.centroid_momenta", (count,))
        geometry = np.zeros(shape)
        geometry.reshape(-1)[indices] = centers
        if "positions" in system_spec:
            supplied = _real_array(system_spec["positions"], "system.positions", shape)
            if not np.array_equal(supplied, geometry):
                raise _error("system.positions must equal the harmonic_ring centers in initial.coordinates "
                             "and zero elsewhere; omit positions to derive this reference geometry")
        initial.update(frequencies=frequencies.tolist(), coordinates=indices,
                       centers=centers.tolist(), centroid_momenta=momenta.tolist())
        warning = ("harmonic_ring samples a finite-bead harmonic reference distribution in initial.coordinates, "
                   "with other initial q/p zero; it is not the coupled electronic/nuclear thermal distribution. "
                   "centroid_momenta shifts the thermal momentum mean and does not fix the realized centroid")
    return initial, geometry, warning


def _dynamics(raw, method, root):
    allowed = {"dt", "integrator", "native", "loop_backend", "block_steps"}
    if method in _MAPPING:
        allowed |= {"electronic_backend", "electronic_device"}
    if method == "rpsh" or method in _ADVANCED_SH:
        allowed |= _RPSH
    if method in _ADVANCED_SH:
        allowed |= {"dboc", "dboc_step", "geometric_force"}
    if method in {"rp-mash", "rp-mash-ba", "multistate-mash"}:
        allowed |= {"rtol", "atol", "max_step", "max_events", "gap_tolerance"}
    if method in {"iesh", "rp-iesh"}:
        allowed |= {"nelectrons", "electronic_substeps", "gap_tolerance", "max_hop_probability"}
    spec = _table(raw, "dynamics", allowed)
    native = _native(root.get("native", method not in {"rp-mash", "rp-mash-ba", "multistate-mash"}), "native")
    if "native" in spec:
        chosen = _native(spec["native"], "dynamics.native")
        if "native" in root and chosen != native:
            raise _error("native and dynamics.native conflict; supply only one or the same value")
        native = chosen
    if method in {"rp-mash", "rp-mash-ba", "multistate-mash"}:
        integrator = _choice(spec.get("integrator", "adaptive-dop853"), "dynamics.integrator", {"adaptive-dop853"})
        if native is not False:
            raise _error(f"{method} uses adaptive-dop853 event integration and requires native=false")
    else:
        try:
            integrator = normalize_integrator(spec.get("integrator", "cayley-bcb"))
        except ValueError as exc:
            raise _error(f"dynamics.integrator: {exc}") from exc
    dt = _quantity(spec.get("dt", 0.1), "dynamics.dt", "time")
    options = {
        "integrator": integrator, "native": native,
        "loop_backend": _choice(spec.get("loop_backend", "auto"), "dynamics.loop_backend", {"auto", "python"}),
        "block_steps": _integer(spec.get("block_steps", 128), "dynamics.block_steps"),
    }
    if method in _MAPPING and ({"electronic_backend", "electronic_device"} & set(spec)):
        backend = _choice(spec.get("electronic_backend", "numpy"), "dynamics.electronic_backend", {"numpy", "native", "torch"})
        device = spec.get("electronic_device", "cpu")
        import re
        if not isinstance(device,str) or re.fullmatch(r"cpu|cuda(?::[0-9]+)?",device) is None:
            raise _error("dynamics.electronic_device must be cpu or cuda[:index]")
        if backend != "torch" and device != "cpu":
            raise _error("a CUDA electronic_device requires electronic_backend='torch'")
        options.update(electronic_backend=backend,electronic_device=device)
    if method in {"rp-mash", "rp-mash-ba", "multistate-mash"}:
        options.update(rtol=_quantity(spec.get("rtol",1e-9),"dynamics.rtol",(0,0,0,0,0,0)),
                       atol=_quantity(spec.get("atol",1e-11),"dynamics.atol",(0,0,0,0,0,0)),
                       max_step=_quantity(spec.get("max_step",dt/4),"dynamics.max_step","time"),
                       max_events=_integer(spec.get("max_events",64),"dynamics.max_events"),
                       gap_tolerance=_quantity(spec.get("gap_tolerance",1e-10),"dynamics.gap_tolerance","energy"))
        if method == "rp-mash-ba" and options["rtol"] < 100.0 * np.finfo(float).eps:
            raise _error("dynamics.rtol is below DOP853's double-precision minimum; "
                         "it would be silently increased")
    if method in {"iesh", "rp-iesh"}:
        options.update(
            electronic_substeps=_integer(spec.get("electronic_substeps", 4), "dynamics.electronic_substeps"),
            gap_tolerance=_quantity(spec.get("gap_tolerance", 1e-10), "dynamics.gap_tolerance", "energy"),
            max_hop_probability=_quantity(spec.get("max_hop_probability", 1.),
                                           "dynamics.max_hop_probability", (0, 0, 0, 0, 0, 0)),
        )
        if options["max_hop_probability"] > 1.:
            raise _error("dynamics.max_hop_probability must be <= 1")
        if "nelectrons" in spec:
            options["nelectrons"] = _integer(spec["nelectrons"], "dynamics.nelectrons")
    if method == "rpsh" or method in _ADVANCED_SH:
        decoherence = _choice(spec.get("decoherence", "none"), "dynamics.decoherence", {"none", "edc"})
        if method == "rpsh-dm" and decoherence != "none":
            raise _error("RPSH-DM uses its density-matrix decoherence and requires decoherence='none'")
        advanced = method in _ADVANCED_SH
        options.update(
            electronic_substeps=_integer(spec.get("electronic_substeps", 8), "dynamics.electronic_substeps"),
            rescaling=_choice(spec.get("rescaling", "bead" if advanced else "centroid"), "dynamics.rescaling",
                              {"centroid", "bead"} if advanced else {"centroid", "ring"}),
            frustrated_hops=_choice(spec.get("frustrated_hops", "keep"), "dynamics.frustrated_hops", {"keep", "reverse"}),
            gap_tolerance=_quantity(spec.get("gap_tolerance", 1e-10), "dynamics.gap_tolerance", "energy"),
            decoherence=decoherence,
        )
        if decoherence == "edc":
            options["decoherence_constant"] = _quantity(
                spec.get("decoherence_constant", 0.1), "dynamics.decoherence_constant", "energy")
        elif "decoherence_constant" in spec:
            raise _error("dynamics.decoherence_constant requires decoherence='edc'")
        if advanced:
            options["dboc"] = _boolean(spec.get("dboc",False),"dynamics.dboc")
            options["geometric_force"] = _boolean(spec.get("geometric_force",True),"dynamics.geometric_force")
            if options["dboc"]:
                options["dboc_step"] = _quantity(spec.get("dboc_step",1e-4),"dynamics.dboc_step","length")
            elif "dboc_step" in spec:
                raise _error("dynamics.dboc_step requires dboc=true")
    return options, dt, native


def _parallel(raw):
    spec = _table(raw, "parallel", {"backend", "mode", "trajectory_workers", "threads",
                                    "threads_per_rank", "bead_workers"})
    workers = _integer(spec.get("trajectory_workers", 1), "parallel.trajectory_workers")
    default_backend = "process" if workers > 1 else "serial"
    backend = _choice(spec.get("backend", default_backend), "parallel.backend", {"serial", "process"})
    if backend == "serial" and workers != 1:
        raise _error("parallel.backend='serial' requires trajectory_workers=1; use backend='process'")
    _choice(spec.get("mode", "serial"), "parallel.mode", {"serial"})
    if _integer(spec.get("bead_workers", 1), "parallel.bead_workers") != 1:
        raise _error("nonadiabatic trajectories require parallel.bead_workers=1")
    threads = _integer(spec.get("threads_per_rank", spec.get("threads", 1)), "parallel.threads_per_rank")
    if "threads" in spec:
        alias = _integer(spec["threads"], "parallel.threads")
        if alias != threads:
            raise _error("parallel.threads and threads_per_rank conflict")
    return {"backend": backend, "mode": "serial", "trajectory_workers": workers,
            "bead_workers": 1, "threads_per_rank": threads}


def _check_reference(model, geometry, method, options):
    from .potentials.base import PotentialError

    try:
        result = model.evaluate(geometry[None])
        if method in ("sm-nrpmd", "rp-mash", "rp-mash-ba") and model.nstates != 2:
            raise ValueError(f"{method} currently requires exactly two electronic states")
        if method == "multistate-mash" and model.nstates < 2:
            raise ValueError("multistate-mash requires at least two electronic states")
        if method in _MAPPING:
            return
        if method in {"rpsh","rpsh-ba","rp-mash","rp-mash-ba","iesh","rp-iesh","multistate-mash"} and (
                np.any(np.imag(result.matrix) != 0) or np.any(np.imag(result.gradients) != 0)):
            label = method if method in {"iesh", "rp-iesh", "multistate-mash", "rp-mash-ba"} else "RPSH"
            raise ValueError(f"{label} requires a real symmetric matrix and real gradients; "
                             "choose a method supporting complex Hermitian models")
        energies = np.linalg.eigvalsh(result.matrix)[0]
        if not np.isfinite(energies).all():
            raise ValueError("RPSH reference energies are not finite")
        if np.any(np.diff(energies) <= options["gap_tolerance"]):
            raise ValueError("RPSH adiabatic states at the initial/reference geometry are degenerate "
                             "or below dynamics.gap_tolerance")
    except (ValueError, ArithmeticError, np.linalg.LinAlgError, PotentialError) as exc:
        raise _error(f"model at initial/reference geometry: {exc}") from exc


def resolve_nonadiabatic_job(raw, *, base_directory=".", input_path=None):
    """Return ``(canonical_config, System)`` for task='nonadiabatic'.

    Exactly one of positive ``beta`` (hartree^-1) and ``temperature`` (kelvin)
    is required.  ``method`` explicitly selects a registered method; ``ensemble.steps``
    is required (zero permits initialization-only output).  Defaults are one
    bead, 32 trajectories, stride 1, seed 0, dt=0.1 atomic time and block 128.

    Surface hopping/MASH ``active_surface`` is a zero-based adiabatic index.
    NRPMD/SM-NRPMD ``initial_state`` is a zero-based fixed diabatic index. The opposite key,
    unused method options and all unknown input fields are rejected.

    ``model`` becomes its complete versioned ``to_dict()`` identity.  Numeric
    arrays in the returned configuration are owned, JSON-safe lists. System
    masses are atom masses and must agree with spin-boson mode-derived masses.
    ``System.geometry`` is the point position or harmonic reference centers;
    harmonic trajectories fluctuate about this geometry. RPSH gap validation
    here tests that reference; every propagated/sample geometry is checked by
    its dynamics separately.
    """
    root = _table(raw, "top-level", _ROOT)
    if _integer(root.get("schema_version", 1), "schema_version") != 1:
        raise _error("Supported schema_version is 1")
    _choice(root.get("task"), "task", {"nonadiabatic"})
    method = _choice(root.get("method"), "method", METHODS)
    if ("beta" in root) == ("temperature" in root):
        raise _error("Specify exactly one of beta or temperature for nonadiabatic dynamics; "
                     "remove beta before applying a temperature override")
    if "beta" in root:
        beta = _quantity(root["beta"], "beta", (0, -1, 0, 0, 0, 0))
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            temperature = float(np.reciprocal(np.float64(KB_AU) * beta))
    else:
        temperature = _quantity(root["temperature"], "temperature", "temperature")
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            beta = float(np.reciprocal(np.float64(KB_AU) * temperature))
    if not np.isfinite(beta) or beta <= 0 or not np.isfinite(temperature) or temperature <= 0:
        raise _error("beta and its corresponding temperature must be representable positive finite floats")
    beads = _integer(root.get("beads", 1), "beads")
    if method in {"iesh", "multistate-mash"} and beads != 1:
        detail = ("use method='rp-iesh' for the separately identified centroid research variant"
                  if method == "iesh" else "no ring-polymer extension is implemented")
        raise _error(f"{method} currently requires beads=1; {detail}")
    seed = _integer(root.get("seed", 0), "seed", 0)
    system_spec = _table(root.get("system", {}), "system", {"masses", "positions", "symbols", "unit"})
    if "symbols" in system_spec:
        value = system_spec["symbols"]
        if (not isinstance(value,(list,tuple,np.ndarray))
                or isinstance(value, np.ndarray) and value.ndim != 1
                or any(not isinstance(x,str) for x in value)):
            raise _error("system.symbols must be a list of element symbols")
        system_spec["symbols"] = list(value)
    model_spec = copy.deepcopy(root.get("model", {}))
    if isinstance(model_spec,Mapping) and model_spec.get("name") == "nah2_leps_5g_1992" and "symbols" in system_spec:
        params = model_spec.setdefault("params",{})
        if not isinstance(params,dict):
            raise _error("model.params must be a table")
        if "symbols" in params:
            value = params["symbols"]
            if (not isinstance(value, (list, tuple, np.ndarray))
                    or isinstance(value, np.ndarray) and value.ndim != 1
                    or any(not isinstance(x, str) for x in value)):
                raise _error("model.params.symbols must be a list of element symbols")
            if list(value) != system_spec["symbols"]:
                raise _error("model.params.symbols and system.symbols disagree")
        params["symbols"] = system_spec["symbols"]
    try:
        base = Path(base_directory).expanduser().resolve()
    except (TypeError, ValueError, OSError, RuntimeError) as exc:
        raise _error(f"Invalid base_directory path: {exc}") from exc
    model = _model(model_spec, base_directory=base, system_spec=system_spec)
    try:
        if isinstance(model, NewnsAndersonModel) and method not in {"iesh", "rp-iesh"}:
            raise _error("newns_anderson requires method='iesh' or 'rp-iesh' "
                         "so its bare nuclear potential is counted once per bead")
        symbols = tuple(getattr(model,"symbols",("X",)*model.natoms))
        if "symbols" in system_spec and tuple(system_spec["symbols"]) != symbols:
            raise _error("system.symbols must match the molecular PES atom order; reduced models use X")
        if "unit" in system_spec:
            unit = _choice(system_spec["unit"],"system.unit",{"bohr","angstrom"})
            if "positions" not in system_spec:
                raise _error("system.unit requires explicit system.positions")
            system_spec["positions"] = (_real_array(system_spec["positions"],"system.positions",(model.natoms,3))
                                        *parse_quantity("1 "+unit,"length")).tolist()
        masses = _masses(system_spec.get("masses", _MISSING), model)
        if method in {"iesh", "rp-iesh"}:
            options, dt, native = _dynamics(root.get("dynamics", {}), method, root)
            options.setdefault("nelectrons", max(model.nstates // 2, 1))
            if not 1 <= options["nelectrons"] <= model.nstates:
                raise _error("dynamics.nelectrons must be in [1, model.nstates]")
            initial, geometry, warning = _initial(root.get("initial", {}), method, model, system_spec,
                                                 nelectrons=options["nelectrons"])
        else:
            initial, geometry, warning = _initial(root.get("initial", {}), method, model, system_spec)
        metadata = getattr(model, "metadata", {})
        system = System(symbols=symbols, masses=masses, geometry=geometry,
                        charge=metadata.get("charge", 0),
                        multiplicity=metadata.get("multiplicity", 1))
        ensemble = _table(root.get("ensemble", {}), "ensemble", {"trajectories", "steps", "sample_stride"})
        if "steps" not in ensemble:
            raise _error("ensemble.steps is required (a nonnegative integer)")
        ensemble = {
            "trajectories": _integer(ensemble.get("trajectories", 32), "ensemble.trajectories"),
            "steps": _integer(ensemble["steps"], "ensemble.steps", 0),
            "sample_stride": _integer(ensemble.get("sample_stride", 1), "ensemble.sample_stride"),
        }
        if method not in {"iesh", "rp-iesh"}:
            options, dt, native = _dynamics(root.get("dynamics", {}), method, root)
        parallel = _parallel(root.get("parallel", {}))
        output = _table(root.get("output", {}), "output", {"directory"})
        directory = output.get("directory", "runs/nonadiabatic")
        if not isinstance(directory, (str, Path)) or not str(directory).strip():
            raise _error("output.directory must be a nonempty path")
        try:
            output_path = Path(directory).expanduser()
            output_path = (base / output_path).resolve() if not output_path.is_absolute() else output_path.resolve()
            origin = None if input_path is None else str((base / Path(input_path)).resolve())
        except (TypeError, ValueError, OSError, RuntimeError) as exc:
            raise _error(f"Invalid input/output path: {exc}") from exc
        _check_reference(model, geometry, method, options)
        notes = [warning]
        if beads == 1:
            notes.append("beads=1 contains no nuclear ring-polymer delocalization")
        if method == "rp-iesh":
            notes.append("rp-iesh uses the Gardner 2023 research centroid approximation: "
                         "hops balance the centroid energy gap and generally change the full ring-polymer "
                         "Hamiltonian. The saved hop_energy_change diagnostics separate these changes "
                         "from integration error; quantum accuracy requires independent validation.")
        resolved = {
            "schema_version": 1, "task": "nonadiabatic", "method": method,
            "model": model.to_dict(), "system": system.to_dict(),
            "beta": beta, "temperature_K": temperature, "beads": beads, "seed": seed,
            "initial": initial, "ensemble": ensemble, "dt_au": dt,
            "native": native, "dynamics": options, "parallel": parallel,
            "output": {"directory": str(output_path)},
            "_warnings": notes, "_base_directory": str(base), "_input_path": origin,
        }
        if "description" in root:
            if not isinstance(root["description"], str):
                raise _error("description must be a string")
            resolved["description"] = root["description"]
        return resolved, system
    finally:
        close = getattr(model, "close", None)
        if callable(close):
            close()
