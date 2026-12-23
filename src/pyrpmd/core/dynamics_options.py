"""Pure canonical option validators and model constants (Layer 0 leaf)."""
from __future__ import annotations

from collections.abc import Mapping
import numbers
from pathlib import Path

import numpy as np

from .constants import AMU_TO_AU
from .execution_plan import MAX_TRAJECTORY_BATCH_SIZE
from .units import parse_quantity, positive_quantity as _positive, unit_factor
from .validation import integer_count as _integer, positive_integer as _pos_int

INTEGRATORS = ("cayley-bcb", "normal-mode-bab", "velocity-verlet")
GLOBAL_BATH_THERMOSTATS = ("nhc", "svr")
FES_DIMENSIONS = {
    "umbrella": (1, 2, 3),
    "metadynamics": (1, 2, 3),
    "opes": (1, 2),
    "abf": (1, 2),
    "eabf": (1, 2),
    "steered": (1, 2),
    "ves": (1, 2),
}
ISOTOPE_MASSES_AU = {
    "H": 1.00782503223 * AMU_TO_AU,
    "D": 2.01410177812 * AMU_TO_AU,
    "T": 3.01604928199 * AMU_TO_AU,
}
NONADIABATIC_METHODS = frozenset((
    "nrpmd", "sm-nrpmd", "rp-mash", "rp-mash-ba", "rpsh", "rpsh-ca",
    "rpsh-ba", "rpsh-dm", "soc-rpsh", "iesh", "rp-iesh", "multistate-mash",
))
NONADIABATIC_EXTENDED_METHODS = NONADIABATIC_METHODS - {"nrpmd", "rpsh"}

_INVERSE_ENERGY = (0, -1, 0, 0, 0, 0)
_SECTION_KEYS = {"method", "beta", "fragments", "j0_energy_policy"}
_FRAGMENT_KEYS = {
    "vibrational_quanta", "j", "hessian", "hessian_file", "hessian_unit",
    "frequencies", "frequency_unit", "modes", "modes_file",
}


def normalize_integrator(value):
    """Return a canonical, checkpoint-significant real-time integrator name."""
    if not isinstance(value, str):
        raise ValueError("integrator must be cayley-bcb, normal-mode-bab or velocity-verlet")
    key = value.strip().lower().replace("_", "-")
    aliases = {
        "cayley": "cayley-bcb", "bcb": "cayley-bcb", "cayley-bcb": "cayley-bcb",
        "normal-mode": "normal-mode-bab", "normal-mode-bab": "normal-mode-bab",
        "exact-normal-mode": "normal-mode-bab", "bab": "normal-mode-bab",
        "velocity-verlet": "velocity-verlet", "verlet": "velocity-verlet", "vv": "velocity-verlet",
    }
    try:
        return aliases[key]
    except KeyError as exc:
        raise ValueError("integrator must be cayley-bcb, normal-mode-bab or velocity-verlet") from exc


def nhc_options(sampling):
    raw = sampling.get("thermostat_params", {})
    if not isinstance(raw, dict) or set(raw) - {"tdamp", "chain_length", "substeps", "reset_after_equilibration"}:
        raise ValueError("NHC thermostat_params accepts tdamp, chain_length, substeps and reset_after_equilibration")
    if not isinstance(raw.get("reset_after_equilibration", False), bool):
        raise ValueError("NHC reset_after_equilibration must be boolean")
    tau = parse_quantity(raw.get("tdamp", "20 fs"), "time")
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("NHC tdamp must be finite and positive")
    return {
        "tdamp": tau,
        "chain_length": _pos_int(raw.get("chain_length", 3), "chain_length"),
        "substeps": _pos_int(raw.get("substeps", 1), "substeps"),
    }


def trajectory_batch_size(config):
    """Validate the execution-only batch size before dispatching any work."""
    parallel = config.get("parallel", {})
    size = parallel.get("trajectory_batch_size", 1)
    if isinstance(size, (bool, np.bool_)) or not isinstance(size, numbers.Integral) or size < 1:
        raise ValueError("parallel.trajectory_batch_size must be an integer >= 1")
    if size > MAX_TRAJECTORY_BATCH_SIZE:
        raise ValueError(f"parallel.trajectory_batch_size must be <= {MAX_TRAJECTORY_BATCH_SIZE}")
    if size > 1:
        if parallel.get("bead_workers", 1) != 1:
            raise ValueError("trajectory batching requires parallel.bead_workers=1")
        if config.get("dynamics", {}).get("loop_backend", "auto") == "native":
            raise ValueError("trajectory batching uses Python PES orchestration; use loop_backend='auto' or 'python'")
        if config.get("nonadiabatic"):
            raise ValueError("trajectory batching requires a scalar, independent-frame PES")
        ensemble = config.get("ensemble", {})
        if (config.get("barostat") or config.get("dynamics", {}).get("barostat")
                or isinstance(ensemble, dict) and (
                    ensemble.get("barostat") or ensemble.get("type", ensemble.get("kind")) == "npt")):
            raise ValueError("trajectory PES batching currently requires a fixed cell")
    return int(size)


def global_thermostat_warning(thermostat, beads):
    """Warning text for a single global bath on a ring polymer, else None."""
    if thermostat not in GLOBAL_BATH_THERMOSTATS or int(beads) <= 1:
        return None
    return (f"sampling.thermostat='{thermostat}' is one global bath for all {int(beads)} beads; "
            "it does not thermalize the ring-polymer internal modes and can bias PIMD "
            "estimators far beyond their error bars. Use 'pile-l' or 'pile-g' for P>1.")


def sampling_splitting(integrator, thermostat, barostat="none", *, middle=None):
    """Name the full map reported by the shared native executor."""
    if barostat != "none":
        return "bzp-" + middle if middle is not None else "obabo"
    if thermostat == "nhc":
        return "obcbo" if integrator == "cayley-bcb" else "obabo"
    return "bcocb" if integrator == "cayley-bcb" else "baoab"


def fes_method(config):
    """Return the scientific method, including the two historical task aliases."""
    task = config.get("task", "fes")
    table = config.get("fes", {})
    if not isinstance(table, Mapping):
        raise ValueError("fes must be a table")
    default = task if task in ("metadynamics", "opes") else "umbrella"
    if "task" not in config and "method" not in table:
        selected = [name for name in FES_DIMENSIONS if name in config]
        if len(selected) > 1:
            raise ValueError("FES configuration must select exactly one method")
        if selected:
            default = selected[0]
    method = table.get("method", default)
    if not isinstance(method, str) or method not in FES_DIMENSIONS:
        raise ValueError("fes.method must be one of " + ", ".join(FES_DIMENSIONS))
    if task in ("metadynamics", "opes") and method != task:
        raise ValueError(f"task='{task}' conflicts with fes.method='{method}'")
    return method


def middle_sampling_method(scheme, requested=None):
    """Resolve a deliberately selected PILE middle map, not the NVE kernel."""
    scheme = normalize_integrator(scheme)
    default = {"cayley-bcb": "bcocb", "normal-mode-bab": "baoab"}.get(scheme)
    selected = default if requested is None else requested
    if default is None or selected not in ("bcocb", "baoab"):
        raise ValueError("PILE-L requires BCOCB or BAOAB with Cayley or normal-mode dynamics")
    return selected


def legacy_metadynamics_sampling(sampling):
    """Keep established MetaD maps, chain resets and random streams intact."""
    mode = sampling.get("thermostat", "andersen")
    parameters = sampling.get("thermostat_params", {})
    composed_pile = isinstance(parameters, Mapping) and bool(
        set(parameters) & {"gamma_centroid", "pile_scale"})
    return mode in ("andersen", "nose-hoover-chain", "pile-l") and not (
        mode == "pile-l" and composed_pile)


def _real_array(value, name):
    try:
        result = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a rectangular real numerical array") from exc
    if result.dtype.kind not in "iuf" or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite real numbers")
    return np.array(result, dtype=float, copy=True, order="C")


def _load_array(path, name):
    if not isinstance(path, (str, Path)) or not str(path):
        raise ValueError(f"{name} must be a .npy or numerical text file path")
    try:
        if Path(path).suffix.lower() == ".npy":
            result = np.load(path, allow_pickle=False)
        else:
            result = np.loadtxt(path, ndmin=2)
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError(f"Cannot read {name}: {path}") from exc
    return _real_array(result, name)


def _frequency(value, declared_unit=None):
    if declared_unit is not None:
        if isinstance(value, (str, tuple, list)):
            raise ValueError("frequency_unit requires numerical frequencies")
        value = [value, declared_unit]
    try:
        result = parse_quantity(value, "energy")
    except ValueError:
        result = parse_quantity(value, "frequency")
    if result <= 0:
        raise ValueError("Vibrational frequencies must be positive and finite")
    return result


def normalize_initial_ensemble(section):
    """Own and unit-resolve an initial-ensemble mapping without using a PES."""
    if not isinstance(section, Mapping):
        raise ValueError("initial_ensemble must be a mapping")
    unknown = set(section) - _SECTION_KEYS
    if unknown:
        raise ValueError(f"Unknown initial_ensemble fields: {sorted(unknown)}")
    method = section.get("method")
    if method not in ("qct", "ne_rpmd"):
        raise ValueError("initial_ensemble.method must be 'qct' or 'ne_rpmd'")
    result = {"method": method}
    policy = section.get("j0_energy_policy", "project")
    if not isinstance(policy, str) or policy not in ("project", "preserve_actions"):
        raise ValueError("initial_ensemble.j0_energy_policy must be 'project' or 'preserve_actions'")
    if method != "qct" and policy != "project":
        raise ValueError("initial_ensemble.j0_energy_policy='preserve_actions' requires method='qct'")
    if "j0_energy_policy" in section:
        result["j0_energy_policy"] = policy
    if "beta" in section:
        result["beta"] = _positive(section["beta"], "initial_ensemble.beta", _INVERSE_ENERGY)
    elif method == "ne_rpmd":
        raise ValueError("ne_rpmd requires an explicit initial_ensemble.beta")
    specs = section.get("fragments", [{}, {}])
    if not isinstance(specs, (list, tuple)) or len(specs) != 2:
        raise ValueError("initial_ensemble.fragments must contain exactly two mappings")
    fragments = []
    for index, spec in enumerate(specs):
        label = f"initial_ensemble.fragments[{index}]"
        if not isinstance(spec, Mapping):
            raise ValueError(f"{label} must be a mapping")
        unknown = set(spec) - _FRAGMENT_KEYS
        if unknown:
            raise ValueError(f"Unknown {label} fields: {sorted(unknown)}")
        if _integer(spec.get("j", 0), label + ".j") != 0:
            raise ValueError("Only j=0 (zero centroid angular momentum) is supported")
        fragment = {"j": 0}
        if "vibrational_quanta" in spec:
            quantum_numbers = spec["vibrational_quanta"]
            if not isinstance(quantum_numbers, (list, tuple, np.ndarray)):
                raise ValueError(f"{label}.vibrational_quanta must be a list of integers")
            fragment["vibrational_quanta"] = [
                _integer(v, label + ".vibrational_quanta") for v in quantum_numbers
            ]
        hessian_sources = [key for key in ("hessian", "hessian_file") if key in spec]
        mode_sources = [key for key in ("modes", "modes_file") if key in spec]
        if len(hessian_sources) > 1 or len(mode_sources) > 1:
            raise ValueError(f"{label}: choose array or file, not both")
        if hessian_sources and (mode_sources or "frequencies" in spec or "frequency_unit" in spec):
            raise ValueError(f"{label}: choose Hessian or explicit frequencies/modes, not both")
        if "hessian_unit" in spec and not hessian_sources:
            raise ValueError(f"{label}.hessian_unit requires a Hessian")
        if bool(mode_sources) != ("frequencies" in spec):
            raise ValueError(f"{label}: explicit frequencies and modes must be supplied together")
        if "frequency_unit" in spec and "frequencies" not in spec:
            raise ValueError(f"{label}.frequency_unit requires frequencies")
        if hessian_sources:
            key = hessian_sources[0]
            hessian = (_load_array(spec[key], label + ".hessian_file") if key.endswith("_file")
                       else _real_array(spec[key], label + ".hessian"))
            hessian *= unit_factor(str(spec.get("hessian_unit", "hartree/bohr^2")), "spring")
            if not np.isfinite(hessian).all():
                raise ValueError(f"{label}.hessian overflows atomic units")
            fragment.update(hessian=hessian.tolist(), hessian_unit="hartree/bohr^2")
        elif mode_sources:
            values = spec["frequencies"]
            if not isinstance(values, (list, tuple, np.ndarray)):
                raise ValueError(f"{label}.frequencies must be a list")
            frequencies = [_frequency(v, spec.get("frequency_unit")) for v in values]
            key = mode_sources[0]
            modes = (_load_array(spec[key], label + ".modes_file") if key.endswith("_file")
                     else _real_array(spec[key], label + ".modes"))
            fragment.update(frequencies=frequencies, frequency_unit="au", modes=modes.tolist())
        fragments.append(fragment)
    result["fragments"] = fragments
    return result
