"""Core engine state, integrator, and operator-plan contracts."""

from __future__ import annotations

from collections.abc import Mapping
import copy
from dataclasses import dataclass
import importlib
import math
import numbers
import threading
from types import MappingProxyType

import numpy as np

from ..core.errors import NativeUnavailableError
from ..core.validation import checked_integer, finite_real

from ..core.dynamics_options import INTEGRATORS  # noqa: F401
from ..core.dynamics_options import normalize_integrator


def _state_clock(step, time):
    """Validate a live clock and normalize NumPy scalars without integer wrap."""
    return (
        checked_integer(step, "state clock", minimum=0, message="invalid state clock"),
        finite_real(time, "state clock", message="invalid state clock"),
    )


@dataclass
class State:
    q: np.ndarray
    p: np.ndarray
    step: int = 0
    time: float = 0.0

    def __post_init__(self):
        if any(np.asarray(value).dtype.kind not in "fiu" for value in (self.q, self.p)):
            raise ValueError("q,p must be real numerical arrays")
        self.q = np.array(self.q, dtype=np.float64, order="C", copy=True)
        self.p = np.array(self.p, dtype=np.float64, order="C", copy=True)
        if (
            self.q.ndim != 3
            or self.q.shape[-1] != 3
            or min(self.q.shape) < 1
            or self.q.shape != self.p.shape
        ):
            raise ValueError("q,p must have equal nonempty [P,N,3] shapes")
        if not np.isfinite(self.q).all() or not np.isfinite(self.p).all():
            raise ValueError("q,p must be finite")
        self.step, self.time = _state_clock(self.step, self.time)

    def copy(self):
        return State(self.q, self.p, self.step, self.time)


def _uses_mixed_radix(native, beads):
    """Match RingFFT's small odd factors only on builds that implement them."""
    return (beads >= 32 and getattr(native, "MIXED_RADIX_FFT_API", 0) >= 1
            and beads // (beads & -beads) in (3, 5, 7))


def native_capabilities():
    try:
        mod = importlib.import_module("pyrpmd._native")
    except ImportError:
        return {"available": False, "openmp": False, "integrators": []}
    schemes = getattr(mod, "integrator_schemes", lambda: ("cayley-bcb",))()
    return {"available": True, "openmp": bool(mod.has_openmp()), "integrators": list(schemes)}


class CayleyIntegrator:
    """Free-ring maps with real masses; legacy class name remains compatible.

    ``free_step`` is C for Cayley, exact A for normal modes, or the spring
    kick/drift/kick for Verlet. Surrounding it by physical half-kicks gives
    the requested complete reversible map in every case.
    """

    def __init__(self, masses, beta, nbeads, dt, threads=1, native=True, scheme="cayley-bcb"):
        self._scheme = normalize_integrator(scheme)
        if np.asarray(masses).dtype.kind not in "fiu":
            raise ValueError("masses must be a real numerical array")
        self.masses = np.array(masses, dtype=float, copy=True)
        if (
            self.masses.ndim != 1
            or not len(self.masses)
            or not np.isfinite(self.masses).all()
            or np.any(self.masses <= 0)
        ):
            raise ValueError("invalid masses")
        self.masses.flags.writeable = False
        if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real)
               for value in (beta, dt)):
            raise ValueError("beta/dt must be real numerical scalars")
        try:
            self.beta = float(beta)
            self.dt = float(dt)
        except (OverflowError, ValueError) as exc:
            raise ValueError("invalid beta/dt") from exc
        if not math.isfinite(self.beta) or self.beta <= 0 or not math.isfinite(self.dt):
            raise ValueError("invalid beta/dt")
        if (
            isinstance(nbeads, bool)
            or not isinstance(nbeads, (int, np.integer))
            or nbeads < 1
        ):
            raise ValueError("nbeads must be positive integer")
        if (
            isinstance(threads, bool)
            or not isinstance(threads, (int, np.integer))
            or threads < 1
        ):
            raise ValueError("threads must be positive integer")
        if native not in (True, False, None, "required"):
            raise ValueError("native must be True/False/None/'required'")
        self.nbeads = int(nbeads)
        self.threads = int(threads)
        self.shape = (self.nbeads, len(self.masses), 3)
        k = np.arange(self.nbeads // 2 + 1)
        self._omega = 2 * self.nbeads / self.beta * np.sin(np.pi * k / self.nbeads)
        if not np.isfinite(self._omega).all() or not np.isfinite(self.dt * self._omega).all():
            raise ValueError("free-ring frequencies or phase overflow")
        self._cached_fourier_coefficients = ((self.dt, self.scheme), {})
        if self.scheme == "velocity-verlet" and abs(self.dt) * float(self._omega.max()) >= 2:
            raise ValueError("velocity-Verlet ring stability requires abs(dt)*max(omega_k) < 2; reduce timestep")
        self._native = None
        self._context = None
        self._lock = threading.Lock()
        self.native_fallback_reason = None
        if native is not False:
            try:
                self._native = importlib.import_module("pyrpmd._native")
            except ImportError as exc:
                if native == "required":
                    raise RuntimeError(
                        "Native kernel not installed; build/install PyRPMD or use native=False"
                    ) from exc
        if self._native is not None and self.scheme != "cayley-bcb":
            available = getattr(self._native, "integrator_schemes", lambda: ("cayley-bcb",))()
            if self.scheme not in available:
                self.native_fallback_reason = f"installed native extension does not support {self.scheme}; rebuild it"
                if native == "required":
                    raise RuntimeError(self.native_fallback_reason)
                # A stale extension must never turn a requested BAB/VV into BCB.
                self._native = None
        if self.threads > 1 and (self._native is None or not self._native.has_openmp()):
            raise RuntimeError("threads>1 requires the compiled OpenMP kernel")
        if self._native:
            args = (self.masses.tolist(), self.beta, self.nbeads, self.dt, self.threads)
            self._context = self._native.create(*args) if self.scheme == "cayley-bcb" else self._native.create(*args, self.scheme)
        self.native = self._native is not None

    @property
    def _supports_native_sampling_size(self):
        p = self.nbeads
        return p <= 8 or p & (p - 1) == 0 or _uses_mixed_radix(self._native, p)

    @property
    def scheme(self):
        return self._scheme

    def _check(self, q, p):
        for a in (q, p):
            if (
                not isinstance(a, np.ndarray)
                or a.dtype != np.float64
                or a.shape != self.shape
                or not a.flags.c_contiguous
                or not a.flags.writeable
            ):
                raise ValueError(f"expected writable C-contiguous float64 {self.shape}")
            if not np.isfinite(a).all():
                raise ValueError("state contains NaN/Inf")
        if np.shares_memory(q, p):
            raise ValueError("q and p must not share memory")

    def free_step(self, q, p):
        self._check(q, p)
        with self._lock:
            if self._native:
                self._native.free_step(self._context, q, p)
            elif self.scheme == "velocity-verlet":
                p += 0.5 * self.dt * self.spring_force(q)
                q += self.dt * p / self.masses[None, :, None]
                p += 0.5 * self.dt * self.spring_force(q)
            else:
                self._fourier_step(q, p, half=False)

    def spring_force(self, q):
        """Physical spring force of H_P (no 1/P factor or fictitious masses)."""
        return -(self.nbeads / self.beta) ** 2 * self.masses[None, :, None] * (
            2 * q - np.roll(q, 1, axis=0) - np.roll(q, -1, axis=0)
        )

    def _fourier_step(self, q, p, half=False):
        qk = np.fft.rfft(q, axis=0, norm="ortho")
        pk = np.fft.rfft(p, axis=0, norm="ortho")
        # These maps depend only on the context, not the evolving coordinates.
        # Keep at most the full and half maps. Include dt/scheme in the key so
        # direct integrator use cannot reuse coefficients from another map.
        key = (self.dt, self.scheme)
        if self._cached_fourier_coefficients[0] != key:
            self._cached_fourier_coefficients = (key, {})
        coefficients = self._cached_fourier_coefficients[1]
        if half not in coefficients:
            z = 0.5 * self.dt * self._omega
            if self.scheme == "normal-mode-bab":
                h = 0.5 * self.dt if half else self.dt
                theta = h * self._omega
                a = np.cos(theta)
                # sinc gives the exact centroid drift without a zero-frequency divide.
                b = h * np.sinc(theta / np.pi)
                c = self._omega * np.sin(theta)
            elif half:
                den = np.sqrt(1 + z * z)
                a = 1 / den
                b = (0.5 * self.dt) / den
                c = 0.5 * self.dt * self._omega**2 / den
            else:
                den = 1 + z * z
                a = (1 - z * z) / den
                b = self.dt / den
                c = self.dt * self._omega**2 / den
            coefficients[half] = tuple(value[:, None, None] for value in (a, b, c))
            for value in coefficients[half]:
                value.flags.writeable = False
        a, b, c = coefficients[half]
        q[:] = np.fft.irfft(
            a * qk + b * pk / self.masses[None, :, None],
            n=self.nbeads,
            axis=0,
            norm="ortho",
        )
        p[:] = np.fft.irfft(
            a * pk - c * self.masses[None, :, None] * qk,
            n=self.nbeads,
            axis=0,
            norm="ortho",
        )

    def half_step(self, q, p):
        """Cayley square root C(dt)**(1/2) or exact normal-mode A(dt/2)."""
        if self.scheme == "velocity-verlet":
            raise ValueError("velocity-verlet has no BCOCB/BAOAB half map; use Andersen sampling")
        self._check(q, p)
        with self._lock:
            self._fourier_step(q, p, half=True)

    def kick(self, p, force, h):
        force = np.ascontiguousarray(force, dtype=np.float64)
        if force.shape != self.shape or not np.isfinite(force).all():
            raise ValueError("invalid physical force")
        if self._native:
            self._native.kick(p, force, float(h), self.threads)
        else:
            p += float(h) * force

State._IS_DYNAMICS_STATE = True

_BLOCK_INTEGRATOR_METHODS = {
    name: getattr(CayleyIntegrator, name)
    for name in ("free_step", "kick", "_fourier_step", "spring_force", "_check")
}
_PILE_INTEGRATOR_METHODS = {
    name: getattr(CayleyIntegrator, name) for name in ("_check", "half_step", "_fourier_step")
}
CayleyIntegrator._BLOCK_INTEGRATOR_METHODS = _BLOCK_INTEGRATOR_METHODS
CayleyIntegrator._PILE_INTEGRATOR_METHODS = _PILE_INTEGRATOR_METHODS
BLOCK_INTEGRATOR_METHODS = _BLOCK_INTEGRATOR_METHODS
PILE_INTEGRATOR_METHODS = _PILE_INTEGRATOR_METHODS
state_clock = _state_clock


def deterministic_step(q, p, *, kick, free, project):
    """Apply B/2--A--B/2 to working arrays (scalar or trajectory batched).

    Projection belongs after every operator, including each kick.  The caller
    owns transaction boundaries and endpoint-force caching.
    """
    kick(q, p)
    project(q, p)
    free(q, p)
    project(q, p)
    kick(q, p)
    project(q, p)


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _real(value, name, *, zero=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite real number")
    value = float(value)
    if not math.isfinite(value) or (value < 0 if zero else value <= 0):
        raise ValueError(f"{name} must be finite and {'nonnegative' if zero else 'positive'}")
    return value


def _json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json(item) for item in value]
    return value


def normalize_thermostat(spec=None):
    """Validate and detach an atomic-unit thermostat specification.

    GLE matrix dimensions/covariances are checked when binding to P, beta and
    the actual bath duration.  No user-supplied matrix is changed in place.
    """
    if spec is None:
        spec = "none"
    if isinstance(spec, str):
        result = {"mode": spec}
    elif isinstance(spec, dict):
        result = copy.deepcopy(spec)
    else:
        raise ValueError("thermostat must be a name or a parameter mapping")
    mode = result.get("mode", "pile-l")
    if not isinstance(mode, str):
        raise ValueError("thermostat mode must be a string")
    mode = mode.lower().replace("_", "-")
    mode = {"nose-hoover-chain": "nhc", "nose-hoover": "nhc"}.get(mode, mode)
    result["mode"] = mode
    if mode == "nhc" and "tdamp" in result:
        if "tau" in result:
            raise ValueError("specify only one of NHC tau and tdamp")
        result["tau"] = result.pop("tdamp")
    fields = {
        "none": set(), "andersen": {"interval", "rng"}, "langevin": {"gamma", "rng"},
        "pile-l": {"gamma_centroid", "pile_scale", "rng"}, "pile-g": {"tau", "pile_scale", "rng"},
        "svr": {"tau", "rng"}, "gle": {"gle", "rng"}, "nm-gle": {"gle", "rng"},
        "nm-gle-g": {"gle", "tau", "rng"}, "piglet": {"gle", "rng"},
        "trpmd": {"pile_scale", "gamma_centroid", "rng"}, "ffl": {"gamma", "rng"},
        "nhc": {"tau", "chain_length", "substeps", "rng"},
    }
    if mode not in fields:
        raise ValueError(f"unsupported thermostat {mode!r}")
    unknown = set(result) - fields[mode] - {"mode"}
    if unknown:
        raise ValueError(f"unknown {mode} thermostat parameters: {', '.join(sorted(unknown))}")
    if "rng" in result:
        if not isinstance(result["rng"], str) or result["rng"] not in ("mt19937_64", "philox-v1"):
            raise ValueError("rng must be 'mt19937_64' or 'philox-v1'")
        if result["rng"] == "mt19937_64":
            del result["rng"]  # Explicit legacy selection retains the old identity.
    for name in ("gamma", "gamma_centroid", "pile_scale", "tau"):
        if name in result:
            result[name] = _real(result[name], name, zero=name != "tau")
    for name in ("interval", "chain_length", "substeps"):
        if name in result:
            result[name] = _integer(result[name], name)
    if mode in ("gle", "nm-gle", "nm-gle-g", "piglet"):
        if not isinstance(result.get("gle"), dict):
            raise ValueError("GLE requires an explicit drift-matrix mapping")
        from .gle_parameters import resolve_gle_parameters
        result["gle"] = resolve_gle_parameters(result["gle"], mode=mode)
    if mode == "trpmd":
        if result.get("gamma_centroid", 0) != 0:
            raise ValueError("TRPMD requires gamma_centroid=0")
        result["gamma_centroid"] = 0.0
    return _json(result)


def normalize_barostat(spec=None):
    """Validate and detach an atomic-unit pressure-operator specification.

    System-dependent requirements (mobile atoms, periodicity and physical
    virials) are checked when binding the plan to a Dynamics instance.
    """
    if spec is None:
        spec = "none"
    if isinstance(spec, str):
        result = {"mode": spec}
    elif isinstance(spec, dict):
        result = copy.deepcopy(spec)
    else:
        raise ValueError("barostat must be a name or a parameter mapping")
    mode = result.get("mode", "none")
    if not isinstance(mode, str):
        raise ValueError("barostat mode must be a string")
    mode = mode.lower().replace("_", "-")
    mode = {"isotropic": "bzp", "flexible": "mttk", "mtk": "mttk",
            "anisotropic": "rgb", "stochastic-rescaling": "scr"}.get(mode, mode)
    if mode in ("sc-isotropic", "suzuki-chin"):
        raise NotImplementedError("select the SC action explicitly: use SuzukiChinPotential with an external BZPBarostat, or the path_integral workflow")
    fields = {
        "none": set(), "bzp": {"pressure", "tau", "gamma"},
        "mttk": {"pressure", "tau", "gamma", "cell_mask"},
        "rgb": {"stress", "reference_cell", "tau", "gamma", "cell_mask"},
        "scr": {"pressure", "tau", "compressibility"},
    }
    if mode not in fields:
        raise ValueError(f"unsupported barostat {mode!r}")
    unknown = set(result) - fields[mode] - {"mode"}
    if unknown:
        raise ValueError(f"unknown {mode} barostat parameters: {', '.join(sorted(map(str, unknown)))}")
    result["mode"] = mode
    if mode not in ("none", "rgb") and "pressure" not in result:
        raise ValueError("NPT requires an explicit external pressure")
    if mode == "rgb" and ("stress" not in result or "reference_cell" not in result):
        raise ValueError("RGB requires explicit stress and reference_cell")
    if "pressure" in result:
        value = result["pressure"]
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real)
                or not math.isfinite(value)):
            raise ValueError("pressure must be a finite real number")
        result["pressure"] = float(value)
    for name in ("tau", "gamma", "compressibility"):
        if name in result:
            result[name] = _real(result[name], f"barostat {name}", zero=name == "gamma")
    if mode == "scr" and "compressibility" not in result:
        raise ValueError("SCR requires an explicit positive compressibility")
    for name in ("stress", "cell_mask"):
        if name not in result:
            continue
        value = np.asarray(result[name])
        kinds = "biuf" if name == "cell_mask" else "iuf"
        if value.shape != (3, 3) or value.dtype.kind not in kinds or not np.isfinite(value).all():
            raise ValueError(f"{name} must be a finite real 3x3 matrix")
        value = np.array(value, dtype=float, copy=True)
        if name == "stress" and not np.allclose(value, value.T, atol=1e-12, rtol=1e-12):
            raise ValueError("external stress must be symmetric")
        if name == "cell_mask":
            if not np.all((value == 0) | (value == 1)):
                raise ValueError("cell_mask must contain only zero/one flags")
            if np.any(value[np.tril_indices(3, -1)]) or not value.any():
                raise ValueError("cell_mask must be upper triangular and nonempty")
        result[name] = value.tolist()
    if "reference_cell" in result:
        from ..core.geometry import validate_cell_pbc
        reference, _ = validate_cell_pbc(result["reference_cell"], [True, True, True])
        if np.linalg.det(reference) <= 0:
            raise ValueError("reference_cell must have positive volume")
        result["reference_cell"] = reference.tolist()
    return result


@dataclass(frozen=True)
class ForceSplitting:
    """Two-level reversible RESPA; dt counts outer steps, springs use dt/M."""

    inner_steps: int = 1

    def __post_init__(self):
        object.__setattr__(self, "inner_steps", _integer(self.inner_steps, "inner_steps"))


def _freeze_spec(value):
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze_spec(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_spec(item) for item in value)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("propagation plan parameters must be finite")
    return value


def _thaw_spec(value):
    if isinstance(value, Mapping):
        return {k: _thaw_spec(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_thaw_spec(item) for item in value]
    return copy.deepcopy(value)


@dataclass(frozen=True)
class PropagationPlan:
    """Immutable scientific choices, independent of block size and backend."""

    integrator: str = "cayley-bcb"
    thermostat: object = None
    barostat: object = None
    force_splitting: ForceSplitting | None = None
    sampling_integrator: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "integrator", normalize_integrator(self.integrator))
        # Freeze normalized mappings recursively so mutating caller dicts or
        # returned views cannot alter a bound trajectory or checkpoint identity.
        frozen_thermostat = _freeze_spec(normalize_thermostat(self.thermostat))
        object.__setattr__(self, "_thermostat_frozen", frozen_thermostat)
        if self.force_splitting is not None and not isinstance(self.force_splitting, ForceSplitting):
            raise TypeError("force_splitting must be ForceSplitting(inner_steps=...)")
        thermostat_mode = frozen_thermostat["mode"]
        if self.sampling_integrator is not None:
            if self.sampling_integrator not in ("bcocb", "baoab"):
                raise ValueError("sampling_integrator must be bcocb or baoab")
            if self.integrator == "velocity-verlet":
                raise ValueError("middle normal-mode sampling requires Cayley or normal-mode dynamics")
            if thermostat_mode not in ("pile-l", "trpmd"):
                raise ValueError("explicit sampling_integrator requires PILE-L or TRPMD")
        barostat = self.barostat
        if barostat is None or isinstance(barostat, (str, dict)):
            normalized_barostat = normalize_barostat(barostat)
            barostat_mode = normalized_barostat["mode"]
            if (self.sampling_integrator is not None and barostat_mode != "none"
                    and (barostat_mode != "bzp" or thermostat_mode != "pile-l")):
                raise ValueError("explicit middle NPT requires isotropic BZP and PILE-L")
            object.__setattr__(self, "_barostat_frozen", _freeze_spec(normalized_barostat))
            object.__setattr__(self, "_external_barostat_frozen", None)
        else:
            from .barostat import BZPBarostat
            if not isinstance(barostat, BZPBarostat):
                raise TypeError("barostat must be a specification or a BZPBarostat")
            barostat_mode = "external-bzp"
            object.__setattr__(self, "_barostat_frozen", None)
            object.__setattr__(self, "_external_barostat_frozen", _freeze_spec({
                "mode": "external-bzp", "pressure": barostat.pressure_au,
                "tau": barostat.tau_au, "gamma": barostat.friction_au,
                "piston_mass": barostat.mass,
                "reference_cell": barostat._reference_cell.tolist(),
            }))
        object.__setattr__(
            self,
            "_active",
            thermostat_mode != "none" or self.force_splitting is not None or barostat_mode != "none",
        )

    @property
    def thermostat_spec(self):
        return _thaw_spec(self._thermostat_frozen)

    @property
    def barostat_spec(self):
        return _thaw_spec(self._barostat_frozen) if self._barostat_frozen is not None else self.barostat

    @property
    def thermostat_mode(self):
        return self._thermostat_frozen["mode"]

    @property
    def barostat_mode(self):
        return "external-bzp" if self._barostat_frozen is None else self._barostat_frozen["mode"]

    @property
    def ring_integrator(self):
        """Actual free-ring kernel, independent of the requested NVE kernel."""
        return {"bcocb": "cayley-bcb", "baoab": "normal-mode-bab"}.get(
            self.sampling_integrator, self.integrator)

    @property
    def active(self):
        return self._active

    def state_dict(self):
        barostat_data = (
            _thaw_spec(self._barostat_frozen)
            if self._barostat_frozen is not None
            else _thaw_spec(self._external_barostat_frozen)
        )
        result = {"integrator": self.integrator, "thermostat": self.thermostat_spec,
                "barostat": barostat_data,
                "inner_steps": None if self.force_splitting is None else self.force_splitting.inner_steps}
        if self.sampling_integrator is not None:
            result["sampling_integrator"] = self.sampling_integrator
        return result




def original_methods(obj, originals):
    return all(name not in obj.__dict__ and getattr(type(obj), name, None) is original
               for name, original in originals.items())


_original_methods = original_methods


def fixed_descriptor(dynamics):
    """One constraint descriptor for both native block transaction policies."""
    if not dynamics.fixed_atoms:
        return {}
    return {"fixed_atoms": list(dynamics.fixed_atoms),
            "fixed_positions": dynamics.fixed_positions.reshape(-1).tolist()}


def loop_options(config):
    """Integrator and execution choices; only block/backend are hash-exempt."""
    options = config.get("dynamics", {})
    return {"loop_backend": options.get("loop_backend", "auto"),
            "block_steps": options.get("block_steps", 256),
            "integrator": normalize_integrator(options.get("integrator", "cayley-bcb"))}


def _check_dynamics_methods(dynamics):
    if getattr(dynamics, "bond_constraints", ()):
        raise NativeUnavailableError("bond constraints require the Python RATTLE propagation loop")
    if getattr(dynamics, "plan", None) is not None and dynamics.plan.active:
        raise NativeUnavailableError("configured operators require the composed propagation executor")
    dyn_cls = getattr(type(dynamics), "_IS_STANDARD_DYNAMICS_CLS", None)
    dyn_methods = getattr(type(dynamics), "_BLOCK_DYNAMICS_METHODS", None)
    if dyn_cls is None or type(dynamics) is not dyn_cls or not original_methods(dynamics, dyn_methods):
        raise NativeUnavailableError("custom Dynamics methods require the Python path")
    integrator = dynamics.integrator
    if type(integrator) is not CayleyIntegrator or not original_methods(integrator, _BLOCK_INTEGRATOR_METHODS):
        raise NativeUnavailableError("custom integrator methods require the Python path")
    if (getattr(dynamics, "fixed_atoms", ()) and integrator._native is not None
            and getattr(integrator._native, "FIXED_ATOMS_API", 0) < 1):
        raise NativeUnavailableError("installed native extension lacks fixed-atom projection; rebuild it")
