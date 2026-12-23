"""Opt-in native bindings, shared library locks, and compiled periodic PES leases.

Only trusted compiled functions may be bound. ``fortran-batch-v1`` is a BIND(C)
function: void(int32_t B, double q[B,N,3], double E[B], double F[B,N,3],
int32_t status[B]). Arrays use atomic units and physical forces, not gradients.
No Python callbacks, hidden units conversions or stateful evaluators are implied.
"""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
import hashlib
import json
import numbers
from pathlib import Path
import sys
import threading
import weakref

import numpy as np

from ..core.errors import NativeUnavailableError
from ..core.geometry import validate_cell_pbc
from ..core.validation import integer_count
from .base import PESResult, Potential, PotentialError, coordinates, validate_result


_LIBRARY_LOCKS: dict[str, threading.RLock] = {}
_LIBRARY_LOCKS_GUARD = threading.Lock()
LIBRARY_LOCKS = _LIBRARY_LOCKS
LIBRARY_LOCKS_GUARD = _LIBRARY_LOCKS_GUARD


def library_lock(path: str | Path) -> threading.RLock:
    """Return the process-wide reentrant lock for a native shared library path."""
    key = str(Path(path))
    with _LIBRARY_LOCKS_GUARD:
        return _LIBRARY_LOCKS.setdefault(key, threading.RLock())


def native_unavailable_error(message: str) -> Exception:
    """Construct a NativeUnavailableError compatible with engine.propagation if loaded."""
    mod = sys.modules.get("pyrpmd.engine.propagation")
    exc_cls = getattr(mod, "NativeUnavailableError", None) if mod is not None else None
    if (
        isinstance(exc_cls, type)
        and issubclass(exc_cls, Exception)
        and exc_cls is not NativeUnavailableError
    ):
        class _CompatNativeUnavailableError(NativeUnavailableError, exc_cls):
            pass

        _CompatNativeUnavailableError.__name__ = "NativeUnavailableError"
        return _CompatNativeUnavailableError(message)
    return NativeUnavailableError(message)


_LEGACY_BINDING_KINDS = {0: "cabi-v1", 1: "fortran-batch-v1"}


@dataclass(frozen=True, init=False)
class NativePESBinding:
    kind: str
    function: object
    natoms: int
    owner: object
    lock: object
    context: object = None
    is_open: object = None

    def __init__(
        self,
        first=None,
        function=None,
        third=None,
        fourth=None,
        fifth=None,
        context=None,
        is_open=None,
        *,
        kind: str | int | None = None,
        natoms: int | None = None,
        owner: object = None,
        lock: object = None,
    ):
        if isinstance(first, str) or (first is None and kind is not None and owner is not None):
            resolved_kind = first if first is not None else kind
            resolved_natoms = third if natoms is None else natoms
            resolved_owner = fourth if owner is None else owner
            resolved_lock = fifth if lock is None else lock
        else:
            resolved_owner = first if owner is None else owner
            resolved_lock = third if lock is None else lock
            resolved_natoms = fourth if natoms is None else natoms
            raw_kind = 0 if (fifth is None and kind is None) else (fifth if kind is None else kind)
            if isinstance(raw_kind, int) and not isinstance(raw_kind, bool):
                resolved_kind = _LEGACY_BINDING_KINDS.get(raw_kind, raw_kind)
            else:
                resolved_kind = raw_kind
        object.__setattr__(self, "kind", resolved_kind)
        object.__setattr__(self, "function", function)
        object.__setattr__(self, "natoms", resolved_natoms)
        object.__setattr__(self, "owner", resolved_owner)
        object.__setattr__(self, "lock", resolved_lock)
        object.__setattr__(self, "context", context)
        object.__setattr__(self, "is_open", is_open)

    @contextmanager
    def acquire(self):
        """Hold the provider's existing lock until the GIL-free block finishes."""
        with self.lock:
            if getattr(self.owner, "closed", False) or (self.is_open is not None and not self.is_open()):
                raise PotentialError("PES context is closed")
            if self.kind not in ("cabi-v1", "fortran-batch-v1"):
                raise PotentialError("unsupported native PES binding version")
            if not isinstance(self.function, ctypes._CFuncPtr):
                raise PotentialError("native binding requires a compiled ctypes symbol")
            if any(
                type(value).__name__ == "CThunkObject"
                for value in (getattr(self.function, "_objects", None) or {}).values()
            ):
                raise PotentialError("native binding does not accept Python callbacks")
            address = ctypes.cast(self.function, ctypes.c_void_p).value
            context = getattr(self.context, "value", self.context) or 0
            if (
                not address
                or isinstance(self.natoms, bool)
                or not isinstance(self.natoms, numbers.Integral)
                or self.natoms < 1
            ):
                raise PotentialError("invalid native PES address or atom count")
            # self.owner and self.function remain alive throughout the with block.
            yield (self.kind, address, int(context), int(self.natoms))


def descriptor_binding(binding):
    """Adapt the original capsule binding without changing its lifetime lease."""
    if isinstance(binding, NativePESBinding):
        return binding
    if (
        hasattr(binding, "kind")
        and isinstance(binding.kind, int)
        and hasattr(binding, "function")
        and hasattr(binding, "natoms")
        and hasattr(binding, "owner")
        and hasattr(binding, "lock")
    ):
        kinds = {0: "cabi-v1", 1: "fortran-batch-v1"}
        if binding.kind not in kinds:
            raise PotentialError("unsupported native PES binding version")
        return NativePESBinding(
            kinds[binding.kind],
            binding.function,
            binding.natoms,
            binding.owner,
            binding.lock,
            getattr(binding, "context", None),
            getattr(binding, "is_open", None),
        )
    raise ValueError("invalid native PES binding")


class NativePeriodicPES(Potential):
    """Trusted compiled callback described by ``include/pyrpmd/thermal_pes.h``.

    ``identity`` must identify all immutable context/model parameters when
    ``context`` is nonzero. The owner is pinned and checked for ``closed`` at
    every block boundary. Evaluators must be stateless with respect to outputs.
    """

    def __init__(
        self,
        library: str | Path,
        symbol: str,
        natoms: int,
        *,
        context: int = 0,
        owner: object | None = None,
        identity: str | None = None,
    ):
        self.path = Path(library).resolve(strict=True)
        self.natoms = integer_count(natoms, "natoms", minimum=1, maximum=2**64 - 1)
        self.context = integer_count(context, "context", minimum=0, maximum=2**64 - 1)
        if self.context and (owner is None or not isinstance(identity, str) or not identity.strip()):
            raise ValueError("a nonzero context requires a lifetime owner and immutable model identity")
        self.owner = owner
        self.lib = ctypes.CDLL(str(self.path))
        self.function = getattr(self.lib, symbol)
        self.address = ctypes.cast(self.function, ctypes.c_void_p).value
        self.identity = {
            "kind": "thermal-callback-v1",
            "symbol": symbol,
            "natoms": self.natoms,
            "library_sha256": hashlib.sha256(self.path.read_bytes()).hexdigest(),
            "model": identity,
        }
        self.lock = library_lock(self.path)

    @contextmanager
    def acquire(self):
        with self.lock:
            if getattr(self.owner, "closed", False):
                raise RuntimeError("native PES context is closed")
            previous = {
                key: getattr(self, key)
                for key in ("cell", "pbc", "metadata")
                if hasattr(self, key)
            }
            try:
                yield ("thermal-v1", self.address, self.context, self.natoms)
            except BaseException:
                for key in ("cell", "pbc", "metadata"):
                    if key in previous:
                        setattr(self, key, previous[key])
                    elif hasattr(self, key):
                        delattr(self, key)
                raise

    def bind_system(self, system):
        get = system.get if isinstance(system, dict) else lambda key, default=None: getattr(system, key, default)
        with self.lock:
            self.cell, flags = validate_cell_pbc(get("cell"), get("pbc"))
            self.pbc = np.ascontiguousarray(flags, dtype=np.int32)
        self.metadata = {
            "supports_pbc": True,
            "provider": "native_periodic",
            "thread_safety": "serialized",
            "execution_device": "cpu",
        }

    _EVAL_SIGNATURE = ctypes.CFUNCTYPE(
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_void_p,
        ctypes.c_int64,
    )

    def evaluate(self, q):
        """Preflight/reference evaluation; not called from the native step loop."""
        x = coordinates(q)
        if x.shape[1] != self.natoms:
            raise PotentialError("native PES atom count mismatch")
        if not hasattr(self, "pbc"):
            raise PotentialError("bind_system must precede Python PES evaluation")
        e = np.full(len(x), np.nan, dtype=np.float64)
        f = np.full_like(x, np.nan)
        v = np.full((len(x), 3, 3), np.nan, dtype=np.float64)
        message = ctypes.create_string_buffer(512)
        dp = ctypes.POINTER(ctypes.c_double)
        ip = ctypes.POINTER(ctypes.c_int32)
        with self.acquire():
            cell = np.eye(3, dtype=np.float64) if self.cell is None else np.ascontiguousarray(self.cell, dtype=np.float64)
            fn = self._EVAL_SIGNATURE(self.address)
            status = fn(
                self.context,
                len(x),
                self.natoms,
                x.ctypes.data_as(dp),
                cell.ctypes.data_as(dp),
                self.pbc.ctypes.data_as(ip),
                e.ctypes.data_as(dp),
                f.ctypes.data_as(dp),
                v.ctypes.data_as(dp),
                message,
                512,
            )
        if status:
            raise PotentialError(f"native thermal PES failed: {message.value.decode(errors='replace')}")
        return validate_result(PESResult(e, f, virial=v), x.shape)


def make_native_periodic_pes(library: str | Path, symbol: str, natoms: int, **kwargs):
    """Construct NativePeriodicPES without importing engine.native_ensemble."""
    mod = sys.modules.get("pyrpmd.engine.native_ensemble")
    legacy_cls = getattr(mod, "NativePeriodicPES", None) if mod is not None else None
    if isinstance(legacy_cls, type) and legacy_cls is not NativePeriodicPES:
        return legacy_cls(library, symbol, natoms, **kwargs)
    return NativePeriodicPES(library, symbol, natoms, **kwargs)


__all__ = [
    "_LIBRARY_LOCKS",
    "_LIBRARY_LOCKS_GUARD",
    "library_lock",
    "native_unavailable_error",
    "NativePESBinding",
    "descriptor_binding",
    "NativePeriodicPES",
    "make_native_periodic_pes",
]


LIBRARY_LOCKS = _LIBRARY_LOCKS
LIBRARY_LOCKS_GUARD = _LIBRARY_LOCKS_GUARD

_BUILTIN_CACHE = weakref.WeakKeyDictionary()
_BUILTIN_CACHE_LOCK = threading.RLock()
_BUILTIN_EVALUATE_CTYPE = ctypes.CFUNCTYPE(
    ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p,
)
_BUILTIN_ADAPTERS: dict[type, dict[str, object]] = {}


def register_builtin_adapter(
    cls: type,
    *,
    evaluate_fn,
    native_binding_fn,
    parameters_fn,
    is_harmonic: bool = False,
) -> None:
    _BUILTIN_ADAPTERS[cls] = {
        "evaluate": evaluate_fn,
        "native_binding": native_binding_fn,
        "parameters": parameters_fn,
        "is_harmonic": is_harmonic,
    }


def resolve_native_binding(potential, natoms, *, cell=None):
    """Supply shape only to the built-in factory, preserving existing hooks."""
    factory = getattr(potential, "native_binding", None)
    if not callable(factory):
        return None
    func = getattr(factory, "__func__", None)
    if any(entry["native_binding"] is func for entry in _BUILTIN_ADAPTERS.values()):
        if cell is not None:
            raise native_unavailable_error(
                "built-in C ABI v1 binding cannot supply cell-aware thermal "
                "forces/virials; this periodic operator combination requires Python"
            )
        return factory(natoms)
    return factory()


def builtin_binding(potential, natoms=None):
    kind = type(potential)
    entry = _BUILTIN_ADAPTERS.get(kind)
    if (entry is None or "evaluate" in potential.__dict__
            or kind.evaluate is not entry["evaluate"]):
        raise native_unavailable_error("overridden built-in potential requires Python")
    metadata = potential.metadata
    if (metadata.get("stateful") is True
            or metadata.get("capabilities", {}).get("stateful") is True
            or metadata.get("ring_polymer_coupled") is True
            or metadata.get("coupled_frames") is True):
        raise native_unavailable_error("native built-in PES requires independent, stateless frames")
    if natoms is None:
        natoms = getattr(potential, "_native_natoms", None)
    if natoms is None:
        raise native_unavailable_error(
            "built-in native binding requires natoms or a prior evaluate() call"
        )
    if (isinstance(natoms, (bool, np.bool_))
            or not isinstance(natoms, numbers.Integral) or natoms < 1):
        raise ValueError("native built-in atom count must be a positive integer")
    natoms = int(natoms)
    try:
        from .. import _native
    except ImportError as exc:
        raise native_unavailable_error("compiled built-in PES extension is unavailable") from exc
    if not hasattr(_native, "builtin_pes"):
        raise native_unavailable_error("installed native extension lacks built-in PES bindings; rebuild it")

    source_parameters = None
    if entry["is_harmonic"]:
        current = tuple(np.asarray(getattr(potential, name)) for name in ("k", "center"))
        with _BUILTIN_CACHE_LOCK:
            previous = _BUILTIN_CACHE.get(potential, {}).get(natoms)
            if previous is not None and len(previous) == 3 and all(
                    new.dtype == old.dtype and new.shape == old.shape and np.array_equal(new, old)
                    for new, old in zip(current, previous[2], strict=False)):
                return previous[1]
        source_parameters = tuple(value.copy() for value in current)

    model, parameters = entry["parameters"](potential, natoms)
    if any(value is not None and not np.isfinite(value).all()
           for value in parameters.values()):
        raise native_unavailable_error("native built-in PES requires finite parameters")
    key = tuple((name, tuple(value) if isinstance(value, list) else value)
                for name, value in parameters.items())
    with _BUILTIN_CACHE_LOCK:
        cached = _BUILTIN_CACHE.setdefault(potential, {})
        previous = cached.get(natoms)
        if previous is None or previous[0] != key:
            capsule, address, context = _native.builtin_pes(model, natoms, parameters)
            binding = NativePESBinding(
                "cabi-v1", _BUILTIN_EVALUATE_CTYPE(address), natoms,
                (capsule, _native), threading.RLock(), context=context,
            )
            cached[natoms] = ((key, binding) if source_parameters is None else
                              (key, binding, source_parameters))
        return cached[natoms][1]


def builtin_identity(potential, natoms):
    """Internal restart identity for known mathematics, never a run option."""
    kind = type(potential)
    entry = _BUILTIN_ADAPTERS.get(kind)
    if (entry is None or "evaluate" in potential.__dict__
            or kind.evaluate is not entry["evaluate"]
            or getattr(potential.native_binding, "__func__", None) is not entry["native_binding"]):
        return None
    model, parameters = entry["parameters"](potential, natoms)
    payload = json.dumps(
        {"model": model, "natoms": natoms, "parameters": parameters},
        sort_keys=True, separators=(",", ":"), allow_nan=False,
    )
    return "builtin-v1:" + hashlib.sha256(payload.encode()).hexdigest()
