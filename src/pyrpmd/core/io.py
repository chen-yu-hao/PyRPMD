"""Atomic metadata and portable array storage for reproducible runs."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib.util
import json
import ntpath
import os
import re
import sys
import tempfile
import time
import tomllib
from dataclasses import asdict, is_dataclass
from functools import partial
from pathlib import Path

import numpy as np


def jsonable(
    value,
    *,
    nonfinite="raise",
    callables=True,
    dataclasses="to_dict",
    to_dict="recursive",
):
    """Convert portable values with an explicit policy for missing numbers.

    Configuration/checkpoint metadata is strict. Numerical reports may select
    ``nonfinite='null'`` to represent unsampled bins in valid JSON. ``callables``
    retains the manifest's callable identity convention; stream identities use
    their historical ``repr`` fallback instead. ``to_dict`` controls whether an
    object's explicit representation is recursively converted, kept shallow
    (legacy FES), or ignored (legacy dRPMD). Dataclasses can explicitly select
    their fields with ``dataclasses='asdict'``.
    """
    if nonfinite not in ("raise", "null"):
        raise ValueError("nonfinite must be 'raise' or 'null'")
    if dataclasses not in ("to_dict", "asdict"):
        raise ValueError("dataclasses must be 'to_dict' or 'asdict'")
    if to_dict not in ("recursive", "shallow", "ignore"):
        raise ValueError("to_dict must be 'recursive', 'shallow' or 'ignore'")

    def convert(item):
        if isinstance(item, np.ndarray):
            return convert(item.tolist())
        if isinstance(item, np.generic):
            return convert(item.item())
        if isinstance(item, Path):
            return str(item)
        if (
            dataclasses == "asdict"
            and is_dataclass(item)
            and not isinstance(item, type)
        ):
            return convert(asdict(item))
        if isinstance(item, dict):
            return {str(k): convert(v) for k, v in item.items()}
        if isinstance(item, (tuple, list)):
            return [convert(x) for x in item]
        if isinstance(item, float) and not np.isfinite(item):
            if nonfinite == "null":
                return None
            raise ValueError("Nonfinite values are not permitted in JSON metadata")
        if to_dict != "ignore" and hasattr(item, "to_dict"):
            result = item.to_dict()
            return convert(result) if to_dict == "recursive" else result
        if callables and callable(item):
            return {"python_callable": f"{item.__module__}:{item.__qualname__}"}
        return item

    return convert(value)


def atomic_replace(source, destination):
    """Retry short Windows rename conflicts without changing publication mode.

    Concurrent MoveFileEx replacements can report access denied (5), sharing
    violation (32), or lock violation (33). Do not retry generic EACCES or other
    platforms/errors. A persistent denial still raises the original OS error;
    there is no unlink/copy fallback and the destination stays atomic.
    """
    delays = (.005, .01, .02, .04, .08)
    for attempt in range(len(delays) + 1):
        try:
            os.replace(source, destination)
            return
        except OSError as error:
            if (sys.platform != "win32" or getattr(error, "winerror", None) not in (5, 32, 33)
                    or attempt == len(delays)):
                raise
            time.sleep(delays[attempt])


_replace_text_file = atomic_replace


def fsync_file(path):
    """Flush OS buffers using a writable descriptor (Windows _commit requirement)."""
    with open(path, "rb+") as stream:
        os.fsync(stream.fileno())


def fsync_directory(directory):
    """Best-effort POSIX directory fsync after atomic file replacement."""
    if os.name == "posix":
        dir_fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)


@contextmanager
def scoped_sys_path(path):
    """Temporarily prepend ``path`` to ``sys.path`` without leaking across calls."""
    if not path:
        yield
        return
    entry = str(path)
    before = list(sys.path)
    try:
        if entry not in sys.path:
            sys.path.insert(0, entry)
        yield
    finally:
        sys.path[:] = before


def compact_json(value, *, allow_nan=False, default=None):
    """Serialize compact deterministic JSON with sorted keys."""
    options = {"sort_keys": True, "separators": (",", ":"), "allow_nan": allow_nan}
    if default is not None:
        options["default"] = default
    return json.dumps(value, **options)


def canonical_json(value, *, allow_nan=False):
    """Serialize canonical JSON (sorted keys, compact separators)."""
    return compact_json(value, allow_nan=allow_nan)


def atomic_write_text(path, text):
    """Publish UTF-8 text using a unique temporary beside the destination.

    A failed write, flush, or replacement leaves the previous file intact and
    removes the temporary. Separate writers never share a temporary filename;
    the last completed replacement wins. This is not a run-directory lock.
    All fallible durability work precedes the commit at ``os.replace``.
    Transient Windows replacement conflicts receive at most five retries
    (155 ms of total backoff); persistent permission failures still propagate.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        atomic_replace(tmp, path)
        fsync_directory(path.parent)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def write_json(
    path,
    value,
    *,
    nonfinite="raise",
    sort_keys=False,
    callables=True,
    dataclasses="to_dict",
    to_dict="recursive",
    ensure_ascii=False,
    trailing_newline=True,
):
    """Atomically write JSON with explicit conversion and text-format policies."""
    raw = (
        json.dumps(
            jsonable(
                value,
                nonfinite=nonfinite,
                callables=callables,
                dataclasses=dataclasses,
                to_dict=to_dict,
            ),
            ensure_ascii=ensure_ascii,
            indent=2,
            sort_keys=sort_keys,
            allow_nan=False,
        )
        + ("\n" if trailing_newline else "")
    )
    atomic_write_text(path, raw)


# Reports deliberately represent missing/nonfinite estimates as JSON null.
report_jsonable = partial(
    jsonable,
    nonfinite="null",
    callables=False,
    to_dict="shallow",
)
write_report_json = partial(
    write_json,
    nonfinite="null",
    callables=False,
    to_dict="shallow",
    ensure_ascii=True,
)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def fingerprint_payload(
    value,
    *,
    compact=False,
    nonfinite="raise",
    default=None,
    callables=True,
    dataclasses="to_dict",
    to_dict="recursive",
    allow_nan=False,
):
    """Hash a canonical JSON payload while preserving versioned encodings."""
    options = {"sort_keys": True, "allow_nan": allow_nan}
    if compact:
        options["separators"] = (",", ":")
    if default is not None:
        options["default"] = default
    return hashlib.sha256(
        json.dumps(
            jsonable(
                value,
                nonfinite=nonfinite,
                callables=callables,
                dataclasses=dataclasses,
                to_dict=to_dict,
            ),
            **options,
        ).encode()
    ).hexdigest()


_MEMORY_ADDRESS_RE = re.compile(r" at 0x[0-9a-fA-F]+>")
_TRANSIENT_LIVE_ATTRS = frozenset({
    "_native_natoms",
    "_resolved_batched",
    "_periodic_kwargs",
    "_cached_cell",
    "_cached_pbc",
    "_cached_cell_bohr",
    "_cached_cell_tensor",
    "_auto_calibrated",
    "_calibrated_cell_volume",
    "_analytic_fast_path",
    "_detached_no_virial",
    "_compiled_by_atoms",
    "_torch_module",
    "_coordinates",
    "_result",
    "_lock",
    "_evaluation_lock",
    "_lifecycle_lock",
    "_pool",
    "_drivers",
    "_eye3",
    "torch",
})


def _stable_live_value(value, *, seen=None, depth=0):
    """Deterministically serialize live objects/potentials without memory addresses."""
    if seen is None:
        seen = set()
    if depth > 6:
        return f"<{type(value).__module__}.{type(value).__qualname__}>"
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if np.isfinite(value) else str(value)
    if isinstance(value, np.generic):
        return _stable_live_value(value.item(), seen=seen, depth=depth + 1)
    if isinstance(value, np.ndarray):
        arr = np.ascontiguousarray(value)
        if arr.size <= 64 and arr.dtype.kind in "biuf":
            return {
                "ndarray": _stable_live_value(arr.tolist(), seen=seen, depth=depth + 1),
                "dtype": str(arr.dtype),
                "shape": list(arr.shape),
            }
        return {
            "ndarray_sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
            "dtype": str(arr.dtype),
            "shape": list(arr.shape),
        }
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (bytes, bytearray)):
        return {"bytes_sha256": hashlib.sha256(bytes(value)).hexdigest(), "len": len(value)}
    if hasattr(value, "to_dict") and callable(value.to_dict):
        obj_id = id(value)
        if obj_id in seen:
            return "<cycle>"
        seen.add(obj_id)
        try:
            return _stable_live_value(value.to_dict(), seen=seen, depth=depth + 1)
        finally:
            seen.discard(obj_id)
    if isinstance(value, dict):
        obj_id = id(value)
        if obj_id in seen:
            return "<cycle>"
        seen.add(obj_id)
        try:
            return {
                str(k): _stable_live_value(v, seen=seen, depth=depth + 1)
                for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
            }
        finally:
            seen.discard(obj_id)
    if isinstance(value, (list, tuple)):
        obj_id = id(value)
        if obj_id in seen:
            return "<cycle>"
        seen.add(obj_id)
        try:
            return [_stable_live_value(v, seen=seen, depth=depth + 1) for v in value]
        finally:
            seen.discard(obj_id)
    if isinstance(value, (set, frozenset)):
        items = [_stable_live_value(v, seen=seen, depth=depth + 1) for v in value]
        return sorted(items, key=lambda item: json.dumps(item, sort_keys=True, default=str))
    if isinstance(value, type):
        return f"type:{value.__module__}:{value.__qualname__}"
    if callable(value) and not hasattr(value, "evaluate"):
        info = {
            "callable": (
                f"{getattr(value, '__module__', '')}:"
                f"{getattr(value, '__qualname__', type(value).__qualname__)}"
            )
        }
        closure = getattr(value, "__closure__", None)
        if closure:
            freevars = getattr(getattr(value, "__code__", None), "co_freevars", ())
            cells = {}
            for name, cell in zip(freevars, closure, strict=False):
                try:
                    cells[name] = _stable_live_value(cell.cell_contents, seen=seen, depth=depth + 1)
                except ValueError:
                    pass
            if cells:
                info["closure"] = cells
        return info
    mod_name = type(value).__module__
    if mod_name.startswith("torch"):
        if (hasattr(value, "detach") and hasattr(value, "cpu")
                and hasattr(value, "numpy") and hasattr(value, "shape")):
            try:
                detached = value.detach().cpu().contiguous()
                try:
                    arr = np.ascontiguousarray(detached.numpy())
                except TypeError:
                    import torch as _torch

                    arr = np.ascontiguousarray(detached.view(_torch.uint8).numpy())
                return {
                    "tensor_sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
                    "dtype": str(getattr(value, "dtype", arr.dtype)),
                    "shape": list(value.shape),
                }
            except Exception:
                pass
        if hasattr(value, "state_dict") and callable(value.state_dict):
            obj_id = id(value)
            if obj_id in seen:
                return "<cycle>"
            seen.add(obj_id)
            try:
                sd = value.state_dict()
                return {
                    "torch_module": f"{type(value).__module__}:{type(value).__qualname__}",
                    "repr": _MEMORY_ADDRESS_RE.sub(">", repr(value)),
                    "state_dict": {
                        str(k): _stable_live_value(v, seen=seen, depth=depth + 1)
                        for k, v in sorted(sd.items())
                    },
                }
            except Exception:
                pass
            finally:
                seen.discard(obj_id)
    if type(value).__repr__ is not object.__repr__:
        return _MEMORY_ADDRESS_RE.sub(">", repr(value))
    obj_id = id(value)
    if obj_id in seen:
        return "<cycle>"
    seen.add(obj_id)
    try:
        items = {}
        attrs = getattr(value, "__dict__", None)
        if isinstance(attrs, dict):
            items.update(attrs)
        sentinel = object()
        for cls in type(value).__mro__:
            slots = cls.__dict__.get("__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for slot in slots:
                if slot in ("__dict__", "__weakref__"):
                    continue
                cls_stripped = cls.__name__.lstrip("_")
                attr = (
                    f"_{cls_stripped}{slot}"
                    if cls_stripped and slot.startswith("__") and not slot.endswith("__")
                    else slot
                )
                if attr in items:
                    continue
                val = getattr(value, attr, sentinel)
                if val is not sentinel:
                    items[attr] = val
        state = {}
        for k, v in sorted(items.items()):
            if k in _TRANSIENT_LIVE_ATTRS:
                continue
            tmod = type(v).__module__
            tname = type(v).__name__.lower()
            if (tmod in ("_thread", "threading", "socket",
                         "concurrent.futures.thread", "concurrent.futures.process")
                    or tname in ("lock", "rlock", "module", "thread", "socket")):
                continue
            state[str(k)] = _stable_live_value(v, seen=seen, depth=depth + 1)
        payload = {"object": f"{type(value).__module__}:{type(value).__qualname__}"}
        if state:
            payload["state"] = state
        cls_md = getattr(type(value), "metadata", None)
        if isinstance(cls_md, dict) and "metadata" not in state:
            payload["metadata"] = _stable_live_value(cls_md, seen=seen, depth=depth + 1)
        return payload
    finally:
        seen.discard(obj_id)


def _stable_repr(value):
    """Address-free fallback for stream fingerprint serialization."""
    if type(value).__repr__ is object.__repr__:
        return _stable_live_value(value)
    text = repr(value)
    if " at 0x" in text:
        return _MEMORY_ADDRESS_RE.sub(">", text)
    return text


def fingerprint(config, system, extras=None):
    """Return the stable identity for a manifest or a sampling stream.

    With ``extras=None``, retain the manifest's original config/system schema.
    Supplying a stream mapping selects the existing v1 stream schema, which
    ignores analysis-only and execution settings but retains sampling measure,
    flux axis and CV geometry. Keeping both schemas byte-compatible lets old
    manifests and checkpoints resume after implementation refactors.
    Versioned geometry and potential-energy conventions remain part of both
    identities when their providers require them.
    """
    from .provenance import (
        energy_convention_identity,
        geometry_convention_identity,
        is_live_potential,
        is_live_potential_spec,
        scientific_config,
    )

    raw_potential = config.get("potential")
    if (
        raw_potential is not None
        and not isinstance(raw_potential, dict)
        and not is_live_potential_spec(raw_potential)
        and is_live_potential(raw_potential)
    ):
        # Stabilize raw live Potential/callable instances before deepcopy()
        # so unpicklable handles do not crash and default object.__repr__
        # addresses never diverge across self-verification calls.
        config = {**config, "potential": _stable_live_value(raw_potential)}
    if extras is not None:
        config = scientific_config(config)
    data = {
        k: v
        for k, v in config.items()
        if k
        not in (
            "output",
            "parallel",
            "resume",
            "_resume",
            "_warnings",
            "_input_path",
            "_base_directory",
        )
        and (extras is None or k != "analysis")
    }
    if extras is None:
        value = {"config": data, "system": system.to_dict()}
    else:
        value = {
            "schema": 1,
            "physics": data,
            "sampling_measure": config.get("analysis", {}).get("measure", "cv_density"),
            "system": system.to_dict(),
            "stream": extras,
        }
        if "flux_axis" in config.get("analysis", {}):
            value["sampling_flux_axis"] = config["analysis"]["flux_axis"]
    convention = geometry_convention_identity(config, system)
    if convention is not None:
        value["cv_geometry_convention"] = convention
    energy_convention = energy_convention_identity(config)
    if energy_convention is not None:
        value["potential_energy_convention"] = energy_convention
    if extras is None:
        return fingerprint_payload(value)
    return fingerprint_payload(
        value,
        compact=True,
        nonfinite="null",
        default=_stable_repr,
        callables=False,
        to_dict="shallow",
        allow_nan=True,
    )


PLUGIN_FILE_SUFFIXES = (".py", ".so", ".pyd")
_PLUGIN_FILE_SUFFIXES = PLUGIN_FILE_SUFFIXES


def split_plugin_reference(value):
    """Split ``module_or_path:attribute`` safely across POSIX and Windows drive paths.

    Returns ``(module, separator, attribute)`` where ``separator`` is ``":"`` when
    an explicit ``:attribute`` suffix is present after any Windows drive prefix
    (e.g. ``C:\\dir\\pes.py:build`` -> ``('C:\\dir\\pes.py', ':', 'build')``),
    or ``(value, '', '')`` when ``value`` is a bare module or file path.
    """
    if not isinstance(value, str):
        return value, "", ""
    if value.lower().endswith(_PLUGIN_FILE_SUFFIXES):
        return value, "", ""
    drive, tail = ntpath.splitdrive(value)
    if ":" not in tail:
        return value, "", ""
    mod_tail, separator, attr = tail.rpartition(":")
    return drive + mod_tail, separator, attr


def plugin_module(value):
    """Return the module/file part of ``module:attribute`` plugin references.

    The attribute follows the last colon, so a Windows drive letter
    (``C:\\path\\pes.py:build``) is not mistaken for the separator. A bare
    ``.py``/``.so``/``.pyd`` path has no attribute part.
    """
    module, _, _ = split_plugin_reference(value)
    return module


def _windows_drive_files(config, discovered):
    """Locate explicit drive-path inputs for legacy provenance diagnostics.

    Preserve ``referenced_files`` hashing rules. Accept arbitrary references
    only when discovered as files today, but retain explicitly declared plugin
    and model inputs even if they have since disappeared. Existing directories
    and unrelated configuration strings are not source evidence.
    ``ntpath`` recognizes a saved Windows reference on any current host.
    """
    files = set()
    declared_keys = {
        "model", "weights", "reference", "references", "library", "manifest",
        "_input_path", "hessian_file", "modes_file", "asset_files",
    }

    def visit(value, key=None):
        if isinstance(value, dict):
            for k, v in value.items():
                if k not in ("directory", "_base_directory"):
                    visit(v, k)
        elif isinstance(value, (list, tuple)):
            for v in value:
                visit(v, key if key in declared_keys else None)
        elif isinstance(value, str):
            declared = key in declared_keys
            if key in ("factory", "module", "function", "initializer"):
                value = plugin_module(value)
                if not value.lower().endswith(_PLUGIN_FILE_SUFFIXES):
                    return
                declared = True
            drive, tail = ntpath.splitdrive(value)
            if (len(drive) == 2 and drive[0].isalpha() and drive[1] == ":"
                    and tail.startswith(("/", "\\"))):
                path = Path(value).resolve()
                if str(path) in discovered or (declared and not path.is_dir()):
                    files.add(str(path))

    visit(config)
    return files


def referenced_files(config):
    """Hash explicit inputs and local plugin sources, including .o link inputs.

    This is not a Python dependency lock: indirect imports and remote potential
    servers must be pinned by the user's environment as well.
    """
    files = {}
    manifests = []

    def add(path):
        path = Path(path).resolve()
        if path.is_file() and str(path) not in files:
            files[str(path)] = file_sha256(path)

    def visit(value, key=None):
        if isinstance(value, dict):
            for k, v in value.items():
                if k == "directory":
                    continue
                visit(v, k)
        elif isinstance(value, (list, tuple)):
            for v in value:
                visit(v)
        elif isinstance(value, str):
            if key in ("factory", "module", "function", "initializer"):
                module, sep, _ = split_plugin_reference(value)
                if module.lower().endswith(_PLUGIN_FILE_SUFFIXES):
                    add(module)
                elif sep == ":" or key == "module":
                    try:
                        spec = importlib.util.find_spec(module)
                        if (
                            spec
                            and spec.origin
                            and spec.origin not in ("built-in", "frozen")
                        ):
                            add(spec.origin)
                    except (ImportError, ValueError, AttributeError):
                        pass
            # Identical to startswith("/") on POSIX; also covers drive paths.
            elif os.path.isabs(value):
                add(value)
                if key == "manifest":
                    manifests.append(Path(value))

    visit(config)
    for path in manifests:
        if not path.is_file():
            continue
        contents = path.read_text(encoding="utf-8")
        manifest = (
            json.loads(contents)
            if path.suffix.lower() == ".json"
            else tomllib.loads(contents)
        )
        for key in ("objects", "wrapper_sources"):
            for item in manifest.get(key, []):
                add(path.parent / Path(item))
    return files


def save_hdf5(path, arrays, metadata=None):
    import h5py

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        with h5py.File(tmp, "w") as f:
            f.attrs["schema_version"] = 1
            f.attrs["metadata_json"] = json.dumps(
                jsonable(metadata or {}), allow_nan=False
            )
            for name, array in arrays.items():
                a = np.asarray(array)
                f.create_dataset(name, data=a, compression="gzip" if a.ndim else None)
            f.flush()
        fsync_file(tmp)
        atomic_replace(tmp, path)
        fsync_directory(path.parent)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

stable_live_value = _stable_live_value
windows_drive_files = _windows_drive_files
def archive_path(value):
    """Accept historical Windows separators without weakening confinement."""
    if not isinstance(value, str) or not value:
        raise ValueError("Archive paths must be nonempty relative strings")
    canonical = value.replace("\\", "/")
    if (":" in canonical or "\x00" in canonical
            or any(part in ("", ".", "..") for part in canonical.split("/"))):
        raise ValueError("Invalid relative archive path")
    return canonical


def archive_path_mapping(value, *, path_values=False):
    """Normalize a mapping in memory, rejecting duplicate path aliases."""
    if not isinstance(value, dict):
        raise ValueError("Archive paths must be recorded in a mapping")
    canonical = {}
    for name, item in value.items():
        path = archive_path(name)
        if path in canonical:
            raise ValueError("Archive mapping contains duplicate path aliases")
        canonical[path] = archive_path(item) if path_values else item
    return canonical
