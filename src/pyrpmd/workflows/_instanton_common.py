"""Shared instanton option, identity, and convergence helpers."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
import inspect
import json
import math
from pathlib import Path

import numpy as np

from ..core.io import file_sha256, jsonable, stable_live_value
from ..core.validation import finite_positive, nonnegative_integer, positive_integer
from ..potentials import LivePotentialSpec


_CONVERGENCE_CRITERION = {"successive_refinements": 2,
                          "minimum_bead_refinement_ratio": 1.5,
                          "minimum_duration_refinement_ratio": 1.1}


def _portable(value, name):
    """Strict JSON, with no repr/callable fallback in a scientific identity."""
    def validate_keys(item):
        # jsonable normally stringifies mapping keys. Scientific identities
        # must reject collisions such as {1: a, "1": b} before that conversion.
        if is_dataclass(item) and not isinstance(item, type):
            item = asdict(item)
        if isinstance(item, np.ndarray):
            item = item.tolist()
        if isinstance(item, Mapping):
            if any(not isinstance(key, str) for key in item):
                raise ValueError(f"{name} mappings must have string keys at every nesting level")
            for child in item.values():
                validate_keys(child)
        elif isinstance(item, (tuple, list)):
            for child in item:
                validate_keys(child)

    validate_keys(value)
    try:
        converted = jsonable(value, callables=False, dataclasses="asdict", to_dict="ignore")
        json.dumps(converted, allow_nan=False, sort_keys=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain finite, JSON-serializable scientific data") from exc
    return converted


def _mapping(value, name):
    if not isinstance(value, Mapping) or any(not isinstance(k, str) for k in value):
        raise ValueError(f"{name} must be a mapping with string keys")
    return dict(value)


def _options(function, supplied, excluded, name, overrides=None):
    """Materialize every scientific default in the versioned run identity."""
    defaults = {
        key: parameter.default
        for key, parameter in inspect.signature(function).parameters.items()
        if key not in excluded and parameter.default is not inspect.Parameter.empty
    }
    value = {} if supplied is None else _mapping(supplied, name)
    unknown = set(value) - set(defaults)
    if unknown:
        raise ValueError(f"unknown or workflow-owned {name}: {sorted(unknown)}")
    defaults.update(overrides or {})
    defaults.update(value)
    return defaults


def _counts(values, *, even):
    if isinstance(values, (str, bytes)):
        raise ValueError("bead_counts must contain at least three increasing integers")
    try:
        counts = [positive_integer(value, "bead_counts entry") for value in values]
    except TypeError as exc:
        raise ValueError("bead_counts must contain at least three increasing integers") from exc
    if (len(counts) < 3 or any(p < 8 or (even and p % 2) for p in counts)
            or any(b <= a for a, b in zip(counts[:-1], counts[1:], strict=False))):
        qualifier = "even " if even else ""
        raise ValueError(f"bead_counts must contain at least three strictly increasing {qualifier}integers >= 8")
    return counts


def _validate_options(optimizer=None, rate=None, splitting=None):
    """Reject malformed numerical controls before stationarity/PES checks."""
    for options in (optimizer, rate, splitting):
        if options is None:
            continue
        for name in ("hessian_step_bohr", "gradient_tolerance", "minimum_spread_bohr",
                     "trust_radius_bohr", "phase_tolerance"):
            if name in options:
                options[name] = finite_positive(options[name], name)
        if "max_iterations" in options:
            options["max_iterations"] = positive_integer(options["max_iterations"], "max_iterations")
    if optimizer is not None:
        if optimizer["method"] not in ("root", "bofill"):
            raise ValueError("optimizer method must be root or bofill")
        optimizer["hessian_update_interval"] = nonnegative_integer(
            optimizer["hessian_update_interval"], "hessian_update_interval")
        if optimizer["method"] == "root" and (optimizer["hessian_update_interval"]
                                               or optimizer["trust_radius_bohr"] != 0.3):
            raise ValueError("Hessian update and trust radius options require method='bofill'")
    if rate is not None:
        if not isinstance(rate["rigid_body"], (bool, np.bool_)):
            raise ValueError("rigid_body must be boolean")
        for name in ("symmetry_number", "electronic_degeneracy", "reaction_degeneracy"):
            rate[name] = positive_integer(rate[name], name)


def _extract_portable_state(obj, depth=0):
    """Extract deterministic JSON-portable parameter state from a PES object."""
    if depth > 4:
        return None
    if callable(getattr(obj, "to_dict", None)):
        try:
            return _portable(obj.to_dict(), "potential_parameters")
        except Exception:
            pass
    attrs = {}
    if hasattr(obj, "__dict__"):
        attrs.update(obj.__dict__)
    for cls in type(obj).__mro__:
        slots = getattr(cls, "__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        for slot in slots:
            if slot in ("__dict__", "__weakref__"):
                continue
            attr_name = (f"_{cls.__name__}{slot}"
                         if slot.startswith("__") and not slot.endswith("__") else slot)
            if attr_name not in attrs and hasattr(obj, attr_name):
                attrs[attr_name] = getattr(obj, attr_name)
    skip_tokens = ("cache", "lock", "native", "ctx", "context", "pool", "rng")
    params = {}
    for key in sorted(attrs):
        if key.startswith("_") and any(tok in key.lower() for tok in skip_tokens):
            continue
        val = attrs[key]
        if callable(val):
            continue
        try:
            params[key] = _portable(val, "potential_parameters")
        except (TypeError, ValueError):
            if hasattr(val, "__dict__") or hasattr(type(val), "__slots__"):
                nested = _extract_portable_state(val, depth + 1)
                if nested:
                    params[key] = nested
    return params or None


def _provider_identity(potential, declared, *, raw_potential=None):

    if declared is None:
        target = potential if raw_potential is None else raw_potential
        if isinstance(target, LivePotentialSpec):
            target = target.potential
        identity = {
            "auto_derived": True,
            "provider": f"{type(target).__module__}:{type(target).__qualname__}",
        }
        if callable(target) and not callable(getattr(target, "evaluate", None)):
            qual = getattr(target, "__qualname__", getattr(target, "__name__", None))
            if isinstance(qual, str) and qual:
                identity["callable"] = f"{getattr(target, '__module__', '')}:{qual}"
            code = getattr(target, "__code__", None)
            closure = getattr(target, "__closure__", None)
            if code is not None and closure:
                captured = {}
                for var, cell in zip(code.co_freevars, closure, strict=False):
                    try:
                        val = cell.cell_contents
                    except ValueError:
                        continue
                    if not callable(val):
                        try:
                            captured[var] = _portable(val, "potential_parameters")
                        except (TypeError, ValueError):
                            captured[var] = stable_live_value(val)
                if captured:
                    identity["closure"] = captured
        else:
            params = _extract_portable_state(target)
            if params:
                identity["parameters"] = params
            else:
                identity["live_state"] = stable_live_value(target)
        meta = getattr(potential, "metadata", None)
        if isinstance(meta, dict) and meta:
            identity["metadata"] = meta
    else:
        identity = _mapping(declared, "potential_identity")
        if not identity:
            raise ValueError("potential_identity must explicitly identify the PES and its scientific parameters")
    if not callable(getattr(potential, "evaluate", None)):
        raise ValueError("potential must implement evaluate(x) in atomic units")
    sources = {}
    for name in ("evaluate", "hessian"):
        method = getattr(potential, name, None)
        if callable(method):
            try:
                filename = inspect.getsourcefile(method)
            except (TypeError, OSError):
                filename = None
            if filename and Path(filename).is_file():
                sources[name] = file_sha256(filename)
    if raw_potential is not None and raw_potential is not potential and callable(raw_potential):
        try:
            filename = inspect.getsourcefile(raw_potential)
        except (TypeError, OSError):
            filename = None
        if filename and Path(filename).is_file():
            sources["callable"] = file_sha256(filename)
    return _portable({"declared": identity,
                      "provider_class": f"{type(potential).__module__}:{type(potential).__qualname__}",
                      "provider_source_sha256": sources,
                      "metadata": getattr(potential, "metadata", {}),
                      "hessian_provider": callable(getattr(potential, "hessian", None))},
                     "potential_identity")



def _convergence(log_values, relative_tolerance, resolutions, minimum_ratio):
    """Require the last two refinements, not a single accidentally small change."""
    differences = [abs(float(b - a)) for a, b in zip(log_values[:-1], log_values[1:], strict=False)]
    changes = [math.expm1(delta) if delta < 700 else None for delta in differences]
    ratios = [float(b/a) for a, b in zip(resolutions[:-1], resolutions[1:], strict=False)]
    meaningful = len(ratios) >= 2 and all(ratio >= minimum_ratio*(1-1e-12)
                                         for ratio in ratios[-2:])
    threshold = math.log1p(relative_tolerance)
    passed = meaningful and all(delta <= threshold for delta in differences[-2:])
    return {"relative_tolerance": relative_tolerance,
            "relative_changes": changes, "absolute_log_changes": differences,
            "converged": bool(passed), "required_successive_refinements": 2,
            "refinement_ratios": ratios, "minimum_refinement_ratio": minimum_ratio,
            "sufficient_refinement_span": bool(meaningful),
            "relative_change_definition": "max(value_a,value_b)/min(value_a,value_b)-1"}


