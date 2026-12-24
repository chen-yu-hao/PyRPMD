"""Unified Python CV and bias lowering targeting Coordinate<false>/Bias<false> ABI."""
from __future__ import annotations

from typing import Any

import numpy as np

from ..core.errors import NotNative


_COMMON_CV_METHODS = (
    "value",
    "value_and_jacobian",
    "centroid_value_gradient",
    "centroid_value_gradient_hessian",
    "centroid_value_gradient_hvp",
    "surfaces",
    "_affine_gradient",
)


def pair_weights(atoms, natoms: int) -> list[float]:
    """Build a length-``natoms`` weight vector (+1, -1) for a two-atom bond."""
    a, b = atoms
    if a == b or min(a, b) < 0 or max(a, b) >= natoms:
        raise ValueError("native CV atom indices are out of range")
    weights = [0.0] * natoms
    weights[a], weights[b] = 1.0, -1.0
    return weights


def validate_atoms(atoms, natoms: int, count: int, label: str) -> list[int]:
    """Validate ``count`` integer atom indices against ``0 <= idx < natoms``."""
    if len(atoms) != count:
        raise ValueError(f"{label} requires {count} atom indices")
    ids = [int(a) for a in atoms]
    if min(ids) < 0 or max(ids) >= natoms:
        raise ValueError(f"{label} atom indices are out of range")
    return ids


def cell_descriptor(geometry) -> dict[str, Any] | None:
    """Serialize FixedCellGeometry into the Coordinate<false> cell descriptor."""
    if geometry is None or geometry.basis is None or not len(geometry.basis):
        return None
    desc = {
        "basis": np.asarray(geometry.basis, dtype=float).ravel().tolist(),
        "squared_lengths": np.asarray(geometry.squared_lengths, dtype=float).tolist(),
    }
    if geometry.triangular is not None:
        desc["orthogonal"] = np.asarray(geometry.orthogonal, dtype=float).ravel().tolist()
        desc["triangular"] = np.asarray(geometry.triangular, dtype=float).ravel().tolist()
    return desc


def check_unmodified_native(obj, expected_cls, originals: dict[str, Any], label: str) -> None:
    """Reject subclasses, instance method overrides, or class monkeypatches."""
    if type(obj) is not expected_cls:
        raise NotNative(f"custom {type(obj).__name__} ({label}) subclass requires the Python path")
    inst_dict = getattr(obj, "__dict__", {})
    if any(
        name in inst_dict
        and (name in originals or callable(getattr(expected_cls, name, None)) or callable(inst_dict[name]))
        for name in _COMMON_CV_METHODS
    ) or any(name in inst_dict for name in originals):
        raise NotNative(f"overridden CV ({label}) methods require the Python path")
    cls = type(obj)
    if any(getattr(cls, name, None) is not original for name, original in originals.items()):
        raise NotNative(f"overridden CV ({label}) methods require the Python path")


def cv_descriptor(cv, natoms: int, memo: dict | None = None) -> dict[str, Any]:
    """Lower one collective variable to the ``Coordinate<false>`` descriptor dict."""
    if memo is not None:
        key = (id(cv), natoms)
        if key in memo:
            return memo[key][1]
    native_fn = getattr(cv, "native_descriptor", None)
    if not callable(native_fn):
        raise NotNative(f"CV {type(cv).__name__} requires the Python path")
    descriptor = dict(native_fn(natoms))
    if memo is not None:
        memo[(id(cv), natoms)] = (cv, descriptor)
    return descriptor


def cv_descriptors(cv, natoms: int, memo: dict | None = None) -> list[dict[str, Any]]:
    """Lower a scalar CV or CVStack into a list of ``Coordinate<false>`` dicts."""
    if cv is None:
        return []
    stack_cls = getattr(type(cv), "_NATIVE_STACK_CLS", None)
    if stack_cls is not None and type(cv) is stack_cls:
        originals = getattr(stack_cls, "_NATIVE_METHODS", None)
        if originals is not None:
            check_unmodified_native(cv, stack_cls, originals, "CV stack")
        return [cv_descriptor(c, natoms, memo) for c in cv.cvs]
    return [cv_descriptor(cv, natoms, memo)]


def bias_descriptors(
    bias,
    natoms: int,
    masses: np.ndarray,
    beta: float,
    *,
    memo: dict | None = None,
    history_api: int = 1,
) -> list[dict[str, Any]]:
    """Lower a Bias or CompositeBias into a list of ``Bias<false>`` dicts."""
    if bias is None:
        return []
    comp_cls = getattr(type(bias), "_NATIVE_COMPOSITE_CLS", None)
    if comp_cls is not None and type(bias) is comp_cls:
        originals = getattr(comp_cls, "_NATIVE_METHODS", None)
        if originals is not None:
            check_unmodified_native(bias, comp_cls, originals, "composite bias")
        return [
            d
            for part in bias.biases
            for d in bias_descriptors(
                part,
                natoms,
                masses,
                beta,
                memo=memo,
                history_api=history_api,
            )
        ]
    if getattr(type(bias), "_REQUIRES_HISTORY_API", False) and history_api < 1:
        raise NotNative("installed native extension lacks history-bias support; rebuild it")
    native_fn = getattr(bias, "native_descriptor", None)
    if not callable(native_fn):
        raise NotNative(f"bias {type(bias).__name__} requires the Python path")
    try:
        result = native_fn(natoms, masses, beta, memo=memo)
    except TypeError:
        result = native_fn(natoms, masses, beta)
    if isinstance(result, dict):
        result = [result]
    return list(result)


__all__ = [
    "NotNative",
    "pair_weights",
    "validate_atoms",
    "cell_descriptor",
    "check_unmodified_native",
    "cv_descriptor",
    "cv_descriptors",
    "bias_descriptors",
]
