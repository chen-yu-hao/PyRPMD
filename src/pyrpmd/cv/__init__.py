"""Collective variables, biases, and PLUMED integration."""

from __future__ import annotations

import importlib


def __getattr__(name: str):
    target = importlib.import_module(f"{__name__}.cv")
    try:
        return getattr(target, name)
    except AttributeError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc


def __dir__():
    target = importlib.import_module(f"{__name__}.cv")
    return sorted(set(globals()) | set(dir(target)))
