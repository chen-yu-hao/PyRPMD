"""Nonadiabatic dynamics, mapping variables, surface hopping, golden rule, and PCET."""

from __future__ import annotations

import importlib


def __getattr__(name: str):
    target = importlib.import_module(f"{__name__}.nonadiabatic")
    try:
        return getattr(target, name)
    except AttributeError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc


def __dir__():
    target = importlib.import_module(f"{__name__}.nonadiabatic")
    return sorted(set(globals()) | set(dir(target)))
