"""Convergence planning, precision ledgers, jobs, and execution."""

from __future__ import annotations

import importlib


def __getattr__(name: str):
    target = importlib.import_module(f"{__name__}.precision")
    try:
        return getattr(target, name)
    except AttributeError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc


def __dir__():
    target = importlib.import_module(f"{__name__}.precision")
    return sorted(set(globals()) | set(dir(target)))
