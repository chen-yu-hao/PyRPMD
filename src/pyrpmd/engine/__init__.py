"""Ring-polymer dynamics, integrators, thermostats, constraints, and native/Torch backends."""

from __future__ import annotations

import importlib


def __getattr__(name: str):
    if name == "DynamicsProtocol":
        return getattr(importlib.import_module(f"{__name__}.protocols"), name)
    if name == "AuxiliaryLayout":
        return getattr(importlib.import_module(f"{__name__}.auxiliary"), name)
    target = importlib.import_module(f"{__name__}.engine")
    try:
        return getattr(target, name)
    except AttributeError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc


def __dir__():
    target = importlib.import_module(f"{__name__}.engine")
    return sorted(set(globals()) | set(dir(target)) | {"DynamicsProtocol", "AuxiliaryLayout"})
