"""Shared protocols for ring-polymer dynamics engines."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class DynamicsProtocol(Protocol):
    """Structural contract shared by ring-polymer dynamics drivers."""

    masses: Any
    beta: float
    nbeads: int
    dt: float

    def step(self, state: Any, bias: Any = None) -> Any: ...


__all__ = ["DynamicsProtocol"]
