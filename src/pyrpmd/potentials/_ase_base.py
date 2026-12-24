"""Lazy, reusable adapters for supported ML and electronic-structure engines.

All public coordinates/cells are bohr; energies and configurational virials are
hartree, and forces are -dE/dq. Optional engines are imported only on request.
"""

from __future__ import annotations

import importlib

import numpy as np

from ..core.geometry import validate_cell_pbc
from ..core.system import ATOMIC_NUMBERS as _Z
from .base import (
    BackendUnavailableError,
    Potential,
    PotentialError,
    coordinates,
)
from .optional import ASEPotential


def _load(module, name, extra):
    try:
        return getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as exc:
        raise BackendUnavailableError(
            f"{extra} provider needs its supported optional API; "
            f"install 'pyrpmd[{extra}]' (missing {module}.{name})"
        ) from exc


def _symbols(symbols):
    if isinstance(symbols, str) or symbols is None:
        raise ValueError("potential symbols must be an explicit sequence of elements")
    result = tuple("H" if s in ("D", "T") else s for s in symbols)
    if not result or any(s not in _Z or _Z[s] == 0 for s in result):
        raise ValueError("potential symbols must contain real chemical elements")
    return result


def _identity(symbols, charge, multiplicity):
    symbols = _symbols(symbols)
    if isinstance(charge, (bool, np.bool_)) or not isinstance(charge, (int, np.integer)):
        raise ValueError("charge must be an integer")
    if (isinstance(multiplicity, (bool, np.bool_))
            or not isinstance(multiplicity, (int, np.integer)) or multiplicity < 1):
        raise ValueError("multiplicity must be a positive integer")
    return symbols, int(charge), int(multiplicity)


def _get(system, key, default=None):
    return system.get(key, default) if isinstance(system, dict) else getattr(system, key, default)


class _BoundPotential(Potential):
    """Fixed composition with cell rebinding, shared by direct engine adapters."""

    def _bind(self, symbols, cell, pbc, charge=0, multiplicity=1):
        self.symbols, self.charge, self.multiplicity = _identity(symbols, charge, multiplicity)
        self.cell, self.pbc = validate_cell_pbc(cell, pbc)
        self.closed = False
        self._check_boundary(self.pbc)

    def _check_boundary(self, pbc):
        pass

    def bind_system(self, system):
        symbols, charge, mult = _identity(
            _get(system, "symbols", self.symbols),
            _get(system, "charge", self.charge),
            _get(system, "multiplicity", self.multiplicity),
        )
        if (symbols, charge, mult) != (self.symbols, self.charge, self.multiplicity):
            raise PotentialError("system composition, charge or multiplicity differs from provider")
        cell, pbc = validate_cell_pbc(_get(system, "cell"), _get(system, "pbc"))
        self._check_boundary(pbc)
        if not np.array_equal(pbc, self.pbc):
            self._reset_engine()
        self.cell, self.pbc = cell, pbc

    def _reset_engine(self):
        pass

    def _coordinates(self, x):
        if self.closed:
            raise PotentialError(f"{self.metadata['provider']} provider is closed")
        x = coordinates(x)
        if x.shape[1] != len(self.symbols):
            raise PotentialError("potential atom count mismatch")
        return x

    def close(self):
        self._reset_engine()
        self.closed = True


class ModelASEPotential(ASEPotential):
    """An engine-owned ASE calculator reused across all frames and calls."""

    def __init__(self, symbols, calculator, *, provider, device="cpu", cell=None,
                 pbc=None, charge=0, multiplicity=1):
        symbols, self.charge, self.multiplicity = _identity(symbols, charge, multiplicity)
        super().__init__(symbols, calculator, cell=cell, pbc=pbc)
        self.atoms.info.update(charge=self.charge, spin=self.multiplicity)
        self.metadata = dict(self.metadata, provider=provider,
                             execution_device=str(device), native_batch=False)
        self.closed = False

    def bind_system(self, system):
        if (_get(system, "charge", self.charge), _get(system, "multiplicity", self.multiplicity)) != (
            self.charge, self.multiplicity
        ):
            raise PotentialError("system charge or multiplicity differs from provider")
        super().bind_system(system)

    def evaluate(self, x):
        if self.closed:
            raise PotentialError(f"{self.metadata['provider']} provider is closed")
        try:
            return super().evaluate(x)
        except PotentialError:
            raise
        except Exception as exc:
            raise PotentialError(f"{self.metadata['provider']} evaluation failed: {exc}") from exc

    def close(self):
        if not self.closed:
            super().close()
            self.closed = True



