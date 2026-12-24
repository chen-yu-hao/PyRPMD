"""Strict file-based excited-state backend infrastructure."""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

import numpy as np

from ._external_common import (
    ExternalWavefunction,
    ParsedExternalResult,
    parse_gradient_blocks,
    parse_transition_properties,
)
from ._external_config import _FileProgramConfigurationMixin
from ._external_runtime import _FileProgramRuntimeMixin
from ._types import BackendFailure, ExcitedStateBackend, ExcitedStateStatus


class FileProgramBackend(
    _FileProgramRuntimeMixin, _FileProgramConfigurationMixin, ExcitedStateBackend
):
    """Base class for strict ORCA/OpenMolcas/Q-Chem file interfaces."""

    def format_xyz_geometry(self, geometry: np.ndarray) -> str:
        """Format Cartesian Bohr coordinates as XYZ lines matching ``self.symbols``."""
        return "\n".join(
            f"{symbol:2s} {x: .16f} {y: .16f} {z: .16f}"
            for symbol, (x, y, z) in zip(self.symbols, geometry, strict=False)
        )


class TDDFTFileBackend(FileProgramBackend):
    """Shared TDA/TDDFT file-program helper for ORCA and Q-Chem backends."""

    DEFAULT_TEMPLATE: str = ""

    def __init__(
        self,
        symbols: Sequence[str],
        nstates: int,
        *,
        program_version: str,
        method: str = "B3LYP",
        basis: str = "def2-SVP",
        tda: bool = True,
        charge: int = 0,
        multiplicity: int = 1,
        command: Sequence[str] = (),
        input_template: str | None = None,
        **kwargs,
    ):
        if not isinstance(tda, (bool, np.bool_)):
            raise ValueError("tda must be boolean")
        self.tda = bool(tda)
        super().__init__(
            symbols,
            nstates,
            program_version=program_version,
            method=method,
            basis=basis,
            charge=charge,
            multiplicity=multiplicity,
            command=command,
            input_template=self.DEFAULT_TEMPLATE if input_template is None else input_template,
            **kwargs,
        )

    def _parse_tddft_output(
        self,
        text: str,
        *,
        program_label: str,
        scf_markers: tuple[str, ...],
        termination_marker: str,
        ground_pattern: str,
        excitation_pattern: str,
        excitation_scale: float = 1.0,
        excitation_flags: int = 0,
        parser_name: str,
    ) -> ParsedExternalResult:
        lower = text.lower()
        if any(marker in lower for marker in scf_markers):
            raise BackendFailure(ExcitedStateStatus.SCF_NOT_CONVERGED, f"{program_label} SCF did not converge")
        if termination_marker not in lower:
            raise BackendFailure(
                ExcitedStateStatus.EXTERNAL_PROGRAM_FAILED,
                f"{program_label} output lacks normal termination",
            )
        ground_matches = re.findall(ground_pattern, text)
        if not ground_matches:
            raise BackendFailure(
                ExcitedStateStatus.OUTPUT_PARSE_ERROR,
                f"{program_label} ground-state energy not found",
            )
        ground = float(ground_matches[-1].replace("D", "E"))
        excitations = {}
        for state, value in re.findall(excitation_pattern, text, flags=excitation_flags):
            excitations[int(state)] = float(value.replace("D", "E")) * excitation_scale
        required = set(range(1, self.nstates))
        missing = sorted(required.difference(excitations))
        if missing:
            raise BackendFailure(
                ExcitedStateStatus.STATE_COUNT_MISMATCH,
                f"{program_label} is missing excited-state roots " + ", ".join(map(str, missing)),
            )
        energies = np.array([ground] + [ground + excitations[state] for state in range(1, self.nstates)])
        gradients = parse_gradient_blocks(text, nstates=self.nstates, natoms=len(self.symbols))
        strengths, dipoles = parse_transition_properties(text, nstates=self.nstates)
        return ParsedExternalResult(energies, gradients, strengths, dipoles, {"parser": parser_name})

    def scientific_identity(self) -> Mapping[str, Any]:
        identity = dict(super().scientific_identity())
        identity["tda"] = self.tda
        return identity


__all__ = [
    "ExternalWavefunction",
    "ParsedExternalResult",
    "parse_gradient_blocks",
    "parse_transition_properties",
    "FileProgramBackend",
    "TDDFTFileBackend",
]
