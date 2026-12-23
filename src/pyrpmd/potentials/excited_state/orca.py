"""ORCA TDDFT/TDA file interface (parser tested; executable not bundled)."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .external import ParsedExternalResult, TDDFTFileBackend


class ORCAExcitedStateBackend(TDDFTFileBackend):
    name = "orca"
    input_filename = "job.inp"
    output_filename = "job.out"
    wavefunction_filenames = ("job.gbw", "job.cis")

    DEFAULT_TEMPLATE = """! {method} {basis} TightSCF EnGrad Bohrs
%tddft
  nroots {nroots}
  tda {tda}
end
* xyz {charge} {multiplicity}
{geometry}
*
"""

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
        command: Sequence[str] = ("orca", "{input}"),
        input_template: str = DEFAULT_TEMPLATE,
        **kwargs,
    ):
        super().__init__(
            symbols,
            nstates,
            program_version=program_version,
            method=method,
            basis=basis,
            tda=tda,
            charge=charge,
            multiplicity=multiplicity,
            command=command,
            input_template=input_template,
            **kwargs,
        )

    def render_input(self, geometry: np.ndarray) -> str:
        return self.input_template.format(
            method=self.method,
            basis=self.basis,
            nroots=self.nstates - 1,
            tda=str(self.tda).lower(),
            charge=self.charge,
            multiplicity=self.multiplicity,
            geometry=self.format_xyz_geometry(geometry),
        )

    def parse_output(self, text: str) -> ParsedExternalResult:
        return self._parse_tddft_output(
            text,
            program_label="ORCA",
            scf_markers=("scf not converged", "scf did not converge"),
            termination_marker="orca terminated normally",
            ground_pattern=r"FINAL SINGLE POINT ENERGY\s+([-+0-9.DEde]+)",
            excitation_pattern=r"STATE\s+(\d+)\s*:\s*E\s*=\s*([-+0-9.DEde]+)\s*au",
            parser_name="orca-v1",
        )
