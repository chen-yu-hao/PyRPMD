"""Q-Chem TDDFT/TDA file interface (parser tested; executable not bundled)."""

from __future__ import annotations

import re
from typing import Sequence

import numpy as np

from .external import ParsedExternalResult, TDDFTFileBackend

EV_TO_HARTREE = 1.0 / 27.211386245988


class QChemExcitedStateBackend(TDDFTFileBackend):
    name = "qchem"
    input_filename = "job.in"
    output_filename = "job.out"
    wavefunction_filenames = ("save/53.0", "save/132.0")

    DEFAULT_TEMPLATE = """$molecule
{charge} {multiplicity}
{geometry}
$end

$rem
JOBTYPE FORCE
METHOD {method}
BASIS {basis}
CIS_N_ROOTS {nroots}
RPA {rpa}
SCF_CONVERGENCE 10
INPUT_BOHR TRUE
$end
"""

    def __init__(
        self,
        symbols: Sequence[str],
        nstates: int,
        *,
        program_version: str,
        method: str = "B3LYP",
        basis: str = "6-31G*",
        tda: bool = True,
        charge: int = 0,
        multiplicity: int = 1,
        command: Sequence[str] = ("qchem", "{input}", "{output}"),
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
            rpa="FALSE" if self.tda else "TRUE",
            charge=self.charge,
            multiplicity=self.multiplicity,
            geometry=self.format_xyz_geometry(geometry),
        )

    def parse_output(self, text: str) -> ParsedExternalResult:
        return self._parse_tddft_output(
            text,
            program_label="Q-Chem",
            scf_markers=("scf failed to converge", "scf convergence failure"),
            termination_marker="thank you very much for using q-chem",
            ground_pattern=r"Total energy in the final basis set\s*=\s*([-+0-9.DEde]+)",
            excitation_pattern=r"Excited state\s+(\d+)\s*:\s*excitation energy \(eV\)\s*=\s*([-+0-9.DEde]+)",
            excitation_scale=EV_TO_HARTREE,
            excitation_flags=re.IGNORECASE,
            parser_name="qchem-v1",
        )
