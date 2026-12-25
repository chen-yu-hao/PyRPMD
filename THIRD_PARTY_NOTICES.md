# Third party code and scientific references

## RPMDrate input conversion

`src/pyrpmd/config/rpmdrate_import.py` implements the input-call contract and adapts the
ordered equivalent-transition-state atom correspondence from
`chen-yu-hao/RPMDrate`, commit `710670c6f753b1159c0147c817e82998c2cc8486`,
`rpmdrate/input.py` and `rpmdrate/main.py`. The force-constant convention is
checked against `rpmdrate/_main.f90` at that commit.

Copyright (c) 2013 Yury V. Suleimanov, Joshua W. Allen, William H. Green.
Licensed under the MIT license reproduced below. Upstream examples and PES
implementations are not bundled by this importer; the conversion example and
handwritten identity reference are newly written PyRPMD inputs.

## RPMDrate

Reference: https://github.com/GreenGroup/RPMDrate

User Cayley and thermal-dRPMD implementation used in this port:
https://github.com/chen-yu-hao/RPMDrate/tree/9a44d6b378d8bf835d67e1b3b7f78b27bdc84a78

Copyright (c) 2012 Joshua W. Allen, William H. Green, Yury V. Suleimanov.
Additional Cayley/thermal-dRPMD changes are attributed to the contributors of
chen-yu-hao/RPMDrate at the pinned commit above. Adaptations are identified in
the relevant PyRPMD modules.

## Caracal

Reference: https://github.com/Trebonius91/Caracal/tree/7f95ce9818b7f6d81d7cb3b634f360373c090820

Copyright (c) 2023 Julien Steffen; Stefan Grimme (QMDFF code).
The rate-workflow organization and recrossing sampling are informed by
`src/calc_rate.f90`, `src/umbrella.f90`, `src/recross.f90` and `src/verlet.f90`.
This package does not redistribute Caracal's bundled QMDFF, xTB or ML models.

## BKMP2 physical H3 benchmark

The optional `benchmarks/h3` suite fetches the original reactive H3 model from
`chen-yu-hao/RPMDrate`, commit
`19ba2602bad5b2145b0d0ba0716d7ba3d90a1003`,
`examples/H+H2/h3_bkmp2.f`. The 61,792-byte source is verified against SHA256
`6fa37803d0d1db4f43e5bc4bfccd5e26585f01116dae9dc4f6d0d28d5d71d237`.

Model authors: Arnold I. Boothroyd, William J. Keogh, Peter G. Martin and
Michael R. Peterson. Reference: *A Refined H3 Potential Energy Surface*,
J. Chem. Phys. 104, 7139–7152 (1996), https://doi.org/10.1063/1.471430.
Author distribution and independent numerical test:
https://www.cita.utoronto.ca/~boothroy/bkmp2.html.

No explicit redistribution license was identified in this PES source.
The fetched Fortran file and its compiled library are **not bundled** with
PyRPMD or its validation artifacts, and are **not relicensed under PyRPMD's
MIT license**. The newly written fetch/build script, C-interoperable wrapper,
adapter and benchmark drivers are PyRPMD code. Source provenance, precise
compiler flags and the build checksum are recorded separately. Users should
acknowledge the PES authors when using this model for scientific work.

## MIT license applying to the above MIT-licensed code

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Scientific citations

### Electrode sampling references (independent implementation)

The `pyrpmd.electrochemistry` additions reuse PyRPMD's existing PES validation,
ring-polymer propagator and sampling conventions. New electrode-specific code
is independently written from the stated statistical definitions. No source
code or trained potential is redistributed from the following reference projects:

- [GC-Constrained-PIHMC](https://github.com/sxu39/GC-Constrained-PIHMC/tree/94337e7e87eeb5f3776bd364145f9650333b156b),
  commit `94337e7e87eeb5f3776bd364145f9650333b156b`: shared electron number,
  mean-bead-energy grand canonical sampling and DeePMD frame-parameter design.
  No license file was present in the inspected tree. PyRPMD uses a symmetric
  additive proposal with out-of-domain rejection, rather than the source's
  truncated proposal and proposal-width correction.
- [TP-RPMD](https://github.com/sxu39/TP-RPMD/tree/ae3d6f0dd0b66401094548f394c99e17e1f2a7a1),
  commit `ae3d6f0dd0b66401094548f394c99e17e1f2a7a1`: number-dependent energy and
  dE/dN interfaces. Modified LAMMPS files retain GPL notices. PyRPMD does not
  reproduce or redistribute that extended electronic dynamics implementation.
- [pyPCET](https://github.com/shsgroup/pyPCET/tree/031a679eab50e210aa7f76698ef5f302de31a460),
  commit `031a679eab50e210aa7f76698ef5f302de31a460`, GPLv3: independent reference
  for the already-existing local golden-rule PCET model and its documented
  cross-validation; no new copy of this functionality is added here.

Full model definitions and limitations: `docs/electrochemistry.md`.

### General methods

- Suleimanov, Allen and Green, *RPMDrate*, CPC 184, 833–840 (2013),
  https://doi.org/10.1016/j.cpc.2012.10.017
- Steffen, *Caracal*, JCTC 19, 5334–5355 (2023),
  https://doi.org/10.1021/acs.jctc.3c00568
- Korol, Bou-Rabee and Miller, *Cayley modification*, JCP 151, 124103 (2019),
  https://doi.org/10.1063/1.5120282
- Suleimanov et al., *Direct RPMD trajectories*, JPCL 9, 2133–2137 (2018),
  https://doi.org/10.1021/acs.jpclett.8b00783


## Optional native Caracal PES generation

`pyrpmd.pesgen` builds a user-supplied Caracal checkout pinned to
`7f95ce9818b7f6d81d7cb3b634f360373c090820`; upstream source and compiled binaries are
not shipped in the PyRPMD wheel. New orchestration, IPC wrapper and reference-data
code is PyRPMD MIT code. The archived safety patch changes charge-input handling
and an allocation, not the original energy equations. Caracal's core copyright
(Julien Steffen; Stefan Grimme for QMDFF) and MIT notice, and all separately bundled
third-party license/header notices, remain applicable. Generated native bundles
include collected notices and identify the full upstream source commit; they do
not relicense dependency code under PyRPMD's license. PySCF is an optional separately
installed dependency. Cite the reference electronic-structure method and software
as well as QMDFF (10.1021/ct500573f), dE-EVB (10.1039/C5CP02580J), TREQ
(10.1063/1.5092589), and Caracal (10.1021/acs.jctc.3c00568), as applicable.

## NaH2 LEPS 5G molecular diabatic potential

`src/pyrpmd/potentials/nah2_leps.py` ports the fitted NaH2 LEPS 5G equations
from [ChemPotPy](https://github.com/shuyinan/chempotpy), pinned to commit
`4716d22e87ae01770cad9ec995c4a02a8e479296`. The source is
`chempotpy/NaH2/NaH2_LEPS_5G_1992_DPEM.f`, SHA256
`b98e2cb6a7355d868346b2a901441998705f9dead1dd233146285fd618d08f61`.
The original Fortran file and its license are retained unchanged in
`benchmarks/molecular_nonadiabatic/vendor/chempotpy/` for independent validation.
The port and original equations retain the upstream Apache License 2.0 terms;
the full license is included in `src/pyrpmd/potentials/_licenses/` and package
distributions. Other PyRPMD orchestration and interfaces remain under the
repository license. See the vendor `NOTICE.md` for exact provenance.

Cite the original NaH2 potential publication
[JCP 96, 2895–2909 (1992)](https://doi.org/10.1063/1.461986) and its
[1994 erratum](https://doi.org/10.1063/1.467282), along with ChemPotPy when using
its implementation. The fitted surface describes two doublet states of neutral
NaH2. It is a specific molecular potential, not a general electronic-structure
model or a fitted SOC Hamiltonian.

## Numerical PIGLET reference parameters from i-PI

`benchmarks/condensed_phase/piglet_4_750K.json` contains numerical A/C matrices
from the i-PI developers' CP2K NPT example,
`examples/clients/cp2k/npt_piglet/input.xml`, Git blob
`87d27b7d1f3c42c3ad5a241dced2e359d932b30f`:
https://api.github.com/repos/i-pi/i-pi/git/blobs/87d27b7d1f3c42c3ad5a241dced2e359d932b30f.
The A entries are unchanged; C was divided by P*T=3000 K for PyRPMD's
dimensionless covariance convention. The associated benchmark scales A by
the explicit temperature ratio; it performs no parameter fitting. No i-PI
integrator, thermostat or estimator implementation is redistributed.

i-PI's `licenses/LICENSE.md` (blob
`8ec3be6733d9c8b03101a803cf75935dd5843f2d`) explicitly offers GPL or MIT at
the user's choice. These parameter data are used under the MIT option.
The complete upstream MIT permission/warranty text (blob
`3a85b00ea712eda2ef237d599d7cd5219d1720ee`) is retained unchanged in
`benchmarks/condensed_phase/ipi_MIT_license.txt`. Attribution: i-PI developers,
https://github.com/i-pi/i-pi. Cite Ceriotti and Manolopoulos, PRL 109, 100604
(2012), https://doi.org/10.1103/PhysRevLett.109.100604, when using PIGLET.
See also `native/thermal-NOTICE.md` for the MIT-licensed C++ barostat convention
reference in `native/thermal.hpp`.

