# Output, analysis and interpreting results

## Summary and run identity

```python
from pyrpmd import analyze_run

summary = analyze_run("my-first-run/run")
print(summary["task"])
print(summary.get("converged"))
print(summary.get("warnings", []))
print(summary.get("files", {}))
```

Every workflow writes its final summary to `results/summary.json`. The high-level entry points add
the software version, output path, preset and input diagnostics; the task adds its physical results,
statistics and file index. Report a result together with its units, unresolved fraction, fitting
window and normalization.

| Path | Contents |
| --- | --- |
| `manifest.json` | Software and dependencies, task identity, hashes of referenced files, native capabilities |
| `input/resolved.json` | Configuration with units and defaults resolved |
| `input/system.json` | Molecular or periodic system; PCET uses `input/model.json` |
| `input/original.*` | Copy of the original input file |
| `checkpoints/` | Task state, random streams and stage checkpoints |
| `samples/`, workflow data directories | Saved trajectories, windows and other task data |
| `summary.json` (top of the run directory) | Summary written by the workflow; an unfinished network writes `network-progress.json` |
| `results/summary.json` | The workflow summary plus software version, output path, preset and input notes; `analyze` reads it first |

Check `status`, sample sizes and failed or unresolved counts in the summary, and resume interrupted
runs with `pyrpmd resume`.

## FES: density, probability mass and free energy

Gridded FES methods (`umbrella`, `metadynamics`, `opes`, `abf`, `eabf` and `ves`) write `fes.npz`, `fes.csv` and `fes.json` (`umbrella` also writes `fes.h5`; `steered` writes `steered.npz` and endpoint work estimates in `summary.json`); `files` in the summary gives the paths. The CSV has one coordinate column per CV and these columns:

| Column | Meaning |
| --- | --- |
| `cv0_bohr`, … | Grid centers; the column name carries the unit |
| `free_energy_hartree` | Relative free energy from the probability density |
| `uncertainty_hartree` | Block-bootstrap standard error (`1 SE`) for umbrella sampling, or independent-replica spread (`1 SD`) for MetaD/OPES/ABF/eABF/VES; `NaN` when unavailable |
| `masked` | Cells without sampling support or excluded by diagnostics (`1` masked, `0` supported) |
| `uncertainty_masked` | Cells where the primary uncertainty is unavailable (`1` masked, `0` available) |
| `raw_count` | Number of samples in the cell |

The archive `fes.npz` (and `fes.h5` for umbrella sampling) additionally stores the multidimensional arrays `probability_mass`, `density`, `edges_0` (…), `standard_error` and `replica_spread`. Probability mass and density differ by the cell volume. Compare FES curves on the same CV, binning
and measure; gas-phase rates use the separate `rate_flux` PMF (`rate_pmf.csv` uses `standard_error_hartree`).

```python
import numpy as np
from pyrpmd import analyze_run

summary = analyze_run("my-first-run/run")
table = np.genfromtxt(summary["files"]["table"], delimiter=",", names=True)
supported = table["masked"] == 0
print("supported bins:", int(supported.sum()))
print(table["free_energy_hartree"][supported])
```

When the window overlap graph is disconnected, add bridging windows or sampling to join the
segments into one free-energy surface.

Rebinning reuses the saved samples without calling the PES:

```bash
pyrpmd analyze my-first-run/run --recompute --bins 8 --bootstrap 20
```

The bootstrap gives the statistical error of the saved samples. When no valid error exists, the
field is `null`.

## Reaction rates: PMF and recrossing

Saved gas-phase rate runs can be reanalyzed with `pyrpmd rate-postprocess RUN --bootstrap 200`.
[2D rate postprocessing](../rate-postprocessing.md) describes dividing-curve integration,
reference normalization and signed channel fluxes. Results are written separately while preserving
the original energy and convergence diagnostics. When a rate run has post-hoc subspace quantum
correction artifacts under `RUN/subspace/` (written by `[rate.subspace_correction]`,
`pyrpmd run ... --stage subspace`, or `pyrpmd subspace-correct`) or
`RUN/rate_quantum_corrected.json` (the default destination of `correct_rate_run`),
`pyrpmd analyze RUN` (`analyze_run`) dynamically attaches the latest `subspace_correction`
status and valid `quantum_corrected_rate` without modifying `summary.json` or
`results/summary.json`; see [Subspace rate correction](../subspace-correction.md).

Gas-phase `rate` follows the Bennett–Chandler procedure: the static PMF/QTST factor and the dynamic
transmission coefficient together give the rate. Check the PMF measure, dividing surface, reactant
normalization, constrained parents and recrossing plateau. `site_rate` and `surface_rate` use an
explicit reactant basin and one directed boundary and give first-order rates in `s^-1`.

Summaries report finite-time estimates, signed κ, plateau detection, failed bootstrap draws and
missing joint intervals as they occur. In basin normalization, each PMF bootstrap draw computes the
density and the basin integral together to keep their covariance. The joint error combines the
PMF/QTST and κ bootstraps as independent samples, with the parent burn-in and independence
assumptions recorded in `rate_uncertainty`. Field names for each workflow are listed in
[Workflows](workflows.md) and [Materials and surfaces](periodic.md).

For dRPMD, read the product, nonreactive, unresolved and failed counts in `counts` together with
`results/channels.csv` and the classification rules. Unresolved and failed trajectories are counted
separately from nonreactive ones, and chemical rates and cross sections need explicit classification
rules. `network` reports each entrance, channel and TS separately.

With NRPMD enabled, also read `summary["nonadiabatic"]` and `results/electronic_channels.csv`.
Electronic populations are signed MMST estimators and can fall outside [0,1]. When trajectories
failed or remain unresolved, the final state-resolved rates or cross sections are empty and the
observed contributions are reported. See [Nonadiabatic NRPMD](nonadiabatic.md).

## Projecting a saved FES

```bash
pyrpmd project runs/meta3d --axes 0 1 --output runs/meta3d-xy
```

`project` integrates the probability density of a saved CV-density FES over the axes you do not
keep (log-sum-exp with bin-width volume factors) and writes `pmf.csv`, `pmf.npz` and
`summary.json` to a new directory. `--selection mask.npy` restricts the integration to a Boolean
channel domain with the full source shape. Slices with missing support are withheld; no radial
Jacobian is added. The PES is never called.

## Automatic figures and reports

```bash
pyrpmd report runs/manual-first
pyrpmd report runs/a runs/b --labels H D --series H D --output reports/kie --kie H D
```

`report` reads saved results only and writes figures (PNG/PDF by default), `index.html` and
`report.json`; `run --report` and `analyze --report` do the same at the end of a command. It needs
the `plots` extra. Styles, unit options, reference CSVs and the scientific checks applied to each
figure are in [Automatic analysis and figures](analysis-reports.md).

## PIMD and diffusion

The PIMD primitive and centroid-virial estimators give physical thermodynamic energies; the ring
Hamiltonian is a propagation diagnostic. PIMD uses a fixed cell unless an explicit supported
barostat selects NPT; read the reported ensemble and, for NPT, the saved cell, volume and pressure.
Kinetic-energy estimators count mobile atoms only. The [materials chapter](periodic.md)
distinguishes the default and native sampling engines.
The native engine streams its records under `samples/native_pimd_NNNN/`; see the
[native PIMD engine](periodic.md#native-pimd-engine) output contract.

Diffusion saves continuous, unwrapped centroid positions and velocities. The MSD fit needs the
long-time diffusive regime, and `analysis_status` flags ballistic motion and unstable fits. The VACF
integral and the between-replica error give two further checks.

Ordinary diffusion production is unthermostatted. With `[electronic_friction]`, energy exchange
with the electronic bath replaces the NVE conservation diagnostic.

```bash
pyrpmd analyze runs/diffusion --recompute \
  --fit-range '10 fs' '100 fs' --axes 0 1 --atoms 0 --max-lag 100
```

This template reanalyzes a diffusion run with enough data; the fit range must lie within the saved
lag times, and the axes and atoms must exist. Reanalysis can reselect the saved atoms, axes, fit
window and bootstrap; the time resolution is set by the saved interval. (`--bins` applies to FES
and metadynamics.) Fields and statuses are described in the [materials chapter](periodic.md).

## PCET and metadynamics

PCET saves the proton spectra, wavefunctions, channel contributions and scan results. For rates that
underflow to 0, read the log rate. The spectral grid, number of states and tail checks measure the
numerical convergence of the local model.

Metadynamics saves the HILLS, the bias and the finite-time bias FES. `analyze --recompute`
re-evaluates the saved bias; bootstrap must stay 0.

## A reproducible report

Record the code commit, installed dependencies, potential source and hash, input and units, run
identity, bead number and time step, equilibration and production lengths, independent replicas,
window or fitting scheme, every diagnostic and every missing quantity. When comparing two results,
state which scientific parameters changed and which were reanalysis settings. Run the convergence
series in [Scientific conventions](science.md) before reporting physical predictions.

## Primary sources and reproduction tasks

Statistical analysis cites MBAR, autocorrelation and block-resampling foundations; the synchronized treatment of shared histories is a package implementation choice. H5MD is a data-format source. A report or export cannot promote an unconverged physical result.

- [M. R. Shirts; J. D. Chodera (2008), Statistically optimal analysis of samples from multiple equilibrium states](references.md#samp-mbar2008). [DOI](https://doi.org/10.1063/1.2978177).
- [C. J. Geyer (1992), Practical Markov Chain Monte Carlo](references.md#samp-geyer1992). [DOI](https://doi.org/10.1214/ss/1177011137).
- [D. N. Politis; J. P. Romano (1992), A Circular Block-Resampling Procedure for Stationary Data](references.md#samp-cblock1992).
- [P. de Buyl; P. H. Colberg; F. Höfling (2014), H5MD: A structured, efficient, and portable file format for molecular data](references.md#h5md2014). [DOI](https://doi.org/10.1016/j.cpc.2014.01.018).

Calculation tasks: [samp-statistics](reproduction.md#task-samp-statistics) · [samp-mbar](reproduction.md#task-samp-mbar) · [h5md-export](reproduction.md#task-h5md-export) · [engineering](reproduction.md#task-engineering).
