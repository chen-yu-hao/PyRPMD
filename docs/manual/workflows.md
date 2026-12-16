# Gas-phase reactions, free energies and enhanced sampling

This chapter covers `rate`, `drpmd`, `fes`, `network` and `metadynamics`. Run the commands from the
repository root and give each calculation a new output directory. Periodic materials and fixed
surfaces are in [Materials and surfaces](periodic.md), local electrochemistry in [PCET](pcet.md),
and units and normalization in [Scientific concepts](science.md).

## Gas-phase RPMD rate: `rate`

For two distant reactant fragments and a transition-state reference structure, `rate` runs the
Bennett–Chandler procedure: it prepares the reaction coordinate, samples an umbrella PMF, generates
constrained parent configurations and launches pairs of unbiased recrossing children. The rate is
$k_{\mathrm{RPMD}}=k_{\mathrm{QTST}}\kappa$.

### Run the example

```bash
pyrpmd validate examples/rate/pilot.inp --check-pes
pyrpmd prepare examples/rate/pilot.inp --pilot
pyrpmd run examples/rate/pilot.inp --output runs/manual-rate
pyrpmd analyze runs/manual-rate
pyrpmd resume runs/manual-rate
```

The [input](https://github.com/chen-yu-hao/PyRPMD/blob/main/examples/rate/pilot.inp) uses the
analytic potential `toy_exchange.py`, starts from `ts.xyz`, and uses 4 beads with short sampling so
it finishes in about 15 s. `prepare --pilot` runs the numerical preparation.

Starting from a TS guess, numerical preparation refines nonstationary coordinates
with P-RFO, checks the forces and unstable mode of a numerical Hessian, and
descends in both directions to identify the two entrance fragments. A pair of
`system.reactant` and `system.product` geometries instead starts a CI-NEB search
followed by P-RFO and the same saddle checks. The optimized TS supplies the rate
coordinate and sampling reference. When the channel is ambiguous, give
`reaction.fragments`, `forming_bonds` and `breaking_bonds` explicitly.

The [transition-state search guide](../transition-state-search.md) includes
controls, atom-mapping requirements, limitations and a runnable endpoint example:

```bash
pyrpmd prepare examples/rate/from_endpoints.inp --pilot
pyrpmd run examples/rate/from_endpoints.inp --output runs/manual-endpoint-rate
```

### Setting up your own system

| Input part | Determines | Check |
| --- | --- | --- |
| `system.transition_state` | TS guess and atom order | Consistency with the PES, isotopes and bonds formed/broken |
| `system.reactant`, `system.product` | Full endpoint geometries for CI-NEB | Matching atom order, common coordinate frame, intended basins |
| `reaction.preparation` | Refinement, path-search and connectivity controls | Converged forces, one unstable mode, matching endpoint connectivity |
| `reaction.fragments`, bonds | The entrance fragments and the reaction coordinate | 0-based indices, atom conservation, channel definition |
| `reaction.rinf` | Asymptotic normalization distance | Fragment decoupling and long-range potential as it varies |
| `umbrella` | Window centers, range, stiffness | Connected support from the reactant reference to the dividing surface |
| `sampling` | Equilibration, production, save interval and replicas per window | Distribution shapes, effective sample size, independent repeats |
| `rate.pmf_method` | `ui` or `mbar` | UI's Gaussian-window assumption; MBAR bins and support |
| `rate.auto` | Automatic AUS + recrossing controller (`beta`, `true` or `[rate.auto]` table) | [Automatic AUS rate calculations](../automatic-rate.md), `sampling_converged` vs physical convergence, `resume --adaptive-max-rounds` / `--auto-max-rounds` |
| `recrossing` | Parent count, sampling interval, child pairs, propagation time | Independent parents, a stable plateau, energy errors |
| `rate.subspace_correction` | Optional exact 1D/2D subspace quantum rate correction $C_S=k_{\mathrm{QM}}(H_S)/k_{\mathrm{RPMD}}(H_S)$ | Validity gates (`path`, `bath`, `grid`, `ribbon`, `surface`, `solver`), `truncation_min` at low $T$, nested 1D/2D sensitivity |

The rate PMF uses the `rate_flux` measure, which includes the mass-weighted flux metric; a generic
`fes` uses `cv_density`. `rate.pmf_method="mbar"` switches the PMF estimator within the same
measure. Set a fixed dividing surface with `recrossing.dividing_surface`; otherwise the workflow
places it at the PMF maximum within `rate.pmf_search_range` (default: the umbrella-center range).

Parents are sampled with a constraint on the dividing surface. Each child pair draws unconstrained
Maxwell momenta and launches with `+p` and `-p`, without thermostat or umbrella.

### Output

| File / summary field | Meaning |
| --- | --- |
| `preparation.json` | Optimized TS, CI-NEB path/energies and P-RFO diagnostics when searched, Hessian eigenvalues, descent endpoints and identified reaction |
| `rate_pmf.csv`, `rate_pmf.npz` | Rate PMF, support region and related arrays |
| `rate_pmf.json` | PMF barrier and error, $k_{\mathrm{QTST}}$, dividing surface `xi_star` and diagnostics |
| `recrossing.csv`, `recrossing.npz` | Full $\kappa(t)$ curve, errors and bootstrap information |
| `umbrella/` | Per-window sampling, checkpoints and intermediate analysis |
| `results/summary.json` | Run summary, warnings and diagnostics |
| `kappa`, `plateau_detected` | Final transmission coefficient and whether a plateau was found |
| `rate_estimate_cm3_s` | Finite-time rate estimate |
| `rate_cm3_s` | The rate, when the plateau and energy diagnostics pass; otherwise `null` |
| `rate_standard_error_cm3_s`, `rate_percentile_95_ci_cm3_s` | Joint PMF/recrossing error and percentile interval; `null` if any PMF draw is rejected or uncertainty support is insufficient |
| `supported_draw_rate_standard_error_cm3_s`, `supported_draw_rate_percentile_95_ci_cm3_s` | When PMF draws are rejected, diagnostics conditional on the accepted draws having complete PMF support and a valid fit; not unconditional confidence intervals |
| `conditional_rate_standard_error_cm3_s` | Recrossing error with the QTST factor held fixed |
| `rate_uncertainty` | Error availability, requested/attempted/valid/rejected bootstrap counts and qualifying notes |
| `pmf.adaptive_umbrella` | Adaptive pilot and independent production diagnostics in the final summary; also `adaptive_umbrella` in `rate_pmf.json` and `umbrella/summary.json` |
| `subspace/` (`rate_quantum_corrected.json`, `subspace_pipeline.json`, `status.json`) | Subspace quantum correction factor $C_S$, validity gates, solver plans and corrected rate when `[rate.subspace_correction]` or `pyrpmd subspace-correct` is used |

Rates are in `cm^3 molecule^-1 s^-1`. If the PMF overlap is disconnected or the dividing surface
lacks support, add windows or sampling before reading a rate.
For an adaptive run, inspect `pmf.adaptive_umbrella.production_target_met` separately from
`pilot_target_met`. A non-null rate or a successful pilot does not establish production sampling
or physical convergence. See the [acceptance procedure](science.md#assessing-adaptive-umbrella-results).

The mathematics is in the
[rate conventions](science.md) and
the [UI / MBAR notes](../rate-pmf-selection.md).
The [H₃/BKMP2 benchmark](https://github.com/chen-yu-hao/PyRPMD/blob/main/benchmarks/h3/README.md)
runs the full workflow on a published reactive potential.

### Extending fixed-window rate production

Continue the existing umbrella streams to a larger production budget with:

```bash
pyrpmd extend runs/manual-rate --production-steps 200000
pyrpmd resume runs/manual-rate
```

The target is **200000 total production steps per existing window and replica**, excluding
equilibration. For example, a stream with 50000 completed production steps advances by another
150000 steps. The saved positions, momenta, random-generator state and sampling cadence continue
from their checkpoints. Existing umbrella samples are retained in append-only chunks; the original
resolved input and run manifest remain unchanged, with the authorized budget recorded separately.

This extension supports fixed-window, one-dimensional gas-phase `rate` runs with local umbrella
sampling. Adaptive umbrellas, replica exchange and an externally supplied PMF are unsupported.
The window centers, stiffnesses, replica count and scientific settings stay fixed. Repeating the
latest authorized target resumes interrupted work or returns its completed result; a smaller target
is rejected. Ordinary `resume` recognizes that target even after the extension has completed.

Every strictly larger target creates a fresh result generation: it reconstructs the PMF and
regenerates constrained parents and recrossing children, including when the dividing surface is
unchanged. An automatically selected `xi_star` may move with the new PMF; a configured
`recrossing.dividing_surface` stays fixed. Earlier result generations are preserved, and the new
generation becomes active only when complete. This keeps each recrossing calculation associated
with the PMF and umbrella endpoints that produced it.

After an extension, `results/summary.json` identifies the current published result. Its
`rate_extension.generation` gives the committed directory, for example
`extensions/rate/production-000000200000/`; read that directory's `rate_pmf.*`, `recrossing.*`
and `umbrella/` for the extended calculation. Root-level PMF and recrossing files retain the
original result. `report` and `rate-postprocess` select the published generation automatically.
During the first pending extension, if the original `umbrella/fes.h5` is unavailable, reports
withhold raw traces from shared checkpoints that have advanced beyond the original budget;
the original PMF and recrossing remain available.

The command extends umbrella production only. It does not increase parent/child counts or their
propagation time, and it does not automatically refresh a containing rate study's aggregate results.
Inspect PMF support, the recrossing plateau and the uncertainty diagnostics again; a larger budget
does not by itself establish convergence or make a withheld rate available.

### Subspace quantum rate correction

To correct the full-dimensional RPMD rate for deep tunnelling, corner cutting or reaction-coordinate
resonances with an exact 1D or 2D quantum calculation ($k \approx k_{\mathrm{RPMD}} \times C_S$,
$C_S = k_{\mathrm{QM}}(H_S)/k_{\mathrm{RPMD}}(H_S)$), choose one of three entry points:

1. **In the same `.inp` (`[rate.subspace_correction] enabled = true`):** automatically enables
   `output.centroid_path = true` before umbrella sampling and runs the subspace solve after
   recrossing (`examples/rate/subspace.inp`).
2. **Postprocessing an existing rate run:** re-run only the subspace stage after editing subspace
   controls with `pyrpmd run calculation.inp --stage subspace`, or run the standalone command
   `pyrpmd subspace-correct correct.toml` on any saved rate directory recorded with
   `output.centroid_path = true` (or using `path.source = "mep"`).
3. **Python API (`pyrpmd.analysis`):** construct $H_S$ directly from a PES and saddle without
   umbrella sampling (`project_linear_subspace`, `project_path_subspace`, `subspace_correction`,
   `correct_rate_run`).

All dimensional controls in `[rate.subspace_correction.*]` use bare atomic units (`bohr * sqrt(m_e)`
for path steps and grid spacings, `Eh` for `truncation_min` and `soft_mode_frequency`, `bohr` for
`hessian_displacement`, and `K` for `crossover_temperature`). See
[Subspace rate correction](../subspace-correction.md) for the complete parameter and unit tables,
validity gates, and low-temperature convergence rules.

## Direct collisions: `drpmd`

`drpmd` samples parent chains of two reactants and launches independent collisions from them, then
classifies the products. The launch distribution decides whether the result is a thermal rate or a
fixed-energy cross section. For collisions from a selected incoming diabatic electronic state on a
coupled matrix potential, use the experimental [NRPMD extension](nonadiabatic.md).

```bash
pyrpmd validate examples/drpmd/free_scattering.inp --check-pes
pyrpmd run examples/drpmd/free_scattering.inp --output runs/manual-scattering
pyrpmd analyze runs/manual-scattering
pyrpmd resume runs/manual-scattering
```

The [free-scattering example](https://github.com/chen-yu-hao/PyRPMD/blob/main/examples/drpmd/free_scattering.inp)
uses `V=0`, so every collision is nonreactive; it exercises launching, propagation, completion and
restart.

`collision.trajectories` is the total number of collisions across all parent chains; the example
splits five collisions over two parents as 3+2. `sampling.equilibration` is the first
thermalization of each parent, and `sampling.interval` is how far a parent advances between two
launches. If you omit `sampling.parents`, a new thermal run uses two chains or one for a
single collision. Set the number of chains explicitly for a different sampling design.

| `collision.sampling` | Launch distribution | Result |
| --- | --- | --- |
| `thermal_flux` | Relative energy $E\sim\mathrm{Gamma}(2,k_BT)$ | Thermal flux-averaged rate |
| `maxwell` | Maxwell distribution of relative velocities | Thermal rate weighted by each trajectory's speed |
| `fixed_energy` | Explicit `collision.energy` | Cross section at that collision energy |

`system.separation` is the initial radial COM distance R0, including the impact-parameter
contribution; `collision.bmax` must be smaller than R0. Impact parameters are sampled uniformly in
$b^2$. Converge R0, bmax and the maximum propagation time separately.

The built-in connectivity classifier uses bond cutoffs, a separation condition and a persistence
time. Isomers with the same formula and exchange channels between identical elements need a custom
classifier through `outcomes.factory`. Without explicit rules, PyRPMD infers cutoffs from covalent
radii, labels the outcomes as candidates and withholds chemical rates and cross sections.

In `results/summary.json`, read `counts`, `all_trajectories_resolved` and `classification`, then
`total_reaction` and `channels`. Channel thermal rates are in `rate_cm3_molecule_s`, fixed-energy
cross sections in `cross_section_bohr2`. Unresolved and failed trajectories are counted separately
and give observed lower and possible upper bounds. `parent_cluster_bootstrap95` accounts for the
correlation between trajectories from one parent.

`results/channels.csv` lists each channel's count, point estimate and bounds. The run directory also
keeps `states/initial-*.npz`, `trajectories/` and checkpoints, so every trajectory's initial state
and classification can be inspected. See the
[dRPMD example notes](https://github.com/chen-yu-hao/PyRPMD/blob/main/examples/drpmd/README.md).

Without a `[collision]` section, a pilot runs 4 `thermal_flux` trajectories with
`max_time="100 fs"` and `bmax=R0/4` and reports no thermal rate; see the defaults in
[Input](input.md#defaults).

### Selected vibrational initial states

`initial_ensemble.method = "ne_rpmd"` prepares a harmonic ring-polymer ensemble
with a random-phase centroid excitation. `method = "qct"` prepares a one-bead
quasi-classical control. Both use independent initial conditions at a fixed
collision energy and skip the thermal parent chain. This experimental method
selects approximate incoming vibrational states with zero centroid angular
momentum; it does not assign final quantum rovibrational states.

```bash
pyrpmd validate examples/state_selected/ne_rpmd.inp
pyrpmd state-check examples/state_selected/ne_rpmd.inp --time '10 fs' --samples 8 --output runs/state-check.json
pyrpmd run examples/state_selected/ne_rpmd.inp --output runs/selected
pyrpmd extend runs/selected --max-time '4 fs'
```

For NE-RPMD, supply `initial_ensemble.beta` explicitly and omit top-level
`temperature`: beta is an auxiliary preparation/ring parameter here. Provide
fragment Hessians or explicit mass-weighted normal modes, actual isotope masses
and `vibrational_quanta`. QCT requires one bead; NE-RPMD requires at least two.
The examples use a nonreactive Morse model and demonstrate mechanics only.

`state-check` propagates separated reactants on the full PES without collision
velocity, then projects sparse observations onto the reference. `extend` changes
only the allowed total propagation time, retaining saved q/p and classifier
persistence for unresolved trajectories. Finished or failed trajectories are not
relaunched. All launches stay in cross-section denominators; unknown-outcome
bounds and eligible statistical intervals are reported separately. Native
production uses the same C++ blocks as thermal dRPMD.

The [state-selected method reference](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/state-selected.md)
gives equations, approximation limits and literature; the
[example notes](https://github.com/chen-yu-hao/PyRPMD/blob/main/examples/state_selected/README.md)
explain configuration and native PES use.

## One- and two-dimensional free energies: `fes`

`fes` with `method="umbrella"` runs umbrella sampling on one to three CV dimensions and unbiases the samples with MBAR, giving the
probability-density free energy of those coordinates.

```bash
pyrpmd validate examples/fes/harmonic2d.inp --check-pes
pyrpmd run examples/fes/harmonic2d.inp --output runs/manual-fes
pyrpmd analyze runs/manual-fes --recompute --bins 20 20 --bootstrap 50
```

The [2D harmonic input](https://github.com/chen-yu-hao/PyRPMD/blob/main/examples/fes/harmonic2d.inp)
defines centroid x/y CVs, a 3×3 umbrella grid and two replicas per window. `umbrella.stiffness` is a
scalar, a diagonal array or a full symmetric positive-definite matrix. Place windows over the whole
region you want to analyze.

Results are in `fes.csv`, `fes.npz` and `fes.h5`, with `free_energy`, `probability_mass`, `density`,
bin edges, counts and `mask`. Check that the overlap is connected and look at the effective sample
size of each time series and the weighted ESS. Cells without support are masked (NaN), and
`overlap_connected=false` means some groups of windows share no common normalization.

`analyze --recompute` rebuilds the analysis from the saved window checkpoints with new bins, count
thresholds or bootstrap settings, without calling the PES.

### PILE-L and replica-exchange umbrellas

FES keeps Andersen as its default thermostat. Set `sampling.thermostat="pile-l"`
to use the existing BCOCB/BAOAB integrator. For fixed windows, add
`[replica_exchange]`, `enabled=true`, and `interval_steps=50` to exchange
complete ring configurations and momenta at the same temperature.

Here, `sampling.replicas` counts independent exchange ensembles. Windows in
one ensemble propagate sequentially, and analysis resamples their time blocks
synchronously. Checkpoints save and restore the whole ensemble together.
Exchange trajectories do not represent physical reaction times. Adaptive
window insertion and the `rate_flux` measure cannot be combined with REUS.
See [replica exchange](../replica-exchange.md) for the accepted input and
method limits.

```bash
pyrpmd run examples/fes/replica_exchange_2d.inp --output runs/manual-reus
pyrpmd resume runs/manual-reus
```

### Adaptive umbrella sampling

The adaptive workflow inserts windows and lengthens pilots according to the pilot overlap and
effective sample sizes, then freezes the windows and runs production on fresh independent streams:

```bash
pyrpmd run examples/fes/adaptive_harmonic.inp --output runs/manual-adaptive
pyrpmd resume runs/manual-adaptive
pyrpmd analyze runs/manual-adaptive --recompute --bins 30 --bootstrap 20
```

`adaptive-plan.json` records each round's decisions, windows, seeds and checksums. Production uses
only its own samples. If `max_rounds` or `max_windows` runs out before the targets are met, the task
stops without starting production and records `failure_reason` in the plan.

Defaults allow 8 rounds and 128 windows. Insufficient effective samples increase the pilot
length up to `max_pilot_steps`; pure placement changes keep the current length. An exhausted
pilot can continue with increased limits, for example
`pyrpmd resume runs/manual-adaptive --adaptive-max-rounds 12 --adaptive-max-windows 192`,
while retaining completed checkpoints. Production ESS is reported separately. Enhanced sampling
uses a 1000 fs production budget when omitted; inspect the resulting statistics before increasing it.

Adaptive umbrellas work for `fes`, surface `fes` and the `rate` PMF, and refine windows inside the
declared domain; `surface_rate` and `site_rate` use fixed windows. Parameters are in the
[enhanced-sampling specification](../enhanced-sampling.md).

## Several entrances and TSs: `network`

`task="network"` runs several gas-phase bimolecular rate problems as one restartable calculation.
Each path runs its own PMF and recrossing and keeps its own entrance normalization, PES, TS geometry
and errors.

```bash
pyrpmd prepare examples/network/two_entrances.py --pilot
pyrpmd run examples/network/two_entrances.py --output runs/manual-network
pyrpmd analyze runs/manual-network
pyrpmd resume runs/manual-network
```

The [example](https://github.com/chen-yu-hao/PyRPMD/blob/main/examples/network/two_entrances.py) has
two entrances with two analytic TS/PES each. All paths share the ordered elements, isotope masses,
charge and multiplicity. Each entrance can set its own fragments and `rinf`; each TS its own
structure, bonds formed and broken, PES and symmetry factor. Different stoichiometries or isotope
inventories go in separate tasks.

The PES is inherited global → entrance → TS, and a more specific `potential` table replaces the one
above it entirely. Sampling and rate tables can be overridden at each level. `parallel` and block
settings belong to the shared configuration.

Results are indexed as `matrix[entrance][channel]["transition_states"][ts_id]`. Each path runs in
`paths/<entrance-id>/<ts-id>/`, and `network-progress.json` records the finished paths; a restart
reuses them and continues the rest.

Fluxes through different dividing surfaces can overlap, so PyRPMD reports each TS separately
(`aggregation="separate"`) and leaves `total_rate_cm3_s` and `summed_rate_cm3_s` as `null`. See the
[reaction network definition](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/reaction-networks.md).

## Metadynamics

The old `task="metadynamics"` is a deprecated alias. Shared-bias multiple walkers,
common result files and checkpoint compatibility are described in the
[unified enhanced-sampling guide](../enhanced-sampling.md).

`task="fes"` with `[fes] method="metadynamics"` supports standard and well-tempered modes on one to three CVs, with
several replicas that each build their own bias history. Periodic cells and fixed atoms
are supported; CV periodicity and atomic PBC are declared separately. Sampling uses
Andersen, Nosé–Hoover chains or PILE-L, with optional quadratic walls on length CVs.

```bash
pyrpmd validate examples/metadynamics/well_tempered_2d.inp
pyrpmd run examples/metadynamics/well_tempered_2d.inp --output runs/manual-meta
pyrpmd analyze runs/manual-meta --recompute --bins 30 30
pyrpmd resume runs/manual-meta
```

| Parameter | Meaning |
| --- | --- |
| `metadynamics.cvs` | Names of one to three declared CVs |
| `mode` | `standard` or `well_tempered` |
| `sigma` | Gaussian width per CV, with units |
| `height` | Hill height |
| `pace` | Completed production steps between depositions |
| `bias_factor` | $\gamma>1$ in WT mode; omitted in standard mode |
| `grid.ranges`, `grid.bins` | Optional bounded bias domain and interval counts for 1D/2D Hermite grid acceleration |
| `analysis.method` | `bias_estimate` |
| `analysis.bootstrap` | 0 |

Hills start with production: the first is deposited after step `pace` completes, and all force
evaluations within a step see the same history. On restart, the bias history in
`checkpoints/metadynamics_XXXX.npz` is authoritative; `replicas/XXXX/HILLS.csv` is rebuilt from it.

The free-energy estimate is $F\approx -V+C$ in standard mode and $F\approx-\gamma V/(\gamma-1)+C$ in
WT mode. `fes.npz` / `fes.csv` hold the finite-time estimate and the support mask. Replicas are
aligned on their common support and compared there; `replica_spread` measures the spread between
replicas.

The history-dependent bias runs in a Python time-step loop with compiled substeps, so
`loop_backend="native"` is rejected. Direct summation costs grow with the number of hills; the
optional [grid backend](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/grid-metadynamics.md)
keeps lookup work independent of history length. Grid resolution introduces a numerical approximation
that needs its own refinement check. Metadynamics outputs free-energy estimates only. A 3D
estimate can be reduced to one or two CVs with `pyrpmd project RUN --axes 0 1 --output NEW`; see
[Output and analysis](results.md#projecting-a-saved-fes). Methods and restart timing are in the
[enhanced-sampling specification](../enhanced-sampling.md).

## Primary sources and reproduction tasks

The rate pipeline combines reactive-flux factorization, RPMD dynamics and bimolecular normalization. dRPMD originated with H2 + H3+; the H + H2 examples are a different system. Adaptive umbrella placement is a package-specific MBAR/overlap composition, not OGRe, and histogram MBAR is not a separate WHAM implementation.

- [C. H. Bennett (1977), Molecular Dynamics and Transition State Theory: The Simulation of Infrequent Events](references.md#bennett1977). [DOI](https://doi.org/10.1021/bk-1977-0046.ch004).
- [D. Chandler (1978), Statistical mechanics of isomerization dynamics in liquids and the transition state approximation](references.md#chandler1978). [DOI](https://doi.org/10.1063/1.436049).
- [I. R. Craig; D. E. Manolopoulos (2005), Chemical reaction rates from ring polymer molecular dynamics](references.md#rate05). [DOI](https://doi.org/10.1063/1.1850093).
- [R. Collepardo-Guevara; Y. V. Suleimanov; D. E. Manolopoulos (2009), Bimolecular reaction rates from ring polymer molecular dynamics](references.md#bimol09). [DOI](https://doi.org/10.1063/1.3127145).
- [Y. V. Suleimanov; J. W. Allen; W. H. Green (2013), RPMDrate: Bimolecular chemical reaction rates from ring polymer molecular dynamics](references.md#rpmrate13). [DOI](https://doi.org/10.1016/j.cpc.2012.10.017).
- [Y. V. Suleimanov; A. Aguado; S. Gómez-Carrasco; O. Roncero (2018), A Ring Polymer Molecular Dynamics Approach to Study the Transition between Statistical and Direct Mechanisms in the H₂ + H₃⁺ → H₃⁺ + H₂ Reaction](references.md#drpmd18). [DOI](https://doi.org/10.1021/acs.jpclett.8b00783).
- [A. Marjollet; R. Welsch (2020), Nuclear quantum effects in state-selective scattering from ring polymer molecular dynamics](references.md#state20). [DOI](https://doi.org/10.1063/5.0004179).
- [G. M. Torrie; J. P. Valleau (1977), Nonphysical sampling distributions in Monte Carlo free-energy estimation: Umbrella sampling](references.md#samp-us1977). [DOI](https://doi.org/10.1016/0021-9991(77)90121-8).
- [M. R. Shirts; J. D. Chodera (2008), Statistically optimal analysis of samples from multiple equilibrium states](references.md#samp-mbar2008). [DOI](https://doi.org/10.1063/1.2978177).
- [J. Kästner; W. Thiel (2005), Bridging the gap between thermodynamic integration and umbrella sampling provides a novel analysis method: “Umbrella integration”](references.md#samp-ui2005). [DOI](https://doi.org/10.1063/1.2052648).

Calculation tasks: [rpm-rate](reproduction.md#task-rpm-rate) · [direct-rpmd](reproduction.md#task-direct-rpmd) · [state-rpmd](reproduction.md#task-state-rpmd) · [samp-adaptive](reproduction.md#task-samp-adaptive).
