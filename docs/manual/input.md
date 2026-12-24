# Input, systems and the command line

## TOML or Python

An input is either a TOML file (`.inp` or `.toml`) or a Python module (`.py`) that defines `build()`
and returns a `JobSpec` or a dictionary. Both go through the same parser. TOML gives a compact record
of one calculation; Python suits parameter scans, batches and importable plugins.

```python
from pathlib import Path
from pyrpmd import JobSpec


def build():
    return JobSpec.from_mapping(
        {
            "task": "pimd",
            "temperature": "300 K",
            "beads": 8,
            "system": {
                "symbols": ["H"],
                "geometry": [[0.0, 0.0, 0.0]],
                "geometry_unit": "bohr",
            },
            "potential": {"provider": "harmonic", "params": {"k": 0.002}},
            "dynamics": {"timestep": "0.1 fs"},
            "sampling": {
                "thermostat": "andersen",
                "equilibration_steps": 100,
                "production_steps": 500,
                "sample_interval": 5,
                "replicas": 2,
            },
        },
        base_directory=Path(__file__).resolve().parent,
    )
```

Save this as `job.py` and run `pyrpmd validate job.py`. Python inputs run as ordinary, trusted
Python code. Production PIMD settings are covered in [Materials and surfaces](periodic.md).

## Relative paths

| Path given in | Relative to |
| --- | --- |
| An input file (XYZ files, models, `file.py:factory`, output directory) | The directory of the input file |
| `JobSpec.from_mapping(..., base_directory=...)` | `base_directory`, or the current directory if omitted |
| CLI `--pes`, `--pes-manifest`, `--output` | The directory where the command runs |
| A `.o` link manifest | The directory of the manifest |

For example, `output.directory="run"` in the starter `my-first-run/quickstart.inp` resolves to
`my-first-run/run`, while CLI `--output runs/custom` resolves from the current directory.
`validate INPUT --output runs/custom` shows the resolved input and output paths without creating
the run directory. Move referenced files together with the input and keep the atom order.

## Common fields

| Field | Meaning |
| --- | --- |
| `schema_version` | 1 (legacy, default); 2 selects explicit rate-reaction defaults and independent parent sampling. Dedicated model schemas remain separate. |
| `task` | One of the tasks in the [task table](../index.md); each task accepts its own sections |
| `preset` | `pilot` (default) or `production`; `production` requires explicit settings |
| `temperature` | Positive temperature, e.g. `"300 K"`; a bare number is in K |
| `beads` | Positive integer; `auto` gives P=32 in a pilot |
| `seed` | Non-negative integer; independent streams derive from stable task IDs |
| `dynamics.timestep` | Positive step, e.g. `"0.1 fs"`; a bare number is in atomic time |
| `dynamics.integrator` | `cayley-bcb`, `normal-mode-bab` or `velocity-verlet` |
| `sampling` | Equilibration, sampling interval, production length, thermostat, replicas or parents |
| `parallel` | Process/MPI topology, bead splitting and threads |
| `output.checkpoint_steps` | Checkpoint interval in steps; `checkpoint_interval` takes a time |
| `output.trajectory_storage` / `chunk_frames` | Materials trajectory storage: `"stream"` (default) or `"memory"`; default chunk buffer 256 frames |
| `barostat` | Optional BZP NPT settings for fully periodic, all-mobile `pimd`: pressure, time constant and friction |

Each task accepts only its own sections. PCET uses a separate `[pcet]` model with no molecular
`system` or beads; see [PCET](pcet.md). Unknown fields and invalid combinations raise an error.

Times must be integer multiples of the time step. For exact counts use the step fields, such as
`equilibration_steps`, `production_steps` and `interval_steps`; a step count takes precedence over
the matching time. Interval fields belong to their task: in dRPMD the interval is the time between
two launches from a parent chain, in FES it is the time between saved samples.

For new rate inputs, use [the explicit rate layout](../rate-input-v2.md) and
[`research.inp`](../../examples/rate/research.inp). It places `sample_every` and
`chains_per_window` in `[umbrella.sampling]`, and separates `[recrossing.parent]`
from `[recrossing.children]`. Stage durations accept unit strings or `{steps=N}`
and reject conflicting declarations instead of relying on legacy precedence.
The regional table sets window spacing and force constants together. New
`force_constant` and `force_matrix` numbers mean `k/T` in atomic stiffness units
per kelvin; legacy `stiffness`/`kappa` numbers keep their physical atomic units.
Explicit reaction fragments/bond changes and `[preparation].ts_action` are
independent: a complete reaction definition does not certify the supplied saddle.

### Defaults

A thermal `pilot` input may omit the fields below; PyRPMD fills in these defaults and records
pilot notes in `input_warnings`. For thermal dynamics, `preset="production"` requires explicit
`temperature`, `beads`, `[dynamics]` and `[sampling]`, plus task-specific checks such as an explicit
dRPMD `bmax`. Values omitted within those sections can still use defaults. The preset checks
input completeness without selecting a higher-accuracy parameter set or establishing scientific
convergence. Specify the physical model and sampling budgets explicitly and inspect the resolved
configuration before production. State-selected preparation and PCET have their own parameter
requirements.

| Field | Default | Note |
| --- | --- | --- |
| `temperature` | `300 K` | Noted in `input_warnings` |
| `beads` | 32 | `"auto"` also gives 32, with a warning; production rejects `auto` |
| `seed` | 0 | Independent streams derive from stable task IDs |
| `system.charge` / `multiplicity` | 0 / 1 | Must match the selected PES |
| `dynamics.timestep` | `0.1 fs` | Check the reported observable again at half the step |
| `dynamics.integrator` | `cayley-bcb` | |
| `dynamics.native` / `loop_backend` / `block_steps` | `true` / `auto` / 256 | See [Execution and parallelism](execution.md) |
| `sampling.thermostat` | `andersen` | `pile-l` for `pimd` / `diffusion` (Andersen with velocity-Verlet) |
| `sampling.equilibration` / `production` / `interval` | `100 fs` / `200 fs` / `1 fs` | Enabled adaptive umbrellas and metadynamics default to `1000 fs` production; explicit lengths override this, and all times must be multiples of the step |
| `sampling.andersen_interval` | 10 steps | Steps between Andersen momentum resamplings |
| `sampling.replicas` | 1 | 4 for `diffusion` |
| `output.directory` | `runs/<task>` | Relative to the input file |
| `output.checkpoint_interval` | `10 fs` | |
| `analysis.bins` | 40 for FES; 100 for the rate PMF | |
| `analysis.bootstrap` | 20 | A short analysis budget, not a precision target; 0 for metadynamics and OPES; 1 is rejected |
| `analysis.bootstrap_workers` | follows `parallel.trajectory_workers` | Overrides the MBAR bootstrap worker count; `1` forces serial execution, MPI keeps implicit bootstrap serial until rank semantics are defined, and the effective count is capped by an estimated memory budget |
| `analysis.min_count` | 1 | Bins with fewer samples are masked |
| `sampling.parents` | 2 for thermal `drpmd` | Capped by the number of collisions, independent of worker count |
| `collision.trajectories` / `max_time` | 4 / `100 fs` | `drpmd` only |
| `collision.sampling` / `bmax` | `thermal_flux` / `auto` = R0/4 | With `auto`, no thermal rate is reported |
| `outcomes.exit_distance` / `persistence` | R0 / `1 fs` | `drpmd` only |

`pyrpmd validate INPUT --write-resolved resolved.json` writes the resolved front-end input.
For gas-phase rate umbrellas, `pmf_plan.umbrella` shows the initial `centers` and either a
shared `kappa_au` or `kappa_au_by_window` in the same order. Adaptive sampling can refine
these settings during the run.

FES, metadynamics and OPES accept canonical thermostat parameters through
`sampling.thermostat_params`; see the [common propagation stack](../propagation-stack.md).
New NHC (`nhc`), SVR and GLE modes checkpoint their bath state with the sampling
history. Existing metadynamics `nose-hoover-chain` inputs retain their explicit
equilibration-reset policy.

The gas-phase `rate` workflow supplies these additional starting values when omitted:

| Field | Default | Meaning |
| --- | --- | --- |
| `rate.pmf_method` | `ui` | Gaussian umbrella integration; `mbar` is an explicit alternative |
| Initial umbrella centers | 23 evenly spaced points from -0.05 to 1.05 | Step 0.05 in the dimensionless reaction coordinate |
| Umbrella stiffness | `50 / beta` for schema 1, `500 / beta` for schema 2 | Physical harmonic stiffness for the dimensionless coordinate; schema 2 narrows the implicit windows |
| `rate.pmf_points` | 401 | UI integration grid, not a number of sampled windows |
| `recrossing.parent_replicas` / `parent_samples` | 2 / 4 | Legacy schema 1 can inherit `sampling.parents`; new stage inputs use independent parent defaults |
| `recrossing.equilibration` / `parent_interval` / `child_time` | `20 fs` / `5 fs` / `50 fs` | Must be converged for the reaction |
| `recrossing.child_pairs` / `bootstrap` | 2 / 100 | Per parent / number of resampling draws |

These are not the RPMDrate manual's production examples. The initial window spacing and stiffness
need system-specific checks, especially with the default Gaussian UI model. Adaptive placement
can add centers. `adaptive_umbrella.adapt_stiffness=true` also tunes each
window's spring from pilot moments. [Automatic rates](../automatic-rate.md)
enable both and default to the MBAR estimator.

For enabled `[adaptive_umbrella]`, the following are **pilot selection criteria and resource
limits**, not guarantees about the production PMF or rate:

| Field | Default | Meaning |
| --- | --- | --- |
| `pilot_steps` | 1000 | Per window and replica; 100 fs at the default time step |
| `pilot_equilibration_steps` | `sampling.equilibration_steps` | 1000 steps / 100 fs with otherwise default input |
| `max_pilot_steps` | `16 * pilot_steps` | Per window and replica; 1.6 ps at the default time step |
| `max_rounds` | 8 | Maximum pilot rounds |
| `max_windows` | 128 | Insertion cap; longer pilots may still satisfy ESS/coverage at this count |
| `target_overlap` | 0.03 | Normalized cosine overlap of MBAR weight columns in new schema-3 plans; legacy schema-1/2 plans retain their metric |
| `min_effective_samples` | 20 | Per-window correlation-corrected ESS, summed over independent replicas |
| `min_spacing` | `1e-6` | Distance in the dimensionless `sqrt(beta * delta.T @ K @ delta)` metric |
| `coverage_bins` / `coverage_ranges` | Omitted | Spatial coverage is not checked unless both are supplied |
| `min_bin_effective_samples` / `target_coverage` | 5 / 0.95 | Apply only to an explicitly enabled coverage grid |

At the default 1 fs save interval, the first 100 fs pilot stores only about 100 frames per
window/replica, before accounting for correlation. Passing ESS 20 is a screening result. Use
independent production diagnostics and the [convergence procedure](science.md#assessing-adaptive-umbrella-results)
to choose lengths, replicas, bead number and uncertainty precision for the actual system.

### Sections by task

| Section | Used by | Main fields |
| --- | --- | --- |
| `[system]` | All except `pcet` | `geometry`, `transition_state`, `reactant`, `product`, `reactants`, `separation`, `symbols`, `masses`, `masses_amu`, `isotopes`, `geometry_unit`, `fragments`, `charge`, `multiplicity`, `cell`, `cell_unit`, `pbc`, `fixed_atoms`, `bond_constraints` |
| `[potential]` | All except `pcet` | `provider`, `factory`, `library`, `manifest`, `params`, `units`, `derivative`, `device`, `abi_version`, `periodic`, `virial`, …; see [Potentials](potentials.md) |
| `[dynamics]`, `[sampling]`, `[parallel]` | All except `pcet` | See above and [Execution and parallelism](execution.md); `sampling.engine="native"` with `thermostat_params` selects the C++ PIMD driver (`pimd` only, see [Materials and surfaces](periodic.md#native-pimd-engine)) |
| `[[cvs]]`, `[analysis]` | All FES methods; `rate`, `network`, `site_rate`, `surface_rate` | CV definitions and reconstruction settings; see below |
| `[umbrella]` | Umbrella FES; `rate`, `network`, `site_rate`, `surface_rate` | Window centers and stiffness; `[fes.umbrella]` is the nested FES form |
| `[reaction]` | `rate` (`drpmd` may use `electronic_weight`) | `fragments`, `forming_bonds`, `breaking_bonds`, `rinf`, `symmetry_factor`, `equivalent_paths`; `entry_side` (integer `0` or `1`) picks one TS descent direction; `preparation` tunes the TS Hessian/descent (`gradient_tolerance`, `hessian_step`, `displacement`, `trace_step`, `trace_steps`, `bond_scale`) |
| `[rate]` | `rate` | `pmf`, `auto` (automatic AUS controller, see [Automatic AUS rate calculations](../automatic-rate.md)), `pmf_method`, `dividing_surface`, `pmf_search_range`, `compare_ui`, optional `pmf_source`; see [PMF sources](../enhanced-sampling.md#choosing-a-pmf-source-for-rate) |
| `[rate.subspace_correction]` | `rate` (local umbrella PMF, or explicit `mode="factor_only"` + `path.source="mep"`) | Optional 1D/2D subspace quantum rate correction $C_S$: `enabled`, `mode`, `dimension`, `environment`, `model_2d`, `anchor`, `curvature`, `zero_point`, `path`, `quantum`, `rpmd`, `validity`, `execution`; see [Subspace rate correction](../subspace-correction.md) |
| `[recrossing]` | `rate`, `network`, `site_rate`, `surface_rate` | Parent count, parent interval, child pairs, child time, bootstrap; `dynamics="trpmd"` with `friction_scale`, `child_batch_pairs` for batched children; see [TRPMD](../trpmd-spectroscopy.md) and [Trajectory batching](../batched-dynamics.md) |
| `[collision]`, `[outcomes]` | `drpmd` | Launch distribution, `energy`, `bmax`, total trajectories, `max_time`; product classification (`factory`, `channels`, `bond_cutoffs`, `exit_distance`, `persistence`, `check_interval`) |
| `[nonadiabatic]` | `drpmd` (experimental NRPMD); `nonadiabatic` | `method`, `nstates`, `initial_state`, `state_labels`, `initialization`, `asymptotic_coupling_tolerance`; see [Nonadiabatic NRPMD](nonadiabatic.md) and [Population workflow](../nonadiabatic-workflow.md) |
| `[electronic_friction]` | `diffusion` | `method = "centroid"`, `provider`, `gamma` or `tensor`, or Python `factory` and `params`; see [electronic friction](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/electronic-friction.md) |
| `[initial_ensemble]` | `drpmd` (experimental nuclear state selection) | `method = "ne_rpmd"` or `"qct"`, explicit NE `beta`, per-fragment Hessians/modes and `vibrational_quanta` under `fragments`; requires `collision.sampling="fixed_energy"` and no top-level `temperature`; see [Direct collisions](workflows.md#selected-vibrational-initial-states) |
| `[adaptive_umbrella]` | Umbrella FES; `rate` | See [Gas phase and free energy](workflows.md) |
| `[fes]`, `[[fes.cvs]]`, `[fes.sampling]`, `[fes.analysis]`, `[fes.<method>]` | `fes` | Select `umbrella`, `metadynamics`, `opes`, `abf`, `eabf`, `steered` or `ves`; common and method parameters, [unified FES guide](../enhanced-sampling.md) and [extended sampling](../tier2-sampling.md) |
| `[fes.metadynamics]` or `[metadynamics]` | FES method `metadynamics` | Hill settings and optional bias grid; `shared_walkers` for synchronized deposition, `multiple_walkers` / `block_steps` for block synchronization, or `walkers_mode="mpi_sync"` / `"async_files"` |
| `[fes.opes]` or `[opes]` | FES method `opes` | Probability-bias widths, barrier, update pace, `mode="explore"` / `adaptive_sigma`, `walkers_mode` and optional freeze/relaxation steps; [OPES guide](../opes.md) |
| `[fes.abf]` / `[abf]`, `[fes.eabf]` / `[eabf]`, `[fes.steered]` / `[steered]`, `[fes.ves]` / `[ves]` | FES methods `abf`, `eabf`, `steered`, `ves` | Adaptive biasing force, extended-system ABF (CZAR), steered MD work, and variationally enhanced sampling; see [Unified FES](../enhanced-sampling.md) and [Extended sampling](../tier2-sampling.md) |
| `[replica_exchange]` | Umbrella FES | Fixed-window same-temperature exchange interval and optional graph; [REUS guide](../replica-exchange.md) |
| `[tempering]` | `pimd`, umbrella `fes` | Parallel tempering (`mode="temperature"`) or Hamiltonian replica exchange (`mode="hamiltonian"`); see [Tempering](../tempering.md) |
| `[barostat]` | `pimd` | Python engine: `method="bzp"`, `pressure`, `time_constant`, `friction`; native engine: `mode="bzp"`/`"mttk"`/`"rgb"`/`"scr"`, `pressure`, `tau`, `gamma`, plus `stress`, `reference_cell` for RGB; see [Materials](periodic.md) |
| `[path_integral]` | `pimd` | Higher-order actions and statistics (`method="suzuki_chin"`, `"bosonic_exchange"`, `"fermionic_exchange"`, `"pigs"`); see [Path-integral actions](../tier2-path-integral.md) |
| `[active_learning]` | `pimd`, `diffusion`, `fes`, `rate` | Committee force/energy uncertainty threshold monitoring (`interval_steps`, `force_threshold`, `energy_threshold`, `directory`, `max_frames`); see [ML lifecycle](../tier2-ml-lifecycle.md) |
| `[diffusion]`, `[site_rate]`, `[surface]` | The task of the same name (`[surface]` belongs to `surface_rate`) | See [Materials and surfaces](periodic.md); `surface.free_energy = {directory, axis, selection}` takes the PMF from a saved multidimensional FES run (`analysis.method="source"`) |
| `[spectroscopy]`, `[path_sampling]`, `[plumed]` | `spectroscopy`, `path_sampling`, `plumed` | RPMD/TRPMD/PA-CMD/f-QCMD spectra ([Spectroscopy](../tier2-spectroscopy.md)); FFS/RETIS/∞RETIS path ensembles ([Extended sampling](../tier2-sampling.md)); optional PLUMED centroid bridge ([PLUMED](../plumed.md)) |
| `[network]` | `network` | Entrances, channels, transition states |
| `[pcet]` | `pcet` | PCET accepts only `schema_version`, `task`, `preset`, `description`, `temperature`, `pcet`, `output` |
| `[output]` | All | `directory`, `checkpoint_interval` / `checkpoint_steps`, `trajectory_stride`; `trajectory_storage`, `chunk_frames` (`pimd`, `diffusion`); `centroid_path` (`rate` window centroid moments for [subspace rate correction](../subspace-correction.md)); `diagnostics = {energy_parts, ring_radii}` (`drpmd`, on by default with `[initial_ensemble]`) |

Every field and combination rule is in the
[input specification](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/input.md).

### Selecting an FES method

Use `task="fes"` and select `method="umbrella"`, `"metadynamics"`, `"opes"`, `"abf"`, `"eabf"`,
`"steered"` or `"ves"` under `[fes]`. The default is `umbrella`. Common `cvs`, `sampling` and
`analysis` settings may be placed under `fes` or at the top level; each section must appear in only
one place. Keep bias parameters in the selected method's table. Tables for inactive methods are
rejected, including empty tables. Umbrella and MetaD support 1–3 CV dimensions; OPES, ABF, eABF,
steered MD and VES support 1–2. See the [unified FES guide](../enhanced-sampling.md) and
[extended sampling guide](../tier2-sampling.md) for complete examples and the common output format.

The old `task="metadynamics"` and `task="opes"` spellings remain accepted with a
deprecation warning. They dispatch to the corresponding FES method and can resume
compatible legacy checkpoints. Output-directory defaults retain the task spelling
from the original input; use an explicit directory when migrating a continuing run.

## Atoms, isotopes and geometry

A typical `[system]`:

```toml
[system]
geometry = "molecule.xyz"
geometry_unit = "angstrom"
charge = 0
multiplicity = 1
isotopes = [{atom = 0, mass = "2.01410177812 amu"}]
```

You can also give inline `symbols` and `geometry=[[x,y,z], ...]`. Inline lengths default to bohr
and XYZ files to angstrom; `geometry_unit` sets either explicitly. `masses` are in electron masses,
`masses_amu` in atomic mass units. H, D and T carry their own nuclear masses and map to hydrogen for
electronic potentials. `charge` and `multiplicity` must match the potential model.

Direct collisions take `reactants=["A.xyz", "B.xyz"]` with an explicit `separation`; a rate
calculation can start from `transition_state="ts.xyz"`. Reaction channels and statistical
degeneracies are defined in the input, not inferred from the XYZ files. Atom indices start at **0**,
and fragments must partition all atoms without overlap.

Periodic cells, PBC, fixed atoms and unwrapped coordinates are covered in
[Materials and surfaces](periodic.md). Always state `geometry_unit`, `cell_unit` and `pbc`
explicitly in new inputs.

## Collective variables and bias

`[[cvs]]` (or `[[fes.cvs]]`) defines named CVs. The selected method's `cvs` list, such as
`fes.umbrella.cvs` or `fes.metadynamics.cvs`, selects the ones to bias; top-level method
tables such as `umbrella.cvs` remain supported. `centroid` evaluates the
coordinate at the ring centroid; `bead_average` evaluates it on each bead and averages, which
differs for nonlinear CVs. Custom CVs return the complete Jacobian; see
[Potentials and plugins](potentials.md).

Numerical umbrella centers use the CV's declared input unit; strings with units carry their own.
Legacy numerical `stiffness`/`kappa` is in atomic units; new `force_constant`/`force_matrix`
coefficients default to atomic stiffness per kelvin (`k/T`). `distance`, `angle` and `bond_difference` act on unwrapped
geometry; for minimum-image geometry use `periodic_distance`, `periodic_angle` or
`periodic_bond_difference`. Continuous `fractional` and `surface_lateral` coordinates are unwrapped
and distinguish neighboring cells.

### CV kinds

`kind` defaults to `distance` and `estimator` to `centroid`. `unit` (or per-component `units`) sets
the unit of **numerical** umbrella centers and analysis ranges; CVs compute in atomic units.

| `kind` | Required fields | Canonical unit | Notes |
| --- | --- | --- | --- |
| `distance` | `atoms=[i,j]` | bohr | Interatomic distance on unwrapped geometry |
| `angle` | `atoms=[i,j,k]` (j is the vertex) | radian | Three distinct atoms; the derivative is undefined at a linear geometry |
| `bond_difference` (alias `difference`) | `atoms=[i,j,k]` or `bonds=[[i,j],[k,l]]` | bohr | $r_{ij}-r_{jk}$ or $r_{ij}-r_{kl}$, e.g. a proton-transfer coordinate |
| `dihedral`, `periodic_dihedral` | `atoms=[i,j,k,l]` | radian | Four-atom torsion angle in $[-\pi,\pi]$ (unwrapped or minimum-image); see [Extended CVs](../tier2-sampling.md) |
| `coordination`, `periodic_coordination` | `group_a`, optional `group_b`, `r0`; optional `exponent=6` | dimensionless | Smooth rational $n:2n$ coordination switch $\sum 1/(1+(r/r_0)^n)$ (even `exponent` $\ge 2$) |
| `rmsd` | `reference`; optional `atoms`, `weights`, `align="optimal"\|"center"\|"none"` | bohr | Kabsch-aligned, translation-centered or unaligned root-mean-square deviation |
| `path` | `references`, `path_lambda`; optional `scale`, `component="both"\|"s"\|"z"`, `atoms`, `weights`, `align` | dimensionless (`s` and `z`) | Branduardi path collective variables $(s,z)$ using `MSD / scale²` |
| `torchscript` | `model`; optional `dimension=1`, `units`, `periods`, `device="cpu"` | Declared `units` (default `dimensionless`) | Exported TorchScript / [mlcolvar](../mlcolvar.md) CV with autograd Jacobian |
| `cartesian` | `atom`, `axis` as `x`/`y`/`z` or 0/1/2 | bohr | Model systems and restrained sampling |
| `com_distance` | Optional `fragments`, defaults to the system fragments | bohr | Distance between fragment centers of mass; molecular systems only |
| `rpmdrate` (alias `rpmdrate_xi`) | `forming_bonds`, `breaking_bonds`, `rinf` | dimensionless | RPMDrate reaction coordinate of the rate workflow; molecular systems only |
| `periodic_distance`, `periodic_angle`, `periodic_bond_difference` | As the non-periodic versions | As above | Minimum image; periodic systems only |
| `projection` | `atom`, `direction`; optional `origin`, `reference_atoms` | bohr | Continuous centroid projected on a direction |
| `fractional` | `atom`, `axis`; optional `origin`, `reference_atoms` | dimensionless | Unwrapped fractional coordinate |
| `surface_height` | `atoms`; optional `normal`, `origin`, `reference_atoms` | bohr | Adsorbate-group COM along the surface normal |
| `surface_lateral` | `atoms`; optional `direction`, `origin`, `reference_atoms` | bohr | Continuous in-plane COM projection |
| `python` | `factory`; optional `params` | Declared by the plugin | Custom CV with a full Jacobian; see [Potentials and plugins](potentials.md) |

With exactly two periodic directions, `surface_height` uses the cross product of the two lattice
vectors as the default normal and `surface_lateral` the first periodic lattice vector as the default
direction; otherwise they default to z and x.

### Umbrella windows

Give the window centers in one of these forms; `cvs` names the biased CVs. For a new
`task="fes"` input, this table can be written as `[fes.umbrella]`. Rate and other
umbrella-based workflows continue to use `[umbrella]`:

```toml
[umbrella]
cvs = ["x"]
centers = [-0.5, 0.0, 0.5]              # in 2D/3D use [[x, y], ...] / [[x, y, z], ...]
# start = -1.0, stop = 1.0, count = 9   # evenly spaced, 1D
# grid = [{start = -1.0, stop = 1.0, count = 3},
#         {start = -1.0, stop = 1.0, count = 3}]  # one grid axis per CV; an axis may be a list
stiffness = "0.002 hartree/bohr^2"      # kappa is accepted as well
```

`centers_au` gives centers in atomic units and ignores the CV `unit`. `stiffness` is a scalar, a
diagonal list with one entry per CV, or a full symmetric positive-definite matrix; for CVs of
different dimensions, write each entry as a string with units.

## Command-line reference

| Command | Purpose | Common options |
| --- | --- | --- |
| `pyrpmd init DIR` | Write a bundled self-contained starter in a new or empty directory | `--task fes\|pimd\|rate\|drpmd` (default `fes`); prints the input path and next commands |
| `pyrpmd validate INPUT` | Parse the configuration and check the task | `--check-pes`, `--output DIR`, `--write-resolved FILE` |
| `pyrpmd prepare INPUT` | Show preparation information | `--pilot` runs the numerical preparation; `--output FILE` writes JSON |
| `pyrpmd run INPUT` | Start a run, or continue one from its input | `--output DIR`, `--resume`, `--stage subspace` (re-run only `[rate.subspace_correction]` postprocessing); `--init-from RUN_OR_CKPT`, `--init-index N`, `--init-bias` (warm start); `--report` writes figures after the run |
| `pyrpmd status DIR` | Inspect committed step progress, stage and ETA without loading the PES | `--watch`, `--interval SECONDS`, `--json`; see [Progress and logs](progress.md) |
| `pyrpmd resume DIR` | Continue from the saved configuration | `--workers N`, `--loop-backend auto`, `--block-steps N`; `--adaptive-max-rounds`, `--adaptive-max-windows`, `--adaptive-max-pilot-steps` extend an exhausted adaptive pilot (`aus_budget_exhausted`); `--auto-max-rounds` extends an exhausted `rate.auto` PMF/recrossing round budget |
| `pyrpmd extend DIR` | Raise a saved dRPMD time budget or fixed-window gas-phase rate production budget | Exactly one of `--max-time '20 ps'` or `--production-steps 200000`; both specify a new total |
| `pyrpmd state-check INPUT` | Evolve prepared nuclear states without a collision kick and report harmonic-mode stability | `--time '100 fs'`, `--samples 8`, `--stride 10`, `--output report.json` |
| `pyrpmd analyze DIR` | Read results or reanalyze offline | `--recompute`, `--bins`, `--bootstrap`; diffusion options below; `--report` |
| `pyrpmd export SOURCE DEST` | Export a saved materials centroid trajectory as extxyz, H5MD or ASE `.traj` | `--replica 0`, `--format extxyz\|h5md\|traj`, `--overwrite`; see [Trajectory export](../trajectory-export.md) |
| `pyrpmd report RUN [RUN ...]` | Automatic analysis, publication figures, `index.html` and `report.json` from saved results | `--output DIR` (required for several runs), `--style jctc\|nature`, `--formats png pdf svg`, `--labels`, `--series`, `--reference CSV`, `--kie A B`, `--convergence beads`, `--overwrite`; see [Automatic analysis](analysis-reports.md) |
| `pyrpmd rate-postprocess DIR` | Rates from a saved PMF/FES and signed channel fluxes, without new dynamics | `--spec FILE.json` (2D dividing surface), `--output FILE`, `--bootstrap 200`, `--seed 0`; see [2D rate postprocessing](../rate-postprocessing.md) |
| `pyrpmd subspace-correct FILE` | Exact 1D/2D subspace quantum rate correction $C_S$ from a saved rate run | Takes `correct.toml` (or `.json`); writes `subspace_pipeline.json` and `rate_quantum_corrected.json`; see [Subspace rate correction](../subspace-correction.md) |
| `pyrpmd nonadiabatic-rate INPUT` | Run a signed thermal NRPMD population-rate workflow | `--output DIR` (required); see [Direct nonadiabatic data and rates](../tier2-nonadiabatic.md) |
| `pyrpmd project DIR` | Boltzmann-marginalize a saved CV-density FES onto fewer CVs | `--axes 0 1` (retained, zero based, required), `--selection mask.npy`, `--output DIR` (required) |
| `pyrpmd study INPUT` | Temperature/isotope and numerical-convergence scans of an existing rate job | `--plan` (list cases without dynamics), `--output DIR`, `--resume`; see [Rate studies](../rate-studies.md) |
| `pyrpmd instanton INPUT` | Deterministic ring-polymer instanton thermal-rate, ground-splitting or golden-rule convergence studies | Python `.py` `build()` input; `--output FILE`; see [Low-temperature cross-checks](../low-temperature.md) |
| `pyrpmd vtst INPUT` | Minimum-energy-path TST, variational TST (CVT), ZCT and small-curvature tunnelling (SCT) comparison rates | `--output DIR` (required), `--temperature`, MEP/Hessian/symmetry options; see [VTST and SCT](../vtst.md) |
| `pyrpmd import-rpmdrate INPUT` | Convert a trusted RPMDrate Python rate input into a PyRPMD directory without loading its PES | `--temperature K`, `--beads P`, `--output DIR` (all required), `--pes-module PATH`, `--allow-unmapped`; see [RPMDrate import](../rpmdrate-import.md) |
| `pyrpmd precision SUBCOMMAND` | Precision-driven thermal rate campaign planner, metered executor and ledger (`plan`, `run`, `status`) | `plan INPUT --spec FILE --output DIR`, `run DIR [--max-jobs N]`, `status DIR`; see [Precision rate planning](../rate_precision.md) |
| `pyrpmd checkpoint FILE` | Verify a checkpoint container | `--require-integrity` rejects legacy containers without checksums |
| `pyrpmd info` | Show version, native capabilities, tasks, integrators and initial ensembles | |
| `pyrpmd pes build/inspect/check` | Build and test C ABI potentials | See [Potentials](potentials.md) |
| `pyrpmd pesgen ...` | Automated PES generation, PIP/JaxPIP fitting, validation, and export workflow | Equivalent to `python -m pyrpmd.pesgen`; supports `build-native`, `generate`, `run-job`, `jaxpip-data`, `jaxpip-fit`, `jaxpip-export`, and `jaxpip-run` subcommands |
| `pyrpmd-native INPUT` | Standalone C++ NVT/NPT trajectory driver (separate entry point) | `--output DIR`, `--resume CHECKPOINT`; see [native ensembles](../native-ensembles.md) |

`validate`, `prepare`, `state-check` and `run` accept the overrides `--pes`, `--pes-manifest`, `--temperature`,
`--beads` and `--workers`, where they apply to the task; PCET accepts only `--temperature` and
`--output`. `pyrpmd COMMAND --help` lists the options of the installed version.

For `extend`, `--max-time` is the dRPMD duration from launch for unresolved trajectories.
`--production-steps` is the total per window and replica for a fixed-window, one-dimensional
gas-phase `rate`, excluding equilibration. Repeating the latest authorized target is idempotent;
`resume` recovers that target after interruption and retains the latest completed extension.
See [extending rate production](workflows.md#extending-fixed-window-rate-production) for scope,
result generations and preserved run identity.

- `validate --check-pes` and `prepare --pilot` run the same numerical preparation: constructing
  the PES, TS preparation, or PCET eigenstates. Without the option, only the input is checked.
- `validate --output DIR` selects the destination to show in its report; it does not create a run.
  `prepare --output FILE` instead writes a preparation JSON file. `--write-resolved FILE` explicitly
  writes the resolved configuration from `validate`.
- `--workers N` sets `parallel.trajectory_workers`; for non-MPI inputs, N>1 selects the `process`
  backend.
- `run` refuses an existing non-empty output directory. Continue a run with `pyrpmd resume DIR`
  or with `pyrpmd run INPUT --resume`.
- `--bins` and `--bootstrap` imply `--recompute`. Offline reanalysis is available for all
  three FES methods (including their legacy task aliases), `diffusion`, `spectroscopy`
  and nonadiabatic populations; for other tasks, `analyze` reads the saved summary. FES bootstrap is available for umbrella
  sampling; MetaD/OPES use independent-replica spread and require `bootstrap=0`.
- `run --report` and `analyze --report` call `pyrpmd report` on the finished directory
  (`--report-output`, `--report-style`, `--report-overwrite` need `--report`; the `plots` extra
  provides matplotlib). If only the report fails, the numerical results stay saved and the error
  prints the `pyrpmd report` command to retry.
- `rate-postprocess`, `project` and `report` read saved files only and never call the PES.

FES validation uses the selected method's preflight checks before a run directory is
created. Umbrella checks include CV/window dimensions, stiffness, histogram ranges and
at least two saved samples per window; `analysis.bootstrap` must be zero or at least
two. These checks catch static input errors. Sample support, window overlap and
scientific convergence are assessed from the resulting trajectories.

Diffusion reanalysis accepts `--fit-range '10 fs' '100 fs'`, `--axes 0 1`, `--atoms 0` and
`--max-lag N`, where the lag counts saved frames. The fit range must lie within the saved duration;
see [Output and analysis](results.md).

### Terminal output and debugging

`python -m pyrpmd` accepts the same commands as the `pyrpmd` executable. Use `pyrpmd --help` for
the command list and `pyrpmd COMMAND --help` for a command's options. Command results are JSON
on standard output; expected input/runtime errors go to standard error and return exit code 2.
A successful command returns 0. This is an execution status: still inspect `ready`, `warnings`,
`converged` and task-specific diagnostics before interpreting a scientific result.

For an actionable error message, run the normal command. When reporting an unexpected failure,
add `--debug` to include its traceback, for example:

```bash
pyrpmd validate my-first-run/quickstart.inp --check-pes --debug
pyrpmd info > environment.json
```

`--debug` is accepted before or after the subcommand. Save the command, input and environment
report with the error; the [troubleshooting guide](troubleshooting.md) explains recovery.

The full section reference is in
[docs/input.md](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/input.md).
