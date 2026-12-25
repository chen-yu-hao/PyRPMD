# Automatic AUS rate calculations

**English** · [中文](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/zh/automatic-rate.md)

> **Maturity:** `rate.auto` is classified as **`beta`** (`feature:auto_rate`) in
> [`src/pyrpmd/app/stability.py`](https://github.com/chen-yu-hao/PyRPMD/blob/main/src/pyrpmd/app/stability.py),
> while the underlying manual `rate` workflow remains `stable`.

Set `rate.auto = true` to let the gas-phase rate workflow choose and refine its
sampling settings. The controller uses adaptive umbrella sampling (AUS), then
the existing Bennett–Chandler constrained-parent/paired-child calculation. It
uses histogram MBAR by default, so non-Gaussian windows do not require a
Gaussian UI model. An explicitly selected UI estimator remains supported and is
checked against the MBAR point estimate on a resolution-matched histogram. The
controller selects the dividing surface from the supported PMF maximum unless an
explicit `rate.dividing_surface` was supplied.

## Quick examples

The minimal [analytic example](../examples/rate/automatic.inp) needs a
temperature, bead count, transition-state geometry and potential:

```toml
schema_version = 2
task = "rate"
temperature = "1000 K"
beads = 4

[system]
transition_state = "ts.xyz"
charge = 0
multiplicity = 2

[potential]
provider = "python"
factory = "toy_exchange.py:build"

[rate]
auto = true

[output]
directory = "runs/automatic-rate"
```

Run from the repository root:

```sh
pyrpmd validate examples/rate/automatic.inp --write-resolved resolved.json
pyrpmd run examples/rate/automatic.inp --output runs/automatic-rate
pyrpmd status runs/automatic-rate
pyrpmd report runs/automatic-rate
pyrpmd resume runs/automatic-rate
```

With schema 2 and no `[reaction]` definition, automatic mode requests reaction
inference (`reaction.definition = "infer"`) and channel checking. When
inference identifies a unique bimolecular entrance and neither
`reaction.equivalent_paths` nor a non-unit `reaction.symmetry_factor` was
supplied, preparation enumerates symmetry-equivalent reactant automorphism
permutations (for example `[[0, 2, 1]]` for $\mathrm{H + H_2}$ or the three
methane-hydrogen transpositions for $\mathrm{H + CH_4}$), preserving element
symbols, isotope masses, reactant connectivity and the fragment partition.
During numerical preparation (`prepare --pilot`, `validate --check-pes`, or
`run`), each structurally inferred permutation is also checked for PES
permutation invariance (`|V(P q) - V(q)|` at the TS and asymmetric
perturbations); permutations that break PES symmetry (for example on non-PIPES
analytic or fixed-atom-role POTLIB surfaces) are dropped with a diagnostic
warning. For asymmetric reactions where both downhill sides yield valid
bimolecular channels, specify `reaction.entry_side = 0` or `1` (integer) or
declare `reaction.definition = "explicit"` with fragments and bonds.

Static validation resolves defaults without evaluating the PES. Use
`prepare --pilot` or `validate --check-pes` to inspect numerical preparation.
`examples/rate/automatic.inp` uses an analytic teaching potential, not a
physical benchmark.

Physical examples in `examples/rate/`:

- [`examples/rate/bkmp2_auto.inp`](../examples/rate/bkmp2_auto.inp):
  $\mathrm{H + H_2}$ at 1500 K, $P = 16$, $\Delta t = 0.05\;\mathrm{fs}$ on
  the pinned BKMP2 PES (build `benchmarks/h3/build/libbkmp2.so` with
  `python benchmarks/h3/build_pes.py`).
- [`examples/rate/hch4_auto.inp`](../examples/rate/hch4_auto.inp):
  6-atom polyatomic $\mathrm{H + CH_4 \to H_2 + CH_3}$ at 1000 K, $P = 16$,
  $\Delta t = 0.05\;\mathrm{fs}$ on the pinned CBE/PES-2008 surface with all
  four equivalent hydrogen-abstraction channels (build with
  `python -m benchmarks.hch4.build_pes --output benchmarks/hch4/build/libcbe2008.so`).

Use a local filesystem for the calculation and archive results afterwards if a
shared filesystem lacks HDF5 file locks.

## Precision and budgets

Use a precision preset in place of `auto = true` (which selects `normal`):

```toml
[rate.auto]
precision = "tight"
max_rounds = 8
```

| Precision | PMF barrier relative SE | Kappa relative SE | Total rate relative SE | Plateau tolerance | AUS overlap | AUS min ESS | AUS coverage |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| `loose` | 2% | 2% | 10% | 5% | 0.02 | 10 | 95% |
| `normal` | 1% | 1% | 5% | 2% | 0.03 | 20 | 98% |
| `tight` | 0.5% | 0.5% | 2% | 1% | 0.05 | 50 | 100% |

All three standard-error limits must pass, along with the existing support,
plateau and energy checks. The PMF percentage is the barrier standard error
divided by the absolute reference-to-maximum barrier height; it is independent
of the arbitrary PMF energy zero. An undefined ratio, including a zero barrier,
cannot pass. Kappa uses its standard error divided by its absolute estimate.
These are one-standard-error percentages, not confidence intervals. Plateau
acceptance additionally bounds drift and the simultaneous centered bootstrap
envelope, including uncertainty in the tail shape.

The precision preset also fills AUS adaptation targets: `target_overlap`,
`min_effective_samples` and `target_coverage`. `target_overlap` and the ESS
target guide pilot window insertion and local force-constant adaptation;
`target_coverage` is intentionally checked both during adaptation and on the
frozen production generation. An explicit `[adaptive_umbrella]` value takes
precedence over the preset.

Optional `pmf_relative_error`, `kappa_relative_error` and
`target_relative_error` override their preset limits individually, using
fractions (`0.01` means 1%). An explicit `recrossing.plateau_tolerance`
overrides the preset plateau tolerance. For example:

```toml
[rate.auto]
precision = "tight"

[adaptive_umbrella]
target_overlap = 0.04
min_effective_samples = 40
target_coverage = 1.0
```

The total-rate target includes both PMF barrier and transmission-coefficient
uncertainty; the nonlinear QTST bootstrap must also meet its allocated share of
that target. `max_rounds` (default `8`) bounds the production refinement and
recrossing refinement loops separately. AUS pilot adaptation uses its own
`adaptive_umbrella.max_rounds` budget (default `12` in automatic mode),
`max_windows` cap (default `128`) and `max_pilot_steps` cap (default `10000 fs`
on the PMF stage clock).

Production time and replica budgets use a bounded growth factor between `1.25`
and `2.0`, driven by the worst of `(QTST relative error / target)` and
`(barrier relative error / barrier target)` squared. Correlated-block support
without a usable error estimate uses the upper bound `2.0`. Replica counts are
rounded upward so every refinement adds an independent stream.

Existing sampling settings are valid starting points (for example
`sampling.production`, `sampling.replicas`, `sampling.andersen_interval` as
either an integer step count or a physical duration such as `"20 fs"`,
`recrossing.child_time`, or operation-named stage settings). Automatic duration
defaults are rounded to the nearest positive number of steps on the
corresponding stage clock; explicitly supplied durations still require an exact
integer number of steps. Automatic mode requires at least two PMF replicas, two
independent parent chains and 100 bootstrap resamples (omitted values default
to 2 replicas, 4 parent chains and 200 resamples). It requires locally sampled
umbrella PMFs, enabled AUS spring adaptation and RPMD child dynamics; TRPMD
requires the manual workflow.

`auto = false`, or `[rate.auto] enabled = false`, leaves ordinary manual rate
sampling in control.

## What is adjusted

- **Initial grid and springs:** The starting search interval is
  `xi = [0, 1.05]` (when `rate.dividing_surface` is unset). Initial umbrella
  centers and histogram bounds extend beyond this interval so endpoints lie
  inside sampled histogram centers. Default initial spacing is `0.05` with
  physical spring `k = k_B T / 0.05^2`. A user-provided center plan or spring
  replaces that start.
- **Per-window stiffness adaptation (schema 4):** Each window adapts its own
  spring from its mean displacement and covariance. In one dimension, the local
  curvature estimate is `F'' = 1/(beta * variance) - K`. Displaced windows
  strengthen up to `2x` per round for moderate displacements and up to `4x` for
  severe displacements (`shift > 1.0` spacings), with total spring scales
  bounded between `1/64` and `1024` of their initial values and a per-window
  centering floor (`stiffness_floor_scales`) preventing previously stiffened
  windows from softening back down and oscillating. Once overlap, effective
  samples, coverage and centering targets are all met, optional softening of
  flat windows does not block freezing. Converged unchanged windows reuse
  authenticated pilot checkpoints across AUS rounds (`pilot_source_rounds` /
  `reused_windows`) while keeping pilot samples strictly excluded from
  production. If a displaced window hits the upper cap without centering,
  adaptation terminates cleanly and propagates `reason = "stiffness_limit"`
  into `results/summary.json` (distinct from `aus_budget_exhausted`). When
  frozen springs imply a stiff harmonic step ($\omega\,\Delta t \ge 0.35$), AUS
  records a non-fatal `timestep_advisory` in `adaptive-plan.json` and surfaces
  a warning in `results/summary.json` (`summary["warnings"]`, recommending a
  smaller timestep such as $\Delta t \le 0.05\;\mathrm{fs}$ for stiff
  light-atom transfers). All decisions and per-window `(n_windows, D, D)`
  physical matrices are stored in the checksummed schema-4 `adaptive-plan.json`.
- **Sampling and checkpoint defaults:** Pilot adaptation defaults to `200 fs`
  equilibration and `200 fs` pilot sampling; formal production starts with
  `500 fs` equilibration, `1000 fs` production (automatically floored to the
  final accepted pilot duration so production is never shorter than the pilot),
  `5 fs` sample interval, `20 fs` Andersen momentum-refresh interval and
  `500 fs` checkpoint interval. Pilot samples never enter the production PMF.
  For Python or external potentials without a native C++ binding, fixed-bias
  umbrella propagation reuses endpoint forces via the FSAL block path under
  default `loop_backend = "auto"` (~1 PES call/step instead of ~2).
- **Spatial support, weight ESS, fixed dividing surface and UI bias gate:**
  Production refinement checks unsupported MBAR histogram intervals, reference
  and dividing-surface endpoints (including explicit `rate.dividing_surface`),
  overlap connectivity and log-domain binned coverage (`logsumexp`, avoiding
  float64 underflow on stiff windows). The MBAR weight-ESS collapse gate
  evaluates `evaluated_domain_kish_ess` and `path_minimum_bin_kish_ess` across
  the evaluated PMF/search domain while still reporting `global_kish_ess` and
  warning if outer-tail frames depress global ESS without affecting the
  evaluated domain; genuine in-domain `weight_ess_collapse` triggers targeted
  window refinement (or stops cleanly with an actionable diagnostic) rather
  than looping `extend_time`. MBAR block-bootstrap support and
  correlated-stream ESS gating align with the configured precision /
  `adaptive_umbrella.min_effective_samples`; for multi-replica windows
  ($R \ge 2$), they aggregate per window (requiring window median and pooled
  targets plus a hard per-stream floor) so a single extreme-value replica dip
  across $K \times R$ streams does not trigger false `extend_time` doublings
  while genuinely stuck replicas or weak windows are still caught, and
  resampling uses exact perturbation-accelerated MBAR bootstrap. If `rate.pmf_method = "ui"` is
  selected, the diagnostic histogram resolution is matched to the narrowest
  thermal window width and a discrepant `ui_mbar_comparison` triggers window
  refinement (or stops with `ui_mbar_discrepancy` at `max_windows`) rather
  than certifying a biased barrier. When an automatic `xi*` lands on an edge of
  `rate.pmf_search_range`, `support.search_boundary_hit` is set to `true` and
  the controller stops cleanly with `reason = "search_boundary_hit"` (without
  launching futile recrossing) so you can inspect or widen the search range.
- **Recrossing adaptation:** Recrossing starts with 4 independent parent chains,
  `100 fs` parent equilibration, `5 fs` parent interval, `20 fs` physical
  `recrossing.parent_thermostat.andersen_interval` (matching the PMF Andersen
  clock unless explicitly overridden), 16 configurations per chain, 2 `±p` child
  pairs per configuration and `50 fs` child trajectories. Drifting tails double
  child duration; noisy flat tails increase parent samples or child pairs;
  correlated parent chains increase `parent_interval_steps` and scale parent
  equilibration to at least `4 * parent_interval_steps`. Each round writes its
  own checkpoints and report under `auto-rate/recrossing/`.

## Monitoring, reporting and recovering exhausted budgets

- **Live status:** `pyrpmd status RUN` reads `auto-rate/state.json`, the active
  generation's `adaptive-plan.json` and the latest `auto-rate/recrossing/round-*`
  checkpoints to show the active generation, AUS pilot round (including
  incomplete AUS halts) or recrossing round and completed integration steps
  (with `total_steps = null` and `percent = null` so unknown adaptive totals
  are never fabricated).
- **Automated report:** `pyrpmd report RUN` natively reads schema-4 per-window
  stiffness plans and automatically follows the active generation directory
  (`umbrella/` or `umbrella-generation-XXX/`).
- **Cached preparation on resume:** `pyrpmd resume RUN` verifies the saved
  `preparation.json` (config fingerprint + SHA-256) and reuses it without
  repeating numerical TS preparation PES calls.
- **Recovering AUS budget exhaustion (`aus_budget_exhausted`):**
  ```sh
  pyrpmd resume RUN --adaptive-max-rounds 20 --adaptive-max-windows 160
  ```
  This extends the active generation's `adaptive-plan.json` without changing
  resolved physics identity or repeating completed pilot rounds (you may also
  pass `--adaptive-max-pilot-steps`).
- **Recovering PMF or recrossing round-budget exhaustion
  (`pmf_budget_exhausted` or `auto_rate_budget_exhausted`):**
  ```sh
  pyrpmd resume RUN --auto-max-rounds 12
  ```
  This records an authorized round-budget override in `auto-rate/state.json`
  while keeping `input/resolved.json` and `manifest.json` untouched, then
  continues from the saved checkpoints and completed rounds. Passing
  `--auto-max-rounds` to a run halted in AUS (`aus_budget_exhausted` or
  `stiffness_limit`) is rejected with an actionable error instead of running
  a no-op resume.

## Interpreting the result

`sampling_converged` means that the automatic statistical criteria were met:
supported PMF sampling and uncertainty, independent parent support, acceptable
child energy conservation, a statistically stable transmission plateau and
the requested total uncertainty. It does not establish convergence in bead
count, timestep, reactant separation, the chosen PMF estimator or the PES.
Those remain physical/model convergence studies, and the ordinary physical
`converged` flag is not promoted by sampling automation.

If a budget is exhausted or a scientific gate requires intervention, the
automatic result reports an incomplete status (`auto_rate_incomplete` or
`auto_rate_budget_exhausted`, with specific terminal reasons such as
`stiffness_limit`, `search_boundary_hit`, `ui_mbar_discrepancy`,
`weight_ess_collapse`, `aus_budget_exhausted`, or `pmf_budget_exhausted`) and
`null` formal rate values. Diagnostic estimates and the reasons for the next
decision remain available in `results/summary.json` and
`auto-rate/pmf/round-*.json`. Dynamics failures, non-finite values,
regular-branch violations and inconsistent reaction coordinates are not
repaired merely by adding samples.
