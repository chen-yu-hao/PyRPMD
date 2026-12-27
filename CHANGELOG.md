# Changelog

User-visible release notes are maintained here. The current working tree has
not been published as a new wheel release; no release date or DOI is assigned.

## Unreleased

- Native ring transforms now accelerate bead counts `P >= 32` of the form
  `3 * 2^k`, `5 * 2^k` and `7 * 2^k`. Finish existing NativeEnsemble runs
  at those counts with the original build. The new checkpoint fingerprint
  rejects a change of transform order. Other bead counts retain their
  fingerprints. The cyclic Cayley solver still operates on complete rings.
- Native PIMD and diffusion now accept `parallel.threads_per_rank`. Large
  PILE-L and TRPMD steps overlap ordered Gaussian draws with forward FFTs.
  Uniform QE–RPMD spectral quadrature uses a zoom FFT with the original
  trapezoidal weights.
- Local CPU workflows reuse worker processes across eligible stages.
  Static thermal dRPMD can distribute saved collisions independently when
  the PES and classifier permit it. The parent count and RNG streams stay
  fixed. CPU NRPMD distributes partial batches more evenly.
- Parallel validation now reports stage capacity, rejects conflicting worker
  counts, and preserves GPU and bead placement with `--workers`. Resuming
  older saved inputs honors the effective worker count. MPI propagates
  serialization and topology errors collectively. Rank-zero rate analysis
  respects the rank's thread budget.

- Fixed-window gas-phase rate inputs now use `beta*kappa=50` for schema 1
  (including omitted schema versions) and `500` for schema 2 when no spring
  is supplied. For schema 1 runs created with the previous implicit `500`,
  use `pyrpmd resume RUN` to retain the saved value. Explicit springs and
  automatic AUS defaults are unchanged. `validate` previews the initial
  umbrella centers and physical stiffnesses in `pmf_plan.umbrella`.
- New thermal dRPMD runs default to two parent chains, capped by the number
  of collisions. Set `sampling.parents` to reproduce a particular allocation.
  Resume and extension keep the original layout for legacy implicit runs.
  dRPMD now shares the package's atomic rate and Boltzmann constants.
- The harmonic starter samples 5 ps per stream at 2.5 fs intervals and
  retains 20,000 frames. Shorter histories can limit bootstrap support.
  The single-H PIMD starter specifies doublet multiplicity.

- Automatic AUS rate workflow (`rate.auto`) reliability, scientific gates,
  MBAR bootstrap acceleration, reporting, recovery and bilingual documentation:
  - Fixed schema-4 per-window `(n_windows, D, D)` stiffness crashes in
    `adaptive_umbrella._production_refinement` and `_continuation_pilot`,
    fixed `AttributeError` when `rate.dividing_surface` sets
    `search_endpoints = None` in `auto_rate._pmf_decision` (and added
    `dividing_surface_endpoint` support checks), and added `__reduce__` to
    both `RPMDrateBranchError` and `PropagationError` so process-pool workers
    propagate regular-branch and propagation failures cleanly instead of
    crashing with `BrokenProcessPool`.
  - Fixed catastrophic `checkpoint_steps = "10 fs"` default in
    `input_auto_rate.py` (set to `"500 fs"` for smooth live progress and
    crash recovery inside initial production), raised automatic PMF defaults
    to `equilibration = "500 fs"`, `interval = "5 fs"`,
    `pilot_equilibration = "200 fs"`, `adaptive_umbrella.max_rounds = 12`,
    and `recrossing.equilibration = "100 fs"` (plus physical `"20 fs"`
    `recrossing.parent_thermostat.andersen_interval` and auto-scaling parent
    equilibration `>= 4 * parent_interval_steps` on correlation detection),
    floored automatic production length to the final accepted pilot duration,
    added time-string support for `sampling.andersen_interval`, cached
    verified `preparation.json` (fingerprint + SHA-256) on `pyrpmd resume`
    to eliminate redundant numerical preparation PES calls, and routed
    non-native Python/external potentials in fixed-bias umbrella sampling
    through the FSAL `propagate_block` path (~1 PES call/step instead of ~2).
  - Hardened schema-4 AUS stiffness adaptation (`adaptive_umbrella.py`):
    prevented optional flat-window softening from blocking freezing once
    overlap/ESS/coverage/centering pass, persisted per-window centering
    stiffness floors (`stiffness_floor_scales`) against softening oscillation,
    reused authenticated converged pilots for unchanged windows across AUS
    rounds, rewrote `_coverage_diagnostic` in log-domain (`logsumexp`) to
    prevent float64 underflow on stiff windows, propagated terminal
    `stiffness_limit` at the `1024x` cap directly into `summary.json`, added a
    non-fatal stiff-window `omega * dt >= 0.35` `timestep_advisory` warning
    persisted in `adaptive-plan.json` and `summary["warnings"]`, enabled
    up to `4x` upward spring ramps for severe displacements (`shift > 1.0`),
    and scaled centering tolerance with window count.
  - Hardened PMF, MBAR support and reaction preparation gates: `prepare_rate`
    automatically infers symmetry-equivalent reactant-automorphism
    `equivalent_paths` in inference mode (while respecting isotope masses and
    validating `reaction.entry_side` in `{0, 1}`) and verifies PES permutation
    invariance (`|V(P q) - V(q)|` at TS and asymmetric perturbations) during
    numerical preparation, dropping broken permutations on non-PIPES surfaces
    with a diagnostic warning; `mbar_rate_pmf` and `rate_support.py` now gate
    `weight_ess_collapse` on the evaluated PMF/search domain
    (`evaluated_domain_kish_ess`, `path_minimum_bin_kish_ess`,
    `log_binned_kish_ess`, `dominant_frame`) while reporting `global_kish_ess`
    and warning on outer-tail-only spikes; `_pmf_decision` scales budgets by
    `max(qtst_ratio, barrier_ratio)`, checks dimensionless `min_spacing` when
    inserting masked-interval midpoints, handles in-domain
    `weight_ess_collapse` via targeted window refinement or actionable stop,
    gates `rate.pmf_method = "ui"` against a thermal-width-resolved
    `ui_mbar_comparison` (`ui_mbar_discrepancy`), and stops cleanly on
    `support.search_boundary_hit` without launching futile recrossing;
    `rate.auto` aligns block-bootstrap deferral and correlated-stream ESS
    gating with configured ESS (`_bootstrap_block_plan(..., min_blocks=...,
    stream_groups=...)`), aggregating multi-replica windows (`R >= 2`) by
    window median, pooled total and hard per-stream floor to prevent `O(R)`
    extreme-value false time doublings; and `classify_stability` marks
    `rate.auto` as `beta` (`feature:auto_rate`).
  - Accelerated MBAR rate-PMF bootstrap resampling (`_BootstrapAccelerator`
    in `analysis/rate_pmf.py` and warm-start/Chord-Newton streaming updates in
    `analysis/mbar_streaming.py` / `mbar_problem.py`): exact perturbation-based
    multiplicity solver with streaming memory-capped CSR cache, exact
    spanning-tree connectedness certificate, single-pass multiplicity-weighted
    log-histogramming, and single-call worker-capped `TaskExecutor.map`
    dispatch (~20–35x faster on 300k-sample / 200-draw production runs with
    bit-for-bit determinism across serial/thread/process paths).
  - Added schema-4 and multi-generation (`umbrella-generation-XXX`) support
    to `pyrpmd report` (`report_sampling.py`, `reporting.py`), live
    auto-rate generation/round/AUS-halt progress to `pyrpmd status`
    (`progress_readers.py`), active-generation `--adaptive-max-rounds` and
    new `--auto-max-rounds` budget-recovery (rejecting `--auto-max-rounds` on
    AUS halts) to `pyrpmd resume`, polyatomic example
    `examples/rate/hch4_auto.inp`, updated EN/ZH docs (`docs/automatic-rate.md`,
    `docs/zh/automatic-rate.md`, `docs/rate-pmf-selection.md`,
    `docs/zh/rate-pmf-selection.md`, `docs/manual/input.md`,
    `docs/zh/manual/input.md`, and `bilingual_pages` switcher in `docs/conf.py`).
- Documentation and regression guards: audit and synchronize the English and
  Chinese user manuals (`docs/` and `docs/zh/`) against current CLI commands,
  input schemas, CV contracts, FES output tables, optional potential adapters,
  and Python APIs; integrate 18 previously orphaned guide pages into the main
  Sphinx navigation (`docs/index.md`); and add fast non-Sphinx documentation
  contract guards (`tests/test_docs_sync.py`, PR #216).
- Subspace correction examples and 3D/9D $\mathrm{H + H_2}$ benchmark: upgrade
  `examples/rate/subspace.inp` (and `examples/rate/README.md`) to a 200 K
  ($P = 24$) tunnelling regime with multi-core `[rate.subspace_correction.execution]`,
  2D RPH, and 9D `anchor = "skeleton"`; add
  `examples/subspace_correction/molecular_ts_to_cs.py` (and
  `examples/subspace_correction/README.md`) demonstrating umbrella-free 9D
  Cartesian P-RFO saddle refinement with rigid-body removal, 1D/2D RPH +
  skeleton instanton anchoring, and complement-matched `harmonic_bead_factor`
  ($B_P$); and modernize `benchmarks/h3_subspace/` (`correct_200K.toml`,
  `correct_200K_curvature.toml`, `parallel.py` `bare_values` downsampling, and
  `benchmarks/h3_subspace/README.md`, PR #215).
- Subspace correction validity gates, CLI safeguards, and precision concurrency:
  add the 2D transverse wall-confinement `truncation` gate (`tight_truncation =
  "reject" | "allow"`, `min_truncation_quanta = 2.5`) and `truncation_confinement`
  diagnostics (`required_truncation_min`, `recommended_truncation_min`,
  `recommended_dense_limit`) to `quantum_solver_plan` and `exact_quantum_rate`;
  extend `project_linear_subspace` and `plane_model` with active-channel
  complement `bath` stability gating (`reference_arc <= s <= absorb_hi`,
  $V_S \le E_{\mathrm{trunc}}$); accept shallow asymptotic van der Waals product
  exits settled within `reference_kt` as `product_asymptote` in
  `assemble_reaction_path`; add upfront `check_correctable_rate_run` preflight
  checks, umbrella-free `path.source = "mep"` postprocessing without
  `centroid_path.npz`, and non-mutating post-hoc `subspace_correction` /
  `quantum_corrected_rate` attachment in `pyrpmd analyze`; and serialize
  per-job execution and ledger-seal ownership for concurrent
  `pyrpmd precision run --max-jobs` executors (PR #214).
- Subspace correction triatomic RPH construction, normal-cut DVR robustness,
  and batched grid evaluation: orient 2D `rph_model` axis 0 along the bisector
  of the reactant reference and product absorber tangents (with oblique endcap
  padding and wall-masked 2D `record_edge_slope` floor refinement) so symmetric
  $120^\circ$ triatomic exchange paths advance cleanly; bound `half_width`
  normal-curvature sampling to the active barrier/channel region to prevent
  asymptotic soft-mode grid bloat; add vectorized `RateRun.energies` and
  chunked `project_rph_values` evaluation with recursive bisection/scalar
  fallback (30.0x RPH grid speedup on 3D H + H$_2$ BKMP2); and cap adaptive
  `zero_point = "dvr"` half-widths / rigid-body displacements while sealing
  non-finite outer cut wings outward.
- Subspace correction performance and multi-core scheduling:
  `_thermal_frequency` in `pyrpmd.analysis.subspace_rpmd` now requires all
  three central-difference stencil points to lie inside the thermally
  accessible region (falling back to the center-point mask only on narrow
  grids), eliminating spurious curvature spikes across `wall_energy` boundaries
  (5.25x 2D RPMD speedup with statistically invariant `kappa` and `C_S` on
  200 K H + H2, P = 128). In `pyrpmd.analysis.subspace_execution` and
  `pyrpmd.workflows.rate_subspace`, local `process` execution now overlaps
  lighter stages alongside heavy 2D tasks with workload-aware dynamic thread
  allocation (avoiding stranding heavy tasks at `cpus // workers` threads while
  preserving thread-count determinism and task checkpoint fingerprints), and
  `execution.cpus = "auto"` resolves process CPU affinity for both `process`
  and `mpi` backends (`pyrpmd subspace-correct` CLI included).
- Subspace correction validity gates and bilingual documentation: two validity
  gates for failures found on the 6D/8D complex-PES benchmark. `surface`
  rejects an RPMD factor whose dividing surface lies more than
  `validity.max_submerged_kt` (1 kT) below the centroid free-energy maximum
  between the reactant reference and the surface: through a barrier submerged
  below the asymptote, QTST exceeds what the entrance channel allows and the
  finite-time transmission coefficient never removes the excess. On the 6D
  submerged-barrier model the exact-reference RPMD rate was 2300 times the
  free-particle flux and its `ln C_exact = -8.67` an artifact; with the RPMD
  surface at the entrance-channel bottleneck it is `-0.89 +- 0.02`. `ribbon`
  rejects an RPH 2D model whose path bends more tightly than its transverse mode
  is wide (`kappa / sqrt(2 omega_n)` above `validity.max_curvature_width`, 0.5),
  where the ribbon coordinates fold inside the wavefunction; on the complex
  models (0.56 in 8D, 0.68 in 6D) its quantum rate was 66% high (8D) and a
  factor of 6 low (6D). `ring_polymer_rate` records `free_energy_bottleneck`;
  `rph_model` records `ribbon_fold`. Both gates are `reject`/`allow` policies
  (`submerged_surface`, `folded_ribbon`). Restructure `docs/subspace-correction.md`
  and add the full Chinese guide `docs/zh/subspace-correction.md` with
  workflow cross-links across EN/ZH manuals.
- Potentials and Torch workflows: add first-class zero-copy JAX DLPack potential
  provider (`provider = "jax-dlpack"`, `JAXDLPackPotential`) and device-resident
  `sampling.engine = "torch"` gas-phase rate workflow (`gpu_rate.py`,
  `torch_rate.py`, issue #205). `JAXDLPackPotential` enforces `jax_enable_x64`
  and `float64` precision on `"cpu"` or `"cuda[:index]"` without implicit device
  or dtype fallback, compiles scalar $E(q)$ or `(energy, forces)` / mapping
  callables via `jax.jit` / `jax.vmap` / `jax.value_and_grad` (including
  periodic `(positions, cell, pbc)` and JAX AD strain virials plus
  `max_frames_per_call` chunking), and hardens PyTorch/XLA DLPack handoff across
  non-default `torch.cuda.Stream`s (`__dlpack__(stream=...)`, `record_stream`,
  cross-stream CUDA event ordering, and retained output buffers).
  `JaxPIPPotential` (`provider = "jaxpip"`) delegates its NumPy and `TorchPES`
  DLPack paths to `JAXDLPackPotential` while preserving `pyrpmd.jaxpip-fit/1`
  manifest and bounds checks, and `sampling.engine = "torch"` under
  `task = "rate"` and `pimd`/`diffusion` accepts `jax-dlpack`, `jaxpip`,
  `torch`, batched ML providers (`*-batched`, `metatomic`), and analytic
  `free`/`harmonic`/`periodic_cosine` models while rejecting host-only or
  `float32` configurations at preflight.
- Subspace correction & instanton anchor: added steepest-descent RPMD defect
  `steepest_descent_defect` and `steepest_descent_rpmd_defect` (`eps_SD = 2*pi /
  (beta * hbar * eta_1)` below `T_c`, `1` at or above `T_c`) in
  `pyrpmd.instanton`, bare-potential skeleton extraction
  `SubspaceModel.skeleton()` (`bare_values` populated with zero extra PES
  evaluations in `project_linear_subspace`, `project_path_subspace`, and
  `project_rph_values(..., return_bare=True)`), and `subspace_instanton_defect`,
  `full_instanton_defect`, `instanton_anchor`, plus `anchor_log_shift` in
  `apply_subspace_correction` (`pyrpmd.analysis`). Setting
  `rate.subspace_correction.anchor = "skeleton"` (or
  `subspace.anchor = "skeleton"` in `run_subspace_pipeline`) anchors `C_S` to
  the full-dimensional instanton via `ln C_S + A_H - A_{S^0}` without
  double-counting the adiabatic zero-point / free-energy dressing, and refuses
  uncontrolled shifts when `T` lies between the full and skeleton crossover
  temperatures. Validated across 95 RPMD tasks on 2D valley models M1–M4
  (`benchmarks/subspace_instanton`,
  [report](docs/validation/2026-11-14-subspace-instanton-anchor/README.md)) and
  across 6D–10D complex potential energy surfaces (`benchmarks/subspace_complex`);
  see [docs/subspace-instanton-anchor.md](docs/subspace-instanton-anchor.md).
- Subspace correction on complex and high-dimensional PESs: barrier dividing
  surfaces and path peaks now select interior saddles by topographic prominence
  rather than global `argmax`, supporting submerged central barriers
  (`V_TS < V_asymptote`) flanked by pre- and post-reaction ion–dipole complexes;
  2D saddle initialization tracks the connected valley from `(s_div, 0)` so
  off-channel L-shaped complex wells do not pull the seed away from the barrier;
  and `subspace_instanton_defect` / `full_instanton_defect` use dome-bounded
  partitioned rational-function optimization (P-RFO) on the folded half-ring
  action with Bofill Hessian updates, rigid-body translation/rotation projection,
  and sparse `LinearOperator` + `eigsh` spectra when `nbeads * D > 2048`.

- Subspace correction: the 2D plane model's reactant absorber now continues
  past the start of the path. When the reference slice lies near the reactant
  end, the absorber region reaches beyond the path; grid points there took the
  arc length of the path's end point, so the absorber ramp stopped far below
  its strength and the grid ended 40 units past the path. Reactant waves
  reflected off the grid edge, and k_QM was 22% low on the curved-valley
  validation model. Validation against exact rates on 2D, 3D and rotated 8D
  model potentials:
  [report](docs/validation/2026-11-13-subspace-rph-2d/README.md).

- Subspace correction: reference slices must also be quantum-free. The
  quantum and the RPMD rate are normalized by the quantum and the centroid
  reactant density on the slice; on a slope these differ at O(hbar^2). The
  slice now needs `beta^2|V''|/12 + beta^3 V'^2/24` below
  `quantum.reference_density_tolerance` (1e-2) besides the 0.3 kT energy
  rule. The plane model also takes the free channel that starts at the
  reactant end instead of the last flat point before the transition state.
- Subspace correction: `exact_quantum_rate` checks a supplied absorber on
  the dividing surface instead of against end caps it does not use; the RPH
  model's channel stays open beyond its box for ring polymers.
- Native ONNX PES (`native/onnx`): add optional `-DPYRPMD_ONNX_CUDA_KERNELS=ON`
  custom float64 CUDA `ScatterND` operator (`none`, `add`, `mul`, `max`, `min`
  reductions with `atomicAdd(double*, double)` accumulation and out-of-bounds
  index detection) bound to `CUDAExecutionProvider` via a load-time custom
  domain rewrite for float64 `ScatterND` nodes, keeping CPU builds free of CUDA
  Toolkit dependencies and reporting `capabilities.float64_cuda_scatter_nd` in
  provider metadata. `tools/export_jaxpip_onnx.py` also canonicalizes dynamic
  batch shape helpers so exported `PolynomialLinearModel` and
  `PolynomialNeuralNetwork` graphs execute on `cuda:<id>` with
  `allow_cpu_fallback=false` and zero CPU fallback nodes (issue #202).

- **Compatibility:** the subspace correction now builds its reaction path from
  the minimum-energy path by default (`path.source = "mep"`; previously
  `"centroid"`), and its 2D model is the reaction-path Hamiltonian on that
  path (`subspace.model_2d = "rph"`; previously the fixed plane through the
  transition state, still available as `"plane"`). Corrections computed with
  the old defaults are not reused. Set `path.source = "centroid"` and
  `subspace.model_2d = "plane"` to reproduce them.
- Subspace correction: new 2D reaction-path Hamiltonian model
  (`analysis/subspace_rph.py`). Axis 0 is the MEP arc length, axis 1 the
  displacement along a Bishop-transported normal that carries the curvature
  near the barrier; the ribbon is unrolled into a plane where the kinetic
  energy `p_s^2/(2(1 - kappa q)^2) + p_q^2/2` is flat, so the existing 2D
  quantum and RPMD solvers include corner cutting. Model potentials in
  abstract coordinates can drive the pipeline with `run.rigid_body = False`.
- Subspace correction: both 2D models now place the reactant reference slice
  on a DVR grid node. The quantum rate was normalized on the nearest grid line
  and the RPMD TI at the exact reference, i.e. on different slices wherever
  the channel is only flat to `reference_kt`.

- Subspace correction: new path sources that do not rely on centroid
  geometries, which are thermal averages (a librating bond's centroid is
  shorter than the bond). `path.source = "mep"` refines the rate run's
  transition state to a first-order saddle and follows the IRC from it;
  `"pmf_minimum"` takes the minimum of `V` on every umbrella window's `xi`
  surface over the full PMF range; `"centroid_all"` uses the centroids of
  every window. New controls `mep_displacement`, `ts_gradient_tolerance` and
  `pmf_constraint_tolerance`. Tested on LEPS H + H2 with and without
  ion–molecule complexes.

- Subspace correction: a reactant continuation that falls into a
  pre-reaction complex climbs out of it along decreasing rate coordinate `xi`
  (hyperplane steps along `-grad xi`, the minima of `V` on the umbrella
  windows' `xi` surfaces) and ends at `xi = 0`, the rate's own `R_inf`
  reactant reference (`coordinate_target_reached`, accepted as
  `reactant_reference`; `path.reactant_xi` moves the target). No long-range
  model is needed, so neutral and ionic reactions use the same rule. The 1D
  model's reactant reference slice must lie in the free reactant channel
  (path potential within `quantum.reference_kt` of the reactant end, as in the
  2D model): a sloped default slice is moved into the flat channel, and a
  model without one fails the path gate. Termination records gain `minima` and
  `exit_coordinate` (issue #191).

- Subspace correction: path continuations stop in a local minimum
  (`minimum_reached`) instead of climbing out of it along the incoming tangent
  (issue #191). Ion–molecule reactions with pre- and post-reaction complexes
  previously wandered for thousands of steps and ended with
  `asymptote_not_approached`, or passed through a well to the asymptote on its
  far side. A product well at least `quantum.product_drop_kt` below the
  barrier top is an accepted terminus, and the 1D model then absorbs products
  inside it (`exact_quantum_rate` accepts a per-end `cap_width` pair); a
  reactant complex is reported with its reason and still fails the path gate.
  Termination records gain `accepted`, `reason`, `max_energy`,
  `drop_below_top` and `gradient_norm`; the path gate now reads "did not
  reach an accepted terminus".

- Subspace correction: plan the solves before running them (issue #195). Each
  model's solver plan (`solver_plans` in `subspace_pipeline.json` and the
  native `status.json`) records grid shape, retained points, route and memory.
  A 2D model whose energy truncation, energy floor and slice normalization need
  the dense route but whose grid exceeds `dense_limit` is refused before
  solving (`solver` gate, report status `solver_capacity_exceeded`, with
  `required_dense_limit` and recommendations), instead of ending the stage in
  a generic `ValueError`. `exact_quantum_rate` raises the same plan as
  `DenseRouteUnavailable` (a `ValueError`); `quantum_solver_plan()` computes it
  without solving, and the task scheduler budgets the same estimate. The 2D
  product absorber no longer jumps to the end of the path when
  `product_drop_kt` kT exceeds the available drop (H + H₂ above ~320 K): it
  starts where the channel has settled within `reference_kt` kT of its
  asymptote, a threshold continuous in temperature; grids where the channel
  can drop 15 kT are unchanged. In the sequential route a dimension whose solve
  raises is recorded in `solve_failures` (status `failed` if none succeeds)
  without discarding the other dimensions. The outside-grid gate reason lists
  the TI, surface and recrossing fractions and the dominant one.

- Subspace correction in `task = "rate"` runs now uses the CPUs the input's
  global `[parallel]` table already allocates (`trajectory_workers ×
  bead_workers × threads_per_rank`, or `threads_per_rank` of MPI rank zero),
  capped by CPU affinity, and runs its QM/RPMD tasks through the existing task
  scheduler. Defaults (one CPU) keep the sequential route. The optional
  `[rate.subspace_correction.execution]` table overrides `cpus`, `workers`,
  `blas_threads` and `memory_limit_mb`. Resources are excluded from the
  factor-cache identity; factors are unchanged.

- Add `pyrpmd status RUN_DIR` and `--watch` with committed-step counters,
  percentages, stage ETA and stale-heartbeat detection. Runner, resume and
  extension paths atomically publish advisory `progress.json`; only the main
  process / MPI root appends structured events to `run.log.jsonl` and stderr.
  Stdout remains result JSON. Explicit subspace postprocessing now updates
  these two advisory root files while preserving scientific source artifacts.
  Unknown/adaptive budgets remain null; execution completion is not scientific
  convergence. Checkpoint formats, numerical work and physics identities are
  unchanged. See [Monitoring](docs/manual/progress.md).

- Add machine-readable stable, beta and research workflow classifications and
  a compatibility policy for public stable inputs, summaries and checkpoints.
- Add analytic tutorial inputs and comparison scripts, keeping the short
  examples identifiable as smoke tests.
- Make the default library CI exclude campaign imports and retain a separate
  scheduled/manual campaign suite.
- Add contribution, citation, convergence and issue-reporting guidance.
- Prepare an additive validation-archive inventory and migration plan. Existing
  tracked scientific data remain in place; no archive has been published.
- Subspace correction: add validity gates for the automatic path subspace
  (issue #182). Path continuations no longer have a step budget
  (`path.max_steps` is optional; the default was 600) and report how they
  terminated; convergence is judged over an arc length instead of ten points.
  Unstable transverse Hessians of the path model are classified and reject
  the model instead of silently losing their zero-point term, and
  `dimension = "auto"` then adds the 2D model. Grid exits of the ring
  polymers are resolved by stage (`grid_exit`). A model that fails a gate
  writes `valid: false`, `factor: null` and `diagnostic_factor` and is never
  applied; `subspace_pipeline.json` gains `status`, `validity` and
  `dimension_escalation`, and `applied_dimension`/`corrected_rate` are null
  when no model passes. New `[rate.subspace_correction.validity]` table,
  `hessian_displacement` and `path.asymptote_patience`. The finite-difference
  normal-plane Hessian now displaces the lightest atom by 5e-3 bohr, which
  changes `C_S` of existing inputs within the finite-difference error.
  `relaxed_path` defaults to `max_steps=None`; a non-positive subspace rate
  now yields an invalid correction record instead of `FloatingPointError`.

## 0.2.0 source baseline

The project metadata declares version 0.2.0. Its existing implementation notes
are preserved in [docs/releases/0.2.0.md](docs/releases/0.2.0.md). This entry
does not assert that a corresponding PyPI or GitHub release was published.
