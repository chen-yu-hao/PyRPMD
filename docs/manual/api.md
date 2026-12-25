# Python API reference

Signatures on this page are generated from the current source. The high-level API handles input
validation, run identity, parallel scheduling and restart. The low-level API gives direct control of
the integrator for method development; the caller manages sampling, results and object lifetimes.

## High-level entry points

```python
from pyrpmd import JobSpec, prepare, run, resume_run, extend_run, analyze_run
```

| Object/function | Input and return value |
| --- | --- |
| `JobSpec.from_file(path)` | Read a TOML or Python input and record the base for relative paths |
| `JobSpec.from_mapping(mapping, base_directory=...)` | Build a configuration from a copy of a mapping |
| `JobSpec.with_overrides(...)` | Return a new configuration with overrides applied |
| `JobSpec.resolve()` | Return `(config, identity)`; the identity is a `System`, or the PCET model |
| `prepare(job, numerical=False)` | Return preparation information; `numerical=True` runs the model preparation and PES |
| `run(job, output=None, resume=False, init_from=None, init_index=None, init_bias=False, stage="all")` | Run the task and return the JSON-compatible summary on the root rank; `init_from` warm-starts a new run from an earlier run's configuration ([warm start](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/checkpoints.md#warm-start-a-new-run-from-an-old-configuration)) |
| `resume_run(directory, parallel=None, execution=None, adaptive_budget=None)` | Continue from saved input and checkpoints; override execution resources or extend an adaptive FES/rate pilot budget |
| `extend_run(directory, *, max_time=None, production_steps=None)` | Authorize exactly one total budget: dRPMD duration from launch, or fixed-window gas-phase rate production steps per window and replica |
| `analyze_run(directory, ...)` | Read the summary, or reanalyze offline for supported tasks |

`job` is a `JobSpec`, a dictionary or an input file path. Non-root MPI ranks return `None`, so handle
the return value on the root. `resume_run` keeps the saved run identity; a new scientific setting
needs a new task.

To change execution resources while resuming:

```python
if __name__ == "__main__":
    summary = resume_run("runs/example", parallel={"workers": 4})
```

Run this from a saved Python script so spawned process workers can import it.
`workers`, `trajectory_workers` and `trajectory_groups` are aliases for this override.
One supplied value replaces the saved worker/group counts; multiple supplied aliases must agree.
Unknown fields and invalid resource combinations raise `InputError` before execution.
These overrides leave the saved input and scientific fingerprint unchanged; the workflow still
checks checkpoint compatibility. PCET does not accept parallel or propagation overrides.
Thermal dRPMD uses two parent chains by default and persists that choice in the resolved input.
Set `sampling.parents` explicitly for another statistical design. Legacy runs recover their parent
allocation from the original parallel settings in `input/resolved.json`.

To extend fixed-window gas-phase rate production:

```python
if __name__ == "__main__":
    summary = extend_run("runs/rate", production_steps=200000)
```

`production_steps` is the total per window and replica, excluding equilibration. Supply exactly
one of `production_steps` or `max_time`; the latter retains the dRPMD total-time behavior.
The original input and manifest stay immutable. Repeating the latest authorized target is
idempotent, and `resume_run` recognizes interrupted or completed extensions. A larger rate target
creates a fresh PMF/recrossing generation while preserving earlier results. The initial scope is
one-dimensional fixed-window gas-phase rates with local umbrella sampling; parent/child budgets
and study-level aggregate refresh are unchanged. See the
[workflow contract](workflows.md#extending-fixed-window-rate-production) for the full scope.

```{autoclass} pyrpmd.input.JobSpec
:members: from_file, from_mapping, with_overrides, resolve
```

```{autofunction} pyrpmd.runner.prepare
```

```{autofunction} pyrpmd.runner.run
```

```{autofunction} pyrpmd.runner.resume_run
```

```{autofunction} pyrpmd.runner.extend_run
```

```{autofunction} pyrpmd.runner.analyze_run
```

## Additional scientific APIs

Temperature and isotope studies reuse the workflows and checkpoints. Instanton and quantum-statistics APIs use `Potential.evaluate` and leave real-time dynamics explicit. See [rate studies](../rate-studies.md), [instantons](../instanton.md) and [quantum statistics](../quantum-statistics.md) for normalization and scope.

```{autofunction} pyrpmd.studies.plan_rate_study
```

```{autofunction} pyrpmd.studies.run_rate_study
```

```{autofunction} pyrpmd.studies.arrhenius_fit
```

```{autofunction} pyrpmd.studies.kinetic_isotope_effect
```

```{autofunction} pyrpmd.instanton.optimize_instanton
```

```{autofunction} pyrpmd.instanton.instanton_rate_1d
```

```{autoclass} pyrpmd.path_integral.PathIntegralAction
:members: evaluate, evaluate_batch
```

```{autofunction} pyrpmd.path_integral.sample_path_integral
```

```{autoclass} pyrpmd.path_integral.OpenPathAction
```

```{autofunction} pyrpmd.path_integral.sample_open_path
```

```{autofunction} pyrpmd.quantum_statistics.energy_heat_capacity
```

```{autofunction} pyrpmd.quantum_statistics.quantum_kinetic_energy
```

```{autofunction} pyrpmd.quantum_statistics.isotope_substitution_free_energy
```

```{autofunction} pyrpmd.quantum_statistics.isotope_fractionation
```

```{autofunction} pyrpmd.quantum_statistics.momentum_distribution_from_open_paths
```

## System and State

`System` holds the atoms, nuclear masses, initial geometry, fragments, electronic state and optional
cell, PBC and fixed atoms. Its constructor takes atomic units: geometry and cell in bohr, masses in
electron masses. `System.from_dict()` reads a saved atomic-unit system; inputs with units go through
`JobSpec`.

`State.q` and `State.p` have shape `[P,N,3]`. `p` is the momentum, so divide by the atomic mass for
velocities. `step` counts steps and `time` is in atomic time. The constructor copies its arrays, and
`copy()` returns an independent state.

```{autoclass} pyrpmd.system.System
:members: natoms, atomic_numbers, to_dict, from_dict
```

```{autoclass} pyrpmd.dynamics.State
:members: copy
```

## A low-level dynamics program

```{literalinclude} ../../examples/manual/low_level.py
:language: python
```

Run it with:

```bash
python examples/manual/low_level.py
```

The program propagates deterministically from zero momenta and prints the change of the ring
Hamiltonian; for thermal averages use the `pimd` task or `sample_step()`. `beta` is in `hartree^-1`
and `dt` in atomic time; in an input, `temperature="300 K"` and `timestep="0.1 fs"` are converted for
you. The last line prints `loop_stats`: the Python `HarmonicPotential` has no native PES binding, so
every step runs in Python and the fallback reason says so.

```{autoclass} pyrpmd.dynamics.Dynamics
:members: step, energy, sample_momenta, propagate, propagate_block, sample_step, trpmd_step, operator_state_dict, load_operator_state_dict, loop_stats
```

```{autofunction} pyrpmd.dynamics.native_capabilities
```

With the default constructor, `step()` takes one thermostat-free deterministic step.
An explicit `thermostat`, `barostat` or `force_splitting` composes the corresponding operators
into that step; see the [common propagation stack](../propagation-stack.md).
`sample_step()` takes one sampling step with the requested thermostat. Save
`operator_state_dict()` with the physical state when using attached baths.
`energy()` returns the summed-bead ring Hamiltonian. `propagate()` and
`propagate_block()` differ in what they commit on failure; see [Execution and restart](execution.md).

## Trajectory batches, RPC/MTS and spectroscopy

```python
from pyrpmd import BatchedState, BatchedDynamics, MTSDynamics
from pyrpmd import RingPolymerContraction, SplitPotential, DifferencePotential
from pyrpmd.analysis.spectroscopy import (
    velocity_autocorrelation, dipole_autocorrelation, flux_correlation,
    power_spectrum, relative_ir_spectrum,
)
```

`BatchedState` stores `[K,P,N,3]` arrays and an independent clock for each trajectory.
`MTSDynamics` separates the outer timestep from the number of inner steps; RPC
requires an explicitly declared slow potential correction. `Dynamics.trpmd_step()`
retains physical nuclear masses and applies friction only to internal ring modes.
Examples and supported combinations are in [Trajectory batching](../batched-dynamics.md),
[RPC/MTS](../rpc-mts.md) and [TRPMD and spectra](../trpmd-spectroscopy.md).

## Potentials

```{autoclass} pyrpmd.potentials.base.PESResult
```

```{autofunction} pyrpmd.potentials.make_potential
```

```{autofunction} pyrpmd.potentials.base.validate_result
```

```{autofunction} pyrpmd.potentials.base.check_potential
```

Adapters own their models and release them in `close()`. Shapes, signs, units, periodic binding and
the optional virial are specified in the [potential chapter](potentials.md).

## Units and checkpoints

```{autofunction} pyrpmd.units.parse_quantity
```

```{autofunction} pyrpmd.units.unit_factor
```

```{autofunction} pyrpmd.checkpoint.atomic_savez
```

```{autofunction} pyrpmd.checkpoint.load_checkpoint
```

```{autofunction} pyrpmd.checkpoint.inspect_checkpoint
```

`load_checkpoint()` is a context manager that verifies the container before exposing the data, and
never reads pickles or object arrays. The `kind` and schema of a custom payload are defined by the
caller.

## PCET kernels

The usual way to run PCET is through `JobSpec` and `run`. The kernels below serve model development
and independent checks; grids, potentials, masses and spectra are in atomic units. The energy zero,
log rates and truncation diagnostics are described in the [PCET tutorial](pcet.md).

```{autofunction} pyrpmd.pcet.solve_proton
```

```{autofunction} pyrpmd.pcet.electrode_log_kernels
```

```{autofunction} pyrpmd.pcet.golden_rule_rates
```

## NRPMD objects (experimental)

These objects are also importable from `pyrpmd` and serve collisions from a selected incoming
diabatic state; see the [nonadiabatic guide](nonadiabatic.md).

`NRPMDState` stores `mapping_q/mapping_p[P,K]` next to the nuclear `q/p[P,N,3]`. `DiabaticResult`
takes the energy matrix `[B,K,K]` and its positive gradient `[B,K,K,N,3]`, both finite and
Hermitian in the electronic indices. Complex spin-orbit couplings retain their phases.

```{autoclass} pyrpmd.nonadiabatic.DiabaticResult
```

```{autoclass} pyrpmd.nonadiabatic.NRPMDState
:members: copy, populations
```

```{autoclass} pyrpmd.nonadiabatic.NRPMDDynamics
:members: step, energy, populations, asymptotic_coupling
```

## Enhanced sampling APIs

```python
from pyrpmd import (
    OPESBias, PlumedBias, TransitionInterfaceSampler, TISPath,
    estimate_effective_flux, combine_tis_rate,
)
```

`task="fes"` with `[fes] method="opes"` (or legacy alias `task="opes"`) uses the
standard `run`/`prepare`/`resume_run`/`analyze_run` entry points.
`OPESBias` also supports direct integration through explicit `update()` events;
force evaluations do not change the probability estimate.
See [OPES](../opes.md) for fixed-bandwidth and frozen-production conventions.

`PlumedBias.step(dynamics, state)` owns the PLUMED update clock and calls the
existing integrator. `evaluate()` returns read-only diagnostics without a
history update. The optional PLUMED runtime is loaded only when constructing
the bridge. See [PLUMED](../plumed.md) for units and its external restart files.

`TransitionInterfaceSampler` generates and samples unbiased path ensembles
using a scalar CV or callable. `TISPath` owns each q/p path; the optional sample
callback can stream retained paths, including rejected-move repeats.
`estimate_effective_flux` consumes a separate unbiased trace, and
`combine_tis_rate` returns a candidate first-order rate with its normalization
and convergence status explicit. See [TIS](../transition-interface-sampling.md).
## Electronic friction and thermal nonadiabatic models

These classes are also available from `pyrpmd`. The [nonadiabatic chapter](nonadiabatic.md)
distinguishes the initial distributions and method restrictions. Friction uses a scalar
mean-force PES; the other methods use a complete diabatic matrix and positive gradients.

```{autoclass} pyrpmd.electronic_friction.ElectronicFrictionDynamics
:members: step, propagate
```

```{autoclass} pyrpmd.electronic_friction.ConstantElectronicFriction
:members: from_rates
```

```{autoclass} pyrpmd.electronic_friction.FrictionResult
```

```{autoclass} pyrpmd.thermal_nrpmd.ThermalNRPMDSampler
:members: sample, snapshot, restore
```

```{autoclass} pyrpmd.thermal_nrpmd.ThermalNRPMDDynamics
:members: step, energy, population_flux
```

```{autofunction} pyrpmd.thermal_nrpmd.thermal_flux_side
```

```{autofunction} pyrpmd.thermal_nrpmd.thermal_population_rate
```

```{autoclass} pyrpmd.surface_hopping.RPSHDynamics
:members: initialize, step, energy, populations, attempt_hop
```

```{autoclass} pyrpmd.mv_rpmd.MVRPMDDynamics
:members: step, energy, populations
```

```{autoclass} pyrpmd.kc_rpmd.KCRPMDDynamics
:members: step, energy
```

```{autoclass} pyrpmd.isomorphic.IsomorphicPotential
:members: evaluate
```

```{autoclass} pyrpmd.isomorphic.IsomorphicEhrenfestDynamics
:members: step, energy
```

## Nonadiabatic ensemble APIs

The independent nonequilibrium model workflow is documented in
[population dynamics](../nonadiabatic-workflow.md). Its reusable APIs are:

```{autofunction} pyrpmd.nonadiabatic_ensemble.run_nonadiabatic_ensemble
```

```{autofunction} pyrpmd.nonadiabatic_ensemble.density_matrix
```

```{autoclass} pyrpmd.nonadiabatic_ensemble.NonadiabaticEnsembleResult
:members: mean_populations, population_sem, mean_density, density_sem_real, density_sem_imag, active_surface_fractions
```

```{autofunction} pyrpmd.nonadiabatic_sampling.sample_harmonic_ring
```

The model classes `TullyModelOne`, `TullyModelTwo`, `TullyModelThree`,
`LinearVibronicCoupling` and `DiscreteSpinBoson` are exported from `pyrpmd`.
Their parameters and coordinate conventions are in the
[model guide](../nonadiabatic-models.md).

## Extended nonadiabatic methods and molecular potentials

The [spin-method guide](../nonadiabatic-spin-methods.md) defines the two-state
W-spin and CA-MASH variants and their different estimators. The
[hopping guide](../nonadiabatic-hopping-extensions.md) defines the BA/DM,
DBOC and complex SOC conventions.

```{autoclass} pyrpmd.spin_mapping.SMNRPMDDynamics
:members: initialize, step, energy, density_matrix, populations
```

```{autoclass} pyrpmd.rp_mash.RPMASHDynamics
:members: initialize, step, energy, populations, correlation
```

```{autoclass} pyrpmd.advanced_surface_hopping.AdvancedRPSHDynamics
:members: initialize, step, energy, density_matrix, populations, attempt_hop
```

```{autoclass} pyrpmd.batched_nonadiabatic.BatchedNRPMDDynamics
:members: step, energy, density_matrix, populations
```

```{autoclass} pyrpmd.batched_nonadiabatic.BatchedNRPMDState
:members: from_states, to_states
```

```{autofunction} pyrpmd.electronic_backends.electronic_mapping_flow
```

```{autofunction} pyrpmd.electronic_backends.torch_electronic_mapping_flow
```

```{autoclass} pyrpmd.potentials.nah2_leps.NaH2LEPS5G
:members: evaluate, to_dict
```

```{autoclass} pyrpmd.potentials.multistate_external.ChemPotPyDPEM
:members: evaluate
```

## Versioning

The package, input schema, run manifest, checkpoint container and PES ABI each carry their own
version. Package 0.2.0 supports the molecular PES C ABI v1 and the cell-aware C ABI v2.
Names that start with an underscore are internal. Interface
and capability negotiation are described in the
[public interface conventions](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/interfaces.md).
