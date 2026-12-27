# Execution, parallelism and restart

## Integrator and execution path

The integrator defines the numerical dynamics. The native/Python and block settings choose how that
dynamics is executed; both paths use the same potential, masses, temperature, bias and random
streams.

```toml
[dynamics]
integrator = "cayley-bcb"
timestep = "0.1 fs"
native = true
loop_backend = "auto"
block_steps = 256
```

| Setting | Meaning |
| --- | --- |
| `native=true` | Use compiled integrator substeps when available, NumPy otherwise |
| `native=false` | Use the NumPy integrator |
| `native="required"` | Require compiled support for the chosen integrator |
| `loop_backend="auto"` | Fuse whole propagation blocks when the PES, CVs and bias allow it; otherwise use a Python loop |
| `loop_backend="python"` | Python outer loop with compiled substeps where available |
| `loop_backend="native"` | Require fused whole-block propagation; error if unavailable |
| `block_steps` | Execution block size, 1–65536 |

Fixed atoms are supported by the native deterministic blocks when the PES and
other requested operators have native descriptors. Legacy automatic PILE-L
sampling retains its Python/NumPy noise sequence; an explicit composed plan
also has a complete native PILE-L route for compatible callback-free inputs.
Python PES/bias callbacks continue to use Python orchestration. The
`pimd`, `diffusion` and `metadynamics` summaries report
native and Python step counts with fallback reasons under `propagation`; in the API,
`Dynamics.loop_stats` gives the same counters.

For equilibrium `pimd`, `sampling.engine="native"` selects the persistent C++ ensemble workflow
with its established PES and checkpoint contracts. The same thermostat/barostat
kernels are available through the [common propagation stack](../propagation-stack.md).
The workflow supports fixed atoms in NVT and supported periodic
NVT/NPT models; no Python-PES fallback is available. Its checkpoint cadence controls transaction
size, and `dynamics.block_steps` does not override that cadence. Changing the engine requires a
new run. See the [native PIMD guide](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/native-pimd-workflow.md).
Selecting `loop_backend="native"` alone does not select this sampling engine.

[NRPMD](nonadiabatic.md) propagates the electronic matrix with CPU NumPy, serially or with local
trajectory processes; its nuclear free-ring substeps use the compiled kernels.

## CPU trajectory and bead parallelism

Parallelize independent windows, parent chains or replicas first. Split the beads of one trajectory
over several processes when a single PES call is expensive.

```toml
[parallel]
backend = "process"
mode = "serial"
trajectory_workers = 4
threads_per_rank = 1
```

`mode="serial"` keeps each PES call in one process and runs four trajectory processes. With
`mode="bead"` and `bead_workers=2`, each concurrent trajectory gets a persistent pool of two bead PES
processes. `collision.trajectories` is always the total for the task.

Independent fixed-window umbrellas, dRPMD collisions and `site_rate` can also
set `parallel.trajectory_batch_size=8` to group up to eight existing tasks into
shared force calls. The supported size is 1–256 per cooperative group.
Task-local clocks, RNGs, thermostat states and checkpoints
remain independent. Set `bead_workers=1`; the task scheduler uses Python
orchestration and requires `loop_backend="auto"` or `"python"`. See
[Trajectory batching](../batched-dynamics.md) for capability checks, the dRPMD
two-phase launch schedule and fixed-cell restrictions.

For cheap analytic potentials, process communication dominates the cost. Choose trajectory
processes × bead processes × potential/BLAS threads to match the allocated CPUs, typically with:

```bash
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
```

## The G × B MPI topology

```toml
[parallel]
backend = "mpi"
mode = "bead"
trajectory_groups = 2
bead_workers = 2
threads_per_rank = 1
pes_ranks = 1
coordinator_ranks = 0
scheduling = "static"
```

This uses four ranks: two trajectory groups with two bead PES ranks each. The first rank of each
group advances the state while the others evaluate PES batches; world rank 0 collects the results.

```bash
mpiexec -n 4 pyrpmd run examples/drpmd/mpi.py --output runs/mpi-first
mpiexec -n 4 pyrpmd resume runs/mpi-first
```

Static scheduling uses `trajectory_groups * bead_workers * pes_ranks` ranks and
`coordinator_ranks=0`. The default `pes_ranks=1` assigns one rank to each bead partition.
LAMMPS also supports multiple ranks per partition. All nodes need the same code,
environment and model paths and a shared output directory.

## Dynamic MPI work queue

For dRPMD trajectories with different stopping times, select dynamic scheduling:

```toml
[parallel]
backend = "mpi"
mode = "bead"
scheduling = "dynamic"
coordinator_ranks = 1
trajectory_groups = 2
bead_workers = 2
threads_per_rank = 1
```

Dynamic scheduling uses `1 + trajectory_groups * bead_workers * pes_ranks` ranks,
giving five here. World rank 0 coordinates the queue. Each available group requests
another task. In GPU mode the coordinator consumes no GPU slot.
Single-host CPU ensembles (`backend="process"`, `mode="serial"`, `bead_workers=1`,
`coordinator_ranks=0`) also support `scheduling="dynamic"` using bounded spawn workers; see
[dynamic CPU trajectory scheduling](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/process-scheduling.md).

```bash
mpiexec -n 5 pyrpmd run examples/drpmd/mpi_dynamic.py --output runs/dynamic-mpi
```

For dRPMD, persistent parent chains first generate restartable launch samples. Individual
collision trajectories then enter the dynamic queue, so an early-stopping trajectory immediately
frees its group. Each task keeps its global index, random stream and checkpoint; returned results
retain task order. New thermal dRPMD runs use two parent chains when `sampling.parents` is omitted,
independent of the worker count. Set it explicitly when a different statistical design is needed.
A task error stops new dispatch, drains active groups, closes provider contexts and reports the
error collectively. MPI process crashes and network failures remain launcher-level failures.

## GPU placement

```toml
[parallel]
backend = "process"
mode = "gpu"
devices = [0, 1]
trajectories_per_gpu = 2
bead_workers = 1
```

This starts four trajectory processes, two per card. Device numbers are local indices after
`CUDA_VISIBLE_DEVICES`; multi-node MPI routes by node-local rank. A request for CUDA fails if the
device is unavailable or the model runs on the CPU. GPU mode uses one bead worker per trajectory.

## Saving and restarting

```bash
pyrpmd resume runs/example
pyrpmd resume runs/example --workers 4 --loop-backend auto --block-steps 128
pyrpmd resume runs/adaptive --adaptive-max-rounds 12 --adaptive-max-windows 192 --adaptive-max-pilot-steps 4000
pyrpmd extend runs/selected --max-time '20 ps'
pyrpmd extend runs/rate --production-steps 200000
```

The adaptive options raise the budget of an exhausted adaptive-umbrella pilot. `extend` raises the
total propagation time of a dRPMD ensemble and continues only unresolved trajectories from their
saved q/p. For a fixed-window gas-phase `rate` run, `--production-steps` instead raises the total
production budget; see [Input and command line](input.md#command-line-reference) for its restrictions.

A restart reads the saved resolved input, the system or PCET model, q/p, RNG state, stage and
history. A finished task stays finished, and a checkpoint that fails verification stops the restart
with an error. Worker layout, backend and block size can change between restarts. Worker processes reuse their
potential objects across tasks by default (`parallel.reuse_potentials=true`); see
[expensive potentials](../performance-dynamics.md). In dRPMD, new runs persist the default of two
thermal parent chains when `sampling.parents` is omitted. Legacy runs recover their parent count
from the parallel settings in the original `input/resolved.json`, even after a partial run.
With static scheduling and one trajectory per batch, each parent runs its own collisions in
sequence. Use dynamic scheduling to distribute collisions over more workers.

Temperature, bead number, isotopes, potential, time step, integrator, CVs and sampling settings form
the run identity; changing any of them needs a new output directory. Hashes of the model and plugin
files are part of the identity; pin indirect Python dependencies, system libraries and remote i-PI
services through your environment.

To inspect one checkpoint, pick an `.npz` file from the run directory:

```bash
pyrpmd checkpoint runs/example/checkpoints/ACTUAL_FILE.npz --require-integrity
```

Replace `ACTUAL_FILE` with a real file name; names differ between workflows. NPZ containers are
verified with per-array SHA256, and old containers without checksums report `unverified_legacy`.
Random streams reproduce on the same platform; different hardware or reduction orders can change the
last bits.

## Failures

`Dynamics.propagate()` commits a block only when every step succeeds; `propagate_block()` keeps the
successful prefix. Workflows commit state at thermostat, observation, hill deposition and checkpoint
boundaries. After a PES failure, the exception and the saved stage information show where the run
stopped; fix the cause and resume from the last checkpoint.

Detailed contracts are in [parallelism](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/parallel.md),
[native propagation](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/native-propagation.md),
the [block API](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/block-propagation.md) *(Chinese)* and
[checkpoints](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/checkpoints.md).
