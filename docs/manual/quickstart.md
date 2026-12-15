# Quickstart: a restartable free-energy calculation

You will go through the full PyRPMD cycle that every task shares: validate an input, run a short
umbrella pilot, read the results, compare them with an exact answer, restart and reanalyze without
rerunning dynamics. The built-in harmonic potential means no external model is needed, and its
centroid free energy is known analytically, so you can check the number you get.

## 1. Run your first task

After [installation](installation.md), open a terminal in your working directory. The starter is
bundled with PyRPMD, so this works with a wheel or a source installation:

```bash
pyrpmd init my-first-run
pyrpmd validate my-first-run/quickstart.inp --check-pes --output my-first-run/run
pyrpmd run my-first-run/quickstart.inp --output my-first-run/run
pyrpmd analyze my-first-run/run
```

`init` writes `quickstart.inp` into a new or empty directory and prints the next commands
(`--task fes` is the default; `--task pimd`, `--task rate` and `--task drpmd` write self-contained
starters for those workflows). It
refuses a nonempty destination, so use another name when starting a separate example. If your
shell cannot find `pyrpmd`, use `python -m pyrpmd` with the same arguments.

`validate` checks the input, units, task restrictions and resources; `--check-pes` also constructs
the potential and performs the numerical preparation. `run` performs the calculation, prints a JSON
summary and writes the run directory. `analyze` reads the saved summary.
The validation report shows the resolved `input`, `output` and `preset`; `validate --output` previews
the run destination without creating it. The starter's `output.directory="run"` resolves next to
the input, so the explicit `--output my-first-run/run` above selects the same location.

The run directory looks like this:

```text
my-first-run/run/
├── manifest.json          # software, dependencies, native capabilities, physics fingerprint
├── input/                 # original.inp, resolved.json (resolved config), system.json
├── checkpoints/           # window_00000_replica_0000.npz … (one per window and replica)
├── samples/  logs/
├── fes.csv  fes.npz  fes.h5
├── summary.json           # summary written by the workflow
└── results/summary.json   # public summary: adds software version, output path, preset, input notes
```

`analyze` and the Python API read `results/summary.json`. `run` refuses an existing non-empty
directory, so pick a new `--output` each time you start over.

## 2. The input

The example computes the **free energy along the x component of the ring-polymer centroid** of one
H nucleus in a 3D harmonic potential at 300 K. Five umbrella windows each run two independent
replicas: 0.5 ps of equilibration, then 5 ps of pilot production with a sample every 2.5 fs, using
four beads and a 0.5 fs step. The native build completes this pilot in a few seconds on one core.
The NumPy fallback uses the same physics and sample count, with a longer runtime.

```{literalinclude} ../../src/pyrpmd/templates/quickstart.inp
:language: toml
```

Source file: [bundled quickstart.inp](https://github.com/chen-yu-hao/PyRPMD/blob/main/src/pyrpmd/templates/quickstart.inp).

| Field | Meaning |
| --- | --- |
| `task="fes"` | MBAR reconstruction from the saved umbrella samples |
| `beads=4` | Each atom is a ring of four beads |
| `potential.params.k=0.002` | Force constant of $V=\tfrac12 k\lvert q\rvert^2$ in atomic units |
| `cvs.estimator="centroid"` | The CV is evaluated at the ring centroid |
| `umbrella.stiffness` | Force constant of the physical umbrella; PyRPMD applies the bead scaling |
| `sampling.andersen_interval=50` | All momenta are resampled every 50 steps (25 fs) |
| `sampling.replicas=2` | Independent random streams per window |
| `analysis.bootstrap=20` | Block-bootstrap draws for the error bars |
| `analysis.min_count=20` | Bins with fewer samples are masked instead of reported |

Write temperatures, lengths, times and force constants as strings with units. Atom indices start
at 0. The full rules are in [Input](input.md) and [Scientific conventions](science.md).

## 3. Read the results

```python
import json
from pathlib import Path

run_dir = Path("my-first-run/run")
summary = json.loads((run_dir / "results/summary.json").read_text())
for key in ("task", "dimension", "windows", "streams", "samples",
            "overlap_connected", "converged", "warnings", "files"):
    print(key, summary.get(key))
```

The summary reports `task="fes"`, a one-dimensional CV, 5 windows, 10 sampling streams and 20000
saved samples; `effective_samples_per_stream` gives the number of statistically independent ones.
`overlap_connected=true` means all windows share one global normalization. `warnings` can flag
limited block support, too few effective samples or unsampled grid cells in this short pilot.
`converged` stays `false` for a single run by design: PyRPMD never
certifies bead, time-step or sampling convergence from one run. Those are established across the
series of runs described in [Scientific conventions](science.md), and in step 4 below you make
the simplest such check yourself.

`summary["files"]` holds the paths of the data files. In the FES table, `free_energy_hartree` is a
relative free energy, `raw_count` the number of samples per cell, and `masked` marks cells without
sampling support, which hold NaN. See [Output and analysis](results.md).

## 4. Compare with the exact result

For a harmonic potential the centroid of the ring polymer decouples from the internal ring modes,
so the centroid free energy is the classical one for every bead number:
$F(x)=\tfrac12 k x^2$ plus a constant. This makes the starter a real test of the sampling, the
bead scaling of the umbrella and the MBAR reconstruction:

```python
import json
from pathlib import Path

import numpy as np

run_dir = Path("my-first-run/run")
beta = json.loads((run_dir / "results/summary.json").read_text())["beta"]  # 1/(kB T), hartree^-1
table = np.genfromtxt(run_dir / "fes.csv", delimiter=",", names=True)
x = table["cv0_bohr"]
exact = 0.5 * 0.002 * x**2
difference = table["free_energy_hartree"] - exact
difference -= difference.mean()            # a free energy has an arbitrary zero
print("x / bohr   F - F_exact (kBT)   1 SE (kBT)")
for row in zip(x, difference * beta, table["uncertainty_hartree"] * beta):
    print("%8.3f %14.3f %14.3f" % row)
print("largest deviation: %.2f kBT" % (np.abs(difference).max() * beta))
```

The largest deviation is typically of order 0.1 $k_BT$ (0.06 kcal/mol at 300 K). Treat this as a
workflow check only. Inspect warnings and repeat the sampling, bead and timestep studies before
using the result quantitatively. The uncertainty of the reference bin (the free-energy zero) is 0
by construction.

Three experiments show what controls the accuracy; give each a new `--output` directory:

- **Less sampling.** Set `production_steps = 500`. The curve becomes noisy and `warnings` reports
  streams with fewer than 20 independent samples: the error bars, not the curve, are what you
  can trust.
- **More beads.** Run with `--beads 16`. The centroid free energy is unchanged within the errors,
  as the theory above requires. This is special to the harmonic centroid: an anharmonic potential
  or an energy estimator needs a bead-convergence series.
- **Larger time step.** `timestep = "2 fs"` still works for this soft model; a real molecule with
  stiff bonds needs the time-step check described in [Scientific conventions](science.md).

## 5. Restart and reanalyze

```bash
pyrpmd resume my-first-run/run
pyrpmd analyze my-first-run/run --recompute --bins 8 --bootstrap 10
```

`resume` continues an interrupted run from its last committed state; a finished run stays as it is.
`--recompute` rebuilds the analysis from the saved samples with new bins or bootstrap settings,
without running dynamics. `--bins` and `--bootstrap` imply `--recompute`. The new analysis
overwrites `fes.*` and `results/summary.json`; copy them first if you want to keep the old version.

The saved input defines the run identity. To change the bead number, temperature, potential, time
step or sampling, start a new run directory.

## 6. The same task from Python

Save as `my_first_run.py` in the working directory containing `my-first-run/`:

```python
from pyrpmd import JobSpec, prepare, run, analyze_run, resume_run


def main():
    spec = JobSpec.from_file("my-first-run/quickstart.inp")
    report = prepare(spec, numerical=True)
    print("ready:", report["ready"])
    summary = run(spec, output="my-first-run/python-run")
    print(summary["samples"])
    resume_run("my-first-run/python-run")
    print(analyze_run("my-first-run/python-run")["task"])


if __name__ == "__main__":
    main()
```

The `if __name__ == "__main__"` guard lets PyRPMD use spawn-based worker processes. Python and the
command line share the same parser and workflows; `run`, `prepare`, `resume_run` and `analyze_run`
are the high-level entry points.

## Next steps

For step-by-step control of the integrator, see the low-level example in the [API](api.md). To use a
real model, [connect a potential](potentials.md) and pick a workflow:
[gas phase](workflows.md), [materials and surfaces](periodic.md) or [PCET](pcet.md).
