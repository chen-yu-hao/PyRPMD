---
orphan: true
---

# Roadmap T19 Real-GPU Validation & Calibration Record (2026-12-01)

This record documents the real-GPU execution of the Roadmap T19 CUDA validation
matrix on an NVIDIA Tesla T4 accelerator, together with the three numerical and
performance fixes calibrated from those measurements on top of
`main@2b0cf95cfbe9e681baa56d8477f2e4949186d2c4`. All short timing runs validate
evaluator and workflow numerical contracts; `physical_converged=false`.

## Hardware and runtime provenance

| Field | Observed value |
| --- | --- |
| GPU | NVIDIA Tesla T4 (`sm_75`, 40 SMs, 15,360 MiB GDDR6; 1:32 hardware FP64:FP32 rate) |
| NVIDIA driver / CUDA runtime | `580.82.07` / CUDA `13.0` (`nvcc V13.0.88`) |
| Host CPU | Intel Xeon @ 2.00 GHz (2 logical CPUs; `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `OPENMM_CPU_THREADS=1`) |
| Python / NumPy / SciPy | `3.13.16` / `2.4.6` / `1.16.3` |
| PyTorch / JAX | `2.14.1+cu130` / `0.11.1` (`cuda:0`, `jax_enable_x64=True`) |
| ML & force-engine packages | `mace-torch 0.3.17`, `vesin-torch 0.6.3`, `metatomic-torch 0.1.19`, `openmm 8.6.1` (`Reference`, `CPU`, `CUDA`) |

Because Turing `sm_75` executes IEEE-754 `float64` arithmetic at 1:32 of its
`float32` throughput, all `float64` GPU speedups reported below are conservative
lower bounds relative to datacenter FP64 accelerators (`sm_80`/`sm_90`).

## Summary of the three real-GPU findings and fixes

### 1. OpenMM CUDA `float32` force-field parameter storage under `Precision="double"`

- **Finding:** Even when `Precision="double"` is configured on OpenMM's `CUDA`
  platform (accumulating coordinates, forces, and energies in `float64`),
  OpenMM's CUDA bonded and nonbonded kernels store force-field parameter tables
  such as `HarmonicBondForce` `(r0, k)` and `NonbondedForce` `(c6, c12)` in
  `float32` (`float2`). For example, `r0 = 0.15 nm` is stored as
  `float32(0.15) = 0.15000000596046448 nm` (`Δr0 = +5.96e-9 nm`), producing
  `max |ΔE| = 7.99e-12 Ha` (`rel = 2.66e-6`) and `max |ΔF| = 1.20e-11 Ha/bohr`
  relative to CPU `Reference` in `test_cuda_rpmd_bank_matches_cpu_float64_and_contexts`,
  and `rel |ΔE| = 3.69e-8` (`max |ΔE| = 8.47e-8 Ha` at `N=4096`) on Lennard-Jones
  in `benchmarks/efficiency/t19_openmm.py`.
- **Fix:**
  - `tests/test_openmm_resident.py`: keeps strict `float64` equivalence
    (`atol=1e-12, rtol=1e-11`) between CUDA `batch_mode="rpmd"` and CUDA
    `batch_mode="contexts"`, verifies exact `float64` agreement with the
    `float32(0.15)` quantized bond formula (`atol=1e-12, rtol=1e-11`), and uses
    physically documented `CUDA`-vs-`Reference` tolerances (`atol=1e-7, rtol=1e-5`
    for energy; `atol=1e-9, rtol=1e-5` for forces).
  - `benchmarks/efficiency/t19_openmm.py`: preserves `Reference` tolerances at
    `(1e-12, 1e-10)`, calibrates non-water `CUDA`-vs-`Reference` tolerances to
    `energy (1e-7, 1e-5)` and `forces (1e-9, 1e-5)`, and adds an explicit
    `cross_mode_consistency` gate (`atol=1e-12, rtol=1e-11`) verifying that
    CUDA `rpmd`, `contexts-*`, and `serial` agree to `float64` across every batch.

### 2. Extensive `float32` cell-virial reduction rounding in `benchmark_batched_ml.py`

- **Finding:** Unlike intensive per-atom forces (`max |ΔF| ≤ 9.14e-9 Ha/bohr < 3e-8`),
  the configurational cell virial `W[f, α, β]` is an extensive sum over all `N`
  atoms (`~30 N` directed edges) in frame `f`. On cubic lattices (`_geometry`),
  diagonal components scale as `|W_αα| ≈ 8e-4 * N Ha` (`0.408 Ha` at `N=512`),
  whereas off-diagonal components cancel near zero (`~7e-4 Ha`), so elementwise
  `rtol * |W_αβ|` vanishes while `float32` tree/`scatter_add` reduction rounding
  scales extensively from the `N=8` baseline (`3e-8 Ha`, i.e. `3.75e-9 Ha/atom`),
  reaching `5.87e-7`–`7.41e-7 Ha` at `N=512` (`|ΔW| / max|W| ≈ 1.4e-6`).
- **Fix:** `examples/potentials/benchmark_batched_ml.py` keeps all `float64`
  tolerances (`rtol=1e-10, atol=2e-13`) and `float32` energy/force tolerances
  (`rtol=3e-5, atol=3e-8`) unchanged, and scales only the `float32` virial
  `atol` extensively with atom count (`3e-8 * max(1.0, N / 8.0)`).

### 3. `metatomic` GPU/CPU neighbor-list and autograd batching (`_batched_metatomic.py`)

- **Finding:** `MetatomicBatchedPotential` previously delegated neighbor
  construction to `vesin.metatomic.NeighborList(..., check_consistency=True)`,
  which invoked `vesin_torch` with default `algorithm="auto"` (omitting
  `algorithm="cell_list"`) and called `register_autograd_neighbors(..., check_consistency=True)`
  per system—triggering per-pair host consistency checks and `P` separate C++
  autograd nodes (`18.98 s` at `512×64` and `18.10 s` at `4096×8` on Tesla T4).
- **Fix:** `src/pyrpmd/potentials/_batched_metatomic.py` now computes discrete
  `(P, S)` topologies via `vesin_torch.NeighborList(..., algorithm="cell_list", skin=0.0)`
  with explicit non-default CUDA stream ordering (`default.wait_stream(caller)` /
  `caller.wait_stream(default)` + `record_stream`), then constructs all strained
  or unstrained edge displacement vectors across all frames in one vectorized
  PyTorch autograd graph (`index_select` + batched cell-shift product + zero-copy
  `torch.split`) while still passing `check_consistency` to `self.model(...)`.

## Real-GPU pytest verification summary

| Test suite | Result on Tesla T4 |
| --- | --- |
| `tools/check_workflow_policy.py` | `workflow policy: OK` (`rc=0`) |
| OpenMM CUDA suite (`test_openmm_{provider,batch_provider,resident}.py`, `test_t19_openmm_benchmark.py`) | **`62 passed, 0 failed`** |
| `tests/test_batched_ml_metatomic.py` (incl. CUDA non-default stream, zero/mixed-edge, & multi-cutoff tests) | **`23 passed, 0 failed`** |
| `tests/test_t19_cuda.py` | **`46 passed, 0 failed`** |
| `tests/test_batched_ml_contract.py` | **`100 passed, 0 failed`** |
| `tests/test_batched_ml_mace.py` | **`74 passed, 0 failed`** |
| `tests/test_batched_ml_workflow.py` | **`2 passed, 0 failed`** |
| Core CUDA/DLPack/C-ABI/Torch suite (`test_jax_dlpack.py`, `test_cabi_cuda.py`, `test_torch_*.py`, `test_batched_*.py`) | **`788 passed, 23 skipped, 0 failed`** |

## Before/after T19 GPU benchmark results (Tesla T4)

### A. `t19_cuda.py --suite ml --providers metatomic` (`float64`, `virial=True`)

| Shape (`N × P`) | Baseline CPU (ms) | Optimized CPU (ms) | Baseline T4 Tensor (ms) | Optimized T4 Tensor (ms) | GPU Before → After Speedup | Optimized GPU vs Baseline CPU | Max `|ΔE|` (Ha) | Max `|ΔF|` (Ha/bohr) | Max `|ΔW|` (Ha) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `64 × 8` | 90.17 | 14.64 | 386.14 | **27.07** | **14.26×** | **3.33×** | `3.89e-16` | `4.40e-17` | `1.78e-15` |
| `64 × 32` | 256.81 | 45.50 | 1232.63 | **87.72** | **14.05×** | **2.93×** | `3.89e-16` | `4.79e-17` | `1.78e-15` |
| `64 × 64` | 466.11 | 134.82 | 2559.90 | **217.94** | **11.75×** | **2.14×** | `3.89e-16` | `5.33e-17` | `2.22e-15` |
| `512 × 8` | 353.40 | 27.33 | 2321.62 | **29.10** | **79.79×** | **12.15×** | `2.66e-15` | `5.38e-17` | `2.84e-14` |
| `512 × 32` | 1403.64 | 99.36 | 9826.28 | **96.31** | **102.03×** | **14.57×** | `3.11e-15` | `5.88e-17` | `2.13e-14` |
| `512 × 64` | 3167.87 | 180.77 | 18981.60 | **171.35** | **110.78×** | **18.49×** | `3.11e-15` | `6.33e-17` | `2.84e-14` |
| `4096 × 8` | 2649.91 | 115.97 | 18099.30 | **49.84** | **363.17×** | **53.17×** (`2.33×` vs opt CPU) | `1.78e-14` | `6.51e-17` | `2.27e-13` |
| `4096 × 32` | — | 464.10 | — | **110.66** | — | **`4.19×` vs opt CPU** | `2.13e-14` | `6.59e-17` | `2.56e-13` |
| `4096 × 64` | — | 956.10 | — | **214.25** | — | **`4.46×` vs opt CPU** | `2.49e-14` | `6.25e-17` | `2.84e-13` |

### B. `t19_openmm.py` (`openmm` CUDA, Lennard-Jones `Precision="double"`, 9/9 `measured`, `rc=0`)

| Shape (`N × P`) | Serial (ms) | Contexts-4 (ms) | RPMD copy bank (ms) | RPMD speedup vs Serial | Cross-mode scaled error (`atol=1e-12, rtol=1e-11`) | Ref `rel |ΔE|` | Ref `max |ΔF|` (Ha/bohr) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `64 × 8` | 2.24 | 3.70 | **1.73** | **1.30×** | `1.03e-5` (passed) | `3.67e-8` | `1.12e-14` |
| `64 × 32` | **7.28** | 13.37 | 7.61 | 0.96× | `1.03e-5` (passed) | `3.67e-8` | `1.15e-14` |
| `64 × 64` | **14.86** | 25.95 | 16.44 | 0.90× | `1.03e-5` (passed) | `3.67e-8` | `1.48e-14` |
| `512 × 8` | 3.76 | 4.71 | **2.73** | **1.38×** | `5.74e-5` (passed) | `3.69e-8` | `3.14e-14` |
| `512 × 32` | 17.57 | 16.67 | **13.55** | **1.30×** | `4.69e-3` (passed) | `3.69e-8` | `3.41e-14` |
| `512 × 64` | 23.13 | 33.34 | **21.38** | **1.08×** | `4.69e-3` (passed) | `3.69e-8` | `3.45e-14` |
| `4096 × 8` | 12.45 | 11.19 | **9.47** | **1.31×** | `3.75e-2` (passed) | `3.69e-8` | `4.67e-14` |
| `4096 × 32` | 43.48 | 41.03 | **37.79** | **1.15×** | `3.75e-2` (passed) | `3.69e-8` | `4.69e-14` |
| `4096 × 64` | **74.09** | 82.20 | 78.21 | 0.95× | `4.22e-2` (passed) | `3.69e-8` | `4.85e-14` |

### C. `examples/potentials/benchmark_batched_ml.py` (`ScaleShiftMACE`, ASE per-frame vs native batch, `rc=0`)

| Precision & Device | `64 × 8` Batch (ms) | `64 × 64` Batch (ms) | `512 × 8` Batch (ms) | `512 × 64` Batch (ms) | Batch Speedup vs Per-Frame ASE | Max `|ΔF|` (Ha/bohr) | Max `|ΔW|` (Ha) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `float64` (`cuda:0`) | 37.34 | 135.78 | 80.57 | 362.80 | `3.35×`–`16.61×` | `2.39e-18` | `2.22e-15` (`atol=2e-13`) |
| `float32` (`cuda:0`) | **36.93** | **113.60** | **43.57** | **211.03** | **`6.42×`–`17.72×`** | `9.11e-9` | `7.41e-7` (`atol=1.92e-6`) |

### D. Companion T19 CUDA workflow & zero-copy benchmarks (`main@2b0cf95c` on Tesla T4)

| Benchmark | Shapes | Result & Numerical Accuracy | Tesla T4 Performance |
| --- | --- | --- | --- |
| `t19_cuda.py --suite workflows` (`pimd` & `diffusion`) | `64,512,4096 × 8,32,64` (18/18 passed) | `float64`; `max |ΔE_obs| ≤ 2.33e-10 Ha`, ballistic `|Δq| ≤ 1.49e-13 bohr` | Up to **`3.89×`** (`pimd`, `50.33 ms/step`) and **`2.62×`** (`diffusion`, `49.41 ms/step`) at `4096×64` incl. disk I/O |
| `t19_cuda.py --suite ml` (`mace-batched`, `float64`) | `64,512 × 8,32,64` + `4096 × 8` (7/7 passed) | `float64`; `max |ΔE| ≤ 4.97e-14 Ha`, `max |ΔF| ≤ 2.54e-17 Ha/bohr` | **`23.06×`** (`512×64`, `291.5 ms`) and **`20.38×`** (`4096×8`, `282.3 ms`) vs CPU |
| `JAXDLPackPotential` + `TorchDynamics` (zero-copy NVE) | `16×32×B=8` & `64×32×B=16` (40 steps) | `float64`; `max |Δq| ≤ 4.67e-14 bohr`, zero host/device copies | **`47.31×` speedup** (`3.034 ms/step` vs `143.56 ms/step` at `64×32×16`) |
| `benchmarks/torch_device_backend.py` (`32×32×B=16`) | `frame_loop` / `batched` / `rpc_mts` | `float64`; `batched == frame_loop` (`rtol=1e-10, atol=1e-10`) | **`12.60×`** vs CPU `batched` (`0.0924 s` vs `1.164 s`); **`101.5×`** vs CUDA `frame_loop` |

## Reproduction commands

```bash
python tools/check_workflow_policy.py

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENMM_CPU_THREADS=1 \
  python -m pytest -q \
  tests/test_openmm_provider.py tests/test_openmm_batch_provider.py \
  tests/test_openmm_resident.py tests/test_t19_openmm_benchmark.py \
  tests/test_batched_ml_metatomic.py tests/test_t19_cuda.py

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENMM_CPU_THREADS=1 \
  python benchmarks/efficiency/t19_openmm.py --device cuda:0 \
  --model lj --beads 8 32 64 --atoms 64 512 4096 --workers 4 \
  --rounds 2 --output t19-openmm-cuda.json

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python examples/potentials/benchmark_batched_ml.py --dtype float64 --device auto \
  --output mace-batch-f64.json

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python examples/potentials/benchmark_batched_ml.py --dtype float32 --device auto \
  --output mace-batch-f32.json

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python benchmarks/efficiency/t19_cuda.py --device cuda:0 --suite ml \
  --providers metatomic --manifest mta_manifest.json \
  --beads 8 32 64 --atoms 64 512 4096 \
  --output t19-metatomic-cuda.json --markdown t19-metatomic-cuda.md
```
