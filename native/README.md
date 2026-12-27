# Native numerical kernel and PES ABI

The normal installation builds `pyrpmd._native` through setuptools. It uses the
Python buffer API, C++17, and OpenMP on Linux; it does not depend on the NumPy C
ABI or require pybind11. Build from a checkout with:

```bash
python -m pip install -e . --no-deps
```

The checkout declares `setuptools>=77` because its PEP 621 license metadata uses
the PEP 639 form. The command above uses an isolated build environment and works
even when the active environment has an older setuptools release. With a matching
setuptools installation, `python setup.py build_ext --inplace` is also supported.

`CC` and `CXX` select compilers. `PYRPMD_NO_NATIVE=1` installs the NumPy reference
implementation only. `PYRPMD_NO_OPENMP=1` builds the native single-thread kernel.
Requesting more than one dynamics thread without an OpenMP build is an error.
The optional CMake build is equivalent and is not required by pip.

## Cayley map

The native map uses `M = I + dt^2*(P/beta)^2*L/4`, solves for midpoint positions,
and updates the complete periodic ring. P=1 and P=2 have explicit special cases;
P>=3 uses Thomas factorization plus a rank-two periodic correction. Parallel
work is over complete Cartesian rings, never independent broken bead segments.
Each Python object owns an immutable factorization. Per-call workspace avoids
shared mutable state; the GIL is released during native propagation and kicks.

The map is adapted from the user's RPMDrate cyclic-Cayley implementation at
commit `19ba2602bad5b2145b0d0ba0716d7ba3d90a1003` and its thermal-dRPMD successor
`9a44d6b378d8bf835d67e1b3b7f78b27bdc84a78`. Original RPMDrate MIT attribution is
retained in `THIRD_PARTY_NOTICES.md`. The NumPy path evaluates the same Cayley
map in Fourier space and is checked against an independent dense midpoint solve.

BCOCB sampling uses the specified square-root Cayley half-step and an OU update
in real orthonormal modes. BAOAB uses exact normal-mode half rotations.
`sample_free` fuses the two half maps and OU, consuming the original NumPy noise
sequence supplied by Python. Fixed Cartesian rings are skipped exactly, and
private workspace permits concurrent independent contexts. Auto selects this
kernel for small rings (`P<=8`), powers of two and mixed-radix rings described
below. Other sizes retain the NumPy sampler. The Python force callbacks and stochastic transaction remain outside
this kernel. See [integrators](../docs/integrators.md) for dispatch and RNG rules.

`ring_fft.h` uses radix-2 butterflies for powers of two. For `P >= 32` with
`P = r * 2^k` and `r` in {3, 5, 7}, it first transforms strided groups of
`r` samples, then combines them with the same butterflies. Other rings use a
direct DFT. Deterministic exact normal-mode steps use the fast plans at
`P >= 32` and the circulant sum otherwise. The cyclic Cayley solve is unchanged.
Both `_native` and `_thermal` advertise `MIXED_RADIX_FFT_API = 1` for builds
with this implementation.

## Potential plugin ABI

`include/pyrpmd/pes_api_v1.h` is the stable v1 physical PES ABI. It accepts host
memory `float64[B,N,3]` in bohr and returns hartree and physical forces in
hartree/bohr. It has separate context lifecycle, version/shape checks, metadata,
global and per-frame statuses, and explicit buffer capacities. The library
must not add ring springs, biases, or divide its forces by the bead count.

The v1 ABI describes nonperiodic fixed-composition single-surface molecular
potentials. It has no MPI communicator/device-pointer/cell parameters. Fortran
wrappers use ISO_C_BINDING, signed int32/int64 and double with BIND(C).

`examples/harmonic_pes.c` is a working ABI example with one Cartesian harmonic
test atom. It is only an interface/numerical reference model, not a chemical
PES. It can be built using:

```bash
cc -std=c11 -fPIC -shared -I native/include native/examples/harmonic_pes.c -o libharmonic.so
```

The tests also compile this example to an object file and exercise the real
manifest-driven `.o` to `.so` linking path. Arbitrary legacy Fortran signatures
are not inferred: supply an explicit wrapper or select the RPMDrate/f2py adapter.

## Fused production blocks

`fused.hpp`, included by `cayley.cpp`, adds `bind_pes` and `run_block` without
replacing the validated Cayley class. The Python public entrypoint is
`Dynamics.propagate`; see [native propagation](../docs/native-propagation.md).
It supports direct C ABI/Fortran calls and native centroid CV/umbrella/flux-metric
observations, with a GIL-free step loop and per-block private workspaces.

`propagation.h` supplies the companion `advance` entrypoint used by
`Dynamics.propagate_block`. It adds bead-average geometric observations,
observation masks, optional full-state snapshots and centroid Cayley-RATTLE.
For ordinary dRPMD it also supports versioned native connectivity/H3 outcome
descriptors, persistence/early-stop events, a single pre-final rollback state,
and opt-in block-local force reuse. Near-threshold outcomes yield to the original
Python predicate without changing the cutoff. The module's `DRPMD_OUTCOMES_API`
marker prevents older builds from silently ignoring event requests.
The `BLOCK_ENERGY_CHECK_API` marker similarly protects `check_energy=True`,
which checks the initial and every accepted-step total energy independently of
the observation mask. FES uses it to keep energy validation while collecting
multiple sampling events in one native call.
`BLOCK_STEP_ENERGIES_API` marks the optional `step_energies` output: the total
ring energy of every accepted step, taken from that step's endpoint PES call and
independent of the observation mask. dRPMD uses it to monitor energy drift at
every step while observing centroids and diagnostics only for saved frames.
`sampling_block.h` adds `advance_sampling` for PILE-L and TRPMD. Python draws
the real-mode noise one step at a time and supplies the scaled buffer; the
native loop performs both physical kicks, reuses `sample_free`, and commits
only a valid prefix when a PES or observation fails. The
`SAMPLING_BLOCK_API` marker guards this entry point. Unsupported bead counts,
custom providers, and Python callbacks retain the one-step sampler.
It commits each accepted step and returns a valid prefix on numerical failure;
`run_block` retains its whole-block transaction contract. Both implementations
share the existing immutable Cayley context and the provider's lifetime lock.
See [the segmented API contract](../docs/block-propagation.md).

`advance` and `advance_sampling` double-buffer the state between the caller's
q/p arrays and one private array: each step reads the accepted half, writes the
other and swaps pointers on acceptance, so neither the block start nor each step
copies the ring. `Cayley::propagate` and `sample_free` accept a separate
position input for that purpose, and the cyclic Cayley solve sweeps complete
bead rows (vectorized across Cartesian coordinates, without integer modulo).
A `BiasStack` evaluates each distinct centroid umbrella/flux/observed coordinate
once per force call and applies the centroid bias forces in one pass over the
force rows. `run_block` also reuses endpoint forces when Python passes
`reuse_forces`. All of these keep each element's floating-point operations and
their order, so results are bit-identical to the previous kernels.

`advance` also accepts a pre-drawn `refresh` descriptor.  Its strictly
increasing step offsets and `[R,P,N,3]` float64 momenta are supplied by Python;
the GIL-free loop installs each momentum before its step and reports the
successful `refreshes_completed` prefix.  `none`, centroid-constraint and
fragment projections reuse the corresponding native projection mathematics.
The `MOMENTUM_REFRESH_API` marker lets older extensions reject this descriptor
before mutating state.

History-bias descriptors are available on the tagged `advance` path when
`NATIVE_HISTORY_BIAS_API` is present. Frozen wall, direct-hill metadynamics and
`tensor_hermite_v1` grid snapshots are evaluated in C++ with the full ring CV
Jacobian; `CompositeBias` is lowered as a sequence of descriptors. The Python
side validates the history version after each block, so subclasses and changed
histories retain the compatibility path.
