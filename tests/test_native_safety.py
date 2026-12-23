"""Boundary, aliasing, overflow, noexcept, and build-parity safety tests for native C++ extensions."""

import ctypes as C
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from pyrpmd import _electronic, _mbar, _native, _subspace, _thermal

ROOT = Path(__file__).resolve().parents[1]


def test_all_five_extensions_expose_openmp_query():
    results = {
        "native": _native.has_openmp(),
        "thermal": _thermal.has_openmp(),
        "electronic": _electronic.has_openmp(),
        "subspace": _subspace.has_openmp(),
        "mbar": _mbar.has_openmp(),
    }
    for name, value in results.items():
        assert isinstance(value, bool), f"{name}.has_openmp() must return bool"
    assert bool(_mbar.OPENMP) is results["mbar"]
    assert bool(_subspace.openmp) is results["subspace"]


def test_sampling_block_rejects_velocity_verlet_without_segfault():
    """A3.1: advance_sampling must reject scheme == 2 before ReleaseGIL."""
    ctx = _native.create([1.0], 1.0, 4, 0.01, 1, "velocity-verlet")
    q = np.zeros((4, 1, 3), dtype=np.float64)
    p = np.zeros((4, 1, 3), dtype=np.float64)
    noise = np.zeros((1, 4, 1, 3), dtype=np.float64)
    decay = np.ones(4, dtype=np.float64)
    amp = np.zeros(4, dtype=np.float64)
    fixed = np.zeros(1, dtype=np.uint8)
    mask = np.ones(1, dtype=np.uint8)
    records = np.zeros((1, 2 + 6), dtype=np.float64)
    binding = ("cabi-v1", 1, 0, 1)
    spec = {
        "beta": 1.0,
        "time": 0.0,
        "cvs": [],
        "biases": [],
        "record_energy": False,
    }
    with pytest.raises(ValueError, match="velocity-verlet|Cayley|normal modes"):
        _native.advance_sampling(
            ctx, binding, q, p, noise, decay, amp, fixed, mask, records, spec
        )


def test_sampling_block_rejects_fixed_mask_aliasing():
    """A3.4: fixed_view must participate in advance_sampling buffer overlap checks."""
    ctx = _native.create([1.0], 1.0, 4, 0.01, 1, "cayley-bcb")
    q = np.zeros((4, 1, 3), dtype=np.float64)
    p = np.zeros((4, 1, 3), dtype=np.float64)
    noise = np.zeros((1, 4, 1, 3), dtype=np.float64)
    decay = np.ones(4, dtype=np.float64)
    amp = np.zeros(4, dtype=np.float64)
    mask = np.ones(1, dtype=np.uint8)
    records = np.zeros((1, 2 + 6), dtype=np.float64)
    # Alias fixed mask onto the writable records buffer's first byte.
    fixed_aliased = records.view(np.uint8).ravel()[:1]
    cap, fn_addr, ctx_addr = _native.builtin_pes(
        "free", 1, {}
    )
    binding = ("cabi-v1", fn_addr, ctx_addr, 1)
    spec = {
        "beta": 1.0,
        "time": 0.0,
        "cvs": [],
        "biases": [],
        "record_energy": False,
    }
    with pytest.raises(ValueError, match="overlap"):
        _native.advance_sampling(
            ctx, binding, q, p, noise, decay, amp, fixed_aliased, mask, records, spec
        )
    del cap


def test_cayley_free_step_and_kick_reject_partial_byte_aliasing():
    """A3.4: free_step and kick must reject partially overlapping sub-views."""
    ctx = _native.create([1.0], 1.0, 2, 0.01, 1, "cayley-bcb")
    backing = np.zeros(2 * 3 + 3, dtype=np.float64)
    q = backing[:6].reshape(2, 1, 3)
    p_overlap = backing[3:9].reshape(2, 1, 3)
    with pytest.raises(ValueError, match="alias"):
        _native.free_step(ctx, q, p_overlap)

    with pytest.raises(ValueError, match="alias"):
        _native.kick(q, p_overlap, 0.5, 1)


def test_builtin_harmonic_pes_large_dims_and_aliasing():
    """A3.2 & A3.4: zero-alloc harmonic pairwise sum for >256 dims & aliasing rejection."""
    from pyrpmd.potentials.cabi import Error, Input, Output

    natoms = 150  # dims = 450 > 256 stack chunk threshold
    rng = np.random.default_rng(42)
    k = rng.uniform(0.5, 2.0, size=3 * natoms)
    center = rng.normal(scale=0.3, size=3 * natoms)
    cap, fn_addr, ctx_addr = _native.builtin_pes(
        "harmonic", natoms, {"k": k.tolist(), "center": center.tolist()}
    )
    fn_type = C.CFUNCTYPE(
        C.c_int32, C.c_void_p, C.POINTER(Input), C.POINTER(Output), C.POINTER(Error)
    )
    evaluate = fn_type(fn_addr)

    q = rng.normal(scale=0.5, size=(2, natoms, 3))
    q[1, 0, 0] = np.nan
    e = np.empty(2, dtype=np.float64)
    f = np.empty_like(q)
    status = np.empty(2, dtype=np.int32)
    err_buf = C.create_string_buffer(256)
    err = Error(C.addressof(err_buf), len(err_buf), 0)
    inp = Input(1, C.sizeof(Input), 1, 1, 2, natoms, q.ctypes.data_as(C.POINTER(C.c_double)), q.size)
    out = Output(
        1, C.sizeof(Output),
        e.ctypes.data_as(C.POINTER(C.c_double)), 2,
        f.ctypes.data_as(C.POINTER(C.c_double)), f.size,
        status.ctypes.data_as(C.POINTER(C.c_int32)), 2,
        None, 0, 0,
    )
    rc = evaluate(ctx_addr, C.byref(inp), C.byref(out), C.byref(err))
    assert rc == 0
    assert status[0] == 0
    assert status[1] == 3  # PYRPMD_STRUCTURE_NONFINITE_V1
    diff0 = q[0].ravel() - center
    np.testing.assert_allclose(e[0], 0.5 * np.sum(k * diff0 * diff0), rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(f[0].ravel(), -k * diff0, rtol=1e-14, atol=1e-14)
    assert np.isnan(e[1]) and np.isnan(f[1]).all()

    # Aliased positions and forces must be rejected cleanly.
    out_alias = Output(
        1, C.sizeof(Output),
        e.ctypes.data_as(C.POINTER(C.c_double)), 2,
        q.ctypes.data_as(C.POINTER(C.c_double)), q.size,
        status.ctypes.data_as(C.POINTER(C.c_int32)), 2,
        None, 0, 0,
    )
    rc_alias = evaluate(ctx_addr, C.byref(inp), C.byref(out_alias), C.byref(err))
    assert rc_alias != 0
    assert b"overlap" in err_buf.value
    del cap


def test_cv_core_grid_overflow_rejected():
    """A3.3: grid bias loader must reject overflowing bin/node counts without OOB read."""
    ctx = _native.create([1.0], 1.0, 1, 0.01, 1, "cayley-bcb")
    cap, fn_addr, ctx_addr = _native.builtin_pes("free", 1, {})
    q = np.zeros((1, 1, 3), dtype=np.float64)
    p = np.zeros((1, 1, 3), dtype=np.float64)
    mask = np.zeros(1, dtype=np.uint8)
    records = np.zeros((0, 8), dtype=np.float64)
    cv_desc = {"kind": "linear", "estimator": "centroid", "weights": [1.0, 0.0, 0.0]}

    # Product of two 2**32 nodes overflows 64-bit count when multiplied by (1 << 2) == 4.
    big = float(2**32)
    grid_bias = {
        "kind": "grid",
        "cvs": [cv_desc, cv_desc],
        "grid_algorithm": "tensor_hermite_v1",
        "periods": [0.0, 0.0],
        "grid_ranges": [[0.0, 1.0], [0.0, 1.0]],
        "grid_bins": [big - 1.0, big - 1.0],
        "grid_nodes": [big, big],
        "values": [0.0],
    }
    options = {
        "beta": 1.0,
        "time": 0.0,
        "cvs": [],
        "biases": [grid_bias],
        "constraint": None,
        "constraint_tolerance": 1e-8,
        "fragments": [],
        "record_energy": False,
    }
    with pytest.raises(ValueError, match="overflow|mismatch|exceeds|invalid"):
        _native.advance(ctx, ("cabi-v1", fn_addr, ctx_addr, 1), q, p, options, mask, records, None)

    # Also check >= 2**53 exactness boundary.
    huge = float(2**55)
    grid_bias["grid_bins"] = [huge - 1.0, 2.0]
    grid_bias["grid_nodes"] = [huge, 3.0]
    with pytest.raises(ValueError):
        _native.advance(ctx, ("cabi-v1", fn_addr, ctx_addr, 1), q, p, options, mask, records, None)
    del cap


def test_subspace_overflow_and_bad_capsule_error_clearing():
    """A3.3 & A4.2: subspace must clear bad capsule errors and reject overflowing bead/step counts."""
    with pytest.raises(ValueError, match="invalid subspace ring"):
        _subspace.evaluate(object(), np.zeros((1, 1)), np.zeros(1), np.zeros((1, 1)), 1)
    # Subsequent call must not see a stale pending Python exception.
    knots = (np.linspace(0.0, 1.0, 8),)
    coeffs = np.zeros(4, dtype=np.float64)
    with pytest.raises(ValueError, match="overflow|bead"):
        _subspace.create(knots, coeffs, 2**30)

    ring = _subspace.create(knots, coeffs, 2)
    q = np.zeros((1, 2, 1), dtype=np.float64)
    p = np.zeros((1, 2, 1), dtype=np.float64)
    f = np.zeros((1, 2, 1), dtype=np.float64)
    e = np.zeros(1, dtype=np.float64)
    g = np.zeros((1, 2, 1), dtype=np.float64)
    prop = np.zeros((3, 2, 1), dtype=np.float64)
    with pytest.raises(ValueError, match="steps"):
        _subspace.advance(ring, q, p, f, e, g, prop, 0.01, 2**31 - 1, 0, 1, None, 0.0)


def test_thermal_early_validation_and_aliasing_checks():
    """A3.4 & A4.2: thermal Engine validates config early & rejects aliased output buffers."""
    base_cfg = {
        "threads": 1,
        "atoms": 1,
        "beads": 2,
        "beta": 1.0,
        "dt": 0.01,
        "masses": np.array([1.0], dtype=np.float64),
        "fixed": np.array([0.0], dtype=np.float64),
        "thermostat": 0,
        "barostat": 0,
        "cayley": True,
        "initialize_momenta": False,
        "has_cell": False,
        "gamma": 1.0,
        "gamma0": 1.0,
        "pile_scale": 1.0,
        "tau": 1.0,
        "interval": 1,
        "seed": 1,
        "gle_size": 0,
        "gle_T": np.zeros(0),
        "gle_S": np.zeros(0),
        "gle_Croot": np.zeros(0),
        "pressure": 0.0,
        "baro_tau": 1.0,
        "baro_gamma": 1.0,
        "compressibility": 0.0,
        "pbc": np.zeros(3),
        "cell_mask": np.array([1, 1, 1, 0, 1, 1, 0, 0, 1], dtype=np.float64),
        "reference_cell": np.eye(3).ravel(),
        "external_stress": np.zeros(9),
        "potential": 0,
        "address": 0,
        "context": 0,
        "parameters": np.zeros(0),
    }
    q = np.zeros(6, dtype=np.float64)
    p = np.zeros(6, dtype=np.float64)
    cell = np.eye(3).ravel()

    # Invalid beta <= 0, extreme overflow beta, and singular reference_cell must fail cleanly at create.
    for key, bad_val in (
        ("beta", 0.0),
        ("beta", -1.0),
        ("beta", 1e-200),
        ("reference_cell", np.zeros(9, dtype=np.float64)),
    ):
        bad_cfg = {**base_cfg, key: bad_val}
        with pytest.raises(ValueError):
            _thermal.create(bad_cfg, q, p, cell, None)

    extreme_cfg = {**base_cfg, "beads": 4, "beta": 1e-160, "dt": 1.0}
    with pytest.raises(ValueError, match="nonfinite|propagator"):
        _thermal.create(extreme_cfg, np.zeros(12, dtype=np.float64), np.zeros(12, dtype=np.float64), cell, None)

    handle = _thermal.create(base_cfg, q, p, cell, None)
    out_q = np.zeros(6, dtype=np.float64)
    with pytest.raises(ValueError, match="alias"):
        _thermal.physical_state(handle, out_q, out_q)

    masses = np.ones(1, dtype=np.float64)
    kinetic = np.zeros(6, dtype=np.float64)
    spring = np.zeros(6, dtype=np.float64)
    with pytest.raises(ValueError, match="alias"):
        _thermal.initial_energy_terms(handle, q, p, masses, kinetic, kinetic)
    with pytest.raises(ValueError, match="alias"):
        _thermal.initial_energy_terms(handle, kinetic, p, masses, kinetic, spring)
    with pytest.raises(ValueError, match="alias"):
        _thermal.initial_energy_terms(handle, q, q, masses, kinetic, spring)


def test_electronic_nonfinite_raises_floating_point_error():
    """A4.2: _electronic.mapping_flow must raise FloatingPointError on nonfinite output."""
    e = np.array([[0.0, 1.0]], dtype=np.float64)
    u = np.eye(2, dtype=np.float64)[None]
    z = np.array([[np.nan + 0.0j, 0.0j]], dtype=np.complex128)
    g = np.zeros((1, 2, 2, 3), dtype=np.float64)
    oz = np.empty_like(z)
    op = np.empty((1, 3), dtype=np.float64)
    with pytest.raises(FloatingPointError, match="nonfinite"):
        _electronic.mapping_flow(e, u, z, g, 0.1, 1.0, oz, op, 1, 0)


def test_thermal_hpp_line_length_and_standalone_compile(tmp_path):
    """B4.7: thermal.hpp stays <=120 chars/line and compiles without Python.h."""
    lines = (ROOT / "native/thermal.hpp").read_text().splitlines()
    too_long = [idx + 1 for idx, line in enumerate(lines) if len(line) > 120]
    assert not too_long, f"thermal.hpp lines > 120 chars: {too_long[:10]}"

    cxx = shutil.which("c++") or shutil.which("g++")
    if cxx is None:
        pytest.skip("C++ compiler unavailable")
    probe = tmp_path / "thermal_standalone.cpp"
    probe.write_text(
        "#include <cstddef>\n"
        "using Py_ssize_t = std::ptrdiff_t;\n"
        '#include "thermal.hpp"\n'
        "int main() { return sizeof(thermal::Config) > 0 ? 0 : 1; }\n"
    )
    obj = tmp_path / "thermal_standalone.o"
    subprocess.run(
        [
            cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-ffp-contract=off",
            "-I", str(ROOT / "native"), "-c", str(probe), "-o", str(obj),
        ],
        check=True,
    )
    assert obj.is_file()


def test_setup_build_ext_selects_flags_from_compiler_type(monkeypatch):
    """A4.1: _BuildExt must select MSVC vs GCC flags from compiler_type, not OS guesses."""
    import importlib.util
    from types import SimpleNamespace
    setuptools = pytest.importorskip("setuptools")
    from setuptools import Distribution, Extension
    from setuptools.command.build_ext import build_ext

    monkeypatch.setattr(setuptools, "setup", lambda **kwargs: None)
    spec = importlib.util.spec_from_file_location("pyrpmd_setup_under_test", ROOT / "setup.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    monkeypatch.setattr(build_ext, "build_extensions", lambda self: None)
    monkeypatch.setenv("PYRPMD_NO_OPENMP", "0")

    ext_msvc = Extension("dummy", ["dummy.cpp"], language="c++")
    cmd_msvc = mod._BuildExt(Distribution({"ext_modules": [ext_msvc]}))
    cmd_msvc.extensions = [ext_msvc]
    cmd_msvc.compiler = SimpleNamespace(compiler_type="msvc")
    cmd_msvc.build_extensions()
    assert ext_msvc.extra_compile_args == ["/O2", "/std:c++17", "/W4", "/openmp"]
    assert ext_msvc.extra_link_args == []

    monkeypatch.setattr(mod, "_probe_openmp", lambda msvc: ([], []) if msvc else (["-fopenmp"], ["-fopenmp"]))
    ext_unix = Extension("dummy", ["dummy.cpp"], language="c++")
    cmd_unix = mod._BuildExt(Distribution({"ext_modules": [ext_unix]}))
    cmd_unix.extensions = [ext_unix]
    cmd_unix.compiler = SimpleNamespace(compiler_type="unix")
    cmd_unix.build_extensions()
    assert ext_unix.extra_compile_args == [
        "-O3", "-ffp-contract=off", "-std=c++17", "-Wall", "-Wextra", "-fopenmp"
    ]
    assert ext_unix.extra_link_args == ["-fopenmp"]


def test_omp_simd_guarded_for_openmp4():
    """A4.1: Every #pragma omp simd in native/ requires _OPENMP >= 201307 (MSVC OpenMP 2.0 compatibility)."""
    simd_hits = []
    for path in sorted((ROOT / "native").rglob("*")):
        if path.suffix not in {".c", ".cc", ".cpp", ".cu", ".h", ".hpp"}:
            continue
        lines = path.read_text().splitlines()
        for idx, line in enumerate(lines):
            if "#pragma omp simd" in line:
                guard = lines[idx - 1].strip() if idx > 0 else ""
                simd_hits.append((path.relative_to(ROOT), idx + 1, guard))
    assert simd_hits, "expected #pragma omp simd directives in native/"
    bad = [hit for hit in simd_hits if "_OPENMP >= 201307" not in hit[2]]
    assert not bad, f"unguarded #pragma omp simd directives: {bad}"
