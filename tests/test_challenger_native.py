"""Adversarial native C++/CUDA, FFI, and ABI regression tests."""

import ctypes as C
import gc
import math
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from pyrpmd import _native, _subspace, _thermal
from pyrpmd.engine import native_ensemble
from pyrpmd.potentials import cabi, native as pot_native

ROOT = Path(__file__).resolve().parents[1]


def test_pes_api_v1_header_byte_identical():
    """M2 ABI invariant: canonical and pesgen pes_api_v1.h headers must stay byte-identical."""
    canonical = ROOT / "native/include/pyrpmd/pes_api_v1.h"
    pesgen = ROOT / "src/pyrpmd/pesgen/_native/pes_api_v1.h"
    assert canonical.read_bytes() == pesgen.read_bytes()


def test_sampling_block_scheme2_zero_steps_and_extra_aliasing():
    """A3.1 & A3.4: sample_free rejects scheme==2; advance_sampling handles steps==0 and extra buffer aliasing."""
    ctx_vv = _native.create([1.0], 1.0, 4, 0.01, 1, "velocity-verlet")
    q = np.zeros((4, 1, 3), dtype=np.float64)
    p = np.zeros((4, 1, 3), dtype=np.float64)
    noise = np.zeros((4, 1, 3), dtype=np.float64)
    decay = np.ones(4, dtype=np.float64)
    amp = np.zeros(4, dtype=np.float64)
    fixed = np.zeros(1, dtype=np.uint8)
    with pytest.raises(ValueError, match="Cayley|normal modes"):
        _native.sample_free(ctx_vv, q, p, noise, decay, amp, fixed)

    ctx = _native.create([1.0], 1.0, 4, 0.01, 1, "cayley-bcb")
    cap, fn_addr, ctx_addr = _native.builtin_pes("free", 1, {})
    binding = ("cabi-v1", fn_addr, ctx_addr, 1)
    spec = {"beta": 1.0, "time": 0.0, "cvs": [], "biases": [], "record_energy": False}
    completed, written, clock, failure = _native.advance_sampling(
        ctx,
        binding,
        q,
        p,
        np.zeros((0, 4, 1, 3), dtype=np.float64),
        decay,
        amp,
        fixed,
        np.zeros(0, dtype=np.uint8),
        np.zeros((0, 8), dtype=np.float64),
        spec,
    )
    assert (completed, written, clock, failure) == (0, 0, 0.0, "")

    step_energies = np.zeros(1, dtype=np.float64)
    fixed_aliased = step_energies.view(np.uint8)[:1]
    with pytest.raises(ValueError, match="overlap"):
        _native.advance_sampling(
            ctx,
            binding,
            q,
            p,
            np.zeros((1, 4, 1, 3), dtype=np.float64),
            decay,
            amp,
            fixed_aliased,
            np.ones(1, dtype=np.uint8),
            np.zeros((1, 8), dtype=np.float64),
            {**spec, "step_energies": step_energies},
        )
    del cap


def test_subspace_negative_and_zero_batch_bounds():
    """A3.3: _subspace rejects nonpositive/overflowing beads and zero-batch evaluate."""
    knots = (np.linspace(0.0, 1.0, 8),)
    coeffs = np.zeros(4, dtype=np.float64)
    for bad_beads in (0, -1, 2**30):
        with pytest.raises(ValueError):
            _subspace.create(knots, coeffs, bad_beads)

    ring = _subspace.create(knots, coeffs, 2)
    with pytest.raises(ValueError):
        _subspace.evaluate(ring, np.zeros((0, 1)), np.zeros(0), np.zeros((0, 1)), 1)


def test_thermal_invalid_beads_beta_cell_and_partial_5buffer_aliasing():
    """A3.4 & A4.2: _thermal rejects invalid beads/beta/cell and partial overlap across all 5 energy buffers."""
    cfg = {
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

    for key, bad_val in (
        ("beta", 0.0),
        ("beta", -1.0),
        ("beads", 0),
        ("beads", 2**60),
        ("reference_cell", np.zeros(9)),
    ):
        with pytest.raises((ValueError, RuntimeError)):
            _thermal.create({**cfg, key: bad_val}, q, p, cell, None)

    handle = _thermal.create(cfg, q, p, cell, None)
    backing = np.ones(20, dtype=np.float64)
    qv = backing[0:6]
    pv = backing[6:12]
    mv_alias_p = backing[11:12]
    kv = backing[12:18]
    sv = np.zeros(6, dtype=np.float64)
    with pytest.raises(ValueError, match="alias"):
        _thermal.initial_energy_terms(handle, qv, pv, mv_alias_p, kv, sv)


def test_builtin_pes_harmonic_pairwise_accuracy_and_morse_domain():
    """A3.2: harmonic_pairwise_sum matches fsum for >256 dims; morse_pair reports per-frame out-of-domain."""
    rng = np.random.default_rng(123)
    natoms = 200
    k = rng.uniform(0.1, 10.0, size=3 * natoms)
    center = rng.normal(size=3 * natoms)
    cap, fn_addr, ctx_addr = _native.builtin_pes(
        "harmonic", natoms, {"k": k.tolist(), "center": center.tolist()}
    )
    fn_type = C.CFUNCTYPE(
        C.c_int32, C.c_void_p, C.POINTER(cabi.Input), C.POINTER(cabi.Output), C.POINTER(cabi.Error)
    )
    evaluate = fn_type(fn_addr)

    q = rng.normal(size=(3, natoms, 3))
    e = np.empty(3, dtype=np.float64)
    f = np.empty_like(q)
    status = np.empty(3, dtype=np.int32)
    err_buf = C.create_string_buffer(256)
    err = cabi.Error(C.addressof(err_buf), len(err_buf), 0)
    inp = cabi.Input(1, C.sizeof(cabi.Input), 1, 1, 3, natoms, cabi._ptr(q), q.size)
    out = cabi.Output(
        1, C.sizeof(cabi.Output),
        cabi._ptr(e), 3,
        cabi._ptr(f), f.size,
        status.ctypes.data_as(C.POINTER(cabi.I32)), 3,
        None, 0, 0,
    )
    rc = evaluate(ctx_addr, C.byref(inp), C.byref(out), C.byref(err))
    assert rc == 0
    assert (status == 0).all()
    for i in range(3):
        diff = q[i].ravel() - center
        ref = 0.5 * math.fsum(k * diff * diff)
        assert abs(e[i] - ref) <= 1e-14 * max(1.0, abs(ref))
    del cap

    cap_m, fn_m_addr, ctx_m_addr = _native.builtin_pes(
        "morse_pair", 2, {"atoms": [0, 1], "depth": 0.1, "alpha": 1.0, "equilibrium": 1.4}
    )
    eval_m = fn_type(fn_m_addr)
    qm = np.array([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]], dtype=np.float64)
    em = np.empty(2, dtype=np.float64)
    fm = np.empty_like(qm)
    stm = np.empty(2, dtype=np.int32)
    inp_m = cabi.Input(1, C.sizeof(cabi.Input), 1, 1, 2, 2, cabi._ptr(qm), qm.size)
    out_m = cabi.Output(
        1, C.sizeof(cabi.Output),
        cabi._ptr(em), 2,
        cabi._ptr(fm), fm.size,
        stm.ctypes.data_as(C.POINTER(cabi.I32)), 2,
        None, 0, 0,
    )
    rc_m = eval_m(ctx_m_addr, C.byref(inp_m), C.byref(out_m), C.byref(err))
    assert rc_m == 0
    assert stm[0] == 2  # PYRPMD_STRUCTURE_OUT_OF_DOMAIN_V1
    assert np.isnan(em[0]) and np.isnan(fm[0]).all()
    assert stm[1] == 0 and np.isfinite(em[1]) and np.isfinite(fm[1]).all()
    del cap_m


def test_native_ensemble_weak_locks_shared_library_locks_and_v2_npt(tmp_path):
    """B4.8: WeakKeyDictionary drops dead Python potentials, LIBRARY_LOCKS is shared, and v2 NPT runs."""
    assert native_ensemble._LIBRARY_LOCKS is pot_native.LIBRARY_LOCKS
    assert cabi._PROCESS_LOCKS is pot_native._LIBRARY_LOCKS

    class DummyPot:
        def evaluate(self, q):
            from pyrpmd.potentials.base import PESResult
            return PESResult(np.zeros(len(q)), np.zeros_like(q))

    before = len(native_ensemble._PYTHON_POTENTIAL_LOCKS)
    pot = DummyPot()
    ens = native_ensemble.NativeEnsemble(
        np.zeros((2, 1, 3)),
        [1.0],
        1.0,
        0.01,
        potential=pot,
        potential_identity="dummy-weakref",
        allow_python=True,
    )
    assert len(native_ensemble._PYTHON_POTENTIAL_LOCKS) == before + 1
    ref = weakref.ref(pot)
    del ens, pot
    gc.collect()
    assert ref() is None
    assert len(native_ensemble._PYTHON_POTENTIAL_LOCKS) == before

    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None:
        pytest.skip("C compiler unavailable")
    so_path = tmp_path / "periodic_cosine.so"
    subprocess.run(
        [
            cc, "-O3", "-std=c11", "-fPIC", "-shared",
            "-I", str(ROOT / "native/include"),
            str(ROOT / "native/examples/periodic_cosine_pes.c"),
            "-lm", "-o", str(so_path),
        ],
        check=True,
    )
    cell_mat = np.array([[6.0, 0.0, 0.0], [0.5, 5.0, 0.0], [0.1, 0.2, 4.0]])
    with cabi.CABIPotential(str(so_path), system={"symbols": ["H"], "cell": cell_mat, "pbc": [True, True, True]}) as pes_v2:
        assert pes_v2._lock is pot_native.library_lock(so_path.resolve())
        ens_npt = native_ensemble.NativeEnsemble(
            np.zeros((2, 1, 3)),
            [1836.15],
            100.0,
            1.0,
            potential=pes_v2,
            potential_identity="periodic-cosine-v2",
            allow_python=True,
            cell=cell_mat,
            pbc=[True, True, True],
            barostat={"mode": "bzp", "pressure": 1e-6, "tau": 100.0},
        )
        out = ens_npt.run(4, stride=1)
        assert len(out["samples"]) == 4
        assert np.isfinite(out["samples"][-1, 6])


def test_cabi_evaluate_cuda_impl_uses_err_buf_not_missing_err_storage(tmp_path):
    """B4.8 regression: CABIPotential._evaluate_cuda_impl must use self._err_buf instead of missing _err_storage."""
    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None:
        pytest.skip("C compiler unavailable")
    src = tmp_path / "mock_cuda_abi.c"
    so = tmp_path / "mock_cuda_abi.so"
    src.write_text(
        """
        #include <stdint.h>
        #include <string.h>
        #include "pyrpmd/pes_api_v1.h"
        #include "pyrpmd/pes_api_cuda_v1.h"
        int32_t pyrpmd_pes_abi_version_v1(void) { return 1; }
        int32_t pyrpmd_pes_cuda_abi_version_v1(void) { return 1; }
        pyrpmd_rc_v1 pyrpmd_pes_create_v1(const pyrpmd_create_options_v1* o, pyrpmd_pes_context_v1** out, pyrpmd_error_v1* e) {
            (void)o; (void)e; *out = (pyrpmd_pes_context_v1*)0x1; return PYRPMD_OK_V1;
        }
        static const char META[] =
            "{\\"schema\\":\\"pyrpmd.pes/1\\",\\"abi_version\\":1,\\"provider_name\\":\\"mock-cuda\\","
            "\\"provider_version\\":\\"1\\",\\"natoms\\":1,\\"atomic_numbers\\":[1],"
            "\\"state\\":{\\"charge\\":0,\\"multiplicity\\":1},\\"layout\\":\\"B,N,3:C\\","
            "\\"dtype\\":\\"float64\\",\\"position_unit\\":\\"bohr\\",\\"energy_unit\\":\\"hartree\\","
            "\\"force_unit\\":\\"hartree/bohr\\",\\"boundary_conditions\\":\\"nonperiodic\\","
            "\\"batch_independent\\":true,\\"capabilities\\":{\\"stateful\\":false,"
            "\\"host_memory\\":true,\\"cuda_device_memory\\":true,\\"execution_device\\":\\"cuda:0\\"}}";
        pyrpmd_rc_v1 pyrpmd_pes_metadata_v1(const pyrpmd_pes_context_v1* c, char* buf, int64_t cap, int64_t* req, pyrpmd_error_v1* e) {
            (void)c; (void)e; *req = (int64_t)sizeof(META);
            if (cap < *req) return PYRPMD_BUFFER_TOO_SMALL_V1;
            memcpy(buf, META, sizeof(META)); return PYRPMD_OK_V1;
        }
        pyrpmd_rc_v1 pyrpmd_pes_evaluate_v1(pyrpmd_pes_context_v1* c, const pyrpmd_pes_input_v1* in, pyrpmd_pes_output_v1* out, pyrpmd_error_v1* e) {
            (void)c; (void)in; (void)out; (void)e; return PYRPMD_OK_V1;
        }
        int32_t pyrpmd_pes_evaluate_cuda_v1(void* c, const pyrpmd_pes_cuda_input_v1* in, pyrpmd_pes_cuda_output_v1* out, pyrpmd_cuda_error_v1* e) {
            (void)c; (void)in; (void)out;
            if (e && e->message && e->capacity > 0) {
                const char* msg = "cuda mock failure";
                memcpy(e->message, msg, strlen(msg) + 1);
            }
            return 1;
        }
        void pyrpmd_pes_destroy_v1(pyrpmd_pes_context_v1* c) { (void)c; }
        """
    )
    subprocess.run(
        [cc, "-O2", "-shared", "-fPIC", "-I", str(ROOT / "native/include"), str(src), "-o", str(so)],
        check=True,
    )

    class FakeTensor:
        def __init__(self, shape, dtype="float64", device="cuda:0"):
            self.ndim = len(shape)
            self.shape = shape
            self.dtype = dtype
            self.device = device

        def is_contiguous(self):
            return True

        def data_ptr(self):
            return 0x1000

    dev = SimpleNamespace(index=0)
    fake_torch = SimpleNamespace(
        Tensor=FakeTensor,
        float64="float64",
        int32="int32",
        is_autocast_enabled=lambda *a: False,
        empty=lambda shape, dtype=None, device=None: FakeTensor(shape, dtype, device),
        full=lambda shape, val, dtype=None, device=None: FakeTensor(shape, dtype, device),
        cuda=SimpleNamespace(current_stream=lambda d: SimpleNamespace(cuda_stream=0)),
    )
    with cabi.CABIPotential(str(so)) as pes:
        with pytest.raises(cabi.PotentialError, match="cuda mock failure"):
            pes._evaluate_cuda_impl(FakeTensor((2, 1, 3), "float64", dev), fake_torch, dev)


def test_native_refresh_projection_failure_rolls_back_momenta():
    """propagation.cpp must restore original p when centroid_constraint projection fails on refresh."""
    from pyrpmd.cv.cv import Distance
    from pyrpmd.engine.block_propagation import propagate_block
    from pyrpmd.engine.dynamics import Dynamics, State
    from pyrpmd.engine.momentum_refresh import RefreshPlan
    from pyrpmd.potentials.builtin import FreePotential

    masses = [1836.0, 1836.0]
    dyn = Dynamics(FreePotential(), masses, 1000.0, 2, 1.0, seed=7)
    # Coincident atoms make Distance gradient undefined/degenerate during centroid_constraint projection.
    q0 = np.zeros((2, 2, 3), dtype=np.float64)
    p0 = np.full((2, 2, 3), 0.25, dtype=np.float64)
    refreshed = np.full((1, 2, 2, 3), 9.0, dtype=np.float64)
    plan = RefreshPlan(
        dynamics=dyn,
        schedule=None,
        start_step=0,
        steps=1,
        offsets=np.array([0], dtype=np.int64),
        momenta=refreshed,
        rng_state=dyn.rng.bit_generator.state,
        schedule_state=None,
        projection="centroid_constraint",
    )
    state = State(q0.copy(), p0.copy())
    res = propagate_block(
        dyn,
        state,
        steps=1,
        constraint=Distance((0, 1)),
        refresh=plan,
        backend="native",
        raise_on_error=False,
    )
    assert res.backend == "native"
    assert res.completed == 0 and res.error
    np.testing.assert_array_equal(state.p, p0)


def test_pesgen_bridge_checks_fork_before_locking_mutex():
    """bridge.cpp must reject forked contexts before locking c->mutex."""
    src = (ROOT / "src/pyrpmd/pesgen/_native/bridge.cpp").read_text(encoding="utf-8")
    eval_body = src.split("pyrpmd_pes_evaluate_v1(", 1)[1]
    fork_pos = eval_body.find("c->owner != getpid()")
    lock_pos = eval_body.find("std::lock_guard<std::mutex> lock(c->mutex)")
    assert fork_pos != -1 and lock_pos != -1 and fork_pos < lock_pos
