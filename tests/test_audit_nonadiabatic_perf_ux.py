"""Regression, performance-invariant, and UX tests for Domain D optimizations."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from pyrpmd import JobSpec, run, resume_run
from pyrpmd.adiabatic import AdiabaticPythonPotential, AdiabaticRPSHDynamics, QDNRPMDDynamics
from pyrpmd.advanced_surface_hopping import AdvancedRPSHDynamics
from pyrpmd.batched_nonadiabatic import BatchedNRPMDDynamics, BatchedNRPMDState
from pyrpmd.dynamics import State
from pyrpmd.electrochemistry import (
    AdiabaticElectrodePotential,
    ConstantPotentialDiabaticPotential,
    ElectronReservoir,
    ElectronicPESResult,
    ElectrodeDiabaticEvaluation,
    StateIndependentElectrodeDiabaticPotential,
)
from pyrpmd.electronic_backends import (
    electronic_mapping_flow,
    torch_electronic_mapping_flow,
)
from pyrpmd.electronic_friction import ElectronicFrictionDynamics
from pyrpmd.isomorphic import IsomorphicEhrenfestDynamics
from pyrpmd.kc_rpmd import KCRPMDDynamics
from pyrpmd.mash import MASHDynamics, MultistateMASHDynamics
from pyrpmd.mv_rpmd import MVRPMDDynamics
from pyrpmd.nonadiabatic import DiabaticResult, NRPMDDynamics, NRPMDState
from pyrpmd.nonadiabatic_input import resolve_nonadiabatic_job
from pyrpmd.potentials.base import PotentialError
from pyrpmd.potentials.diabatic import DiabaticPythonPotential, as_diabatic_potential
from pyrpmd.potentials.excited_state import AvoidedCrossingBackend, ExcitedStateProvider
from pyrpmd.potentials.nonadiabatic_models import (
    DiscreteSpinBoson,
    LinearVibronicCoupling,
    TullyModelOne,
)
from pyrpmd.rp_mash import RPMASHDynamics
from pyrpmd.rp_mash_ba import RPMASHBADynamics
from pyrpmd.spin_mapping import SMNRPMDDynamics
from pyrpmd.surface_hopping import RPSHDynamics
from pyrpmd.thermal_nrpmd import ThermalNRPMDDynamics, ThermalNRPMDSampler
from pyrpmd.workflows.nonadiabatic_rate import (
    resolve_nonadiabatic_rate_config,
    run_nonadiabatic_rate,
)


class _CountingDiabatic:
    """Wrap a diabatic model to count evaluate() calls and evaluated frames."""

    def __init__(self, inner, *, trajectory_batch_safe=None):
        self.inner = inner
        self.calls = 0
        self.frames = 0
        meta = dict(getattr(inner, "metadata", {}) or {})
        if trajectory_batch_safe is not None:
            meta["trajectory_batch_safe"] = trajectory_batch_safe
        self.metadata = meta

    def evaluate(self, q):
        q = np.asarray(q)
        self.calls += 1
        self.frames += len(q)
        return self.inner.evaluate(q)

    def close(self):
        close = getattr(self.inner, "close", None)
        if callable(close):
            close()


def _make_lvc(nstates=4, complex_coupling=False, seed=7):
    rng = np.random.default_rng(seed)
    a = rng.normal(scale=0.05, size=(nstates, nstates))
    h0 = 0.5 * (a + a.T) + np.diag(np.linspace(-0.2, 0.2, nstates))
    g = rng.normal(scale=0.03, size=(2, nstates, nstates))
    linear = 0.5 * (g + g.swapaxes(-1, -2))
    if complex_coupling:
        b = rng.normal(scale=0.02, size=(nstates, nstates))
        h0 = h0 + 1j * 0.5 * (b - b.T)
        c = rng.normal(scale=0.01, size=(2, nstates, nstates))
        linear = linear + 1j * 0.5 * (c - c.swapaxes(-1, -2))
    return LinearVibronicCoupling(h0=h0, linear=linear, harmonic=[0.1, 0.15])


# ---------------------------------------------------------------------------
# Pillar 1: electronic_backends validate=False, native/electronic.cpp, CUDA
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("nstates", [2, 5, 8])
@pytest.mark.parametrize("complex_h", [False, True])
def test_electronic_mapping_flow_validate_false_and_native_parity(nstates, complex_h):
    rng = np.random.default_rng(100 + nstates + int(complex_h))
    batch, natoms = 16, 2
    raw_h = rng.normal(scale=0.1, size=(batch, nstates, nstates))
    v = 0.5 * (raw_h + raw_h.swapaxes(-1, -2))
    raw_g = rng.normal(scale=0.05, size=(batch, nstates, nstates, natoms, 3))
    g = 0.5 * (raw_g + raw_g.swapaxes(1, 2))
    if complex_h:
        im_h = rng.normal(scale=0.05, size=(batch, nstates, nstates))
        v = v + 1j * 0.5 * (im_h - im_h.swapaxes(-1, -2))
        im_g = rng.normal(scale=0.02, size=(batch, nstates, nstates, natoms, 3))
        g = g + 1j * 0.5 * (im_g - im_g.swapaxes(1, 2))
    # Force one frame into tiny-angle Taylor branch (|phase| < 0.05)
    v[0] *= 1e-4
    mq = rng.normal(size=(batch, nstates))
    mp = rng.normal(size=(batch, nstates))
    z = mq + 1j * mp
    dt = 0.05

    ref = electronic_mapping_flow(z, v, g, dt, backend="numpy", validate=True)
    fast_np = electronic_mapping_flow(z, v, g, dt, backend="numpy", validate=False)
    for a, b in zip(ref, fast_np):
        np.testing.assert_allclose(a, b, rtol=1e-13, atol=1e-13)

    pytest.importorskip("pyrpmd._electronic")
    for threads in (1, 4):
        nat_val = electronic_mapping_flow(
            z, v, g, dt, backend="native", threads=threads, validate=True
        )
        nat_fast = electronic_mapping_flow(
            z, v, g, dt, backend="native", threads=threads, validate=False
        )
        for a, b in zip(ref, nat_val):
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
        for a, b in zip(nat_val, nat_fast):
            np.testing.assert_allclose(a, b, rtol=1e-13, atol=1e-13)


def test_torch_electronic_mapping_flow_cpu_and_cuda_parity():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(142)
    batch, nstates, natoms = 24, 6, 2
    raw_h = rng.normal(scale=0.1, size=(batch, nstates, nstates))
    v = 0.5 * (raw_h + raw_h.swapaxes(-1, -2))
    raw_g = rng.normal(scale=0.05, size=(batch, nstates, nstates, natoms, 3))
    g = 0.5 * (raw_g + raw_g.swapaxes(1, 2))
    mq = rng.normal(size=(batch, nstates))
    mp = rng.normal(size=(batch, nstates))
    z = mq + 1j * mp
    dt = 0.04
    ref = electronic_mapping_flow(z, v, g, dt, backend="numpy", validate=True)

    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    for dev in devices:
        for val in (True, False):
            out = electronic_mapping_flow(
                z, v, g, dt, backend="torch", device=dev, validate=val
            )
            for a, b in zip(ref, out):
                np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
        # Tensor-resident path
        tz = torch.as_tensor(z, dtype=torch.complex128, device=dev)
        tv = torch.as_tensor(v, dtype=torch.float64, device=dev)
        tg = torch.as_tensor(g, dtype=torch.float64, device=dev)
        tout = torch_electronic_mapping_flow(tz, tv, tg, dt, validate=False)
        for a, b in zip(ref, tout):
            assert isinstance(b, torch.Tensor) and b.device.type == dev
            np.testing.assert_allclose(a, b.detach().cpu().numpy(), rtol=1e-12, atol=1e-12)


def test_batched_nrpmd_fsal_propagate_and_cuda_parity():
    model = _make_lvc(nstates=4, complex_coupling=False, seed=19)
    counted = _CountingDiabatic(model, trajectory_batch_safe=True)
    masses = np.array([10.0])
    beta, nbeads, dt, ntraj, steps = 4.0, 4, 0.02, 6, 10
    rng = np.random.default_rng(202)
    states_scalar = [
        NRPMDState.from_nuclear(
            State(rng.normal(scale=0.2, size=(nbeads, 1, 3)), rng.normal(scale=0.5, size=(nbeads, 1, 3))),
            4, 0, rng,
        )
        for _ in range(ntraj)
    ]
    states_batched = [s.copy() for s in states_scalar]

    scalar_dyn = NRPMDDynamics(model, masses, beta, nbeads, dt, 4, native=False)
    for st in states_scalar:
        for _ in range(steps):
            scalar_dyn.step(st)

    batched_dyn = BatchedNRPMDDynamics(counted, masses, beta, nbeads, dt, 4, native=False)
    bstate = BatchedNRPMDState.from_states(states_batched)
    batched_dyn.propagate(bstate, steps)
    assert counted.calls == steps + 1  # FSAL: 1 PES eval per step + 1 initial
    for ref_s, got_s in zip(states_scalar, bstate.to_states()):
        np.testing.assert_allclose(got_s.q, ref_s.q, atol=1e-13, rtol=1e-13)
        np.testing.assert_allclose(got_s.p, ref_s.p, atol=1e-13, rtol=1e-13)
        np.testing.assert_allclose(got_s.mapping_q, ref_s.mapping_q, atol=1e-13, rtol=1e-13)
        np.testing.assert_allclose(got_s.mapping_p, ref_s.mapping_p, atol=1e-13, rtol=1e-13)

    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        cuda_dyn = BatchedNRPMDDynamics(
            model, masses, beta, nbeads, dt, 4, native=False,
            electronic_backend="torch", electronic_device="cuda",
        )
        bstate_gpu = BatchedNRPMDState.from_states([s.copy() for s in states_batched])
        cuda_dyn.propagate(bstate_gpu, steps)
        for ref_s, got_s in zip(states_scalar, bstate_gpu.to_states()):
            np.testing.assert_allclose(got_s.q, ref_s.q, atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(got_s.p, ref_s.p, atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(got_s.mapping_q, ref_s.mapping_q, atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(got_s.mapping_p, ref_s.mapping_p, atol=1e-12, rtol=1e-12)


# ---------------------------------------------------------------------------
# Pillar 2: Batched workflow parity, sidecars, and coalesced checkpointing
# ---------------------------------------------------------------------------


def test_workflow_nrpmd_batched_matches_python_and_writes_sidecars(tmp_path):
    base = {
        "task": "nonadiabatic",
        "method": "nrpmd",
        "beta": 8.0,
        "beads": 4,
        "seed": 17,
        "model": {"name": "tully1"},
        "system": {"masses": [2000.0], "positions": [[-3.0, 0.0, 0.0]]},
        "initial": {"kind": "point", "momenta": [[12.0, 0.0, 0.0]], "initial_state": 0},
        "ensemble": {"trajectories": 6, "steps": 12, "sample_stride": 3},
        "dynamics": {"dt": 0.1, "native": False, "block_steps": 4},
    }
    auto_dir = tmp_path / "auto"
    py_dir = tmp_path / "python"
    res_auto = run({**base, "dynamics": {**base["dynamics"], "loop_backend": "auto"}}, output=auto_dir)
    res_py = run({**base, "dynamics": {**base["dynamics"], "loop_backend": "python"}}, output=py_dir)
    np.testing.assert_allclose(res_auto["final_populations"], res_py["final_populations"], atol=1e-14, rtol=0)
    with np.load(auto_dir / "results" / "nonadiabatic.npz") as a, np.load(py_dir / "results" / "nonadiabatic.npz") as b:
        for key in ("diabatic_density", "energy", "electronic_norm", "centroid_q", "centroid_p"):
            np.testing.assert_array_equal(a[key], b[key])
    # Sidecar written at completed trajectory checkpoints
    for idx in range(6):
        assert (auto_dir / "checkpoints" / f"nonadiabatic_{idx:06d}.operator.npz").is_file()
    # Resume works seamlessly
    resumed = resume_run(auto_dir)
    assert resumed["completed"]
    assert resumed["final_populations"] == res_auto["final_populations"]


# ---------------------------------------------------------------------------
# Pillar 3: Universal FSAL, Rodrigues SM-NRPMD, O(P) sampler, fast MASH/SH/MV/KC/Iso
# ---------------------------------------------------------------------------


def test_nrpmd_thermal_sm_fsal_and_sm_native_rodrigues():
    model = TullyModelOne()
    masses = np.array([2000.0])
    beta, nbeads, dt, steps = 10.0, 4, 0.1, 8
    q0 = np.repeat(np.array([[[-2.0, 0.0, 0.0]]]), nbeads, axis=0)
    p0 = np.repeat(np.array([[[12.0, 0.0, 0.0]]]), nbeads, axis=0)
    nuclear = State(q0, p0)

    # NRPMD FSAL
    c1 = _CountingDiabatic(model)
    d1 = NRPMDDynamics(c1, masses, beta, nbeads, dt, 2, native=False)
    s1 = NRPMDState.from_nuclear(nuclear, 2, 0, np.random.default_rng(1))
    for _ in range(steps):
        d1.step(s1)
    assert c1.calls == steps + 1

    # ThermalNRPMD FSAL
    c2 = _CountingDiabatic(model)
    d2 = ThermalNRPMDDynamics(c2, masses, beta, nbeads, dt, 2, native=False)
    s2 = NRPMDState.from_nuclear(nuclear, 2, 0, np.random.default_rng(2))
    for _ in range(steps):
        d2.step(s2)
    assert c2.calls == steps + 1

    # SM-NRPMD FSAL + native backend keeps Rodrigues & matches numpy
    c3_np = _CountingDiabatic(model)
    d3_np = SMNRPMDDynamics(c3_np, masses, beta, nbeads, dt, 2, native=False, electronic_backend="numpy")
    s3_np = d3_np.initialize(nuclear, initial_state=0, rng=np.random.default_rng(3))
    s3_nat = s3_np.copy()
    for _ in range(steps):
        d3_np.step(s3_np)
    assert c3_np.calls == steps + 1

    c3_nat = _CountingDiabatic(model)
    d3_nat = SMNRPMDDynamics(c3_nat, masses, beta, nbeads, dt, 2, native=False, electronic_backend="native")
    for _ in range(steps):
        d3_nat.step(s3_nat)
    assert c3_nat.calls == steps + 1
    np.testing.assert_allclose(s3_nat.q, s3_np.q, atol=1e-14)
    np.testing.assert_allclose(s3_nat.spin, s3_np.spin, atol=1e-14)


def test_thermal_nrpmd_sampler_single_bead_linear_scaling():
    model = DiscreteSpinBoson(frequencies=[0.4], couplings=[0.1], masses=[1.0], bias=0.05, tunnelling=0.1)
    counted = _CountingDiabatic(model)
    nbeads = 8
    q0 = np.zeros((nbeads, 1, 3))
    sampler = ThermalNRPMDSampler(counted, model.nuclear_masses, 4.0, q0, 2, seed=42)
    counted.calls = 0
    counted.frames = 0
    sweeps = 10
    sampler.sample(5, burn_in=5, stride=1)
    # Previously O(P^2) = 72 frames/sweep; now O(P) = 2*P = 16 frames/sweep!
    assert counted.frames / sweeps <= 2.2 * nbeads


def test_surface_hopping_and_advanced_rpsh_fsal_and_batched_substeps():
    model = TullyModelOne()
    masses = np.array([2000.0])
    beta, nbeads, dt, steps = 10.0, 4, 0.1, 8
    q0 = np.repeat(np.array([[[-2.5, 0.0, 0.0]]]), nbeads, axis=0)
    p0 = np.repeat(np.array([[[15.0, 0.0, 0.0]]]), nbeads, axis=0)
    nuclear = State(q0, p0)

    c_sh = _CountingDiabatic(model)
    d_sh = RPSHDynamics(c_sh, masses, beta, nbeads, dt, 2, native=False, electronic_substeps=8, seed=11)
    s_sh = d_sh.initialize(nuclear, active_surface=0)
    c_sh.calls = 0
    for _ in range(steps):
        d_sh.step(s_sh)
    assert c_sh.calls <= steps + 1

    for variant in ("ca", "ba", "dm"):
        c_adv = _CountingDiabatic(model)
        d_adv = AdvancedRPSHDynamics(
            c_adv, masses, beta, nbeads, dt, 2, method=variant, native=False, electronic_substeps=8, seed=12
        )
        s_adv = d_adv.initialize(nuclear, active_surface=0)
        c_adv.calls = 0
        for _ in range(steps):
            d_adv.step(s_adv)
        assert c_adv.calls <= steps + 1, f"{variant} used {c_adv.calls} calls for {steps} steps"

    # DBOC batches all 6*N finite-difference displacements into 1 extra call/step (<= 2 calls/step)
    c_dboc = _CountingDiabatic(model)
    d_dboc = AdvancedRPSHDynamics(
        c_dboc, masses, beta, nbeads, dt, 2, method="ca", dboc=True, native=False, electronic_substeps=8, seed=13
    )
    s_dboc = d_dboc.initialize(nuclear, active_surface=0)
    c_dboc.calls = 0
    for _ in range(steps):
        d_dboc.step(s_dboc)
    assert c_dboc.calls <= 2 * steps + 2


def test_mash_family_fast_symplectic_and_accuracy():
    model = TullyModelOne()
    masses = np.array([2000.0])
    beta, nbeads, dt, steps = 10.0, 4, 0.1, 10
    q0 = np.repeat(np.array([[[-4.0, 0.0, 0.0]]]), nbeads, axis=0)
    p0 = np.repeat(np.array([[[15.0, 0.0, 0.0]]]), nbeads, axis=0)
    nuclear = State(q0, p0)

    # RP-MASH-CA
    c_ca = _CountingDiabatic(model)
    d_ca = RPMASHDynamics(c_ca, masses, beta, nbeads, dt, 2, native=False, seed=21)
    s_ca = d_ca.initialize(nuclear, active_surface=0, rng=np.random.default_rng(21))
    e0 = d_ca.energy(s_ca)
    c_ca.calls = 0
    for _ in range(steps):
        d_ca.step(s_ca)
    assert c_ca.calls / steps < 6.0  # Was ~107 PES/step!
    assert abs(d_ca.energy(s_ca) - e0) < 1e-6

    # RP-MASH-BA
    c_ba = _CountingDiabatic(model)
    d_ba = RPMASHBADynamics(c_ba, masses, beta, nbeads, dt, 2, native=False, seed=22)
    s_ba = d_ba.initialize(nuclear, active_surface=0, rng=np.random.default_rng(22))
    e0 = d_ba.energy(s_ba)
    c_ba.calls = 0
    for _ in range(steps):
        d_ba.step(s_ba)
    assert c_ba.calls / steps < 6.0  # Was ~52 PES/step!
    assert abs(d_ba.energy(s_ba) - e0) < 1e-6

    # MultistateMASH (P=1)
    c_ms = _CountingDiabatic(model)
    d_ms = MultistateMASHDynamics(c_ms, masses, beta, 1, dt, 2, native=False, seed=23)
    s_ms = d_ms.initialize(State(q0[:1], p0[:1]), 0, rng=np.random.default_rng(23))
    e0 = d_ms.energy(s_ms)
    c_ms.calls = 0
    for _ in range(steps):
        d_ms.step(s_ms)
    assert c_ms.calls / steps < 6.0  # Was ~47 PES/step!
    assert abs(d_ms.energy(s_ms) - e0) < 1e-6


def test_mv_kc_isomorphic_fsal_call_counts_and_energy_conservation():
    from pyrpmd.isomorphic import IsomorphicEhrenfestState
    from pyrpmd.kc_rpmd import KCCalibration, KCRPMDState
    from pyrpmd.mv_rpmd import MVRPMDState

    model = DiscreteSpinBoson(frequencies=[0.4], couplings=[0.1], masses=[1.0], bias=0.05, tunnelling=0.1)
    masses = model.nuclear_masses
    beta, nbeads, dt, steps = 4.0, 4, 0.02, 10
    rng = np.random.default_rng(31)
    nuclear = State(rng.normal(scale=0.1, size=(nbeads, 1, 3)), rng.normal(scale=0.2, size=(nbeads, 1, 3)))

    # MV-RPMD
    c_mv = _CountingDiabatic(model)
    d_mv = MVRPMDDynamics(c_mv, masses, beta, nbeads, dt, 2, native=False)
    nr0 = NRPMDState.from_nuclear(nuclear, 2, 0, np.random.default_rng(31))
    s_mv = MVRPMDState(nuclear.q, nuclear.p, mapping_q=nr0.mapping_q, mapping_p=nr0.mapping_p)
    e0 = d_mv.energy(s_mv)
    c_mv.calls = 0
    for _ in range(steps):
        d_mv.step(s_mv)
    assert c_mv.calls <= steps + 1  # Down from 4.0/step!
    assert abs(d_mv.energy(s_mv) - e0) < 1e-3

    # KC-RPMD
    c_kc = _CountingDiabatic(model)
    d_kc = KCRPMDDynamics(c_kc, masses, beta, nbeads, dt, calibration=KCCalibration(3.0, 5.0), a=0.15, b=7.0, native=False)
    s_kc = KCRPMDState(nuclear.q, nuclear.p, y=0.0, p_y=0.1)
    e0 = d_kc.energy(s_kc)
    c_kc.calls = 0
    for _ in range(steps):
        d_kc.step(s_kc)
    assert c_kc.calls <= 2 * steps + 2  # Down from 4.0/step!
    assert abs(d_kc.energy(s_kc) - e0) < 1e-3

    # Isomorphic-Ehrenfest
    c_iso = _CountingDiabatic(model)
    d_iso = IsomorphicEhrenfestDynamics(c_iso, masses, beta, nbeads, dt, native=False)
    s_iso = IsomorphicEhrenfestState(nuclear.q, nuclear.p, amplitudes=np.array([1.0 + 0.0j, 0.0 + 0.0j]))
    e0 = d_iso.energy(s_iso)
    c_iso.calls = 0
    for _ in range(steps):
        d_iso.step(s_iso)
    assert c_iso.calls <= 2 * steps + 2  # Down from 4.0/step!
    assert abs(d_iso.energy(s_iso) - e0) < 1e-3


# ---------------------------------------------------------------------------
# Pillar 4: ElectronicFriction auto-native, Electrode warm-start, Scratchless ES
# ---------------------------------------------------------------------------


def test_electronic_friction_propagate_auto_native_matches_python():
    pytest.importorskip("pyrpmd._native")
    from pyrpmd.electronic_friction import ConstantElectronicFriction
    from pyrpmd.potentials import HarmonicPotential

    pot = HarmonicPotential(k=0.5)
    masses = np.array([10.0])
    beta, nbeads, dt = 5.0, 4, 0.05
    gamma = ConstantElectronicFriction(np.diag([0.04, 0.04, 0.04]))
    q0 = np.random.default_rng(44).normal(scale=0.1, size=(nbeads, 1, 3))
    p0 = np.random.default_rng(45).normal(scale=0.1, size=(nbeads, 1, 3))

    ef_auto = ElectronicFrictionDynamics(pot, masses, beta, nbeads, dt, friction=gamma, native=True, seed=99)
    ef_py = ElectronicFrictionDynamics(pot, masses, beta, nbeads, dt, friction=gamma, native=True, seed=99)
    s_auto, s_py = State(q0.copy(), p0.copy()), State(q0.copy(), p0.copy())
    t_auto = ef_auto.propagate(s_auto, 40, sample_interval=10, backend="auto")
    t_py = ef_py.propagate(s_py, 40, sample_interval=10, backend="python")
    assert t_auto.backend == "native"
    assert t_py.backend == "python"
    np.testing.assert_allclose(s_auto.q, s_py.q, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(s_auto.p, s_py.p, atol=1e-12, rtol=1e-12)

    # Off-diagonal friction falls back cleanly to python with explicit reason
    gamma_off = ConstantElectronicFriction(np.array([[0.04, 0.01, 0.0], [0.01, 0.04, 0.0], [0.0, 0.0, 0.04]]))
    ef_off = ElectronicFrictionDynamics(pot, masses, beta, nbeads, dt, friction=gamma_off, native=True, seed=99)
    s_off = State(q0.copy(), p0.copy())
    t_off = ef_off.propagate(s_off, 10, sample_interval=5, backend="auto")
    assert t_off.backend == "python"
    assert t_off.fallback_reason is not None


def test_adiabatic_electrode_warm_start_efficiency_and_concavity_safety():
    class _NonlinearConvexModel:
        def __init__(self):
            self.calls = 0

        def evaluate(self, q, n):
            self.calls += 1
            x = q[:, 0, 0]
            dn = n - 0.3 * x
            e = 0.5 * np.sum(q * q, axis=(1, 2)) + 0.5 * dn**2 + 0.08 * dn**4
            f = -q.copy()
            f[:, 0, 0] += 0.3 * (dn + 0.32 * dn**3)
            mu = dn + 0.32 * dn**3
            return ElectronicPESResult(e, f, mu)

    model = _NonlinearConvexModel()
    bath = ElectronReservoir(0.25, 0.0, 0.1, "test-ref")
    el = AdiabaticElectrodePotential(model, bath, electron_bounds=(-5.0, 5.0))
    q = np.random.default_rng(51).normal(scale=0.2, size=(4, 1, 3))
    r0 = el.solve(q)
    # Warm-started MD-sized steps should use <= 4.5 model evaluations/eval!
    model.calls = 0
    for step in range(10):
        q_step = q + 1e-4 * (step + 1)
        r = el.solve(q_step)
        np.testing.assert_allclose(r.chemical_potentials_au, bath.chemical_potential_au, atol=1e-11)
    assert model.calls / 10.0 <= 4.5  # Was ~12-14 calls/eval!

    # Local maximum MUST still be rejected even after a cold solve
    class _QuarticMax:
        def evaluate(self, q, n):
            e = (n * n - 1.0) ** 2
            return ElectronicPESResult(e, np.zeros_like(q), 4.0 * n * (n * n - 1.0))

    el_bad = AdiabaticElectrodePotential(_QuarticMax(), ElectronReservoir(0.0, 0.0, 0.0, "zero"), electron_bounds=(-0.5, 0.5))
    with pytest.raises(PotentialError, match="minimum|convex|slope|bracket"):
        el_bad.solve(np.zeros((1, 1, 3)))


def test_excited_state_provider_scratchless_and_batched(tmp_path):
    scratch_dir = tmp_path / "es_scratch"
    backend = AvoidedCrossingBackend(natoms=1)
    provider = ExcitedStateProvider(backend, symbols=("X",), nstates=2, scratch_root=scratch_dir)
    q = np.random.default_rng(61).normal(scale=0.3, size=(4, 1, 3))
    r1 = provider.evaluate(q)
    r2 = provider.evaluate(q + 0.01, previous_q=q, previous_context=r1.context)
    assert r2.overlaps is not None
    # Zero scratch directories allocated for in-memory analytic backend!
    assert not scratch_dir.exists() or not any(scratch_dir.iterdir())
    provider.close()

    # Subclass overriding calculate() still gets scratch dirs
    class _Sub(AvoidedCrossingBackend):
        def calculate(self, coordinates, *, scratch_dir, previous_payload=None):
            assert scratch_dir is not None and scratch_dir.is_dir()
            return super().calculate(coordinates, scratch_dir=scratch_dir, previous_payload=previous_payload)

    sub_scratch = tmp_path / "sub_scratch"
    p_sub = ExcitedStateProvider(_Sub(natoms=1), symbols=("X",), nstates=2, scratch_root=sub_scratch, scratch_cleanup="never")
    p_sub.evaluate(q)
    assert sub_scratch.is_dir() and any(sub_scratch.iterdir())
    p_sub.close()


# ---------------------------------------------------------------------------
# Pillar 5: Domain D Potential-Calling UX Unification
# ---------------------------------------------------------------------------


def test_diabatic_python_ux_bare_callables_force_and_unbatched():
    tully = TullyModelOne()

    def unbatched_force_fn(q_single):
        # Single-frame [N,3] -> ([S,S], [S,S,N,3]) with FORCES (-dV/dq)
        res = tully.evaluate(q_single[None])
        return res.matrix[0], -res.gradients[0]

    wrapped = DiabaticPythonPotential(
        unbatched_force_fn, derivative="force", batched="auto", trajectory_batch_safe=True
    )
    q = np.random.default_rng(71).normal(scale=0.5, size=(4, 1, 3))
    r_ref = tully.evaluate(q)
    r_wrap = wrapped.evaluate(q)
    assert wrapped.metadata["trajectory_batch_safe"] is True
    np.testing.assert_allclose(r_wrap.matrix, r_ref.matrix, atol=1e-14)
    np.testing.assert_allclose(r_wrap.gradients, r_ref.gradients, atol=1e-14)

    # Bare callable accepted directly in NRPMDDynamics & BatchedNRPMDDynamics
    def batched_callable(q_batch):
        r = tully.evaluate(q_batch)
        return r.matrix, r.gradients

    masses = np.array([2000.0])
    d_bare = NRPMDDynamics(batched_callable, masses, 10.0, 2, 0.05, 2, native=False)
    st = NRPMDState.from_nuclear(State(q[:2], np.zeros((2, 1, 3))), 2, 0, np.random.default_rng(72))
    d_bare.step(st)
    assert st.step == 1

    bd_bare = BatchedNRPMDDynamics(
        as_diabatic_potential(batched_callable, trajectory_batch_safe=True),
        masses, 10.0, 2, 0.05, 2, native=False,
    )
    bs = BatchedNRPMDState.from_states([st.copy(), st.copy()])
    bd_bare.step(bs)
    assert np.all(bs.step == 2)


def test_electrochemistry_diabatic_exports_and_batched_nrpmd():
    assert StateIndependentElectrodeDiabaticPotential is not None
    assert ElectrodeDiabaticEvaluation is not None

    class _Charge:
        def evaluate(self, q, n):
            excess = n - 0.2 * q[:, 0, 0]
            f = -0.3 * q.copy()
            f[:, 0, 0] += 0.2 * excess / 1.5
            return ElectronicPESResult(
                0.15 * np.sum(q * q, axis=(1, 2)) + 0.5 * excess**2 / 1.5,
                f,
                excess / 1.5,
            )

    bath = ElectronReservoir(0.1, 0.0, 0.12, "ref")
    el = AdiabaticElectrodePotential(_Charge(), bath, electron_bounds=(-5.0, 5.0))
    cp = ConstantPotentialDiabaticPotential(TullyModelOne(), el)
    si = StateIndependentElectrodeDiabaticPotential(TullyModelOne(), el)
    assert cp.metadata["trajectory_batch_safe"] is True
    assert si.metadata["trajectory_batch_safe"] is True

    masses = np.array([2000.0])
    rng = np.random.default_rng(81)
    states = [
        NRPMDState.from_nuclear(
            State(rng.normal(scale=0.2, size=(2, 1, 3)), rng.normal(scale=1.0, size=(2, 1, 3))),
            2, 0, rng,
        )
        for _ in range(3)
    ]
    for pot in (cp, si):
        bd = BatchedNRPMDDynamics(pot, masses, 8.0, 2, 0.05, 2, native=False)
        sd = NRPMDDynamics(pot, masses, 8.0, 2, 0.05, 2, native=False)
        bs = BatchedNRPMDState.from_states([s.copy() for s in states])
        ref_states = [s.copy() for s in states]
        bd.propagate(bs, 4)
        for rs in ref_states:
            for _ in range(4):
                sd.step(rs)
        for rs, gs in zip(ref_states, bs.to_states()):
            np.testing.assert_allclose(gs.q, rs.q, atol=1e-11)
            np.testing.assert_allclose(gs.mapping_q, rs.mapping_q, atol=1e-11)


def test_cli_split_brain_nonadiabatic_accepts_diabatic_python(tmp_path):
    factory_file = tmp_path / "custom_tully.py"
    factory_file.write_text(
        "from pyrpmd.potentials.nonadiabatic_models import TullyModelOne\n"
        "def build(a=0.01):\n"
        "    return TullyModelOne(a=a)\n"
    )
    job = {
        "task": "nonadiabatic",
        "method": "nrpmd",
        "beta": 10.0,
        "beads": 2,
        "seed": 5,
        "model": {
            "name": "diabatic_python",
            "params": {
                "factory": "custom_tully.py:build",
                "params": {"a": 0.012},
                "trajectory_batch_safe": True,
            },
        },
        "system": {"masses": [2000.0], "positions": [[-3.0, 0.0, 0.0]]},
        "initial": {"kind": "point", "momenta": [[10.0, 0.0, 0.0]], "initial_state": 0},
        "ensemble": {"trajectories": 3, "steps": 4, "sample_stride": 2},
        "dynamics": {"dt": 0.05, "native": False},
    }
    cfg, sys_obj = resolve_nonadiabatic_job(job, base_directory=tmp_path)
    assert cfg["model"]["schema"] == "pyrpmd.diabatic_python_model"
    assert cfg["model"]["natoms"] == 1 and cfg["model"]["nstates"] == 2
    assert "factory_sha256" in cfg["model"]

    out_dir = tmp_path / "run_custom"
    res = run(JobSpec.from_mapping(job, base_directory=tmp_path), output=out_dir)
    assert res["completed"] and res["model"] == "diabatic_python"
    assert len(res["final_populations"]) == 2


def test_cli_split_brain_nonadiabatic_rate_accepts_builtin_models(tmp_path):
    cfg_tully = {
        "task": "nonadiabatic_rate",
        "masses": [1.0],
        "q": [[0.0, 0.0, 0.0]],
        "beta": 4.0,
        "beads": 2,
        "nstates": 2,
        "seed": 3,
        "potential": {
            "provider": "spin_boson",
            "params": {"frequencies": [0.4], "couplings": [0.1], "masses": [1.0], "bias": 0.02, "tunnelling": 0.1},
        },
        "sampling": {"samples": 6, "burn_in": 2, "stride": 1},
        "dynamics": {"dt": 0.05, "steps": 4, "stride": 1, "native": False},
    }
    resolved = resolve_nonadiabatic_rate_config(cfg_tully)
    assert resolved["potential"]["provider"] == "nonadiabatic_model"
    res = run_nonadiabatic_rate(cfg_tully, tmp_path / "rate_sb")
    assert res["task"] == "nonadiabatic_rate"
    assert (tmp_path / "rate_sb" / "population-rate.npz").is_file()

    # Also accepts top-level model={name="tully1"} without explicit nstates
    cfg_top = {
        "task": "nonadiabatic_rate",
        "masses": [2000.0],
        "q": [[0.0, 0.0, 0.0]],
        "beta": 8.0,
        "beads": 2,
        "model": {"name": "tully1"},
    }
    resolved_top = resolve_nonadiabatic_rate_config(cfg_top)
    assert resolved_top["nstates"] == 2
    assert resolved_top["potential"]["provider"] == "nonadiabatic_model"

    # Rejects complex built-in models and adiabatic_python
    cfg_bad = dict(cfg_top)
    cfg_bad["model"] = {
        "name": "lvc",
        "params": {"h0": {"real": [[0.1, 0.0], [0.0, -0.1]], "imag": [[0.0, 0.05], [-0.05, 0.0]]}, "linear": [[[0.0, 0.0], [0.0, 0.0]]]},
    }
    with pytest.raises(ValueError, match="real diabatic"):
        resolve_nonadiabatic_rate_config(cfg_bad)


def test_raw_excited_state_provider_works_directly_in_adiabatic_drivers(tmp_path):
    p_raw = ExcitedStateProvider(AvoidedCrossingBackend(natoms=1), symbols=("X",), nstates=2, scratch_root=tmp_path / "s1")
    p_wrap = AdiabaticPythonPotential(
        ExcitedStateProvider(AvoidedCrossingBackend(natoms=1), symbols=("X",), nstates=2, scratch_root=tmp_path / "s2")
    )
    masses = np.array([2000.0])
    q0 = np.array([[[-1.5, 0.0, 0.0]], [[-1.4, 0.0, 0.0]]])
    p0 = np.array([[[10.0, 0.0, 0.0]], [[10.0, 0.0, 0.0]]])
    nuc = State(q0, p0)

    # QDNRPMDDynamics
    qd_raw = QDNRPMDDynamics(p_raw, masses, 8.0, 2, 0.05, 2, native=False)
    qd_wrap = QDNRPMDDynamics(p_wrap, masses, 8.0, 2, 0.05, 2, native=False)
    s_raw = qd_raw.initialize(nuc, 0, seed=10)
    s_wrap = qd_wrap.initialize(nuc, 0, seed=10)
    for _ in range(5):
        qd_raw.step(s_raw)
        qd_wrap.step(s_wrap)
    np.testing.assert_allclose(s_raw.q, s_wrap.q, atol=1e-13)
    np.testing.assert_allclose(s_raw.mapping_q, s_wrap.mapping_q, atol=1e-13)

    # AdiabaticRPSHDynamics
    sh_raw = AdiabaticRPSHDynamics(p_raw, masses, 8.0, 2, 0.05, 2, native=False, seed=11)
    sh_wrap = AdiabaticRPSHDynamics(p_wrap, masses, 8.0, 2, 0.05, 2, native=False, seed=11)
    ss_raw = sh_raw.initialize(nuc, 0)
    ss_wrap = sh_wrap.initialize(nuc, 0)
    for _ in range(5):
        sh_raw.step(ss_raw)
        sh_wrap.step(ss_wrap)
    np.testing.assert_allclose(ss_raw.q, ss_wrap.q, atol=1e-13)

    # MASHDynamics
    m_raw = MASHDynamics(p_raw, masses, 8.0, 2, 0.05, 2, native=False, seed=12)
    m_wrap = MASHDynamics(p_wrap, masses, 8.0, 2, 0.05, 2, native=False, seed=12)
    sm_raw = m_raw.initialize(nuc, 0, seed=12)
    sm_wrap = m_wrap.initialize(nuc, 0, seed=12)
    for _ in range(5):
        m_raw.step(sm_raw)
        m_wrap.step(sm_wrap)
    np.testing.assert_allclose(sm_raw.q, sm_wrap.q, atol=1e-13)
    p_raw.close()
    p_wrap.close()


# ---------------------------------------------------------------------------
# Verifier #71 targeted regression tests
# ---------------------------------------------------------------------------


def test_verifier_batched_nrpmd_stateful_propagate_no_stale_fsal():
    class _TimeVaryingDiabatic:
        def __init__(self):
            self.calls = 0
            self.metadata = {
                "trajectory_batch_safe": True,
                "batch_independent": True,
                "stateful": True,
            }

        def evaluate(self, q):
            self.calls += 1
            shift = 0.01 * self.calls
            b, natoms, _ = q.shape
            v = np.zeros((b, 2, 2))
            g = np.zeros((b, 2, 2, natoms, 3))
            v[:, 0, 0] = 0.1 * q[:, 0, 0] + shift
            v[:, 1, 1] = -0.1 * q[:, 0, 0] - shift
            v[:, 0, 1] = v[:, 1, 0] = 0.05
            g[:, 0, 0, 0, 0] = 0.1
            g[:, 1, 1, 0, 0] = -0.1
            return DiabaticResult(v, g)

    pot = _TimeVaryingDiabatic()
    masses = np.array([10.0])
    rng = np.random.default_rng(710)
    states = [
        NRPMDState.from_nuclear(
            State(rng.normal(scale=0.1, size=(2, 1, 3)), rng.normal(scale=0.1, size=(2, 1, 3))),
            2, 0, rng,
        )
        for _ in range(3)
    ]
    bd = BatchedNRPMDDynamics(pot, masses, 4.0, 2, 0.02, 2, native=False, fsal=True)
    assert bd.fsal is False
    bs = BatchedNRPMDState.from_states(states)
    bd.propagate(bs, 4)
    # Must evaluate twice per step (no cross-step FSAL reuse on stateful provider!)
    assert pot.calls == 8


def test_verifier_electrode_narrow_local_max_rejected():
    class _NarrowDoubleWell:
        # Local maximum at N=0 surrounded by minima at N = +/- 0.01
        def evaluate(self, q, n):
            e = (n * n - 1e-4) ** 2
            dedn = 4.0 * n * (n * n - 1e-4)
            return ElectronicPESResult(e, np.zeros_like(q), dedn)

    # Symmetric bracket (-0.015, 0.015) lands iteration 1 directly on N=0
    # (a stationary local maximum with minima at +/-0.01 inside old 0.02 rad).
    el = AdiabaticElectrodePotential(
        _NarrowDoubleWell(),
        ElectronReservoir(0.0, 0.0, 0.0, "zero"),
        electron_bounds=(-0.015, 0.015),
    )
    with pytest.raises(PotentialError, match="convex|monotone|increasing"):
        el.solve(np.zeros((1, 1, 3)))


def test_verifier_electronic_friction_propagate_exact_extrema_and_nonfinite_init():
    pytest.importorskip("pyrpmd._native")
    from pyrpmd.electronic_friction import ConstantElectronicFriction
    from pyrpmd.potentials import HarmonicPotential

    pot = HarmonicPotential(k=0.5)
    masses = np.array([10.0])
    gamma = ConstantElectronicFriction(np.diag([0.05, 0.05, 0.05]))
    q0 = np.random.default_rng(711).normal(scale=0.3, size=(4, 1, 3))
    p0 = np.random.default_rng(712).normal(scale=0.3, size=(4, 1, 3))

    ef_nat = ElectronicFrictionDynamics(pot, masses, 5.0, 4, 0.05, friction=gamma, native=True, seed=77)
    ef_py = ElectronicFrictionDynamics(pot, masses, 5.0, 4, 0.05, friction=gamma, native=True, seed=77)
    r_nat = ef_nat.propagate(State(q0.copy(), p0.copy()), 40, sample_interval=20, backend="auto")
    r_py = ef_py.propagate(State(q0.copy(), p0.copy()), 40, sample_interval=20, backend="python")
    assert r_nat.backend == "native" and r_py.backend == "python"
    np.testing.assert_allclose(r_nat.energies, r_py.energies, rtol=1e-12, atol=1e-12)
    assert r_nat.minimum_energy == pytest.approx(r_py.minimum_energy, rel=1e-12, abs=1e-12)
    assert r_nat.maximum_energy == pytest.approx(r_py.maximum_energy, rel=1e-12, abs=1e-12)
    # Decimated frames alone should not hide extrema attained on intermediate steps
    assert r_nat.minimum_energy <= float(np.min(r_nat.energies)) + 1e-15
    assert r_nat.maximum_energy >= float(np.max(r_nat.energies)) - 1e-15


def test_verifier_stateless_guards_wrapped_rpsh_and_thermal_sampler():
    from types import MappingProxyType
    from pyrpmd.nonadiabatic import _is_stateless_diabatic

    tully = TullyModelOne()

    class _StatefulInner:
        def __init__(self, mode="stateful"):
            self.calls = 0
            self.frames = 0
            if mode == "cap_td":
                self.metadata = MappingProxyType({"capabilities": MappingProxyType({"time_dependent": True})})
            else:
                self.metadata = MappingProxyType({mode: True})

        def evaluate(self, q):
            self.calls += 1
            self.frames += len(q)
            return tully.evaluate(q)

    for mode in ("stateful", "time_dependent", "history_dependent", "cap_td"):
        inner = _StatefulInner(mode)
        wrapped = DiabaticPythonPotential(inner)
        assert _is_stateless_diabatic(wrapped) is False

    # RPSHDynamics must NOT batch substeps or FSAL-cache a stateful provider
    st_pot = _StatefulInner("stateful")
    d_sh = RPSHDynamics(st_pot, [2000.0], 10.0, 4, 0.1, 2, native=False, electronic_substeps=4, seed=1)
    nuc = State(np.full((4, 1, 3), -2.5), np.full((4, 1, 3), 15.0))
    s_sh = d_sh.initialize(nuc, active_surface=0)
    st_pot.calls = 0
    d_sh.step(s_sh)
    # Unbatched: bead0 + bead1 + u0 + 4 substeps >= 6 calls (vs 1 batched call)
    assert st_pot.calls >= 6

    # ThermalNRPMDSampler must evaluate full P beads (not 1-bead partial) on stateful provider
    st_pot2 = _StatefulInner("history_dependent")
    samp = ThermalNRPMDSampler(st_pot2, [2000.0], 10.0, np.zeros((4, 1, 3)), 2, seed=2)
    st_pot2.calls = 0
    st_pot2.frames = 0
    samp.sweep()
    # 1 centroid move (4 frames) + 4 nuclear bead moves (4*4 = 16 frames) = 20 frames (not 8)
    assert st_pot2.frames == 20


def test_verifier_mash_invalid_state_yoshida_fallback_and_magnus4():
    tully = TullyModelOne()
    masses = np.array([2000.0])
    q0 = np.repeat(np.array([[[-4.0, 0.0, 0.0]]]), 2, axis=0)
    p0 = np.repeat(np.array([[[15.0, 0.0, 0.0]]]), 2, axis=0)
    nuc = State(q0, p0)

    # (a) Invalid non-State input after cached step raises ValueError, NOT AttributeError
    for cls, nb in ((RPMASHDynamics, 2), (RPMASHBADynamics, 2), (MultistateMASHDynamics, 1)):
        dyn = cls(tully, masses, 10.0, nb, 0.1, 2, native=False, seed=3)
        st = dyn.initialize(State(q0[:nb], p0[:nb]), 0, rng=np.random.default_rng(3))
        dyn.step(st)
        with pytest.raises(ValueError):
            dyn.step(None)
        with pytest.raises(ValueError):
            dyn.step("not-a-state")

    # (b) Out-of-interval PotentialError in Yoshida overshoot falls back cleanly to DOP853
    class _DomainLimited:
        def __init__(self, x_max):
            self.x_max = x_max
            self.metadata = {"batch_independent": True}

        def evaluate(self, q):
            if np.any(q[:, 0, 0] > self.x_max):
                raise PotentialError("out of domain")
            return tully.evaluate(q)

    # At x0=-2.0, p=20, m=2000, dt=0.2 -> x(dt)=-1.998; Yoshida w1*dt reaches -1.997298
    limited = _DomainLimited(x_max=-1.9975)
    for cls, nb in ((RPMASHDynamics, 2), (RPMASHBADynamics, 2), (MultistateMASHDynamics, 1)):
        dyn = cls(limited, masses, 10.0, nb, 0.2, 2, native=False, seed=4)
        q_lim = np.full((nb, 1, 3), -2.0)
        q_lim[:, 0, 1:] = 0.0
        p_lim = np.full((nb, 1, 3), 20.0)
        p_lim[:, 0, 1:] = 0.0
        st = dyn.initialize(State(q_lim, p_lim), 0, rng=np.random.default_rng(4))
        dyn.step(st)
        assert st.step == 1 and float(np.max(st.q[:, 0, 0])) < -1.9975

    # (c) BA-RP-MASH Yoshida + 4th-order Magnus matches DOP853 tightly with nonzero forces
    d_fast = RPMASHBADynamics(tully, masses, 10.0, 4, 0.2, 2, native=False, seed=5)
    d_ref = RPMASHBADynamics(tully, masses, 10.0, 4, 0.2, 2, native=False, max_step=0.01, seed=5)
    q_ba = np.full((4, 1, 3), -2.0)
    q_ba[:, 0, 1:] = 0.0
    p_ba = np.full((4, 1, 3), 20.0)
    p_ba[:, 0, 1:] = 0.0
    s_fast = d_fast.initialize(State(q_ba.copy(), p_ba.copy()), 0, rng=np.random.default_rng(5))
    s_ref = s_fast.copy()
    for _ in range(10):
        d_fast.step(s_fast)
        d_ref.step(s_ref)
    np.testing.assert_allclose(s_fast.q, s_ref.q, atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(s_fast.p, s_ref.p, atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(s_fast.spin, s_ref.spin, atol=1e-8, rtol=1e-8)


def test_verifier_rate_options_validation_and_registry_dimension_mismatch(tmp_path):
    from pyrpmd.input import InputError

    # Unbatched single-frame [N,3] factory with batched=False in nonadiabatic_rate
    mod_file = tmp_path / "single_frame_rate.py"
    mod_file.write_text(
        "import numpy as np\n"
        "def build():\n"
        "    def fn(q_single):\n"
        "        assert q_single.ndim == 2\n"
        "        x = float(q_single[0, 0])\n"
        "        v = np.array([[0.2*x*x + 0.05*x, 0.08], [0.08, 0.2*x*x - 0.05*x]])\n"
        "        g = np.zeros((2, 2, 1, 3))\n"
        "        g[0, 0, 0, :] = 0.4 * q_single[0]; g[0, 0, 0, 0] += 0.05\n"
        "        g[1, 1, 0, :] = 0.4 * q_single[0]; g[1, 1, 0, 0] -= 0.05\n"
        "        return v, g\n"
        "    return fn\n"
    )
    base_rate = {
        "task": "nonadiabatic_rate",
        "masses": [1.0],
        "q": [[0.0, 0.0, 0.0]],
        "beta": 4.0,
        "beads": 2,
        "nstates": 2,
        "seed": 1,
        "potential": {
            "provider": "diabatic_python",
            "factory": str(mod_file) + ":build",
            "batched": False,
            "trajectory_batch_safe": True,
        },
        "sampling": {"samples": 4, "burn_in": 1, "stride": 1},
        "dynamics": {"dt": 0.05, "steps": 2, "stride": 1, "native": False},
    }
    res = run_nonadiabatic_rate(base_rate, tmp_path / "rate_unbatched")
    assert res["task"] == "nonadiabatic_rate"

    # Rejects invalid batched / trajectory_batch_safe
    bad1 = {**base_rate, "potential": {**base_rate["potential"], "batched": 2}}
    with pytest.raises(ValueError, match="batched"):
        resolve_nonadiabatic_rate_config(bad1)
    bad2 = {**base_rate, "potential": {**base_rate["potential"], "trajectory_batch_safe": "yes"}}
    with pytest.raises(ValueError, match="trajectory_batch_safe"):
        resolve_nonadiabatic_rate_config(bad2)

    # nonadiabatic_registry rejects natoms / nstates mismatch against built model
    tully_file = tmp_path / "tully_fac.py"
    tully_file.write_text(
        "from pyrpmd.potentials.nonadiabatic_models import TullyModelOne\n"
        "def build():\n"
        "    return TullyModelOne()\n"
    )
    job_bad_natoms = {
        "task": "nonadiabatic",
        "method": "nrpmd",
        "beta": 8.0,
        "model": {"name": "diabatic_python", "factory": str(tully_file) + ":build", "natoms": 2},
        "system": {"masses": [2000.0, 2000.0]},
        "ensemble": {"steps": 0},
        "native": False,
    }
    with pytest.raises(InputError, match="natoms disagrees"):
        resolve_nonadiabatic_job(job_bad_natoms)
    job_bad_nstates = {
        "task": "nonadiabatic",
        "method": "nrpmd",
        "beta": 8.0,
        "model": {"name": "diabatic_python", "factory": str(tully_file) + ":build", "nstates": 3},
        "system": {"masses": [2000.0]},
        "ensemble": {"steps": 0},
        "native": False,
    }
    with pytest.raises(InputError, match="nstates disagrees"):
        resolve_nonadiabatic_job(job_bad_nstates)


class _ThreadSafeConvex:
    metadata = {"thread_safety": "reentrant"}

    def evaluate(self, q, n):
        x = q[:, 0, 0]
        dn = n - 0.4 * x
        return ElectronicPESResult(
            0.5 * np.sum(q * q, axis=(1, 2)) + 0.5 * dn**2 + 0.05 * dn**4,
            -q,
            dn + 0.2 * dn**3,
        )


def test_review_nrpmd_torch_scalar_mash_markovian_and_electrode_threads(tmp_path):
    import concurrent.futures
    import pickle

    # 1. NRPMDDynamics scalar loop with electronic_backend="torch" (2-tuple unpack regression)
    torch = pytest.importorskip("torch")
    model = _make_lvc(nstates=3, complex_coupling=True, seed=91)
    masses = np.array([5.0])
    q0 = np.random.default_rng(92).normal(scale=0.1, size=(3, 1, 3))
    p0 = np.random.default_rng(93).normal(scale=0.2, size=(3, 1, 3))
    s_np = NRPMDState.from_nuclear(State(q0, p0), 3, 0, np.random.default_rng(94))
    s_th = s_np.copy()
    d_np = NRPMDDynamics(model, masses, 4.0, 3, 0.02, 3, native=False, electronic_backend="numpy")
    d_th = NRPMDDynamics(
        model, masses, 4.0, 3, 0.02, 3, native=False,
        electronic_backend="torch", electronic_device="cpu",
    )
    for _ in range(5):
        d_np.step(s_np)
        d_th.step(s_th)
    np.testing.assert_allclose(s_th.q, s_np.q, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(s_th.mapping_q, s_np.mapping_q, atol=1e-12, rtol=1e-12)

    # 2. MASH drivers are strictly Markovian across interleaved states
    tully = TullyModelOne()
    q_a = np.full((2, 1, 3), -2.2)
    q_a[:, 0, 1:] = 0.0
    p_a = np.full((2, 1, 3), 18.0)
    p_a[:, 0, 1:] = 0.0
    q_b = np.full((2, 1, 3), -0.1)
    q_b[:, 0, 1:] = 0.0
    p_b = np.full((2, 1, 3), 8.0)
    p_b[:, 0, 1:] = 0.0
    for cls, nb in ((RPMASHDynamics, 2), (RPMASHBADynamics, 2), (MultistateMASHDynamics, 1)):
        d_shared = cls(tully, [2000.0], 10.0, nb, 0.1, 2, native=False, seed=1)
        d_solo = cls(tully, [2000.0], 10.0, nb, 0.1, 2, native=False, seed=1)
        sa1 = d_shared.initialize(State(q_a[:nb].copy(), p_a[:nb].copy()), 0, rng=np.random.default_rng(10))
        sa2 = sa1.copy()
        sb = d_shared.initialize(State(q_b[:nb].copy(), p_b[:nb].copy()), 0, rng=np.random.default_rng(11))
        for _ in range(4):
            d_shared.step(sa1)
            d_shared.step(sb)
            d_solo.step(sa2)
        np.testing.assert_array_equal(sa1.q, sa2.q)
        np.testing.assert_array_equal(sa1.p, sa2.p)

    # 3. AdiabaticElectrodePotential pickle + multithreaded solve() safety
    bath = ElectronReservoir(0.15, 0.0, 0.05, "ref")
    el = pickle.loads(pickle.dumps(AdiabaticElectrodePotential(_ThreadSafeConvex(), bath, electron_bounds=(-5.0, 5.0))))

    def _worker(tid):
        rng_t = np.random.default_rng(500 + tid)
        nframes = 2 + (tid % 3)
        q_t = rng_t.normal(scale=0.3, size=(nframes, 1, 3))
        for step in range(8):
            res = el.solve(q_t + 1e-3 * step)
            np.testing.assert_allclose(res.chemical_potentials_au, bath.chemical_potential_au, atol=1e-9)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_worker, range(8)))
