"""Regression tests for P0/P1 CPU, native, batched, OPES and REMD performance fixes."""

from __future__ import annotations

import copy
import ctypes
import math
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from pyrpmd.batched import BatchedDynamics, BatchedState
from pyrpmd.bias import UmbrellaBias
from pyrpmd.cv import CVStack, Cartesian
from pyrpmd.dynamics import Dynamics, State, native_capabilities
from pyrpmd.engine import ForceSplitting
from pyrpmd.opes import OPESBias
from pyrpmd.potentials import CABIPotential, FreePotential, HarmonicPotential, PESResult
from pyrpmd.potentials.contraction import SplitPotential
from pyrpmd.replica_exchange import ReplicaExchange, reduced_configurational_energy
from pyrpmd.sampling_block import propagate_sampling_block


requires_native = pytest.mark.skipif(
    not native_capabilities()["available"], reason="native build required"
)


class CountedPythonHarmonic:
    """Pure-Python PES without native_binding, counting every evaluate() call."""

    metadata = {"trajectory_batch_safe": True}

    def __init__(self, k=0.4):
        self.k = float(k)
        self.calls = 0
        self.frames = 0
        self.fail_at = None

    def evaluate(self, q):
        self.calls += 1
        self.frames += len(q)
        if self.fail_at is not None and self.calls == self.fail_at:
            raise RuntimeError("injected Python PES failure")
        energy = 0.5 * self.k * np.sum(q * q, axis=(1, 2))
        forces = -self.k * q
        return PESResult(energy, forces)


def _initial_state(beads=8, atoms=2, seed=19):
    rng = np.random.default_rng(seed)
    return State(
        rng.normal(scale=0.2, size=(beads, atoms, 3)),
        rng.normal(scale=0.3, size=(beads, atoms, 3)),
        step=2,
        time=0.1,
    )


# ---------------------------------------------------------------------------
# Deliverable 1: propagate_sampling_block (~1.0x PES/step, native & Python)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("thermostat,extra", [
    ("pile-l", {}),
    ("trpmd", {"friction_scale": 0.5}),
])
@pytest.mark.parametrize("beads", [8, 12])
@pytest.mark.parametrize("record_energy,record_step_energies,check_energy", [
    (True, False, False),
    (True, True, True),
    (False, False, False),
])
def test_sampling_block_python_pes_fsal_call_count_and_exact_parity(
    thermostat, extra, beads, record_energy, record_step_energies, check_energy
):
    steps = 32
    pes = CountedPythonHarmonic(0.35)
    ref_pes = CountedPythonHarmonic(0.35)
    bias = UmbrellaBias(Cartesian(0, 0), [0.1], [[1.3]])
    actual = _initial_state(beads=beads, atoms=2, seed=41)
    expected = actual.copy()
    dyn = Dynamics(pes, [1.0, 2.0], 3.0, beads, 0.01, native=False, seed=101)
    ref = Dynamics(ref_pes, [1.0, 2.0], 3.0, beads, 0.01, native=False, seed=101)
    mask = np.zeros(steps, dtype=np.uint8)
    mask[::2] = 1

    result = propagate_sampling_block(
        dyn, actual, steps, thermostat=thermostat, bias=bias, cv=Cartesian(0, 0),
        observe=mask, record_energy=record_energy,
        record_step_energies=record_step_energies, check_energy=check_energy,
        **extra,
    )
    ref_step_energies = []
    for _ in range(steps):
        if thermostat == "trpmd":
            ref.trpmd_step(expected, bias, **extra)
        else:
            ref.sample_step(expected, bias)
        ref_step_energies.append(ref.energy(expected, bias))

    assert result.backend == "python"
    assert result.completed == steps
    # Exact FSAL: L+1 calls for L steps (<= 1.05x/step), regardless of energy flags.
    assert pes.calls == steps + 1
    assert pes.calls / steps <= 1.05
    np.testing.assert_array_equal(actual.q, expected.q)
    np.testing.assert_array_equal(actual.p, expected.p)
    assert dyn.rng.bit_generator.state == ref.rng.bit_generator.state
    if record_step_energies:
        np.testing.assert_array_equal(result.step_energies, ref_step_energies)
    if record_energy:
        np.testing.assert_array_equal(result.energies, np.asarray(ref_step_energies)[mask.astype(bool)])
    else:
        assert np.isnan(result.energies).all()


def test_sampling_block_python_reuse_forces_false_and_stateful_fallback():
    steps = 10
    pes = CountedPythonHarmonic(0.4)
    dyn = Dynamics(pes, [1.0], 2.5, 4, 0.01, native=False, seed=7)
    propagate_sampling_block(dyn, _initial_state(4, 1), steps, record_energy=True, reuse_forces=False)
    # reuse_forces=False keeps 2 force evaluations/step without a 3rd energy() call.
    assert pes.calls == 2 * steps

    stateful_pes = CountedPythonHarmonic(0.4)
    stateful_pes.metadata = {"stateful": True}
    dyn_stateful = Dynamics(stateful_pes, [1.0], 2.5, 4, 0.01, native=False, seed=7)
    propagate_sampling_block(dyn_stateful, _initial_state(4, 1), steps, record_energy=True)
    # Stateful PES retains reference schedule (2 force calls + 1 energy call per step).
    assert stateful_pes.calls == 3 * steps


def test_sampling_block_python_fsal_rollback_on_failure():
    pes = CountedPythonHarmonic(0.4)
    pes.fail_at = 5  # initial + 3 completed steps + fail at step 4 endpoint
    actual = _initial_state(beads=4, atoms=2, seed=55)
    expected = actual.copy()
    dyn = Dynamics(pes, [1.0, 2.0], 3.0, 4, 0.01, native=False, seed=88)
    ref = Dynamics(CountedPythonHarmonic(0.4), [1.0, 2.0], 3.0, 4, 0.01, native=False, seed=88)
    result = propagate_sampling_block(
        dyn, actual, 8, record_energy=True, record_step_energies=True, raise_on_error=False
    )
    for _ in range(3):
        ref.sample_step(expected)
    assert result.completed == 3
    assert "injected Python PES failure" in result.error
    np.testing.assert_array_equal(actual.q, expected.q)
    np.testing.assert_array_equal(actual.p, expected.p)
    assert (actual.step, actual.time) == (expected.step, expected.time)
    assert dyn.rng.bit_generator.state == ref.rng.bit_generator.state


@requires_native
def test_sampling_block_native_builtin_zero_python_energy_calls(monkeypatch):
    import pyrpmd.dynamics as dynamics_mod

    steps = 64
    pot = HarmonicPotential(0.4)
    python_eval_calls = 0
    original_eval_checked = dynamics_mod.evaluate_checked

    def spy_eval_checked(potential, q):
        nonlocal python_eval_calls
        python_eval_calls += 1
        return original_eval_checked(potential, q)

    actual = _initial_state(beads=8, atoms=4, seed=77)
    expected = actual.copy()
    dyn = Dynamics(pot, [1.0, 1.5, 2.0, 2.5], 3.0, 8, 0.01, native=True, seed=303)
    ref = Dynamics(HarmonicPotential(0.4), [1.0, 1.5, 2.0, 2.5], 3.0, 8, 0.01, native=True, seed=303)
    bias = UmbrellaBias(Cartesian(0, 0), [0.05], [[1.2]])

    with monkeypatch.context() as patch:
        patch.setattr(dynamics_mod, "evaluate_checked", spy_eval_checked)
        result = propagate_sampling_block(
            dyn, actual, steps, bias=bias, cv=Cartesian(0, 0),
            record_energy=True, record_step_energies=True, check_energy=True,
        )
    assert result.backend == "native"
    assert result.completed == steps
    # Zero Python evaluate_checked() calls (no Dynamics.energy() PES recomputation!)
    assert python_eval_calls == 0

    ref_energies = []
    for _ in range(steps):
        ref.sample_step(expected, bias)
        ref_energies.append(ref.energy(expected, bias))
    np.testing.assert_array_equal(actual.q, expected.q)
    np.testing.assert_array_equal(actual.p, expected.p)
    assert dyn.rng.bit_generator.state == ref.rng.bit_generator.state
    np.testing.assert_allclose(result.energies, ref_energies, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(result.step_energies, ref_energies, rtol=1e-13, atol=1e-13)

    # Also verify sparse observe with record_energy=True, record_step_energies=False
    # (uses compact energy_rows == rows buffer with zero Python PES calls).
    sparse_mask = np.zeros(steps, dtype=np.uint8)
    sparse_mask[::8] = 1
    actual2 = _initial_state(beads=8, atoms=4, seed=77)
    dyn2 = Dynamics(HarmonicPotential(0.4), [1.0, 1.5, 2.0, 2.5], 3.0, 8, 0.01, native=True, seed=303)
    python_eval_calls = 0
    with monkeypatch.context() as patch:
        patch.setattr(dynamics_mod, "evaluate_checked", spy_eval_checked)
        res2 = propagate_sampling_block(
            dyn2, actual2, steps, bias=bias, cv=Cartesian(0, 0),
            observe=sparse_mask, record_energy=True, record_step_energies=False,
        )
    assert res2.backend == "native"
    assert res2.completed == steps
    assert python_eval_calls == 0
    np.testing.assert_array_equal(res2.energies, result.energies[sparse_mask.astype(bool)])


@requires_native
def test_sampling_block_native_cabi_exact_call_count(tmp_path):
    compiler = shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        pytest.skip("C compiler required for audited C ABI test")
    root = Path(__file__).resolve().parents[1]
    source = (root / "native/examples/harmonic_pes.c").read_text()
    source = source.replace(
        "#include <stdio.h>",
        "#include <stdio.h>\nstatic int audit_calls=0;\n"
        "void audit_reset(void){audit_calls=0;}\n"
        "int audit_get_calls(void){return audit_calls;}\n",
    )
    marker = "pyrpmd_rc_v1 pyrpmd_pes_evaluate_v1"
    opening = source.index("{", source.index(marker)) + 1
    source = source[:opening] + "\n ++audit_calls;\n" + source[opening:]
    cfile, sofile = tmp_path / "harmonic.c", tmp_path / "harmonic.so"
    cfile.write_text(source)
    subprocess.run(
        [compiler, "-shared", "-fPIC", "-O2", "-std=c11",
         "-I", str(root / "native/include"), str(cfile), "-o", str(sofile)],
        check=True, capture_output=True,
    )
    controls = ctypes.CDLL(str(sofile))
    controls.audit_reset.restype = None
    controls.audit_get_calls.restype = ctypes.c_int
    provider = CABIPotential(sofile)
    try:
        steps = 64
        dyn = Dynamics(provider, [1.0], 3.0, 8, 0.01, native=True, seed=19)
        controls.audit_reset()
        result = propagate_sampling_block(
            dyn, _initial_state(8, 1, seed=11), steps,
            record_energy=True, record_step_energies=True, check_energy=True,
        )
        assert result.backend == "native"
        assert result.completed == steps
        assert controls.audit_get_calls() == steps + 1
        assert controls.audit_get_calls() / steps <= 1.05
    finally:
        provider.close()


# ---------------------------------------------------------------------------
# Deliverable 2: Composed BatchedDynamics (no ThreadPool/Dynamics rebuild, ~1x PES)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["pile-l", "andersen", "nhc", "svr", "gle"])
@pytest.mark.parametrize("split", [False, True])
def test_composed_batched_dynamics_fsal_and_zero_threadpool_rebuild(monkeypatch, mode, split):
    pytest.importorskip("pyrpmd._thermal")
    import pyrpmd.trajectory_batch as trajectory_batch

    def forbidden_pool(*args, **kwargs):
        raise AssertionError("composed BatchedDynamics must not recreate ThreadPoolExecutor per step")

    monkeypatch.setattr(trajectory_batch, "ThreadPoolExecutor", forbidden_pool)

    K, P, N, steps = 4, 4, 2, 16
    rng = np.random.default_rng(123)
    q = rng.normal(scale=0.15, size=(K, P, N, 3))
    p = rng.normal(scale=0.2, size=(K, P, N, 3))
    initial = BatchedState(q, p)
    actual = initial.copy()

    if mode == "nhc":
        thermo = {"mode": "nhc", "tau": 0.4, "chain_length": 3, "substeps": 2}
    elif mode == "gle":
        thermo = {"mode": "gle", "gle": {"A": [[1.0, 2.0], [-2.0, 1.0]], "C": np.eye(2).tolist()}}
    else:
        thermo = mode

    if split:
        fast_pes = CountedPythonHarmonic(0.3)
        slow_pes = CountedPythonHarmonic(0.1)
        potential = SplitPotential(fast_pes, slow_pes, P, 2)
        kwargs = {"force_splitting": ForceSplitting(3)}
    else:
        pes = CountedPythonHarmonic(0.4)
        potential = pes
        kwargs = {}

    batch = BatchedDynamics(
        potential, [1.5, 2.5], 2.5, P, 0.01,
        native=False, integrator="normal-mode-bab", thermostat=thermo, seed=77, **kwargs,
    )
    result = batch.propagate_block(actual, steps)
    assert result.success
    if split:
        assert fast_pes.calls == 3 * steps + 1
        assert slow_pes.calls == steps + 1
    else:
        assert pes.calls == steps + 1
        assert result.pes_calls == steps + 1
        assert result.pes_calls / steps <= 1.07

    # Exact parity against independent scalar Dynamics engines.
    for lane, reference in enumerate(initial.to_states()):
        ref_pot = (SplitPotential(HarmonicPotential(0.3), HarmonicPotential(0.1), P, 2)
                   if split else HarmonicPotential(0.4))
        dyn = Dynamics(
            ref_pot, [1.5, 2.5], 2.5, P, 0.01, native=False,
            integrator="normal-mode-bab", loop_backend="python",
            thermostat=thermo, seed=np.random.SeedSequence([77, lane]), **kwargs,
        )
        for _ in range(steps):
            dyn.step(reference)
        np.testing.assert_allclose(actual.q[lane], reference.q, atol=2e-13, rtol=1e-13)
        np.testing.assert_allclose(actual.p[lane], reference.p, atol=2e-13, rtol=1e-13)
        assert result.energies[-1, lane] == pytest.approx(dyn.energy(reference), abs=2e-12)


def test_composed_batched_dynamics_persistent_engines_and_failure_rollback():
    pytest.importorskip("pyrpmd._thermal")
    pes = CountedPythonHarmonic(0.4)
    rng = np.random.default_rng(909)
    q = rng.normal(scale=0.1, size=(3, 4, 2, 3))
    p = rng.normal(scale=0.1, size=(3, 4, 2, 3))
    state = BatchedState(q, p)
    batch = BatchedDynamics(pes, [1.0, 2.0], 2.0, 4, 0.01, native=False, thermostat="pile-l", seed=11)
    batch.propagate_block(state, 5)
    engines_after_first = {k: id(v) for k, v in batch._lane_engines.items()}
    assert len(engines_after_first) == 3

    saved_state = state.copy()
    saved_ops = copy.deepcopy(batch.operator_state_dict())

    def stop_fail_lane1(lane, snap):
        if lane == 1 and snap.step == 7:
            raise RuntimeError("injected lane-1 stop failure")
        return False

    result = batch.propagate_block(state, 5, stop=stop_fail_lane1, raise_on_error=False)
    # Persistent lane engines reused without recreating Dynamics!
    assert {k: id(v) for k, v in batch._lane_engines.items()} == engines_after_first
    assert result.completed.tolist() == [5, 1, 5]
    assert result.failed.tolist() == [False, True, False]

    # Verify lane 1 rolled back cleanly to step 6 (1 committed step after saved_state).
    replay = BatchedDynamics(CountedPythonHarmonic(0.4), [1.0, 2.0], 2.0, 4, 0.01,
                             native=False, thermostat="pile-l", seed=11)
    replay.load_operator_state_dict(saved_ops)
    replay_state = saved_state.copy()
    replay.propagate_block(replay_state, 1, active=np.array([False, True, False]))
    np.testing.assert_array_equal(state.q[1], replay_state.q[1])
    np.testing.assert_array_equal(state.p[1], replay_state.p[1])
    assert batch.operator_state_dict()["lanes"]["1"] == replay.operator_state_dict()["lanes"]["1"]


# ---------------------------------------------------------------------------
# Deliverable 3: NativeEnsemble middle_npt & NPT barostat checks
# ---------------------------------------------------------------------------


def test_native_middle_npt_skips_zero_dilation_refresh_and_matches_bzp():
    pytest.importorskip("pyrpmd._thermal")
    from pyrpmd.native_ensemble import NativeEnsemble

    # When cell_p == 0 and pressure exactly cancels ideal-gas/zero virial with
    # gamma=0 and zero momenta, x == 0 leaves (q, cell) unchanged, skipping both
    # redundant post-dilation refreshes (1 PES/step instead of 3!).
    beads, atoms, beta = 4, 2, 2.0
    cell = np.eye(3) * 2.0
    # Use exact volume 2.0**3 (np.linalg.det introduces ~2e-15 LU roundoff).
    vol = 8.0
    # piston_kick force = 0 - 3*P*pressure*vol + 3*P/beta = 0 => pressure = 1/(beta*vol).
    balanced_pressure = 1.0 / (beta * vol)
    zero_engine = NativeEnsemble(
        np.zeros((beads, atoms, 3)), [1.0, 2.0], beta, 0.01,
        p=np.zeros((beads, atoms, 3)), cell=cell,
        thermostat={"mode": "pile-l", "gamma_centroid": 0.0, "pile_scale": 0.0},
        barostat={"mode": "bzp", "pressure": balanced_pressure, "tau": 1.0, "gamma": 0.0},
        integrator="normal-mode-bab", sampling_integrator="bcocb",
        potential={"kind": "free"}, seed=1,
    )
    out = zero_engine.run(16)
    # 1 initial + 16 mid-step refreshes (both zero-x post-dilation refreshes skipped!).
    assert out["force_evaluations"] == 17

    # Default coupled-kick BZP remains strictly 1 PES/step (64 + 1 = 65).
    default_bzp = NativeEnsemble(
        np.full((4, 4, 3), 0.1), np.ones(4), 2.0, 0.01,
        cell=np.eye(3) * 3.0, thermostat="pile-l",
        barostat={"mode": "bzp", "pressure": 0.1, "tau": 1.5, "gamma": 1.0},
        potential={"kind": "periodic_cosine", "heights": [0.1, 0.2, 0.3]}, seed=7,
    )
    out_default = default_bzp.run(64)
    assert out_default["force_evaluations"] == 65


# ---------------------------------------------------------------------------
# Deliverable 4A: Vectorized OPESBias adaptive_sigma=True
# ---------------------------------------------------------------------------


def _scalar_reference_kernel(bias, values, centers, sigmas, *, gradient=False):
    logs = np.empty(values.shape[:-1] + (len(centers),))
    scores = np.empty(logs.shape + (bias.cv.dimension,)) if gradient else None
    for idx, (center, width) in enumerate(zip(centers, sigmas)):
        local, deriv = bias._fixed_kernel(values, center[None], gradient=gradient, sigma=width)
        logs[..., idx] = local[..., 0]
        if gradient:
            scores[..., idx, :] = deriv[..., 0, :]
    return logs, scores


@pytest.mark.parametrize("periods", [(None,), (None, None), (2 * np.pi,), (2 * np.pi, None), (2 * np.pi, 3.0)])
def test_opes_adaptive_sigma_vectorized_matches_scalar_reference_all_regimes(periods):
    dim = len(periods)
    cvs = [Cartesian(0, axis) for axis in range(dim)]
    for cv, period in zip(cvs, periods):
        cv.periods = (period,)
    stack = CVStack(cvs) if dim > 1 else cvs[0]
    bias = OPESBias(
        stack, [0.5] * dim, 2.0, barrier=3.0, bias_factor=5.0,
        adaptive_sigma=True, sigma_min=[0.01] * dim,
    )
    rng = np.random.default_rng(4242 + dim)
    n_kernels = 45
    centers = rng.uniform(-3.0, 3.0, size=(n_kernels, dim))
    # Explicitly span all 3 periodic regimes: ratio >= 2, 0.2 <= ratio < 2, ratio < 0.2.
    sigmas = np.empty((n_kernels, dim))
    for j, period in enumerate(periods):
        scale = 1.0 if period is None else period
        sigmas[:15, j] = rng.uniform(2.1 * scale, 4.0 * scale, size=15)
        sigmas[15:30, j] = rng.uniform(0.21 * scale, 1.9 * scale, size=15)
        sigmas[30:, j] = rng.uniform(0.02 * scale, 0.19 * scale, size=15)

    # Test both 1D (single point) and 2D (batch of points) values, with/without gradient.
    for values in (rng.uniform(-4.0, 4.0, size=(dim,)), rng.uniform(-4.0, 4.0, size=(17, dim))):
        for grad in (False, True):
            got_logs, got_scores = bias._kernel(values, centers, gradient=grad, sigmas=sigmas)
            ref_logs, ref_scores = _scalar_reference_kernel(bias, values, centers, sigmas, gradient=grad)
            np.testing.assert_allclose(got_logs, ref_logs, rtol=1e-14, atol=1e-14)
            if grad:
                np.testing.assert_allclose(got_scores, ref_scores, rtol=1e-13, atol=1e-13)
            else:
                assert got_scores is None


def test_opes_adaptive_sigma_empty_and_200_kernel_workflow():
    bias = OPESBias(Cartesian(0), [0.4], 2.0, barrier=2.5, adaptive_sigma=True, sigma_min=[0.02])
    empty_logs, empty_scores = bias._kernel(np.array([0.0]), np.empty((0, 1)), gradient=True, sigmas=np.empty((0, 1)))
    assert empty_logs.shape == (0,) and empty_scores.shape == (0, 1)

    rng = np.random.default_rng(7)
    for step in range(1, 201):
        bias.update([float(rng.normal(scale=0.6))], step=step, time=step * 0.05)
    e, g = bias.physical_energy_gradient(np.linspace(-2.0, 2.0, 25)[:, None])
    assert np.isfinite(e).all() and np.isfinite(g).all()
    restored = OPESBias(
        Cartesian(0), [0.4], 2.0, barrier=2.5, adaptive_sigma=True,
        sigma_min=[0.02], state=bias.state_dict(),
    )
    assert restored.state_dict() == bias.state_dict()


# ---------------------------------------------------------------------------
# Deliverable 4B: ReplicaExchange cached swap energies & invalidation
# ---------------------------------------------------------------------------


def test_replica_exchange_caches_energies_for_tremd_and_hremd():
    # Temperature REMD: shared potential -> 0 swap PES calls after advance()!
    shared_pes = CountedPythonHarmonic(0.5)
    betas = [1.5, 2.5, 4.0, 6.0]
    dyns = [Dynamics(shared_pes, [1.0, 2.0], b, 4, 0.01, native=False, seed=10 + i)
            for i, b in enumerate(betas)]
    states = [_initial_state(4, 2, seed=20 + i) for i in range(len(betas))]
    rex = ReplicaExchange(dyns, states, seed=99)

    steps = 10
    rex.advance(steps)
    # Each replica does FSAL steps+1 = 11 MD calls; swap sweep adds 0 PES calls!
    assert shared_pes.calls == len(betas) * (steps + 1)

    calls_before_exchange = shared_pes.calls
    rex.exchange()
    assert shared_pes.calls == calls_before_exchange

    # Hamiltonian REMD: distinct potentials -> only 2 cross-evaluations per pair (not 4)!
    p0, p1 = CountedPythonHarmonic(0.3), CountedPythonHarmonic(1.1)
    h_dyns = [Dynamics(p0, [1.0], 2.0, 4, 0.01, native=False, seed=1),
              Dynamics(p1, [1.0], 2.0, 4, 0.01, native=False, seed=2)]
    h_states = [_initial_state(4, 1, seed=3), _initial_state(4, 1, seed=4)]
    h_rex = ReplicaExchange(h_dyns, h_states, seed=5)
    h_rex.advance(8)
    # 9 MD calls each + 1 cross call each (NOT 2 extra per slot!).
    assert p0.calls == 10
    assert p1.calls == 10
    # Verify exact match with uncached reduced_configurational_energy.
    expected = (
        reduced_configurational_energy(h_dyns[0], h_rex.states[0].q)
        + reduced_configurational_energy(h_dyns[1], h_rex.states[1].q)
        - reduced_configurational_energy(h_dyns[0], h_rex.states[1].q)
        - reduced_configurational_energy(h_dyns[1], h_rex.states[0].q)
    )
    assert h_rex.log_acceptance_ratio(0, 1) == pytest.approx(expected, abs=1e-14)


def test_replica_exchange_cache_invalidates_on_mutations_and_swaps():
    pes = CountedPythonHarmonic(0.6)
    dyns = [Dynamics(pes, [1.5], 2.0, 4, 0.01, native=False, seed=1),
            Dynamics(pes, [1.5], 5.0, 4, 0.01, native=False, seed=2)]
    states = [_initial_state(4, 1, seed=11), _initial_state(4, 1, seed=12)]
    rex = ReplicaExchange(dyns, states, seed=3)

    def ref_ratio():
        return (
            reduced_configurational_energy(dyns[0], rex.states[0].q)
            + reduced_configurational_energy(dyns[1], rex.states[1].q)
            - reduced_configurational_energy(dyns[0], rex.states[1].q)
            - reduced_configurational_energy(dyns[1], rex.states[0].q)
        )

    # Initial ratio populates cache (only 2 calls, not 4!).
    r0 = rex.log_acceptance_ratio(0, 1)
    assert pes.calls == 2
    assert r0 == pytest.approx(ref_ratio(), abs=1e-14)

    # Coordinate mutation invalidates cache.
    rex.states[0].q += 0.3
    r1 = rex.log_acceptance_ratio(0, 1)
    assert r1 == pytest.approx(ref_ratio(), abs=1e-14)
    assert r1 != pytest.approx(r0)

    # State list reversal invalidates cache.
    rex.states.reverse()
    assert rex.log_acceptance_ratio(0, 1) == pytest.approx(-r1, abs=1e-14)

    # Immutable beta mutation is rejected before using any cached energy.
    dyns[1].beta = 7.5
    with pytest.raises(ValueError, match="immutable"):
        rex.log_acceptance_ratio(0, 1)
    dyns[1].beta = 5.0

    # Replacing a slot's Dynamics with a new temperature uses the new beta cleanly.
    hot_dyn = Dynamics(pes, [1.5], 7.5, 4, 0.01, native=False, seed=2)
    rex.dynamics = (dyns[0], hot_dyn)
    expected_hot = (
        reduced_configurational_energy(rex.dynamics[0], rex.states[0].q)
        + reduced_configurational_energy(rex.dynamics[1], rex.states[1].q)
        - reduced_configurational_energy(rex.dynamics[0], rex.states[1].q)
        - reduced_configurational_energy(rex.dynamics[1], rex.states[0].q)
    )
    assert rex.log_acceptance_ratio(0, 1) == pytest.approx(expected_hot, abs=1e-14)
    rex.dynamics = tuple(dyns)

    # Potential replacement invalidates cache.
    dyns[0].potential = CountedPythonHarmonic(1.4)
    assert rex.log_acceptance_ratio(0, 1) == pytest.approx(ref_ratio(), abs=1e-14)


def test_composed_batched_dynamics_split_potential_subclass():
    class CustomSplitPotential(SplitPotential):
        def __init__(self, fast, slow, nbeads):
            super().__init__(fast, slow, nbeads, nbeads)
            # With contracted_beads == nbeads, frames are independent across rings.
            self.metadata = {"trajectory_batch_safe": True}
            self.fast_calls = 0
            self.slow_calls = 0

        def evaluate_fast(self, q):
            self.fast_calls += 1
            return super().evaluate_fast(q)

        def evaluate_slow(self, q):
            self.slow_calls += 1
            return super().evaluate_slow(q)

    K, P, N, steps = 3, 4, 2, 6
    rng = np.random.default_rng(515)
    initial = BatchedState(
        rng.normal(scale=0.15, size=(K, P, N, 3)),
        rng.normal(scale=0.2, size=(K, P, N, 3)),
    )
    actual = initial.copy()
    sub = CustomSplitPotential(CountedPythonHarmonic(0.35), CountedPythonHarmonic(0.15), P)
    batch = BatchedDynamics(
        sub, [1.5, 2.5], 2.5, P, 0.01,
        native=False, integrator="normal-mode-bab",
        force_splitting=ForceSplitting(3), seed=42,
    )
    result = batch.propagate_block(actual, steps)
    assert result.success
    assert sub.fast_calls == K * (3 * steps + 1)
    assert sub.slow_calls == K * (steps + 1)

    for lane, reference in enumerate(initial.to_states()):
        ref_pot = SplitPotential(HarmonicPotential(0.35), HarmonicPotential(0.15), P, P)
        dyn = Dynamics(
            ref_pot, [1.5, 2.5], 2.5, P, 0.01, native=False,
            integrator="normal-mode-bab", loop_backend="python",
            force_splitting=ForceSplitting(3),
        )
        for _ in range(steps):
            dyn.step(reference)
        np.testing.assert_allclose(actual.q[lane], reference.q, atol=2e-13, rtol=1e-13)
        np.testing.assert_allclose(actual.p[lane], reference.p, atol=2e-13, rtol=1e-13)
        assert result.energies[-1, lane] == pytest.approx(dyn.energy(reference), abs=2e-12)


def test_replica_exchange_attempt_respects_log_acceptance_ratio_overrides(monkeypatch):
    # 1. Subclass override
    class SubclassREMD(ReplicaExchange):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.override_calls = 0

        def log_acceptance_ratio(self, i, j):
            self.override_calls += 1
            return 0.0

    p0, p1 = CountedPythonHarmonic(0.3), CountedPythonHarmonic(0.9)
    dyns = [Dynamics(p0, [1.0], 2.0, 4, 0.01, native=False, seed=1),
            Dynamics(p1, [1.0], 4.0, 4, 0.01, native=False, seed=2)]
    states = [_initial_state(4, 1, seed=11), _initial_state(4, 1, seed=12)]
    sub_rex = SubclassREMD(dyns, [s.copy() for s in states], seed=7)
    sub_rex._potential_cache[0] = (sub_rex.states[0].q.copy(), p0, p0.evaluate, 999.0)
    sub_rex._potential_cache[1] = (sub_rex.states[1].q.copy(), p1, p1.evaluate, 888.0)
    move = sub_rex.attempt(0, 1)
    assert sub_rex.override_calls == 1
    assert move.accepted is True
    assert move.log_acceptance_ratio == 0.0
    assert sub_rex._potential_cache == [None, None]

    # 2. Instance override
    rex_inst = ReplicaExchange(dyns, [s.copy() for s in states], seed=7)
    inst_calls = 0

    def inst_ratio(i, j):
        nonlocal inst_calls
        inst_calls += 1
        return -1e9

    rex_inst.log_acceptance_ratio = inst_ratio
    move_inst = rex_inst.attempt(0, 1)
    assert inst_calls == 1
    assert move_inst.accepted is False

    # 3. Class-level monkeypatch override
    rex_cls = ReplicaExchange(dyns, [s.copy() for s in states], seed=7)
    cls_calls = 0

    def cls_ratio(self, i, j):
        nonlocal cls_calls
        cls_calls += 1
        return 0.0

    with monkeypatch.context() as patch:
        patch.setattr(ReplicaExchange, "log_acceptance_ratio", cls_ratio)
        move_cls = rex_cls.attempt(0, 1)
    assert cls_calls == 1
    assert move_cls.accepted is True
    assert rex_cls._potential_cache == [None, None]
