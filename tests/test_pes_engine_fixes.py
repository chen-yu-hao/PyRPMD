"""Regression tests for PES/engine fixes (P0 #2, P0 #3, P1 #5)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import copy
import json
import multiprocessing
from pathlib import Path
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from pyrpmd.analysis.centroid_path import CentroidAccumulator
from pyrpmd.bias import UmbrellaBias
from pyrpmd.block_propagation import BlockResult, PropagationError
from pyrpmd.cv import CVStack, Distance, RPMDrateCoordinate
from pyrpmd.dynamics import Dynamics, State
from pyrpmd.input import JobSpec
from pyrpmd.potentials import PESResult, PotentialError
from pyrpmd.potentials.python import PythonPotential
from pyrpmd.system import System
from pyrpmd.workflows import fes
from pyrpmd.workflows.biased_sampling import SamplingRuntime, run_biased_sampling
from pyrpmd.workflows.prepare import _filter_pes_symmetric_paths, prepare_rate
from pyrpmd.workflows.sampling import AndersenSchedule, FESSampler


EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "rate"


# ---------------------------------------------------------------------------
# Helpers for P0 #2 (module-level for spawn ProcessPoolExecutor pickling)
# ---------------------------------------------------------------------------


class _FailingStepPotential:
    """Pure Python potential that fails on a specific evaluation count."""

    def __init__(self, fail_at: int):
        self.fail_at = fail_at
        self.calls = 0

    def evaluate(self, q):
        self.calls += 1
        q = np.asarray(q, dtype=float)
        if self.calls >= self.fail_at:
            raise PotentialError(f"injected PES failure at call {self.calls}")
        energy = 0.5 * np.sum(q * q, axis=(1, 2))
        forces = -q
        return PESResult(energy, forces)


def _worker_trigger_propagation_error(mode: str):
    if mode == "ok":
        return "pool_healthy"
    masses = np.ones(3)
    ts = np.array([[-1.757, 0.0, 0.0], [0.0, 0.0, 0.0], [1.757, 0.0, 0.0]])
    if mode == "branch_guard":
        cv = CVStack([
            RPMDrateCoordinate(
                [[0], [1, 2]], masses, ts, [[0, 1]], [[1, 2]], 10.0,
                equivalent_paths=[[0, 2, 1]], regular_branch_only=True,
            )
        ])
        far = np.array([[[-1.4, 0.0, 0.0], [0.0, 0.0, 0.0], [40.0, 0.0, 0.0]]])
        state = State(far, np.zeros_like(far))
        dyn = Dynamics(_FailingStepPotential(fail_at=999), masses, 100.0, 1, 0.01,
                       native=False, loop_backend="python")
        bias = UmbrellaBias(cv, [1.1], [[0.1]])
        dyn.propagate_block(state, 3, bias=bias, cv=cv, raise_on_error=True)
    else:
        state = State(np.full((2, 3, 3), 0.2), np.zeros((2, 3, 3)))
        dyn = Dynamics(_FailingStepPotential(fail_at=3), masses, 10.0, 2, 0.05,
                       native=False, loop_backend="python")
        dyn.propagate_block(state, 5, raise_on_error=True)
    return "unexpected"


# ---------------------------------------------------------------------------
# Helpers for P0 #3 (symmetric and non-PIPES analytic test potentials)
# ---------------------------------------------------------------------------


class _SymmetricH3LEPS:
    """Permutationally invariant (S_3) Sato-LEPS H3 surface with linear saddle."""

    def __init__(self, depth=0.1745, alpha=1.028, re=1.401, sato=0.14,
                 asymmetry_coeff=0.0):
        self.depth = float(depth)
        self.alpha = float(alpha)
        self.re = float(re)
        self.sato = float(sato)
        self.asymmetry_coeff = float(asymmetry_coeff)

    def _pair_energy_and_deriv(self, r):
        x = np.exp(-self.alpha * (r - self.re))
        dx_dr = -self.alpha * x
        e1 = self.depth * (x * x - 2.0 * x)
        de1_dr = self.depth * (2.0 * x - 2.0) * dx_dr
        factor = 0.5 * self.depth * (1.0 - self.sato) / (1.0 + self.sato)
        e3 = factor * (x * x + 2.0 * x)
        de3_dr = factor * (2.0 * x + 2.0) * dx_dr
        q_term = 0.5 * (e1 + e3)
        dq_dr = 0.5 * (de1_dr + de3_dr)
        j_term = 0.5 * (e1 - e3)
        dj_dr = 0.5 * (de1_dr - de3_dr)
        return q_term, dq_dr, j_term, dj_dr

    def evaluate(self, positions):
        q = np.asarray(positions, dtype=float)
        pairs = ((0, 1), (1, 2), (0, 2))
        vecs = [q[:, i] - q[:, j] for i, j in pairs]
        rs = [np.linalg.norm(v, axis=1) for v in vecs]
        if any(np.any(r < 1e-10) for r in rs):
            raise PotentialError("coincident atoms")
        us = [v / r[:, None] for v, r in zip(vecs, rs)]

        qs, dqs, js, djs = [], [], [], []
        for r in rs:
            qt, dqt, jt, djt = self._pair_energy_and_deriv(r)
            qs.append(qt)
            dqs.append(dqt)
            js.append(jt)
            djs.append(djt)

        eps2 = 1e-24
        rad_arg = 0.5 * ((js[0] - js[1]) ** 2 + (js[1] - js[2]) ** 2 + (js[2] - js[0]) ** 2) + eps2
        rad = np.sqrt(rad_arg)
        energy = qs[0] + qs[1] + qs[2] - rad

        # d(-rad)/dJ_k = -(3 J_k - (J0+J1+J2)) / (2 * rad)
        j_sum = js[0] + js[1] + js[2]
        dE_dr = [
            dqs[k] - ((3.0 * js[k] - j_sum) / (2.0 * rad)) * djs[k]
            for k in range(3)
        ]

        if self.asymmetry_coeff != 0.0:
            # Antisymmetric under swap (1, 2): r01 <-> r02, r12 fixed.
            # Vanishes (with zero gradient & Hessian) at both the linear
            # saddle (r01 == r12) and its (1, 2)-permuted image (r12 == r02),
            # decays smoothly in the asymptotes via a symmetric Gaussian, and
            # breaks PES invariance for any generic asymmetric displacement.
            c = self.asymmetry_coeff
            lam = 0.08
            r2_sum = rs[0] ** 2 + rs[1] ** 2 + rs[2] ** 2
            w = np.exp(-lam * r2_sum)
            a = rs[0] - rs[1]
            b = rs[1] - rs[2]
            d = rs[0] - rs[2]
            poly = c * (a * b) ** 2 * d
            dpoly = [
                c * (2.0 * a * b * b * d + (a * b) ** 2),
                c * (2.0 * a * b * (a - b) * d),
                c * (-2.0 * a * a * b * d - (a * b) ** 2),
            ]
            energy = energy + w * poly
            for k in range(3):
                dE_dr[k] = dE_dr[k] + w * (dpoly[k] - 2.0 * lam * rs[k] * poly)

        forces = np.zeros_like(q)
        for (i, j), u, g in zip(pairs, us, dE_dr):
            f_pair = -g[:, None] * u
            forces[:, i] += f_pair
            forces[:, j] -= f_pair
        return PESResult(energy, forces)


class _PartialSymmetry6AtomPES:
    """6-atom potential symmetric only on a chosen subset of H indices (like CBE/PES-2008)."""

    def __init__(self, weights):
        self.weights = np.asarray(weights, dtype=float)

    def evaluate(self, positions):
        q = np.asarray(positions, dtype=float)
        # Pairwise potential with atom-dependent weights: invariant under P iff
        # weights[P[i]] == weights[i] for all i.
        energy = np.zeros(len(q), dtype=float)
        forces = np.zeros_like(q)
        natoms = q.shape[1]
        for i in range(natoms):
            for j in range(i + 1, natoms):
                diff = q[:, i] - q[:, j]
                r2 = np.sum(diff * diff, axis=1)
                wij = self.weights[i] * self.weights[j]
                energy += 0.5 * wij * r2
                forces[:, i] -= wij * diff
                forces[:, j] += wij * diff
        return PESResult(energy, forces)


# ---------------------------------------------------------------------------
# Helpers for P1 #5 (call-counting pure-Python potential without native_binding)
# ---------------------------------------------------------------------------


class _CountingAnharmonicPES:
    """Pure Python anharmonic 2-atom PES with no native_binding()."""

    def __init__(self, metadata=None, fail_at=None):
        self.calls = 0
        self.fail_at = fail_at
        if metadata is not None:
            self.metadata = metadata

    def evaluate(self, q):
        self.calls += 1
        q = np.asarray(q, dtype=float)
        if self.fail_at is not None and self.calls >= self.fail_at:
            raise PotentialError(f"injected failure at call {self.calls}")
        diff = q[:, 0] - q[:, 1]
        r2 = np.sum(diff * diff, axis=-1)
        r = np.sqrt(r2 + 1e-12)
        dr = r - 1.5
        # Soft quartic + harmonic bond + weak confinement so dynamics stay bounded
        e_bond = 0.2 * dr * dr + 0.05 * dr ** 4
        de_dr = 0.4 * dr + 0.2 * dr ** 3
        e_conf = 0.02 * np.sum(q * q, axis=(1, 2))
        energy = e_bond + e_conf
        forces = -0.04 * q
        f_bond = -(de_dr / r)[:, None] * diff
        forces[:, 0] += f_bond
        forces[:, 1] -= f_bond
        return PESResult(energy, forces)


# ===========================================================================
# Tests for P0 #2: PropagationError pickling & ProcessPoolExecutor
# ===========================================================================


def test_propagation_error_pickle_roundtrip_all_protocols():
    result = BlockResult(
        requested=75,
        completed=2,
        backend="native",
        fallback_reason=None,
        steps=np.array([1, 2], dtype=np.int64),
        times=np.array([0.1, 0.2], dtype=float),
        energies=np.array([-0.5, -0.49], dtype=float),
        centroids=np.ones((2, 3, 3), dtype=float),
        centroid_momenta=np.zeros((2, 3, 3), dtype=float),
        values=np.array([[0.95], [0.99]], dtype=float),
        q=np.ones((2, 4, 3, 3), dtype=float),
        p=np.zeros((2, 4, 3, 3), dtype=float),
        error="RPMDrate umbrella left the regular branch: s0-s1<=0",
        outcome={"candidate": ("product", "ch0"), "candidate_since": 1,
                 "resolved": None, "checks": 2, "pending_check": False},
        diagnostics={"ring_radii": np.full((2, 3), 0.1)},
        step_energies=np.array([-0.5, -0.49], dtype=float),
        refreshes_completed=1,
    )
    err = PropagationError(result)
    err.add_note("diagnostic context note")

    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        restored = pickle.loads(pickle.dumps(err, protocol=protocol))
        assert isinstance(restored, PropagationError)
        assert isinstance(restored, RuntimeError)
        assert str(restored) == str(err)
        assert restored.args == err.args
        assert restored.__notes__ == ["diagnostic context note"]
        assert isinstance(restored.result, BlockResult)
        assert restored.result.backend == "native"
        assert restored.result.completed == 2
        assert restored.result.requested == 75
        assert restored.result.error == result.error
        assert restored.result.outcome == result.outcome
        assert restored.result.refreshes_completed == 1
        np.testing.assert_array_equal(restored.result.steps, result.steps)
        np.testing.assert_array_equal(restored.result.energies, result.energies)
        np.testing.assert_array_equal(restored.result.values, result.values)
        np.testing.assert_array_equal(restored.result.q, result.q)
        np.testing.assert_array_equal(restored.result.step_energies, result.step_energies)


def test_propagation_error_pickle_unpicklable_stub_and_str_init():
    class _LocalUnpicklableStub:
        backend = "python"
        completed = 3
        requested = 10
        error = "custom local failure"

    err = PropagationError(_LocalUnpicklableStub())
    restored = pickle.loads(pickle.dumps(err))
    assert isinstance(restored, PropagationError)
    assert str(restored) == "python propagation failed after 3/10 steps: custom local failure"
    assert restored.result.backend == "python"
    assert restored.result.completed == 3
    assert restored.result.requested == 10
    assert restored.result.error == "custom local failure"

    plain = PropagationError("plain message")
    plain_restored = pickle.loads(pickle.dumps(plain))
    assert isinstance(plain_restored, PropagationError)
    assert plain_restored.result is None
    assert str(plain_restored) == "plain message"


@pytest.mark.parametrize("mode,expected_msg,expected_completed", [
    ("pes_fail", "injected PES failure", 1),
    ("branch_guard", "regular branch", 0),
])
def test_propagation_error_propagates_across_process_pool_executor(
    mode, expected_msg, expected_completed,
):
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool:
        future = pool.submit(_worker_trigger_propagation_error, mode)
        with pytest.raises(PropagationError, match=expected_msg) as caught:
            future.result()
        assert caught.value.result is not None
        assert isinstance(caught.value.result, BlockResult)
        assert caught.value.result.completed == expected_completed
        assert expected_msg in caught.value.result.error
        # The pool itself must remain healthy (not BrokenProcessPool).
        assert pool.submit(_worker_trigger_propagation_error, "ok").result() == "pool_healthy"


# ===========================================================================
# Tests for P0 #3: PES permutation invariance verification in prepare.py
# ===========================================================================


def test_prepare_rejects_non_pip_permutation_on_toy_exchange(monkeypatch):
    spec = JobSpec.from_file(EXAMPLES / "automatic.inp")
    config, system = spec.resolve()
    prepared = prepare_rate(config, system, numerical=True)
    assert prepared["ready"] is True
    assert prepared["reaction"]["fragments"] == [[0], [1, 2]]
    assert "equivalent_paths" not in prepared["reaction"]
    assert any(
        "excluded" in line.lower() and "[0, 2, 1]" in line and "permutation invariance" in line.lower()
        for line in prepared["diagnostics"]
    )
    # Canonical direction selection must be invariant to LAPACK eigh eigenvector sign.
    orig_eigh = np.linalg.eigh

    def flipped_eigh(a, *args, **kwargs):
        vals, vecs = orig_eigh(a, *args, **kwargs)
        return vals, -vecs

    monkeypatch.setattr(np.linalg, "eigh", flipped_eigh)
    prepared_flipped = prepare_rate(copy.deepcopy(config), system, numerical=True)
    assert prepared_flipped["ready"] is True
    assert prepared_flipped["reaction"]["fragments"] == prepared["reaction"]["fragments"]
    assert prepared_flipped["reaction"]["forming_bonds"] == prepared["reaction"]["forming_bonds"]
    assert prepared_flipped["reaction"]["breaking_bonds"] == prepared["reaction"]["breaking_bonds"]
    assert "equivalent_paths" not in prepared_flipped["reaction"]
    assert any(
        "excluded" in line.lower() and "[0, 2, 1]" in line and "permutation invariance" in line.lower()
        for line in prepared_flipped["diagnostics"]
    )


def test_prepare_keeps_genuinely_pes_symmetric_3h_permutation():
    leps = _SymmetricH3LEPS()
    # Start near the symmetric collinear LEPS H3 saddle (r ~ 1.76 bohr)
    guess = np.array([[-1.76, 0.0, 0.0], [0.0, 0.0, 0.0], [1.76, 0.0, 0.0]])
    system = System(("H", "H", "H"), np.full(3, 1837.1526), guess)
    config = {
        "task": "rate",
        "reaction": {
            "definition": "infer",
            "rinf": "10 bohr",
            "preparation": {"ts_action": "refine", "check_channel": True},
        },
    }
    prepared = prepare_rate(config, system, leps, numerical=True)
    assert prepared["ready"] is True
    assert prepared["saddle_valid"] is True
    assert prepared["channel_consistent"] is True
    expected_perm = [0, 2, 1] if [0] in prepared["reaction"]["fragments"] else [1, 0, 2]
    assert prepared["reaction"]["equivalent_paths"] == [expected_perm]
    assert any("PES-verified" in line for line in prepared["diagnostics"])
    assert not any("excluded" in line.lower() for line in prepared["diagnostics"])


def test_prepare_asymmetric_perturbation_catches_coincidental_saddle_degeneracy():
    # Asymmetry term vanishes identically at the linear saddle AND at BOTH its
    # [0, 2, 1] and [1, 0, 2] permuted images, yet breaks PES invariance at
    # generic asymmetric displacements.
    tricky_pes = _SymmetricH3LEPS(asymmetry_coeff=0.5)
    leps = _SymmetricH3LEPS()
    guess = np.array([[-1.76, 0.0, 0.0], [0.0, 0.0, 0.0], [1.76, 0.0, 0.0]])
    system = System(("H", "H", "H"), np.full(3, 1837.1526), guess)
    config = {
        "task": "rate",
        "reaction": {
            "definition": "infer",
            "rinf": "10 bohr",
            "preparation": {"ts_action": "refine", "check_channel": True},
        },
    }
    # Verify the saddle itself has exact coincidental degeneracy |V(P*q_ts)-V(q_ts)| == 0
    ref_prep = prepare_rate(copy.deepcopy(config), system, leps, numerical=True)
    q_ts = np.asarray(ref_prep["transition_state"], dtype=float)
    e_ts = tricky_pes.evaluate(q_ts[None]).energy[0]
    for perm in ([0, 2, 1], [1, 0, 2]):
        e_ts_perm = tricky_pes.evaluate(q_ts[perm][None]).energy[0]
        assert abs(e_ts_perm - e_ts) < 1e-12

    # Full prepare_rate must still reject the non-invariant permutation via ts_perturbed!
    prepared = prepare_rate(config, system, tricky_pes, numerical=True)
    assert prepared["ready"] is True
    assert "equivalent_paths" not in prepared["reaction"]
    expected_perm = [0, 2, 1] if [0] in prepared["reaction"]["fragments"] else [1, 0, 2]
    assert any(
        "excluded" in line.lower() and str(expected_perm) in line and "ts_perturbed" in line
        for line in prepared["diagnostics"]
    )


def test_prepare_explicit_channel_check_does_not_suggest_non_pip_permutation():
    spec = JobSpec.from_file(EXAMPLES / "automatic.inp")
    spec.data["reaction"] = {
        "definition": "explicit",
        "reactant_fragments": [[0], [1, 2]],
        "product_fragments": [[0, 1], [2]],
        "forming_bonds": [[0, 1]],
        "breaking_bonds": [[1, 2]],
        "rinf": "10 bohr",
    }
    spec.data["preparation"] = {"ts_action": "validate", "check_channel": True}
    config, system = spec.resolve()
    prepared = prepare_rate(config, system, numerical=True)
    assert prepared["ready"] is True
    assert "equivalent_paths" not in prepared["reaction"]
    assert not any("supply reaction.equivalent_paths" in line for line in prepared["diagnostics"])
    assert any(
        "excluded" in line.lower() and "[0, 2, 1]" in line
        for line in prepared["diagnostics"]
    )


def test_filter_pes_symmetric_paths_partial_and_cbe2008_style_symmetry():
    q6 = np.array([
        [-1.0, -0.9, -0.2],
        [-1.5,  1.0, -0.1],
        [-0.7,  2.1,  1.5],
        [-0.6,  2.3, -2.2],
        [-3.6,  1.2, -0.1],
        [-0.1,  3.1, -3.6],
    ])
    # CBE/PES-2008 pattern: atoms {0, 2, 3, 4} are symmetric methane H's,
    # atom 1 is C, atom 5 is distinguished incoming H.
    cbe_like = _PartialSymmetry6AtomPES([1.0, 4.0, 1.0, 1.0, 1.0, 2.5])

    # entry_side=1 (H + CH4): all 3 methane-H permutations must be kept.
    methane_perms = [
        [3, 1, 2, 0, 4, 5],
        [0, 1, 3, 2, 4, 5],
        [0, 1, 2, 4, 3, 5],
    ]
    kept_1, rej_1 = _filter_pes_symmetric_paths(cbe_like, q6, methane_perms)
    assert kept_1 == methane_perms
    assert rej_1 == []

    # entry_side=0 (H2 + CH3): swapping atom 3 and distinguished atom 5 must be rejected.
    h2_ch3_perms = [[0, 1, 2, 5, 4, 3]]
    kept_0, rej_0 = _filter_pes_symmetric_paths(cbe_like, q6, h2_ch3_perms)
    assert kept_0 == []
    assert len(rej_0) == 1
    assert rej_0[0]["permutation"] == [0, 1, 2, 5, 4, 3]
    assert rej_0[0]["max_delta_hartree"] > 1e-2

    # Mixed candidates: symmetric ones kept, broken ones dropped.
    partial = _PartialSymmetry6AtomPES([1.0, 4.0, 1.0, 1.0, 1.8, 2.5])
    kept_m, rej_m = _filter_pes_symmetric_paths(partial, q6, methane_perms)
    assert kept_m == [[3, 1, 2, 0, 4, 5], [0, 1, 3, 2, 4, 5]]
    assert [item["permutation"] for item in rej_m] == [[0, 1, 2, 4, 3, 5]]


def test_prepare_numerical_false_does_not_evaluate_pes():
    spec = JobSpec.from_file(EXAMPLES / "automatic.inp")
    config, system = spec.resolve()

    class _ForbiddenPES:
        def evaluate(self, q):
            raise AssertionError("numerical=False must not evaluate PES")

    prepared = prepare_rate(config, system, _ForbiddenPES(), numerical=False)
    assert prepared["ready"] is False
    assert prepared["requires_numerical_preparation"] is True


# ===========================================================================
# Tests for P1 #5: Python PES FSAL (~1.0 PES call/step) in umbrella sampling
# ===========================================================================


@pytest.mark.parametrize("andersen_interval", [5, 25])
@pytest.mark.parametrize("schedule", ["fixed", "geometric"])
def test_umbrella_sampling_python_pes_uses_fsal_about_one_call_per_step(
    tmp_path, monkeypatch, andersen_interval, schedule,
):
    system = System(
        ("H", "H"), np.array([1.0, 2.0]),
        np.array([[-0.8, 0.05, -0.02], [0.8, -0.05, 0.02]]),
    )
    specs = [{"name": "d", "kind": "distance", "atoms": [0, 1]}]
    neq, nprod, interval = 20, 200, 5
    total = neq + nprod

    def make_task(output, loop_backend):
        return {
            "config": {
                "task": "fes", "beta": 2.0, "beads": 4, "dt_au": 0.02, "seed": 2026,
                "native": False,
                "potential": {"provider": "harmonic", "k": 1.0},  # replaced via monkeypatch
                "sampling": {
                    "equilibration_steps": neq,
                    "production_steps": nprod,
                    "sample_interval": interval,
                    "andersen_interval": andersen_interval,
                    "andersen_schedule": schedule,
                },
                "dynamics": {"loop_backend": loop_backend, "block_steps": 64},
                "output": {"checkpoint_steps": 40},
            },
            "system": system, "specs": specs,
            "center": [1.6], "stiffness": [[0.5]],
            "window": 0, "replica": 0, "output": str(output),
        }

    # Reference scalar Python path (loop_backend="python")
    ref_pes = _CountingAnharmonicPES()
    monkeypatch.setattr("pyrpmd.parallel.execution.make_task_potential",
                        lambda spec, sys: PythonPotential(ref_pes))
    ref = fes._sample_window(make_task(tmp_path / "ref", "python"))
    expected_ref_calls = 2 * total + (nprod // interval)
    assert ref_pes.calls == expected_ref_calls

    # Default auto path (loop_backend="auto") for Python PES without native_binding()
    auto_pes = _CountingAnharmonicPES()
    monkeypatch.setattr("pyrpmd.parallel.execution.make_task_potential",
                        lambda spec, sys: PythonPotential(auto_pes))
    actual = fes._sample_window(make_task(tmp_path / "auto", "auto"))

    # FSAL: 1 initial force + 1 endpoint PES evaluation per step across the
    # entire stream (even across Andersen refreshes and checkpoints).
    assert auto_pes.calls == total + 1
    assert auto_pes.calls / total < 1.02
    assert actual["propagation"]["python_steps"] == total
    assert actual["propagation"]["native_steps"] == 0

    # Physics, observables, final state and RNG must match reference bitwise.
    np.testing.assert_array_equal(actual["samples"], ref["samples"])
    np.testing.assert_array_equal(actual["energies"], ref["energies"])
    np.testing.assert_array_equal(actual["last_q"], ref["last_q"])
    np.testing.assert_array_equal(actual["last_p"], ref["last_p"])


def test_umbrella_sampling_python_pes_fsal_checkpoint_resume_and_failure_rollback(
    tmp_path, monkeypatch,
):
    system = System(
        ("H", "H"), np.array([1.0, 2.0]),
        np.array([[-0.8, 0.05, 0.0], [0.8, -0.05, 0.0]]),
    )
    specs = [{"name": "d", "kind": "distance", "atoms": [0, 1]}]
    neq, nprod, interval = 10, 90, 5
    total = neq + nprod

    def make_task(output):
        return {
            "config": {
                "task": "fes", "beta": 2.0, "beads": 3, "dt_au": 0.02, "seed": 77,
                "native": False,
                "potential": {"provider": "harmonic", "k": 1.0},
                "sampling": {
                    "equilibration_steps": neq,
                    "production_steps": nprod,
                    "sample_interval": interval,
                    "andersen_interval": 7,
                },
                "dynamics": {"loop_backend": "auto", "block_steps": 32},
                "output": {"checkpoint_steps": 25},
            },
            "system": system, "specs": specs,
            "center": [1.55], "stiffness": [[0.4]],
            "window": 0, "replica": 0, "output": str(output),
        }

    # Uninterrupted run
    clean_pes = _CountingAnharmonicPES()
    monkeypatch.setattr("pyrpmd.parallel.execution.make_task_potential",
                        lambda spec, sys: PythonPotential(clean_pes))
    clean = fes._sample_window(make_task(tmp_path / "clean"))
    assert clean_pes.calls == total + 1

    # Failing run: fail at PES call 45 (mid-block after step 43 completes)
    failing_pes = _CountingAnharmonicPES(fail_at=45)
    monkeypatch.setattr("pyrpmd.parallel.execution.make_task_potential",
                        lambda spec, sys: PythonPotential(failing_pes))
    with pytest.raises(PropagationError, match="injected failure") as caught:
        fes._sample_window(make_task(tmp_path / "resumed"))
    # Returned PropagationError must pickle cleanly too.
    restored_err = pickle.loads(pickle.dumps(caught.value))
    assert str(restored_err) == str(caught.value)

    failure_file = tmp_path / "resumed" / "failures" / "window_00000_replica_0000.json"
    record = json.loads(failure_file.read_text())
    assert record["status"] == "history_failed"
    committed = record["state"]["elapsed_steps"]
    assert 0 < committed < total

    # Resume with healthy PES: remaining steps must also run at ~1.0 call/step
    # and reproduce the uninterrupted stream bitwise.
    resume_pes = _CountingAnharmonicPES()
    monkeypatch.setattr("pyrpmd.parallel.execution.make_task_potential",
                        lambda spec, sys: PythonPotential(resume_pes))
    resumed = fes._sample_window(make_task(tmp_path / "resumed"))
    remaining = total - committed
    assert resume_pes.calls == remaining + 1
    np.testing.assert_array_equal(resumed["samples"], clean["samples"])
    np.testing.assert_array_equal(resumed["energies"], clean["energies"])
    np.testing.assert_array_equal(resumed["last_q"], clean["last_q"])
    np.testing.assert_array_equal(resumed["last_p"], clean["last_p"])


def test_umbrella_sampling_stateful_python_pes_keeps_reference_schedule(tmp_path, monkeypatch):
    system = System(("H", "H"), np.array([1.0, 2.0]), np.array([[-0.7, 0.0, 0.0], [0.7, 0.0, 0.0]]))
    specs = [{"name": "d", "kind": "distance", "atoms": [0, 1]}]
    neq, nprod, interval = 5, 30, 5
    total = neq + nprod
    stateful_pes = _CountingAnharmonicPES(metadata={"stateful": True})
    monkeypatch.setattr("pyrpmd.parallel.execution.make_task_potential",
                        lambda spec, sys: PythonPotential(stateful_pes))
    task = {
        "config": {
            "task": "fes", "beta": 2.0, "beads": 2, "dt_au": 0.02, "seed": 11,
            "native": False,
            "potential": {"provider": "harmonic", "k": 1.0},
            "sampling": {"equilibration_steps": neq, "production_steps": nprod,
                         "sample_interval": interval, "andersen_interval": 10},
            "dynamics": {"loop_backend": "auto", "block_steps": 32},
            "output": {"checkpoint_steps": 20},
        },
        "system": system, "specs": specs,
        "center": [1.4], "stiffness": [[0.5]],
        "window": 0, "replica": 0, "output": str(tmp_path / "stateful"),
    }
    fes._sample_window(task)
    # Stateful provider must retain the two-call + observation-energy schedule.
    assert stateful_pes.calls == 2 * total + (nprod // interval)


def test_umbrella_sampling_python_fsal_with_centroid_accumulator():
    masses = np.array([1.0, 2.0])
    q0 = np.repeat(np.array([[[-0.8, 0.0, 0.0], [0.8, 0.0, 0.0]]]), 3, axis=0)
    cv = CVStack([Distance((0, 1))])
    bias = UmbrellaBias(cv, [1.6], [[0.5]])
    sampler = FESSampler("andersen", "cayley-bcb-andersen")

    def run(backend):
        pes = _CountingAnharmonicPES()
        dyn = Dynamics(PythonPotential(pes), masses, 2.0, 3, 0.02, seed=42,
                       native=False, loop_backend=backend, block_steps=16)
        state = State(q0.copy(), dyn.sample_momenta())
        acc = CentroidAccumulator(masses, q0[0])
        runtime = SamplingRuntime(
            state, collision_clock=AndersenSchedule(8), centroid_accumulator=acc,
        )
        run_biased_sampling(
            runtime, dyn, cv, bias, neq=4, nprod=40, interval=4,
            checkpoint_steps=20, sampling={"andersen_interval": 8}, sampler=sampler,
        )
        return pes.calls, runtime, acc.to_arrays()

    ref_calls, ref_rt, ref_path = run("python")
    auto_calls, auto_rt, auto_path = run("auto")

    assert ref_calls == 2 * 44 + 10
    assert auto_calls == 44 + 1
    np.testing.assert_array_equal(auto_rt.values, ref_rt.values)
    np.testing.assert_array_equal(auto_rt.energies, ref_rt.energies)
    np.testing.assert_array_equal(auto_rt.state.q, ref_rt.state.q)
    np.testing.assert_array_equal(auto_rt.state.p, ref_rt.state.p)
    assert set(auto_path) == set(ref_path)
    for key in ref_path:
        np.testing.assert_array_equal(auto_path[key], ref_path[key])


def test_umbrella_sampling_python_fsal_with_rpmdrate_coordinate():
    masses = np.full(3, 1837.1526)
    ts = np.array([[-1.76, 0.0, 0.0], [0.0, 0.0, 0.0], [1.76, 0.0, 0.0]])
    q0 = np.repeat(ts[None], 4, axis=0)
    cv = CVStack([
        RPMDrateCoordinate(
            [[0], [1, 2]], masses, ts, [[0, 1]], [[1, 2]], 10.0,
            equivalent_paths=[[0, 2, 1]], regular_branch_only=True,
        )
    ])
    bias = UmbrellaBias(cv, [0.95], [[0.4]])
    sampler = FESSampler("andersen", "cayley-bcb-andersen")
    neq, nprod, interval = 10, 100, 5
    total = neq + nprod

    class _CountingLEPS(_SymmetricH3LEPS):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def evaluate(self, positions):
            self.calls += 1
            return super().evaluate(positions)

    def run(backend):
        pes = _CountingLEPS()
        dyn = Dynamics(PythonPotential(pes), masses, 300.0, 4, 2.0, seed=99,
                       native=False, loop_backend=backend, block_steps=32)
        state = State(q0.copy(), dyn.sample_momenta())
        runtime = SamplingRuntime(state, collision_clock=AndersenSchedule(20))
        run_biased_sampling(
            runtime, dyn, cv, bias, neq=neq, nprod=nprod, interval=interval,
            checkpoint_steps=50, sampling={"andersen_interval": 20}, sampler=sampler,
        )
        return pes.calls, runtime

    ref_calls, ref_rt = run("python")
    auto_calls, auto_rt = run("auto")

    assert ref_calls == 2 * total + (nprod // interval)
    assert auto_calls == total + 1
    assert auto_calls / total < 1.02
    np.testing.assert_array_equal(auto_rt.values, ref_rt.values)
    np.testing.assert_array_equal(auto_rt.energies, ref_rt.energies)
    np.testing.assert_array_equal(auto_rt.state.q, ref_rt.state.q)
    np.testing.assert_array_equal(auto_rt.state.p, ref_rt.state.p)
