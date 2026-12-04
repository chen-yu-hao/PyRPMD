"""Comprehensive regression tests for P0/P1/P2 Potential-Layer, UX, Dispatch & CLI fixes."""

from __future__ import annotations

import json
import socket
import struct
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

import pyrpmd
from pyrpmd import (
    DoubleWellPotential,
    FreePotential,
    HarmonicPotential,
    JobSpec,
    MorsePairPotential,
    PESResult,
    PeriodicCosinePotential,
    Potential,
    PythonPotential,
    System,
    as_potential,
    from_ase,
)
from pyrpmd.cli import main as cli_main, parser as cli_parser
from pyrpmd.constants import ANGSTROM_TO_AU, EV_TO_AU
from pyrpmd.input_schema import InputError
from pyrpmd.io import fingerprint
from pyrpmd.pesgen import jax_dlpack_potential_spec, run_jaxpip_job
from pyrpmd.pesgen.jaxpip_data import write_checked
from pyrpmd.pesgen.jaxpip_fit import FitSettings
from pyrpmd.pesgen.reference import file_hash
from pyrpmd.potentials import (
    PotentialError,
    make_workflow_torch_pes,
)
from pyrpmd.potentials.base import _self_validating_evaluate
from pyrpmd.potentials.cache import StepEvaluationCache
from pyrpmd.potentials.socket import IPIPotential
from pyrpmd.propagation import scientific_config
from pyrpmd.runner import _append_backend_warnings, run


ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _LockedCustomPotential(Potential):
    """Custom Potential holding an un-deepcopyable Lock and default object.__repr__."""

    def __init__(self, k=0.05):
        self.k = float(k)
        self._lock = threading.Lock()
        self.metadata = {"provider": "custom-locked"}

    def evaluate(self, positions):
        q = np.asarray(positions, dtype=np.float64)
        e = 0.5 * self.k * np.sum(q * q, axis=(1, 2))
        f = -self.k * q
        return PESResult(e, f)


class _DefaultReprPotential(Potential):
    """Custom Potential without custom __repr__ (deepcopy changes 0x... id)."""

    def __init__(self, k=0.05, label="v1"):
        self.k = float(k)
        self.label = label
        self.metadata = {"provider": "custom-default-repr"}

    def evaluate(self, positions):
        q = np.asarray(positions, dtype=np.float64)
        return PESResult(0.5 * self.k * np.sum(q * q, axis=(1, 2)), -self.k * q)


def _h2_system():
    return System(
        ("H", "H"),
        np.array([1836.15, 1836.15]),
        np.array([[0.0, 0.0, -0.7], [0.0, 0.0, 0.7]]),
    )


def _h2_system_dict():
    return {
        "symbols": ["H", "H"],
        "masses": [1836.15, 1836.15],
        "geometry": [[0.0, 0.0, -0.7], [0.0, 0.0, 0.7]],
        "geometry_unit": "bohr",
    }


def _rate_torch_job(*, potential=None, device="cpu"):
    return {
        "task": "rate",
        "temperature": "300 K",
        "beads": 2,
        "seed": 11,
        "system": {
            "symbols": ["H", "H", "H"],
            "masses": [1836.15, 1836.15, 1836.15],
            "geometry": [[-1.5, 0.0, 0.0], [0.0, 0.0, 0.0], [1.5, 0.0, 0.0]],
            "geometry_unit": "bohr",
            "fragments": [[0], [1, 2]],
        },
        "potential": potential
        or {
            "provider": "builtin",
            "model": "harmonic",
            "params": {"k": 0.05},
        },
        "reaction": {
            "fragments": [[0], [1, 2]],
            "forming_bonds": [[0, 1]],
            "breaking_bonds": [[1, 2]],
            "rinf": "4.0 bohr",
        },
        "umbrella": {
            "centers": [-0.02, 0.25, 0.5, 0.75, 1.0],
            "stiffness": 0.5,
        },
        "recrossing": {
            "parent_replicas": 1,
            "parent_samples": 2,
            "equilibration_steps": 2,
            "parent_interval_steps": 2,
            "child_pairs": 1,
            "child_steps": 4,
            "bootstrap": 0,
        },
        "dynamics": {"timestep": "0.1 fs", "integrator": "cayley-bcb"},
        "sampling": {
            "engine": "torch",
            "device": device,
            "thermostat": "andersen",
            "andersen_interval": 2,
            "normal_mode_layout": "rfft",
            "equilibration_steps": 2,
            "production_steps": 4,
            "sample_interval": 2,
            "replicas": 1,
        },
    }


# ---------------------------------------------------------------------------
# P0 #1: gpu_rate via pyrpmd.run()
# ---------------------------------------------------------------------------


def test_gpu_rate_via_pyrpmd_run_end_to_end(tmp_path):
    pytest.importorskip("torch")
    job = _rate_torch_job(device="cpu")
    result = run(job, output=tmp_path / "gpu_rate_run")
    assert result["task"] == "rate"
    assert (tmp_path / "gpu_rate_run" / "manifest.json").is_file()


def test_gpu_rate_rejects_unsupported_provider_before_creating_output(tmp_path):
    pytest.importorskip("torch")
    job = _rate_torch_job(
        potential={"provider": "python", "function": "pyrpmd.potentials:FreePotential"},
        device="cpu",
    )
    out = tmp_path / "bad_gpu_rate"
    with pytest.raises(InputError, match="torch|unsupported|not supported|requires"):
        run(job, output=out)
    assert not out.exists()


# ---------------------------------------------------------------------------
# P0 #2: Live-potential deepcopy crashes in spectroscopy, path_sampling, plumed
# ---------------------------------------------------------------------------


def test_live_unpicklable_potential_in_spectroscopy_path_sampling_and_plumed(tmp_path):
    pes = _LockedCustomPotential(k=0.05)

    prop_mod = tmp_path / "prop_mod.py"
    prop_mod.write_text(
        "import numpy as np\n"
        "def build():\n"
        "    def evaluate(q):\n"
        "        mu = q.sum(axis=1)\n"
        "        return {'dipole': mu}\n"
        "    return evaluate\n"
    )
    spec_job = {
        "task": "spectroscopy",
        "temperature": "300 K",
        "beads": 2,
        "system": _h2_system_dict(),
        "potential": pes,
        "properties": {"provider": "python", "factory": f"{prop_mod}:build"},
        "dynamics": {"timestep": "0.2 fs"},
        "sampling": {"equilibration_steps": 2, "production_steps": 4, "sample_interval": 1, "replicas": 1},
        "spectroscopy": {"method": "rpmd", "spectra": ["ir"], "max_lag": 2},
    }
    cfg_s, _ = JobSpec.from_mapping(spec_job).resolve()
    assert cfg_s["potential"].potential is pes

    ps_job = {
        "task": "path_sampling",
        "temperature": "300 K",
        "beads": 1,
        "seed": 71,
        "system": {
            "symbols": ["H"],
            "masses": [1.0],
            "geometry": [[-0.3, 0.0, 0.0]],
            "geometry_unit": "bohr",
        },
        "potential": pes,
        "dynamics": {"timestep": "0.04 au", "native": False},
        "cvs": [{"name": "x", "kind": "cartesian", "atom": 0, "axis": "x"}],
        "path_sampling": {
            "method": "retis",
            "cv": "x",
            "basin_a": -1.0,
            "basin_b": 1.0,
            "interfaces": [-1.0, -0.5],
            "samples": 4,
            "burn_in": 1,
            "max_path_steps": 20,
            "seeds": [{"q": [[-0.3, 0.0, 0.0]], "p": [[1.4, 0.0, 0.0]]}] * 2,
            "minus_seed": {"q": [[-1.1, 0.0, 0.0]], "p": [[-0.7, 0.0, 0.0]]},
        },
    }
    cfg_p, _ = JobSpec.from_mapping(ps_job).resolve()
    assert cfg_p["potential"].potential is pes

    ps_parallel = {**ps_job, "parallel": {"backend": "process", "trajectory_workers": 2}}
    with pytest.raises(InputError, match="serial"):
        JobSpec.from_mapping(ps_parallel).resolve()

    plumed_job = {
        "task": "plumed",
        "temperature": "300 K",
        "beads": 2,
        "system": _h2_system_dict(),
        "potential": pes,
        "dynamics": {"timestep": "0.2 fs"},
        "sampling": {"equilibration_steps": 1, "production_steps": 2, "sample_interval": 1},
        "plumed": {"input": "d: DISTANCE ATOMS=1,2\nPRINT ARG=d FILE=COLVAR STRIDE=1\n"},
    }
    cfg_pl, _ = JobSpec.from_mapping(plumed_job).resolve()
    assert cfg_pl["potential"].potential is pes


# ---------------------------------------------------------------------------
# P0 #3: Custom-Potential checkpoint fingerprint stability across deepcopy
# ---------------------------------------------------------------------------


def test_custom_potential_fingerprint_stable_across_deepcopy_and_sensitive_to_state():
    sys_h2 = _h2_system()
    p1 = _DefaultReprPotential(k=0.05, label="v1")
    p2 = _DefaultReprPotential(k=0.05, label="v1")
    p3 = _DefaultReprPotential(k=0.08, label="v1")
    p_locked = _LockedCustomPotential(k=0.05)

    cfg1 = {"task": "metadynamics", "temperature_K": 300.0, "potential": p1}
    cfg2 = {"task": "metadynamics", "temperature_K": 300.0, "potential": p2}
    cfg3 = {"task": "metadynamics", "temperature_K": 300.0, "potential": p3}
    cfg_locked = {"task": "metadynamics", "temperature_K": 300.0, "potential": p_locked}

    fp1 = fingerprint(cfg1, sys_h2)
    assert fp1 == fingerprint(scientific_config(cfg1), sys_h2)
    assert fp1 == fingerprint(cfg2, sys_h2)
    assert fp1 != fingerprint(cfg3, sys_h2)
    # Even an un-deepcopyable live potential (holding a Lock) fingerprints cleanly
    assert fingerprint(cfg_locked, sys_h2) == fingerprint(
        {"task": "metadynamics", "temperature_K": 300.0, "potential": _LockedCustomPotential(k=0.05)},
        sys_h2,
    )


def test_metadynamics_direct_with_default_repr_custom_potential(tmp_path):
    from pyrpmd.workflows.metadynamics import run_metadynamics

    pes = _DefaultReprPotential(k=0.05, label="meta")
    job = {
        "task": "fes",
        "temperature": "300 K",
        "beads": 2,
        "seed": 3,
        "system": _h2_system_dict(),
        "potential": {"provider": "builtin", "model": "harmonic", "params": {"k": 0.05}},
        "dynamics": {"timestep": "0.2 fs", "integrator": "cayley-bcb"},
        "sampling": {
            "thermostat": "pile-l",
            "equilibration_steps": 1,
            "production_steps": 6,
            "sample_interval": 2,
            "replicas": 1,
        },
        "fes": {"method": "metadynamics"},
        "cvs": [{"name": "r", "type": "distance", "atoms": [0, 1]}],
        "metadynamics": {
            "cvs": ["r"],
            "sigma": "0.2 bohr",
            "height": "0.001 hartree",
            "pace": 2,
            "bias_factor": 5.0,
        },
        "output": {"checkpoint_steps": 3},
    }
    resolved, system = JobSpec.from_mapping(job).resolve()
    # Direct workflow call with raw custom Potential instance (no _LivePotentialSpec)
    resolved["potential"] = pes
    out = tmp_path / "meta_direct"
    res = run_metadynamics(resolved, system, out)
    assert res["method"] == "metadynamics"
    # Second direct call verifies checkpoint fingerprint matches across deepcopy/scientific_config!
    res2 = run_metadynamics(resolved, system, out)
    assert res2["method"] == "metadynamics"


# ---------------------------------------------------------------------------
# P0 #4: IPIPotential TCP_NODELAY & coalesced POSDATA
# ---------------------------------------------------------------------------


def _run_ipi_tcp_client(port, n_evals):
    """Minimal i-PI harmonic TCP client responding to STATUS/INIT/POSDATA/GETFORCE."""
    sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def recv_exact(n):
        buf = bytearray()
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise EOFError
            buf.extend(chunk)
        return bytes(buf)

    try:
        have_data = False
        energy = 0.0
        forces = np.zeros((1, 3), dtype=np.float64)
        evals = 0
        while True:
            hdr = recv_exact(12)
            if hdr == b"STATUS      ":
                sock.sendall(b"HAVEDATA    " if have_data else b"READY       ")
            elif hdr == b"INIT        ":
                _ = recv_exact(4)
                nbytes = struct.unpack("=i", recv_exact(4))[0]
                if nbytes > 0:
                    _ = recv_exact(nbytes)
            elif hdr == b"POSDATA     ":
                _ = recv_exact(9 * 8)  # cell
                _ = recv_exact(9 * 8)  # icell
                natoms = struct.unpack("=i", recv_exact(4))[0]
                coords = np.frombuffer(recv_exact(natoms * 3 * 8), dtype="=f8").reshape(natoms, 3)
                energy = float(0.5 * 0.1 * np.sum(coords * coords))
                forces = -0.1 * coords
                have_data = True
                evals += 1
            elif hdr == b"GETFORCE    ":
                payload = (
                    b"FORCEREADY  "
                    + struct.pack("=d", energy)
                    + struct.pack("=i", forces.shape[0])
                    + forces.astype("=f8").tobytes()
                    + np.zeros(9, dtype="=f8").tobytes()
                    + struct.pack("=i", 0)
                )
                sock.sendall(payload)
                have_data = False
                if evals >= n_evals:
                    break
            elif hdr == b"EXIT        ":
                break
    finally:
        sock.close()


def test_ipi_tcp_nodelay_and_coalesced_posdata_latency():
    n_evals = 25
    pes = IPIPotential(host="127.0.0.1", port=0, timeout=5.0)
    port = pes.server.getsockname()[1]
    assert pes.server.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY) != 0

    t = threading.Thread(target=_run_ipi_tcp_client, args=(port, n_evals), daemon=True)
    t.start()
    try:
        q = np.array([[[0.2, -0.3, 0.4], [1.1, 0.0, -0.2]]], dtype=np.float64)
        res0 = pes.evaluate(q)
        conn = pes.connection
        assert conn.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY) != 0
        np.testing.assert_allclose(res0.energy, [0.5 * 0.1 * np.sum(q * q)])
        np.testing.assert_allclose(res0.forces, -0.1 * q)

        # Verify coalescing: POSDATA header + payload goes out in ONE sendall() call
        sent_sizes = []
        driver = pes._drivers[0]
        orig_conn = driver.connection

        class _SpyConn:
            def __getattr__(self, name):
                return getattr(orig_conn, name)

            def sendall(self, data):
                sent_sizes.append(len(data))
                return orig_conn.sendall(data)

        driver.connection = _SpyConn()
        try:
            pes.evaluate(q)
        finally:
            driver.connection = orig_conn
        # POSDATA packet = 12 (hdr) + 72 (cell) + 72 (icell) + 4 (natoms) + 48 (2*3*8) = 208 bytes
        assert 208 in sent_sizes

        # Latency sanity: 23 evaluations should complete well under 750ms (without TCP_NODELAY: ~920ms+)
        t0 = time.perf_counter()
        for _ in range(n_evals - 2):
            pes.evaluate(q)
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        assert elapsed_ms < 750.0, f"TCP i-PI latency too slow ({elapsed_ms:.1f} ms for {n_evals - 2} evals)"
    finally:
        pes.close()
        t.join(timeout=5.0)


# ---------------------------------------------------------------------------
# P0 #5: _batched_ml_base deferred CUDA .item() syncs
# ---------------------------------------------------------------------------


def test_batched_ml_base_cpu_nan_guard_and_deferred_cuda_item_syncs(monkeypatch):
    torch = pytest.importorskip("torch")
    from pyrpmd.potentials._batched_ml_base import _TensorBatchPotential
    from pyrpmd.torch_backend import TensorPESResult

    class _DummyBatchedML(_TensorBatchPotential):
        def __init__(self, **kwargs):
            self._setup(["H", "H"], "dummy-batched", **kwargs)

        def _evaluate_tensor(self, q):
            e = 0.5 * 0.1 * (q * q).sum(dim=(1, 2))
            f = -0.1 * q
            v = (
                torch.zeros((q.shape[0], 3, 3), dtype=q.dtype, device=q.device)
                if self.virial
                else None
            )
            return TensorPESResult(e, f, v)

    # CPU: NaN input still raises PotentialError before model forward
    cpu_pes = _DummyBatchedML(device="cpu")
    q_nan = torch.tensor([[[float("nan"), 0.0, 0.0], [1.0, 0.0, 0.0]]], dtype=torch.float64)
    with pytest.raises(PotentialError, match="NaN/Inf|nonfinite"):
        cpu_pes.evaluate_tensor(q_nan)

    # Default as_torch_pes() still enforces CPU NaN guard AND float64; allow_float32=True opts into float32
    tpes_strict = cpu_pes.as_torch_pes()
    with pytest.raises(PotentialError, match="NaN/Inf|nonfinite"):
        tpes_strict.evaluate_tensor(q_nan)
    with pytest.raises(PotentialError, match="float64"):
        tpes_strict.evaluate_tensor(torch.zeros((1, 2, 3), dtype=torch.float32))
    cpu_pes_f32 = _DummyBatchedML(device="cpu", dtype="float32")
    tpes_f32 = cpu_pes_f32.as_torch_pes(allow_float32=True)
    res_f32 = tpes_f32.evaluate_tensor(torch.ones((1, 2, 3), dtype=torch.float32))
    assert res_f32.energy.dtype == torch.float32

    # Zero .item() calls on CUDA (or when check_finite=False on CPU)
    item_calls = 0
    orig_item = torch.Tensor.item

    def _counting_item(self):
        nonlocal item_calls
        item_calls += 1
        return orig_item(self)

    if torch.cuda.is_available():
        cuda_pes = _DummyBatchedML(device="cuda:0")
        q_cuda = torch.randn((4, 2, 3), dtype=torch.float64, device="cuda:0")
        tpes_cuda = cuda_pes.as_torch_pes()
        # Warmup once
        cuda_pes.evaluate_tensor(q_cuda)
        tpes_cuda.evaluate_tensor(q_cuda)
        monkeypatch.setattr(torch.Tensor, "item", _counting_item)
        item_calls = 0
        cuda_pes.evaluate_tensor(q_cuda)
        tpes_cuda.evaluate_tensor(q_cuda)
        assert item_calls == 0
    else:
        q_cpu = torch.randn((4, 2, 3), dtype=torch.float64)
        monkeypatch.setattr(torch.Tensor, "item", _counting_item)
        item_calls = 0
        cpu_pes.evaluate_tensor(q_cpu, check_finite=False)
        assert item_calls == 0


# ---------------------------------------------------------------------------
# P1 #6: Potential-calling UX
# ---------------------------------------------------------------------------


def test_python_potential_auto_batch_dicts_and_finite_diff_wrapper():
    # Single-frame callable works out-of-the-box with default batched="auto"
    def single_fn(q):
        assert q.ndim == 2
        return 0.5 * float(np.sum(q * q)), -q

    # Batched callable also works out-of-the-box with default batched="auto"
    def batched_fn(q):
        assert q.ndim == 3
        return 0.5 * np.sum(q * q, axis=(1, 2)), -q

    q = np.array([[[0.2, -0.3, 0.4], [0.5, 0.1, -0.2]], [[0.1, 0.2, 0.3], [-0.4, 0.0, 0.2]]])
    p_single = as_potential(single_fn)
    p_batch = as_potential(batched_fn)
    assert p_single.batched == "auto"
    r1 = p_single.evaluate(q)
    r2 = p_batch.evaluate(q)
    np.testing.assert_allclose(r1.energy, r2.energy)
    np.testing.assert_allclose(r1.forces, r2.forces)

    # Dict return with energy, forces, virial / stress
    cell = np.diag([10.0, 10.0, 10.0])
    vol = abs(np.linalg.det(cell))

    def dict_virial_fn(coords):
        return {
            "energy": 0.5 * np.sum(coords * coords, axis=(1, 2)),
            "forces": -coords,
            "virial": np.broadcast_to(np.eye(3) * 0.25, (coords.shape[0], 3, 3)).copy(),
        }

    class _PeriodicStressDict:
        metadata = {"periodic": True}

        def evaluate(self, coords, *, cell, pbc):
            return {
                "energy": float(0.5 * np.sum(coords * coords)),
                "forces": -coords,
                "stress": np.eye(3) * (-0.25 / vol),
            }

    rv = as_potential(dict_virial_fn).evaluate(q)
    rs = PythonPotential(_PeriodicStressDict(), cell=cell, pbc=(True, True, True), batched=False).evaluate(q)
    np.testing.assert_allclose(rv.virial, rs.virial, rtol=1e-12, atol=1e-12)

    # Energy-only callable without finite_diff_step -> actionable hint
    def energy_only(coords):
        return 0.5 * float(np.sum(coords * coords))

    with pytest.raises(PotentialError, match="finite_diff_step"):
        as_potential(energy_only).evaluate(q)

    # Energy-only callable WITH finite_diff_step + units works cleanly
    def energy_only_ang_ev(coords_ang):
        if coords_ang.ndim == 2:
            return 0.5 * 1.2 * float(np.sum(coords_ang * coords_ang))
        return 0.5 * 1.2 * np.sum(coords_ang * coords_ang, axis=(1, 2))

    p_fd = as_potential(
        energy_only_ang_ev,
        position_unit="angstrom",
        energy_unit="eV",
        finite_diff_step=1e-5,
    )
    fd_res = p_fd.evaluate(q)
    k_au = 1.2 * EV_TO_AU / (ANGSTROM_TO_AU ** 2)
    np.testing.assert_allclose(fd_res.energy, 0.5 * k_au * np.sum(q * q, axis=(1, 2)), rtol=1e-11)
    np.testing.assert_allclose(fd_res.forces, -k_au * q, rtol=1e-8, atol=1e-8)

    # Single-frame energy-only FD too
    p_fd_single = as_potential(energy_only, batched=False, finite_diff_step=1e-5)
    np.testing.assert_allclose(p_fd_single.evaluate(q).forces, -q, rtol=1e-8, atol=1e-8)


def test_builtin_quantity_strings_and_bare_float_fingerprint():
    sys_h2 = _h2_system()
    h_bare = HarmonicPotential(k=0.05)
    h_bare_2 = HarmonicPotential(k=0.05, center=0.0)
    assert fingerprint({"potential": h_bare}, sys_h2) == fingerprint({"potential": h_bare_2}, sys_h2)

    h_qty = HarmonicPotential(k="0.05 eV/angstrom^2", center="0.1 angstrom")
    expected_k = 0.05 * EV_TO_AU / (ANGSTROM_TO_AU ** 2)
    expected_c = 0.1 * ANGSTROM_TO_AU
    np.testing.assert_allclose(h_qty.k, expected_k)
    np.testing.assert_allclose(h_qty.center, expected_c)

    m_qty = MorsePairPotential(depth="1.0 eV", alpha="1.0 angstrom^-1", equilibrium="1.0 angstrom")
    np.testing.assert_allclose(m_qty.depth, EV_TO_AU)
    np.testing.assert_allclose(m_qty.alpha, 1.0 / ANGSTROM_TO_AU)
    np.testing.assert_allclose(m_qty.equilibrium, ANGSTROM_TO_AU)

    dw_qty = DoubleWellPotential(height="0.1 eV", width="0.5 angstrom", confinement="0.05 eV/angstrom^2")
    np.testing.assert_allclose(dw_qty.height, 0.1 * EV_TO_AU)
    np.testing.assert_allclose(dw_qty.width, 0.5 * ANGSTROM_TO_AU)
    np.testing.assert_allclose(dw_qty.confinement, 0.05 * EV_TO_AU / (ANGSTROM_TO_AU ** 2))


def test_root_from_ase_with_symbols_and_make_workflow_torch_pes_export():
    assert pyrpmd.from_ase is from_ase
    assert callable(make_workflow_torch_pes)

    ase = pytest.importorskip("ase")
    from ase.calculators.emt import EMT

    atoms = ase.Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    atoms.calc = EMT()
    p1 = from_ase(atoms)
    p2 = from_ase(EMT(), symbols=["Cu", "Cu"])
    q = np.array([[[0.0, 0.0, 0.0], [2.5 * ANGSTROM_TO_AU, 0.0, 0.0]]])
    np.testing.assert_allclose(p1.evaluate(q).energy, p2.evaluate(q).energy)
    np.testing.assert_allclose(p1.evaluate(q).forces, p2.evaluate(q).forces)


def test_torch_potential_callable_device_auto_batch_safe_and_set_cell():
    torch = pytest.importorskip("torch")
    from pyrpmd.potentials import TorchPotential

    # Plain lambda (energy-only -> autograd)
    tp_auto = TorchPotential(lambda q: 0.5 * 0.2 * (q * q).sum(dim=(-1, -2)))
    expected_dev = "cuda" if torch.cuda.is_available() else "cpu"
    assert tp_auto.device.type == expected_dev
    q = np.array([[[0.3, -0.4, 0.5], [0.1, 0.2, -0.3]]], dtype=np.float64)
    res = tp_auto.evaluate(q)
    np.testing.assert_allclose(res.energy, [0.5 * 0.2 * np.sum(q * q)])
    np.testing.assert_allclose(res.forces, -0.2 * q)

    # Analytic plain callable + batch_independent=True -> trajectory_batch_safe=True
    tp_bi = TorchPotential(
        lambda x: (0.5 * (x * x).sum(dim=(-1, -2)), -x),
        device="cpu",
        batch_independent=True,
    )
    assert tp_bi.metadata["trajectory_batch_safe"] is True
    assert tp_bi.metadata["batch_independent"] is True

    # set_cell updates periodic NPT cell & virial
    cell1 = np.diag([10.0, 10.0, 10.0])
    cell2 = np.diag([12.0, 12.0, 12.0])

    def periodic_vol_energy(q_m, cell_m, pbc_m):
        vol = torch.abs(torch.linalg.det(cell_m))
        return 0.01 * vol + 0.5 * 0.05 * (q_m * q_m).sum(dim=(-1, -2))

    tp_per = TorchPotential(
        periodic_vol_energy,
        device="cpu",
        periodic=True,
        cell=cell1,
        pbc=(True, True, True),
    )
    r_c1 = tp_per.evaluate(q)
    tp_per.set_cell(cell2)
    r_c2 = tp_per.evaluate(q)
    assert r_c2.energy[0] > r_c1.energy[0]
    np.testing.assert_allclose(r_c2.energy - r_c1.energy, [0.01 * (12.0**3 - 10.0**3)], rtol=1e-10)
    assert r_c2.virial is not None


def test_torch_workflow_morse_and_double_well_parity_and_coincident_nan():
    torch = pytest.importorskip("torch")
    devices = ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"]
    q_morse = np.array(
        [[[0.0, 0.0, 0.0], [1.6, 0.2, -0.1]], [[0.1, -0.2, 0.3], [1.9, 0.4, 0.1]]],
        dtype=np.float64,
    )
    morse = MorsePairPotential(depth=0.18, alpha=1.05, equilibrium=1.4)
    dw = DoubleWellPotential(height=0.05, width=1.2, confinement=0.08)

    for dev in devices:
        t_morse = make_workflow_torch_pes(morse, device=dev)
        ref_m = morse.evaluate(q_morse)
        got_m = t_morse.evaluate_tensor(torch.as_tensor(q_morse, dtype=torch.float64, device=dev))
        np.testing.assert_allclose(got_m.energy.cpu().numpy(), ref_m.energy, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(got_m.forces.cpu().numpy(), ref_m.forces, rtol=1e-12, atol=1e-12)

        # Coincident atoms in Morse produce NaN without crashing / host .item() sync
        q_coinc = np.array([[[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]]], dtype=np.float64)
        got_c = t_morse.evaluate_tensor(torch.as_tensor(q_coinc, dtype=torch.float64, device=dev))
        assert torch.isnan(got_c.energy).all()
        assert torch.isnan(got_c.forces).all()

        t_dw = make_workflow_torch_pes(dw, device=dev)
        ref_dw = dw.evaluate(q_morse)
        got_dw = t_dw.evaluate_tensor(torch.as_tensor(q_morse, dtype=torch.float64, device=dev))
        np.testing.assert_allclose(got_dw.energy.cpu().numpy(), ref_dw.energy, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(got_dw.forces.cpu().numpy(), ref_dw.forces, rtol=1e-12, atol=1e-12)


def test_slow_python_fallback_warning_threshold_10k():
    cfg_below = {"_warnings": []}
    _append_backend_warnings(
        cfg_below,
        [{"backend": "python", "reason": "custom PES", "planned_steps": 10_000, "stage": "production"}],
    )
    assert cfg_below["_warnings"] == []

    cfg_above = {"_warnings": []}
    _append_backend_warnings(
        cfg_above,
        [{"backend": "python", "reason": "custom PES", "planned_steps": 10_001, "stage": "production"}],
    )
    assert len(cfg_above["_warnings"]) == 1
    assert "Python propagation loop" in cfg_above["_warnings"][0]


# ---------------------------------------------------------------------------
# P1 #7: Hot-path dispatch overhead & #43 FP32 coordination
# ---------------------------------------------------------------------------


def test_builtins_self_validating_and_trajectory_batch_safe_without_subclass_leak():
    for pes in (
        FreePotential(),
        HarmonicPotential(0.1),
        MorsePairPotential(),
        DoubleWellPotential(),
        PeriodicCosinePotential(cell=np.diag([10.0, 10.0, 10.0]), pbc=(True, True, True)),
    ):
        assert _self_validating_evaluate(pes) is True
        assert pes.metadata.get("trajectory_batch_safe") is True

    # Frame-dependent center (ndim > 2) must NOT claim trajectory_batch_safe
    h_fd = HarmonicPotential(0.1, center=np.zeros((2, 1, 3)))
    assert h_fd.metadata.get("trajectory_batch_safe") is not True

    # Subclass must NOT inherit trajectory_batch_safe=True
    class _SubHarmonic(HarmonicPotential):
        pass

    assert _SubHarmonic(0.1).metadata.get("trajectory_batch_safe") is not True
    assert _self_validating_evaluate(_SubHarmonic(0.1)) is False

    # StepEvaluationCache preserves metadata identity and hits cache cleanly inside step()
    raw = HarmonicPotential(0.1)
    cache = StepEvaluationCache(raw)
    assert cache.metadata is raw.metadata
    q = np.array([[[0.1, 0.2, 0.3]]])
    with cache.step():
        r1 = cache.evaluate(q)
        r2 = cache.evaluate(q)
        assert r1 is r2
        assert r1.energy.flags.writeable is False
        assert r1.forces.flags.writeable is False
    np.testing.assert_allclose(r1.forces, -0.1 * q)


def test_torch_pes_analytic_no_grad_fast_path_periodic_virial_and_fp32():
    torch = pytest.importorskip("torch")
    from pyrpmd.torch_backend import TorchDynamics, TorchPES, TorchState

    grad_flags = []

    def analytic_fn(q):
        grad_flags.append((torch.is_grad_enabled(), q.requires_grad))
        return 0.5 * 0.1 * (q * q).sum(dim=(-1, -2)), -0.1 * q

    tpes = TorchPES(analytic_fn, device="cpu", batch_independent=True)
    q = torch.randn((4, 2, 3), dtype=torch.float64)
    _ = tpes.evaluate_tensor(q)  # call 1: discovers analytic fast path
    _ = tpes.evaluate_tensor(q)  # call 2: runs under no_grad without requires_grad
    assert grad_flags[1] == (False, False)
    assert tpes._analytic_fast_path is True

    # Periodic analytic virial / virial="none" skips autograd strain path
    per_grad_flags = []

    def periodic_analytic(q_m, cell_m, pbc_m):
        per_grad_flags.append((torch.is_grad_enabled(), q_m.requires_grad, cell_m.requires_grad))
        b = q_m.shape[0]
        return {
            "energy": 0.5 * 0.1 * (q_m * q_m).sum(dim=(-1, -2)),
            "forces": -0.1 * q_m,
            "virial": torch.zeros((b, 3, 3), dtype=q_m.dtype, device=q_m.device),
        }

    cell = torch.diag(torch.tensor([10.0, 10.0, 10.0], dtype=torch.float64))
    tpes_per = TorchPES(
        periodic_analytic,
        device="cpu",
        periodic=True,
        cell=cell.numpy(),
        pbc=(True, True, True),
        virial="auto",
        batch_independent=True,
    )
    _ = tpes_per.evaluate_tensor(q)
    _ = tpes_per.evaluate_tensor(q)
    assert per_grad_flags[1] == (False, False, False)

    # #43: FP32 support in TorchPES + TorchDynamics + input_schema sampling.dtype
    for layout in ("rfft", "rpmdrate"):
        tpes_f32 = TorchPES(
            lambda x: (0.5 * 0.05 * (x * x).sum(dim=(-1, -2)), -0.05 * x),
            device="cpu",
            dtype=torch.float32,
            batch_independent=True,
        )
        dyn = TorchDynamics(
            tpes_f32,
            masses=[1836.15, 1836.15],
            beta=1052.0,
            nbeads=4,
            dt=2.0,
            normal_mode_layout=layout,
            dtype=torch.float32,
            seed=5,
        )
        st = TorchState.from_arrays(
            np.zeros((2, 4, 2, 3), dtype=np.float32),
            dyn.sample_momenta(2),
            device="cpu",
            dtype=torch.float32,
        )
        dyn.propagate(st, 4)
        assert st.q.dtype == torch.float32
        assert st.p.dtype == torch.float32

    # input_schema accepts sampling.dtype
    from pyrpmd.input_schema import _SECTIONS
    assert "dtype" in _SECTIONS["sampling"]


# ---------------------------------------------------------------------------
# P2 #8: CLI pes check/inspect & --pes, pesgen CLI + jax-dlpack, notebook, adapters
# ---------------------------------------------------------------------------


def test_cli_pes_override_and_inspect_check_for_python_torch_and_spec(tmp_path, capsys):
    # Write a Python PES module with both function and 0-arg factory
    plugin = tmp_path / "my_pes.py"
    plugin.write_text(
        "import numpy as np\n"
        "from pyrpmd.potentials import HarmonicPotential\n"
        "def eval_fn(q):\n"
        "    return 0.5 * 0.2 * np.sum(q * q, axis=(1, 2)), -0.2 * q\n"
        "def energy_only(q):\n"
        "    return 0.5 * 0.2 * np.sum(q * q, axis=(1, 2))\n"
        "def make_pes():\n"
        "    return HarmonicPotential(0.2)\n"
    )
    geom = tmp_path / "h2.xyz"
    geom.write_text("2\nangstrom\nH 0.0 0.0 0.0\nH 0.0 0.0 0.8\n")

    # JobSpec.with_overrides(pes=...) for python plugin and inline JSON
    base = {
        "task": "pimd",
        "temperature": "300 K",
        "beads": 2,
        "system": _h2_system_dict(),
        "potential": {"provider": "builtin", "model": "harmonic", "params": {"k": 0.1}},
        "dynamics": {"timestep": "0.1 fs"},
        "sampling": {"equilibration_steps": 1, "production_steps": 2, "sample_interval": 1},
    }
    s_py = JobSpec.from_mapping(base).with_overrides(pes=f"{plugin}:eval_fn")
    assert s_py.data["potential"]["provider"] == "python"
    assert s_py.data["potential"]["function"].endswith(":eval_fn")

    s_json = JobSpec.from_mapping(base).with_overrides(
        pes='{"provider": "builtin", "model": "double_well", "params": {"height": 0.05}}'
    )
    assert s_json.data["potential"]["model"] == "double_well"

    # CLI pes inspect & check for python function
    code = cli_main(["pes", "inspect", f"{plugin}:eval_fn"])
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["provider"] == "python"

    code = cli_main(["pes", "check", f"{plugin}:eval_fn", "--geometry", str(geom), "--tolerance", "1e-7"])
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is True
    assert out["max_force_error_au"] < 1e-8

    # CLI pes check auto-detects 0-arg factory
    code = cli_main(["pes", "check", f"{plugin}:make_pes", "--geometry", str(geom), "--tolerance", "1e-7"])
    assert code == 0
    assert json.loads(capsys.readouterr().out)["passed"] is True

    # CLI pes check with --finite-diff-step for energy-only function
    code = cli_main([
        "pes", "check", f"{plugin}:energy_only", "--geometry", str(geom),
        "--finite-diff-step", "1e-5", "--tolerance", "1e-6",
    ])
    assert code == 0
    assert json.loads(capsys.readouterr().out)["passed"] is True

    # CLI pes check for builtin & TOML spec file
    spec_toml = tmp_path / "pes_spec.toml"
    spec_toml.write_text('provider = "builtin"\nmodel = "harmonic"\n[params]\nk = 0.15\n')
    code = cli_main(["pes", "check", str(spec_toml), "--geometry", str(geom), "--tolerance", "1e-7"])
    assert code == 0
    assert json.loads(capsys.readouterr().out)["passed"] is True

    # CLI pes check for TorchScript .pt file
    torch = pytest.importorskip("torch")

    class _HarmonicTS(torch.nn.Module):
        def forward(self, q):
            return 0.5 * 0.2 * (q * q).sum(dim=(-1, -2))

    pt_path = tmp_path / "harmonic.pt"
    torch.jit.script(_HarmonicTS()).save(str(pt_path))
    code = cli_main(["pes", "check", str(pt_path), "--geometry", str(geom), "--device", "cpu", "--tolerance", "1e-7"])
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is True
    assert out["provider"] == "torch"


def test_pesgen_wired_into_main_cli_and_jax_dlpack_mode(tmp_path, monkeypatch):
    # Verify pyrpmd pesgen subcommand is registered on main parser
    parsed = cli_parser().parse_args(
        ["pesgen", "jaxpip-run", "fit_dir", "job.inp", "--backend", "jax-dlpack", "--output", "out_dir"]
    )
    assert parsed.command == "pesgen"
    assert parsed.pesgen_command == "jaxpip-run"
    assert parsed.backend == "jax-dlpack"
    assert parsed.library is None

    # Create checked fit fixture
    fit = tmp_path / "fit"
    fit.mkdir()
    for name in ("basis.json", "model.eqx", "probe.npy", "metrics.json"):
        (fit / name).write_text("fixture")
    manifest = {
        "schema": "pyrpmd.jaxpip-fit/1",
        "basis": "basis.json",
        "checkpoint": "model.eqx",
        "settings": asdict(FitSettings()),
        "contract": {"atomic_numbers": [1, 1], "charge": 0, "multiplicity": 1},
        "artifacts": {p.name: file_hash(p) for p in fit.iterdir()},
        "within_requested_test_bounds": False,
    }
    write_checked(fit / "model.json", manifest)

    with pytest.raises(ValueError, match="allow_unvalidated"):
        jax_dlpack_potential_spec(fit)

    spec = jax_dlpack_potential_spec(fit, device="cuda:0", max_frames_per_call=128, allow_unvalidated=True)
    assert spec == {
        "provider": "jaxpip",
        "model_directory": str(fit.resolve()),
        "device": "cuda:0",
        "allow_unvalidated": True,
        "max_frames_per_call": 128,
    }

    # Verify jax_dlpack_potential_spec does NOT import jax or pyscf
    probe = (
        "import sys; sys.modules['jax']=None; sys.modules['pyscf']=None; "
        "from pyrpmd.pesgen import jax_dlpack_potential_spec; "
        f"spec = jax_dlpack_potential_spec({str(fit)!r}, allow_unvalidated=True); "
        "assert spec['provider'] == 'jaxpip'"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

    # Verify run_jaxpip_job with backend='jax-dlpack' injects jaxpip spec without library
    captured = {}

    def _fake_run(job_spec, *, output, resume):
        captured["potential"] = job_spec.data["potential"]
        captured["output"] = output
        return {"ok": True}

    monkeypatch.setattr("pyrpmd.runner.run", _fake_run)
    res = run_jaxpip_job(
        fit,
        None,
        {"task": "pimd", "system": _h2_system_dict(), "potential": {"provider": "builtin", "model": "free"}},
        output=tmp_path / "out",
        backend="jax-dlpack",
        device="cpu",
        allow_unvalidated=True,
    )
    assert res == {"ok": True}
    assert captured["potential"]["provider"] == "jaxpip"
    assert captured["potential"]["device"] == "cpu"


def test_notebook_06_showcases_builtin_jax_dlpack():
    nb_path = ROOT / "examples" / "notebooks" / "06_jaxpip_jax_gpu.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    source = "\n".join("".join(cell.get("source", [])) for cell in nb["cells"])
    assert "JAXDLPackPotential" in source
    assert "make_workflow_torch_pes" in source
    assert "as_torch_pes" in source
    assert "class JaxPIPTorchBridge" not in source


def test_adapter_harmonized_unit_kwargs_validation():
    from pyrpmd.potentials.optional import ASEPotential
    from pyrpmd.potentials.lammps import LAMMPSPotential
    from pyrpmd.potentials.openmm import OpenMMPotential

    # Mismatched unit requests fail cleanly with ValueError/PotentialError
    with pytest.raises((ValueError, PotentialError)):
        ASEPotential(["H"], object(), position_unit="bohr")
    with pytest.raises((ValueError, PotentialError)):
        LAMMPSPotential(["H"], "dummy.in", position_unit="bohr")
    with pytest.raises((ValueError, PotentialError)):
        OpenMMPotential("dummy.xml", ["H"], position_unit="angstrom")


# ---------------------------------------------------------------------------
# Verifier-2 hardening regressions (#56)
# ---------------------------------------------------------------------------


def test_builtin_finite_energy_with_inf_forces_raises_through_evaluate_checked():
    from pyrpmd.potentials import evaluate_checked

    dw = DoubleWellPotential(height=1.0, width=1e-308, confinement=0.0)
    q_dw = np.array([[[2e-308, 0.0, 0.0]]], dtype=np.float64)
    with pytest.raises(PotentialError, match="nonfinite"):
        evaluate_checked(dw, q_dw)

    morse = MorsePairPotential(depth=1.0, alpha=1e308, equilibrium=1.4)
    q_m = np.array([[[0.0, 0.0, 0.0], [1.4 - 1e-308, 0.0, 0.0]]], dtype=np.float64)
    with pytest.raises(PotentialError, match="nonfinite"):
        evaluate_checked(morse, q_m)


def test_python_potential_reusable_status_buffer_not_mutated_by_step_cache():
    shared_status = np.zeros(1, dtype=np.int32)

    def dict_with_reusable_status(q):
        return {
            "energy": 0.5 * np.sum(q * q, axis=(1, 2)),
            "forces": -q,
            "status": shared_status,
        }

    for units in (None, {"positions": "angstrom", "energy": "eV"}):
        pes = PythonPotential(dict_with_reusable_status, units=units, batched=True)
        cache = StepEvaluationCache(pes)
        q = np.array([[[0.1, 0.2, 0.3]]], dtype=np.float64)
        with cache.step():
            res = cache.evaluate(q)
            assert res.status.flags.writeable is False
            assert shared_status.flags.writeable is True
            shared_status[0] = 7
            assert res.status[0] == 0
            shared_status[0] = 0


def test_slotted_custom_potential_fingerprint_distinguishes_slot_state():
    class _SlottedPotential(Potential):
        __slots__ = ("k", "label")

        def __init__(self, k, label):
            self.k = float(k)
            self.label = label

        def evaluate(self, positions):
            q = np.asarray(positions, dtype=np.float64)
            return PESResult(0.5 * self.k * np.sum(q * q, axis=(1, 2)), -self.k * q)

    sys_h2 = _h2_system()
    s1 = _SlottedPotential(0.05, "a")
    s2 = _SlottedPotential(0.05, "a")
    s3 = _SlottedPotential(0.10, "a")
    s4 = _SlottedPotential(0.05, "b")
    fp1 = fingerprint({"task": "pimd", "potential": s1}, sys_h2)
    assert fp1 == fingerprint({"task": "pimd", "potential": s2}, sys_h2)
    assert fp1 == fingerprint(scientific_config({"task": "pimd", "potential": s1}), sys_h2)
    assert fp1 != fingerprint({"task": "pimd", "potential": s3}, sys_h2)
    assert fp1 != fingerprint({"task": "pimd", "potential": s4}, sys_h2)


def test_live_cuda_potential_device_inference_and_serial_parallel_default():
    """Cross-branch regression: JobSpec.resolve() preserves live potential device for
    sampling.engine='torch' and does not auto-default parallel.mode='gpu' for live potentials.
    """
    class _FakeCudaTorchPotential(Potential):
        metadata = {"provider": "torch", "batch_independent": True}
        device = "cuda:0"

        def evaluate(self, positions):
            q = np.asarray(positions, dtype=np.float64)
            return PESResult(0.5 * np.sum(q * q, axis=(1, 2)), -q)

    live_cuda = _FakeCudaTorchPotential()

    # 1. task="pimd", sampling.engine="torch" without explicit sampling.device
    pimd_job = {
        "task": "pimd",
        "temperature": "300 K",
        "beads": 2,
        "seed": 11,
        "system": _h2_system_dict(),
        "potential": live_cuda,
        "dynamics": {"timestep": "0.1 fs", "integrator": "cayley-bcb"},
        "sampling": {
            "engine": "torch",
            "dtype": "float32",
            "thermostat": "pile-l",
            "equilibration_steps": 2,
            "production_steps": 6,
            "sample_interval": 2,
            "replicas": 1,
        },
    }
    cfg_pimd, _ = JobSpec.from_mapping(pimd_job).resolve()
    assert cfg_pimd["sampling"]["device"] == "cuda:0"
    assert cfg_pimd["parallel"]["mode"] == "serial"

    # 2. Non-torch engine task (path_sampling) with live CUDA potential defaults to serial
    ps_job = {
        "task": "path_sampling",
        "temperature": "300 K",
        "beads": 1,
        "seed": 13,
        "system": {
            "symbols": ["H"],
            "masses": [1.0],
            "geometry": [[-0.3, 0.0, 0.0]],
            "geometry_unit": "bohr",
        },
        "potential": live_cuda,
        "dynamics": {"timestep": "0.04 au", "native": False},
        "cvs": [{"name": "x", "kind": "cartesian", "atom": 0, "axis": "x"}],
        "path_sampling": {
            "method": "retis",
            "cv": "x",
            "basin_a": -1.0,
            "basin_b": 1.0,
            "interfaces": [-1.0, -0.5],
            "samples": 4,
            "burn_in": 1,
            "max_path_steps": 100,
            "seeds": [{"q": [[-0.3, 0.0, 0.0]], "p": [[1.4, 0.0, 0.0]]}] * 2,
            "minus_seed": {"q": [[-1.1, 0.0, 0.0]], "p": [[-0.7, 0.0, 0.0]]},
        },
    }
    cfg_ps, _ = JobSpec.from_mapping(ps_job).resolve()
    assert cfg_ps["parallel"]["mode"] == "serial"
    assert cfg_ps["parallel"]["backend"] == "serial"

    # 3. Explicit parallel.mode="gpu" with a live potential must still be rejected
    with pytest.raises(InputError, match="serial"):
        JobSpec.from_mapping({**ps_job, "parallel": {"mode": "gpu"}}).resolve()


def test_windows_drive_plugin_reference_and_float32_checkpoint_inspect(tmp_path):
    from pyrpmd.input import parse_pes_cli_spec
    from pyrpmd.io import plugin_module, split_plugin_reference
    from pyrpmd.pimd_checkpoint import inspect_pimd_checkpoint

    win_py = r"C:\Users\runneradmin\AppData\Local\Temp\my_pes.py:eval_fn"
    assert split_plugin_reference(win_py) == (
        r"C:\Users\runneradmin\AppData\Local\Temp\my_pes.py",
        ":",
        "eval_fn",
    )
    assert plugin_module(win_py) == r"C:\Users\runneradmin\AppData\Local\Temp\my_pes.py"
    spec_py = parse_pes_cli_spec(win_py)
    assert spec_py["provider"] == "python"
    assert spec_py["function"].endswith("my_pes.py:eval_fn")

    win_pyd = r"C:\Users\runneradmin\AppData\Local\Temp\pes.pyd"
    assert split_plugin_reference(win_pyd) == (win_pyd, "", "")
    assert parse_pes_cli_spec(win_pyd)["provider"] == "cabi"

    # PythonPotential batched="auto" must not latch True on B=1
    def _single_only_accepting_b1_3d(q):
        if q.ndim == 3:
            if q.shape[0] > 1:
                raise ValueError("cannot batch B>1")
            return np.array([0.5 * float(np.sum(q * q))]), -q
        return 0.5 * float(np.sum(q * q)), -q

    pot = PythonPotential(_single_only_accepting_b1_3d, batched="auto")
    r1 = pot.evaluate(np.ones((1, 2, 3)))
    assert r1.energy.shape == (1,)
    r4 = pot.evaluate(np.ones((4, 2, 3)))
    assert r4.energy.shape == (4,)

    # Float32 Torch PIMD checkpoint inspection must accept 4-byte state arrays
    torch = pytest.importorskip("torch")
    from pyrpmd.potentials import HarmonicPotential

    pimd_fp32 = {
        "task": "pimd",
        "temperature": "300 K",
        "beads": 2,
        "seed": 29,
        "system": _h2_system_dict(),
        "potential": HarmonicPotential(k=0.2),
        "dynamics": {"timestep": "0.1 fs", "integrator": "cayley-bcb"},
        "sampling": {
            "engine": "torch",
            "device": "cpu",
            "dtype": "float32",
            "thermostat": "pile-l",
            "equilibration_steps": 1,
            "production_steps": 4,
            "sample_interval": 2,
            "replicas": 1,
        },
    }
    out_dir = tmp_path / "pimd_fp32"
    pyrpmd.run(pimd_fp32, output=out_dir)
    ckpt = next((out_dir / "checkpoints").glob("*.npz"))
    info = inspect_pimd_checkpoint(ckpt)
    assert info["engine"] == "torch"
    assert info["runtime"]["dtype"] == "float32"
