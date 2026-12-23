"""ONNX Runtime host/CUDA ABI safety, aliasing, and per-frame nonfinite parity tests."""

import ctypes as C
import json
import os
from pathlib import Path

import numpy as np
import pytest

LIBRARY = os.environ.get("PYRPMD_ONNX_LIBRARY", "")
if not LIBRARY or not Path(LIBRARY).is_file():
    pytest.skip("optional native ONNX plugin not configured", allow_module_level=True)

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper, numpy_helper

from pyrpmd.constants import BOHR_ANGSTROM, EV_TO_AU
from pyrpmd.potentials import CABIPotential, cabi


def _make_harmonic_model(path: Path) -> Path:
    inputs = [helper.make_tensor_value_info("q", TensorProto.DOUBLE, ["B", 3, 3])]
    outputs = [
        helper.make_tensor_value_info("energy", TensorProto.DOUBLE, ["B"]),
        helper.make_tensor_value_info("forces", TensorProto.DOUBLE, ["B", 3, 3]),
    ]
    initializers = [
        numpy_helper.from_array(np.asarray([1, 2], np.int64), "axes"),
        numpy_helper.from_array(np.asarray(0.1, np.float64), "half_k"),
        numpy_helper.from_array(np.asarray(-0.2, np.float64), "minus_k"),
    ]
    nodes = [
        helper.make_node("Mul", ["q", "q"], ["square"]),
        helper.make_node("ReduceSum", ["square", "axes"], ["sum"], keepdims=0),
        helper.make_node("Mul", ["sum", "half_k"], ["energy"]),
        helper.make_node("Mul", ["q", "minus_k"], ["forces"]),
    ]
    graph = helper.make_graph(nodes, "harmonic-safety-test", inputs, outputs, initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 10
    spec = {
        "schema": "pyrpmd.onnx/1",
        "batch_independent": True,
        "atomic_numbers": [1, 1, 8],
        "state": {"charge": 0, "multiplicity": 1},
        "position_unit": "bohr",
        "energy_unit": "hartree",
        "force_unit": "hartree/bohr",
        "derivative": "force",
        "constants": {"bohr_angstrom": BOHR_ANGSTROM, "ev_to_hartree": EV_TO_AU},
    }
    helper.set_model_props(model, {"pyrpmd.onnx": json.dumps(spec)})
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return path


def test_onnx_host_per_frame_nonfinite_and_aliasing(tmp_path):
    model_path = _make_harmonic_model(tmp_path / "harmonic.onnx")
    with CABIPotential(LIBRARY, {"model": str(model_path), "device": "cpu"}) as pes:
        q = np.ones((3, 3, 3), dtype=np.float64)
        q[1, 0, 0] = np.nan
        res = pes.evaluate(q)
        assert res.status[0] == 0
        assert res.status[1] == 3  # PYRPMD_STRUCTURE_NONFINITE_V1
        assert res.status[2] == 0
        assert np.isfinite(res.energy[0]) and np.isfinite(res.energy[2])
        assert np.isnan(res.energy[1]) and np.isnan(res.forces[1]).all()

        # Aliasing positions and forces must be rejected before NaN fill corrupts input.
        e = np.empty(3, dtype=np.float64)
        status = np.empty(3, dtype=np.int32)
        q_clean = np.ones((3, 3, 3), dtype=np.float64)
        q_before = q_clean.copy()
        inp = cabi.Input(1, C.sizeof(cabi.Input), 1, 1, 3, 3, cabi._ptr(q_clean), q_clean.size)
        out = cabi.Output(
            1, C.sizeof(cabi.Output),
            cabi._ptr(e), 3,
            cabi._ptr(q_clean), q_clean.size,
            status.ctypes.data_as(C.POINTER(C.c_int32)), 3,
            None, 0, 0,
        )
        errbuf = C.create_string_buffer(256)
        err = cabi.Error(C.addressof(errbuf), len(errbuf), 0)
        rc = pes._evaluate(pes._context, C.byref(inp), C.byref(out), C.byref(err))
        assert rc != 0
        assert b"overlap" in errbuf.value
        np.testing.assert_array_equal(q_clean, q_before)
