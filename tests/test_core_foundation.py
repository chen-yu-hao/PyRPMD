"""Unit tests for M4 core errors, validation, scoped_sys_path, and Windows-safe I/O."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest

from pyrpmd.core.checkpoint import CheckpointError
from pyrpmd.core.errors import InputError, NativeUnavailableError, NotNative, PyRPMDError
from pyrpmd.core.io import atomic_replace, canonical_json, compact_json, fsync_file, save_hdf5, scoped_sys_path
from pyrpmd.core.validation import validated_real_array, validated_table
from pyrpmd.cv.cv import RPMDrateBranchError
from pyrpmd.parallel.execution import RootCallError
from pyrpmd.potentials.base import BackendUnavailableError, PotentialError
from pyrpmd.potentials.excited_state import BackendFailure, StateTrackingError
from pyrpmd.potentials.pyscf_multistate import _CalculationFailure


def test_pyrpmd_error_hierarchy():
    for exc_cls in (
        InputError,
        NotNative,
        NativeUnavailableError,
        CheckpointError,
        PotentialError,
        BackendUnavailableError,
        RPMDrateBranchError,
        RootCallError,
        BackendFailure,
        StateTrackingError,
        _CalculationFailure,
    ):
        assert issubclass(exc_cls, PyRPMDError), f"{exc_cls} must inherit from PyRPMDError"
    assert issubclass(NotNative, ValueError)
    assert issubclass(CheckpointError, ValueError)
    assert issubclass(RPMDrateBranchError, ValueError)
    assert issubclass(NativeUnavailableError, RuntimeError)
    assert issubclass(PotentialError, RuntimeError)
    assert issubclass(RootCallError, RuntimeError)


def test_scoped_sys_path_restores_on_exit_and_exception(tmp_path):
    extra = str(tmp_path / "plugin_dir")
    before = list(sys.path)
    with scoped_sys_path(extra):
        assert sys.path[0] == extra
    assert sys.path == before

    with pytest.raises(RuntimeError, match="boom"):
        with scoped_sys_path(extra):
            assert sys.path[0] == extra
            raise RuntimeError("boom")
    assert sys.path == before


def test_atomic_replace_retries_windows_sharing_errors(tmp_path):
    src = tmp_path / "tmp.txt"
    dst = tmp_path / "out.txt"
    src.write_text("new-data", encoding="utf-8")

    attempts = {"count": 0}
    real_replace = os.replace

    def flaky_replace(a, b):
        attempts["count"] += 1
        if attempts["count"] < 3:
            err = PermissionError("sharing violation")
            err.winerror = 32
            raise err
        return real_replace(a, b)

    with patch("pyrpmd.core.io.sys.platform", "win32"), patch(
        "pyrpmd.core.io.os.replace", side_effect=flaky_replace
    ), patch("pyrpmd.core.io.time.sleep") as sleeper:
        atomic_replace(src, dst)

    assert attempts["count"] == 3
    assert sleeper.call_count == 2
    assert dst.read_text(encoding="utf-8") == "new-data"


def test_save_hdf5_uses_writable_fsync_and_atomic_replace(tmp_path):
    h5py = pytest.importorskip("h5py")
    target = tmp_path / "data.h5"
    seen = []

    def spy_fsync(path):
        seen.append(Path(path))

    with patch("pyrpmd.core.io.fsync_file", side_effect=spy_fsync):
        save_hdf5(target, {"energy": np.array([1.0, 2.0])})

    assert target.exists()
    assert len(seen) == 1
    assert seen[0].parent == tmp_path
    with h5py.File(target, "r") as handle:
        np.testing.assert_allclose(handle["energy"][:], [1.0, 2.0])


def test_fsync_file_opens_existing_file(tmp_path):
    f = tmp_path / "sample.bin"
    f.write_bytes(b"hello")
    fsync_file(f)


def test_validation_and_json_helpers():
    tbl = validated_table({"a": 1.0, "b": 2.0}, "tbl", allowed=("a", "b"))
    assert tbl == {"a": 1.0, "b": 2.0}
    with pytest.raises(ValueError, match="Unknown tbl"):
        validated_table({"c": 3.0}, "tbl", allowed=("a", "b"))
    arr = validated_real_array([1.0, 2.0], "arr", shape=(2,))
    assert arr.shape == (2,)
    with pytest.raises(ValueError):
        validated_real_array([1.0, np.nan], "arr")
    assert compact_json({"b": 1, "a": 2}) == '{"a":2,"b":1}'
    assert canonical_json({"b": 1, "a": 2}) == '{"a":2,"b":1}'
