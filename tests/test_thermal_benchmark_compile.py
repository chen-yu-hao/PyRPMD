"""Verify thermal.hpp compiles standalone alongside the efficiency benchmark kernel."""

from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_thermal_hpp_standalone_benchmark_compile(tmp_path):
    cxx = shutil.which("c++") or shutil.which("g++")
    if cxx is None:
        pytest.skip("C++ compiler unavailable")
    obj = tmp_path / "thermal_kernels.o"
    subprocess.run(
        [
            cxx,
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-ffp-contract=off",
            "-I",
            str(ROOT / "native"),
            "-c",
            str(ROOT / "benchmarks/efficiency/thermal_kernels.cpp"),
            "-o",
            str(obj),
        ],
        check=True,
    )
    assert obj.is_file()
