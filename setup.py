"""Minimal build: Python C API avoids a NumPy ABI/build-header dependency."""

import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from setuptools import Extension, setup


def _resolve_cxx():
    configured = shlex.split(sysconfig.get_config_var("CXX") or "")
    if os.environ.get("CXX"):
        return shlex.split(os.environ["CXX"])
    if configured and shutil.which(configured[0]):
        return configured
    return []


def _is_msvc():
    if sys.platform != "win32":
        return False
    if "mingw" in sysconfig.get_platform().lower():
        return False
    cxx = _resolve_cxx()
    if cxx:
        name = Path(cxx[0]).name.lower()
        if any(token in name for token in ("gcc", "g++", "clang", "mingw", "c++")):
            return False
    return True


def _probe_openmp(msvc):
    if os.environ.get("PYRPMD_NO_OPENMP", "0") == "1":
        return [], []
    if msvc:
        return ["/openmp"], []
    cxx = _resolve_cxx()
    if not cxx:
        return (["-fopenmp"], ["-fopenmp"]) if sys.platform.startswith("linux") else ([], [])
    candidates = [
        (["-fopenmp"], ["-fopenmp"]),
    ]
    if sys.platform == "darwin":
        candidates.append((["-Xpreprocessor", "-fopenmp"], ["-lomp"]))
    with tempfile.TemporaryDirectory() as tmpdir:
        src = Path(tmpdir) / "omp_probe.cpp"
        exe = Path(tmpdir) / ("omp_probe.exe" if sys.platform == "win32" else "omp_probe")
        src.write_text("#include <omp.h>\nint main() { return omp_get_max_threads() > 0 ? 0 : 1; }\n")
        for cflags, lflags in candidates:
            cmd = [*cxx, "-std=c++17", *cflags, str(src), "-o", str(exe), *lflags]
            try:
                proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            except OSError:
                continue
            if proc.returncode == 0:
                return cflags, lflags
    return [], []


extensions = []
if os.environ.get("PYRPMD_NO_NATIVE", "0") != "1":
    # Some portable Python builds remember a compiler which is absent on the
    # runtime host. Respect explicit choices, otherwise choose an available one.
    for variable, candidates in (
        ("CC", ("cc", "gcc", "clang")),
        ("CXX", ("c++", "g++", "clang++")),
    ):
        configured = shlex.split(sysconfig.get_config_var(variable) or "")
        if variable not in os.environ and (
            not configured or shutil.which(configured[0]) is None
        ):
            replacement = next(
                (shutil.which(name) for name in candidates if shutil.which(name)), None
            )
            if replacement:
                os.environ[variable] = replacement
    msvc = _is_msvc()
    compile_args = (
        ["/O2", "/std:c++17", "/W4"]
        if msvc
        else ["-O3", "-ffp-contract=off", "-std=c++17", "-Wall", "-Wextra"]
    )
    omp_compile, link_args = _probe_openmp(msvc)
    compile_args.extend(omp_compile)

    extensions.append(
        Extension(
            "pyrpmd._native",
            [
                "native/cayley.cpp",
                "native/fused.cpp",
                "native/propagation.cpp",
                "native/sampling_block.cpp",
            ],
            language="c++",
            depends=[
                "native/py_compat.hpp",
                "native/pes_helpers.hpp",
                "native/cayley_core.hpp",
                "native/ring_fft.h",
                "native/fused.hpp",
                "native/propagation.h",
                "native/sampling_block.h",
                "native/centroid_friction.h",
                "native/cv_core.hpp",
                "native/fixed_atoms.hpp",
                "native/builtin_pes.hpp",
                "native/include/pyrpmd/pes_api_v1.h",
            ],
            extra_compile_args=compile_args,
            extra_link_args=link_args,
        )
    )
    extensions.append(
        Extension(
            "pyrpmd._thermal",
            ["native/thermal.cpp"],
            language="c++",
            depends=[
                "native/py_compat.hpp",
                "native/thermal.hpp",
                "native/philox.h",
                "native/ring_fft.h",
                "native/include/pyrpmd/pes_api_v1.h",
                "native/include/pyrpmd/thermal_pes.h",
            ],
            extra_compile_args=compile_args,
            extra_link_args=link_args,
        )
    )
    extensions.append(
        Extension(
            "pyrpmd._electronic",
            ["native/electronic.cpp"],
            language="c++",
            depends=["native/py_compat.hpp"],
            extra_compile_args=compile_args,
            extra_link_args=link_args,
        )
    )
    extensions.append(
        Extension(
            "pyrpmd._subspace",
            ["native/subspace.cpp"],
            language="c++",
            depends=["native/py_compat.hpp", "native/ring_fft.h"],
            extra_compile_args=compile_args,
            extra_link_args=link_args,
        )
    )
    extensions.append(
        Extension(
            "pyrpmd._mbar",
            ["native/mbar.cpp"],
            language="c++",
            depends=["native/py_compat.hpp"],
            extra_compile_args=compile_args,
            extra_link_args=link_args,
        )
    )
setup(
    ext_modules=extensions,
    data_files=[
        (
            "include/pyrpmd",
            [
                "native/include/pyrpmd/pes_api_v1.h",
                "native/include/pyrpmd/pes_api_v2.h",
                "native/include/pyrpmd/pes_api_cuda_v1.h",
                "native/include/pyrpmd/thermal_pes.h",
            ],
        ),
        (
            "share/pyrpmd/examples",
            [
                "native/examples/harmonic_pes.c",
                "native/examples/periodic_cosine_pes.c",
            ],
        ),
    ],
)
