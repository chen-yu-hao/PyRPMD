"""Minimal build: Python C API avoids a NumPy ABI/build-header dependency."""

import os
import shlex
import shutil
import sys
import sysconfig
from setuptools import Extension, setup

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
    compile_args = (
        ["/O2", "/std:c++17"]
        if sys.platform == "win32"
        else ["-O3", "-ffp-contract=off", "-std=c++17"]
    )
    link_args = []
    if (
        sys.platform.startswith("linux")
        and os.environ.get("PYRPMD_NO_OPENMP", "0") != "1"
    ):
        compile_args.append("-fopenmp")
        link_args.append("-fopenmp")
    extensions.append(
        Extension(
            "pyrpmd._native",
            ["native/cayley.cpp"],
            language="c++",
            depends=["native/ring_fft.h", "native/fused.hpp", "native/propagation.h", "native/sampling_block.h", "native/centroid_friction.h", "native/cv_core.hpp", "native/fixed_atoms.hpp", "native/builtin_pes.hpp", "native/include/pyrpmd/pes_api_v1.h"],
            extra_compile_args=compile_args,
            extra_link_args=link_args,
        )
    )
    extensions.append(
        Extension(
            "pyrpmd._thermal",
            ["native/thermal.cpp"],
            language="c++",
            depends=["native/thermal.hpp", "native/philox.h", "native/ring_fft.h", "native/include/pyrpmd/pes_api_v1.h", "native/include/pyrpmd/thermal_pes.h"],
            extra_compile_args=compile_args,
            extra_link_args=link_args,
        )
    )
    extensions.append(
        Extension(
            "pyrpmd._electronic",
            ["native/electronic.cpp"],
            language="c++",
            extra_compile_args=compile_args,
            extra_link_args=link_args,
        )
    )
    extensions.append(
        Extension(
            "pyrpmd._subspace",
            ["native/subspace.cpp"],
            language="c++",
            depends=["native/ring_fft.h"],
            extra_compile_args=compile_args,
            extra_link_args=link_args,
        )
    )
    extensions.append(Extension("pyrpmd._mbar", ["native/mbar.cpp"], language="c++",
                                extra_compile_args=compile_args, extra_link_args=link_args))
setup(
    ext_modules=extensions,
    license_files=["LICENSE", "THIRD_PARTY_NOTICES.md", "native/thermal-NOTICE.md",
                   "src/pyrpmd/potentials/_licenses/chempotpy-APACHE-2.0.txt"],
    data_files=[
        ("include/pyrpmd", ["native/include/pyrpmd/pes_api_v1.h", "native/include/pyrpmd/pes_api_v2.h", "native/include/pyrpmd/pes_api_cuda_v1.h", "native/include/pyrpmd/thermal_pes.h"]),
        ("share/pyrpmd/examples", ["native/examples/harmonic_pes.c", "native/examples/periodic_cosine_pes.c"]),
    ],
)

