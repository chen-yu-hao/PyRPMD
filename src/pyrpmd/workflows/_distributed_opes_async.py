"""Distributed OPES async walker runner."""
from __future__ import annotations

from ..sampling.walker_exchange import mpi_world
from ._distributed_opes_async_io import (  # noqa: F401
    _async_identity,
    _async_path,
    _collect_async,
    _read_async,
)
from ._distributed_opes_common import (  # noqa: F401
    ASYNC_KIND,
    MPI_KIND,
    OPES_WALKER_SPEC,
    _analyze_shared,
    _new_shared_bias,
    _shared_fingerprint,
    _validate_shared_options,
)
from ._distributed_walkers import run_async_walker


def _run_async(config, system, output, *, return_data=False):
    return run_async_walker(
        OPES_WALKER_SPEC, config, system, output, mpi_world_fn=mpi_world, return_data=return_data
    )
