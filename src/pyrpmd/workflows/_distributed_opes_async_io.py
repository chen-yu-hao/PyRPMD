"""Distributed OPES async I/O helpers."""
from __future__ import annotations

from ..sampling.walker_exchange import mpi_world
from ._distributed_opes_common import (  # noqa: F401
    ASYNC_KIND,
    MPI_KIND,
    OPES_WALKER_SPEC,
    _analyze_shared,
    _new_shared_bias,
    _shared_fingerprint,
    _validate_shared_options,
)
from ._distributed_walkers import (
    async_identity,
    async_path,
    collect_async_walkers,
    read_async_walker,
)


def _async_identity(config):
    return async_identity(config, mpi_world_fn=mpi_world, mpi_label="MPI")


def _async_path(output, walker):
    return async_path(OPES_WALKER_SPEC, output, walker)


def _read_async(config, system, output, walker, cv, options):
    return read_async_walker(OPES_WALKER_SPEC, config, system, output, walker, cv, options)


def _collect_async(config, system, output, cv, options, *, return_data):
    return collect_async_walkers(
        OPES_WALKER_SPEC, config, system, output, cv, options, return_data=return_data
    )
