"""Distributed OPES MPI runner."""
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
    mpi_path,
    read_mpi_checkpoint_root,
    reanalyze_mpi_walkers,
    root_collective,
    run_mpi_walkers,
)


def _root_collective(comm, operation, label):
    return root_collective(comm, operation, label)


def _mpi_path(output):
    return mpi_path(OPES_WALKER_SPEC, output)


def _read_mpi_root(config, system, output, cv, options):
    return read_mpi_checkpoint_root(OPES_WALKER_SPEC, config, system, output, cv, options)


def _read_mpi(config, system, output, cv, options, comm):
    return _root_collective(
        comm,
        lambda: _read_mpi_root(config, system, output, cv, options),
        "shared MPI OPES checkpoint read",
    )


def _run_mpi(config, system, output, *, return_data=False):
    return run_mpi_walkers(
        OPES_WALKER_SPEC, config, system, output, mpi_world_fn=mpi_world, return_data=return_data
    )


def reanalyze_mpi(config, system, output, cv, options, *, return_data=False):
    return reanalyze_mpi_walkers(
        OPES_WALKER_SPEC, config, system, output, cv, options, return_data=return_data
    )
