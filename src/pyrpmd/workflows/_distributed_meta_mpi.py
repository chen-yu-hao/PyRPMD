"""Distributed shared-metadynamics MPI runner."""
from __future__ import annotations

from ..sampling.walker_exchange import mpi_world
from ._distributed_meta_common import META_WALKER_SPEC
from ._distributed_walkers import (
    read_mpi_checkpoint_root,
    reanalyze_mpi_walkers,
    root_collective,
    run_mpi_walkers,
)


def _root_collective(comm, operation, label):
    return root_collective(comm, operation, label)


def _read_mpi_checkpoint_root(config, system, output, cv, options):
    return read_mpi_checkpoint_root(META_WALKER_SPEC, config, system, output, cv, options)


def _mpi_checkpoint(config, system, output, cv, options, comm):
    return _root_collective(
        comm,
        lambda: _read_mpi_checkpoint_root(config, system, output, cv, options),
        "MPI shared metadynamics checkpoint read",
    )


def _run_mpi(config, system, output, *, return_data=False):
    return run_mpi_walkers(
        META_WALKER_SPEC, config, system, output, mpi_world_fn=mpi_world, return_data=return_data
    )


def reanalyze_mpi(config, system, output, cv, options, *, return_data=False):
    return reanalyze_mpi_walkers(
        META_WALKER_SPEC, config, system, output, cv, options, return_data=return_data
    )
