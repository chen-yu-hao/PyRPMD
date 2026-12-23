"""Distributed shared-metadynamics async I/O helpers."""
from __future__ import annotations

from ..sampling.walker_exchange import mpi_world
from ._distributed_meta_common import META_WALKER_SPEC, _new_meta_bias
from ._distributed_walkers import (
    async_identity,
    async_path,
    collect_async_walkers,
    read_async_walker,
)


def _new_async_bias(cv, config, options, records=None):
    return _new_meta_bias(cv, config, options, records)


def _async_identity(config):
    return async_identity(config, mpi_world_fn=mpi_world, mpi_label="an MPI launch")


def _async_path(output, walker):
    return async_path(META_WALKER_SPEC, output, walker)


def _read_async_walker(config, system, output, walker, cv, options):
    return read_async_walker(META_WALKER_SPEC, config, system, output, walker, cv, options)


def _collect_async(config, system, output, cv, options, *, return_data):
    return collect_async_walkers(
        META_WALKER_SPEC, config, system, output, cv, options, return_data=return_data
    )
