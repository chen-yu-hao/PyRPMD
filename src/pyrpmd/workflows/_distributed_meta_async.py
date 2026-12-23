"""Distributed shared-metadynamics async walker runner."""
from __future__ import annotations

from ..sampling.walker_exchange import mpi_world
from ._distributed_meta_async_io import (  # noqa: F401
    _async_identity,
    _async_path,
    _collect_async,
    _new_async_bias,
    _read_async_walker,
)
from ._distributed_meta_common import META_WALKER_SPEC
from ._distributed_walkers import peer_logs_changed, run_async_walker


def _peer_logs_changed(exchange):
    return peer_logs_changed(exchange)


def _run_async(config, system, output, *, return_data=False):
    return run_async_walker(
        META_WALKER_SPEC, config, system, output, mpi_world_fn=mpi_world, return_data=return_data
    )
