"""Pure workflow helpers for consuming a resolved warm-start configuration."""

from __future__ import annotations

import numpy as np


def initial_ring(config, system, beads=None):
    """Return the fresh-start ring coordinates for a supported workflow."""
    beads = int(config["beads"] if beads is None else beads)
    record = config.get("warm_start")
    if not record:
        return np.repeat(system.geometry[None], beads, axis=0)
    q = np.array(record["configuration"], dtype=float)
    if q.shape != (beads, system.natoms, 3) or not np.isfinite(q).all():
        raise ValueError("warm-start configuration does not match the run's beads and atoms")
    return q


def initial_hills(config):
    """Imported initial metadynamics hills, or None."""
    record = config.get("warm_start") or {}
    bias = record.get("initial_bias")
    return None if not bias else bias["hills"]
