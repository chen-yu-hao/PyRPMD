"""Shared PES evaluation and finite-difference Hessian helpers for TS preparation."""
from __future__ import annotations

import numpy as np


def _potential_values(provider, q):
    from ..potentials import as_potential
    from ..potentials.base import PotentialError, coordinates, evaluate_checked

    wrapped = as_potential(provider)
    try:
        batch = coordinates(np.asarray(q)[None])
        r = evaluate_checked(wrapped, batch)
    except PotentialError as error:
        raise ValueError(f"PES failed during transition-state preparation: {error}") from error
    # Retain this evaluation across later PES calls. Compiled and Python
    # providers may overwrite their force buffers when evaluating the next
    # finite-difference displacement.
    return float(r.energy[0]), np.array(r.forces[0], dtype=float, copy=True)


def _can_batch_independent_frames(potential):
    """Return True when stacking arbitrary independent frames into one evaluate() call is safe."""
    from collections.abc import Mapping

    meta = getattr(potential, "metadata", None)
    if isinstance(meta, Mapping):
        caps = meta.get("capabilities", {})
        caps = caps if isinstance(caps, Mapping) else {}
        if (
            meta.get("batch_independent") is False
            or meta.get("trajectory_batch_safe") is False
            or any(
                src.get(key) is True
                for src in (meta, caps)
                for key in (
                    "stateful",
                    "history_dependent",
                    "time_dependent",
                    "coupled_frames",
                    "ring_polymer_coupled",
                )
            )
        ):
            return False
    if getattr(potential, "batched", None) is False or getattr(potential, "_resolved_batched", None) is False:
        return False
    return True


def _potential_batch(provider, coords):
    """Evaluate a batch of geometries in one PES call, copying outputs immediately."""
    from ..potentials import as_potential
    from ..potentials.base import PotentialError, coordinates, evaluate_checked

    wrapped = as_potential(provider)
    batch = coordinates(np.asarray(coords, dtype=float))
    if len(batch) > 1 and not _can_batch_independent_frames(wrapped):
        energies = np.empty(len(batch), dtype=float)
        forces = np.empty_like(batch)
        for idx in range(len(batch)):
            energies[idx], forces[idx] = _potential_values(wrapped, batch[idx])
        return energies, forces
    try:
        r = evaluate_checked(wrapped, batch)
        return np.array(r.energy, dtype=float, copy=True), np.array(r.forces, dtype=float, copy=True)
    except PotentialError as error:
        if len(batch) > 1 and "shape mismatch" in str(error):
            energies = np.empty(len(batch), dtype=float)
            forces = np.empty_like(batch)
            for idx in range(len(batch)):
                energies[idx], forces[idx] = _potential_values(wrapped, batch[idx])
            return energies, forces
        raise ValueError(f"PES failed during transition-state preparation: {error}") from error
    except (ValueError, TypeError):
        if len(batch) <= 1:
            raise
        energies = np.empty(len(batch), dtype=float)
        forces = np.empty_like(batch)
        for idx in range(len(batch)):
            energies[idx], forces[idx] = _potential_values(wrapped, batch[idx])
        return energies, forces


def numerical_hessian(provider, geometry, step=1e-4):
    from ..potentials import as_potential
    from ..potentials.base import coordinates

    q = coordinates(np.asarray(geometry)[None])[0]
    if isinstance(step, (bool, np.bool_)) or not np.isscalar(step) or not np.isfinite(step) or step <= 0:
        raise ValueError("Hessian displacement must be positive and finite")
    wrapped = as_potential(provider)
    analytic = getattr(wrapped, "hessian", getattr(provider, "hessian", None))
    if callable(analytic):
        n = len(q)
        raw = np.asarray(analytic(q[None]))
        if raw.shape == (1, n, 3, n, 3) or raw.shape == (n, 3, n, 3):
            mat = raw.reshape(3 * n, 3 * n)
        elif raw.shape == (1, 3 * n, 3 * n) or raw.shape == (3 * n, 3 * n):
            mat = raw.reshape(3 * n, 3 * n)
        else:
            raise ValueError("potential.hessian returned an invalid Hessian shape")
        mat = np.array(mat, dtype=float, copy=True)
        if not np.isfinite(mat).all():
            raise ValueError("potential.hessian returned nonfinite values")
        if not np.allclose(mat, mat.T, rtol=1e-8, atol=1e-12):
            raise ValueError("potential.hessian returned a nonsymmetric matrix")
        return 0.5 * (mat + mat.T)
    flat = q.ravel()
    dim = flat.size
    batch = np.broadcast_to(flat, (2 * dim, dim)).copy()
    idx = np.arange(dim)
    batch[idx, idx] += step
    batch[dim + idx, idx] -= step
    _, forces = _potential_batch(wrapped, batch.reshape((2 * dim,) + q.shape))
    fp = forces[:dim].reshape(dim, dim)
    fm = forces[dim:].reshape(dim, dim)
    h = -(fp - fm).T / (2.0 * step)
    return 0.5 * (h + h.T)


