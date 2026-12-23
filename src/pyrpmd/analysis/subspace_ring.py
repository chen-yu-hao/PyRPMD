"""Vectorized normal-mode ring polymer representation for subspace models."""

from __future__ import annotations

import numpy as np

from .subspace_model import SubspaceModel


def normal_mode_matrix(nbeads: int) -> np.ndarray:
    """Real orthonormal bead-to-normal-mode matrix; column 0 is the centroid."""
    p = int(nbeads)
    j = np.arange(p)
    matrix = np.empty((p, p))
    matrix[:, 0] = 1.0 / np.sqrt(p)
    for column in range(1, p):
        if 2 * column < p:
            matrix[:, column] = np.sqrt(2.0 / p) * np.cos(2 * np.pi * j * column / p)
        elif 2 * column == p:
            matrix[:, column] = np.where(j % 2, -1.0, 1.0) / np.sqrt(p)
        else:
            matrix[:, column] = np.sqrt(2.0 / p) * np.sin(2 * np.pi * j * column / p)
    return matrix


def free_ring_frequencies(nbeads: int, beta: float) -> np.ndarray:
    """Exact free ring-polymer frequencies at inverse temperature ``beta``."""
    p = int(nbeads)
    beta_p = float(beta) / p
    k = np.arange(p)
    modes = np.where(2 * k <= p, k, p - k)
    return (2.0 / beta_p) * np.sin(np.pi * modes / p)


class _RingPolymer:
    """Vectorized ring polymers ``[batch, bead, dimension]`` in normal modes."""

    def __init__(self, model: SubspaceModel, beta: float, nbeads: int):
        self.model = model
        self.beta = float(beta)
        self.p = int(nbeads)
        self.d = model.dimension
        self.beta_p = self.beta / self.p
        self.mass = np.asarray(model.masses, dtype=float)
        self.c = normal_mode_matrix(self.p)
        self.omega = free_ring_frequencies(self.p, self.beta)
        self.momentum_scale = np.sqrt(self.mass / self.beta_p)
        self.backend = "python"
        self.native_steps = self.python_steps = self.python_pes_calls = 0
        self.threads_used = 1
        self.fallback_reason = None

    def beads(self, modes):
        return np.einsum("jk,bkd->bjd", self.c, modes)

    def modes(self, beads):
        return np.einsum("jk,bjd->bkd", self.c, beads)

    def potential(self, modes):
        self.python_pes_calls += 1
        energy, gradient = self.model.energy_and_gradient(self.beads(modes))
        if not np.isfinite(energy).all() or not np.isfinite(gradient).all():
            raise FloatingPointError("subspace potential returned non-finite values")
        return energy.sum(axis=1), gradient

    def spring(self, modes):
        return 0.5 * np.sum(self.mass[None, None, :] * (self.omega[None, :, None] * modes) ** 2, axis=(1, 2))

    def kinetic(self, momenta):
        return 0.5 * np.sum(momenta**2 / self.mass[None, None, :], axis=(1, 2))

    def free_propagator(self, dt):
        w = self.omega[:, None] * np.ones((1, self.d))
        m = np.ones((self.p, 1)) * self.mass[None, :]
        cos = np.cos(w * dt)
        sin = np.sin(w * dt)
        with np.errstate(divide="ignore", invalid="ignore"):
            q_from_p = np.where(w > 0, sin / (m * w), dt / m)
        p_from_q = -m * w * sin
        return cos, q_from_p, p_from_q

    def step(self, modes, momenta, force, dt, propagator, constrained):
        self.python_steps += len(modes)
        momenta = momenta + 0.5 * dt * force
        cos, q_from_p, p_from_q = propagator
        modes, momenta = cos * modes + q_from_p * momenta, p_from_q * modes + cos * momenta
        energy, gradient = self.potential(modes)
        force = -self.modes(gradient)
        if constrained:
            force[:, 0, 0] = 0.0
        momenta = momenta + 0.5 * dt * force
        return modes, momenta, force, energy, gradient

    def propagate(self, modes, momenta, force, dt, propagator, constrained, steps, *, surface=None):
        side = None if surface is None else np.empty((steps + 1, len(modes)), dtype=bool)
        if side is not None:
            side[0] = modes[:, 0, 0] / np.sqrt(self.p) > surface
        for step in range(steps):
            trial = self.step(modes, momenta, force, dt, propagator, constrained)
            modes, momenta, force = trial[:3]
            if side is not None:
                side[step + 1] = modes[:, 0, 0] / np.sqrt(self.p) > surface
        return trial, side

    def sample_momenta(self, rng, batch, constrained):
        momenta = rng.normal(size=(batch, self.p, self.d)) * self.momentum_scale[None, None, :]
        if constrained:
            momenta[:, 0, 0] = 0.0
        return momenta
