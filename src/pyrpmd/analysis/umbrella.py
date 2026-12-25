"""Umbrella bias energies, density histograms, and Gaussian integration."""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from ..cv.bias import displacement


def umbrella_reduced_potentials(samples, centers, stiffness, beta, periods=None):
    x = np.asarray(samples, float)
    centers = np.asarray(centers, float)
    stiffness = np.asarray(stiffness, float)
    if stiffness.ndim == 2:
        stiffness = np.broadcast_to(stiffness, (len(centers),) + stiffness.shape)
    values = []
    for center, k in zip(centers, stiffness, strict=False):
        delta = displacement(x, center, periods)
        values.append(beta * 0.5 * np.einsum("ni,ij,nj->n", delta, k, delta))
    return np.asarray(values)


def _histogram(x, weights, edges, beta, min_count=1):
    mass, _ = np.histogramdd(x, bins=edges, weights=weights)
    count, _ = np.histogramdd(x, bins=edges)
    volumes = np.ones(tuple(len(e) - 1 for e in edges))
    for d, e in enumerate(edges):
        shape = [1] * len(edges)
        shape[d] = len(e) - 1
        volumes *= np.diff(e).reshape(shape)
    density = mass / volumes
    mask = (count < min_count) | (mass <= 0) | ~np.isfinite(density) | (density <= 0)
    f = np.full_like(mass, np.nan)
    f[~mask] = -np.log(density[~mask]) / beta
    if np.any(~mask):
        f[~mask] -= np.nanmin(f)
    return mass, density, count, f, mask


def _log_histogram_nd(x, log_weights, edges, beta, min_count=1):
    """Weighted ND density histogram accumulated in the log domain per cell."""
    pts = np.asarray(x, float)
    if pts.ndim == 1:
        pts = pts[:, None]
    n_samples, ndim = pts.shape
    lw = np.asarray(log_weights, float).reshape(-1)
    if lw.shape != (n_samples,):
        raise ValueError("one log weight per sample is required")
    finite_lw = np.isfinite(lw)
    if np.any(finite_lw):
        lw = lw - float(logsumexp(lw[finite_lw]))
    edge_list = [np.asarray(e, float) for e in edges]
    shape = tuple(len(e) - 1 for e in edge_list)
    total_bins = int(np.prod(shape))
    in_bounds = np.ones(n_samples, dtype=bool)
    flat = np.zeros(n_samples, dtype=np.int64)
    stride = 1
    log_volumes = np.zeros(shape, dtype=float)
    for axis in range(ndim - 1, -1, -1):
        e = edge_list[axis]
        nb = shape[axis]
        coord = pts[:, axis]
        idx = np.searchsorted(e, coord, side="right") - 1
        idx[coord == e[-1]] = nb - 1
        valid = np.isfinite(coord) & (idx >= 0) & (idx < nb)
        in_bounds &= valid
        flat += np.where(valid, idx, 0) * stride
        stride *= nb
        v_shape = [1] * ndim
        v_shape[axis] = nb
        log_volumes = log_volumes + np.log(np.diff(e)).reshape(v_shape)
    count = np.bincount(flat[in_bounds], minlength=total_bins).astype(float).reshape(shape)
    active = in_bounds & finite_lw
    peak = np.full(total_bins, -np.inf, dtype=float)
    total = np.zeros(total_bins, dtype=float)
    if np.any(active):
        b = flat[active]
        lwa = lw[active]
        np.maximum.at(peak, b, lwa)
        np.add.at(total, b, np.exp(lwa - peak[b]))
    with np.errstate(divide="ignore"):
        log_mass = np.where(total > 0.0, peak + np.log(total), -np.inf).reshape(shape)
    log_density = log_mass - log_volumes
    with np.errstate(over="ignore", under="ignore"):
        mass = np.exp(log_mass)
        density = np.exp(log_density)
    mask = (count < min_count) | ~np.isfinite(log_density)
    f = np.full(shape, np.nan, dtype=float)
    f[~mask] = -log_density[~mask] / beta
    if np.any(~mask):
        f[~mask] -= np.nanmin(f)
    return mass, density, count, f, mask, log_density


def umbrella_integration(samples, centers, kappa, beta, grid):
    """RPMDrate 1D Gaussian umbrella integration, using sampled mean/variance.

    Mathematical port of RPMDrate main.py computePotentialOfMeanForce,
    Copyright (c) 2012 Allen, Green, Suleimanov, MIT. Gaussian-window
    approximation is explicit; MBAR overlap must be inspected separately.
    """
    arrays = []
    for sample in samples:
        a = np.asarray(sample, float)
        if a.ndim == 2 and a.shape[1] == 1:
            a = a[:, 0]
        if a.ndim != 1 or len(a) < 2 or not np.isfinite(a).all():
            raise ValueError("UI samples must be finite scalar streams with >=2 points")
        arrays.append(a)
    if not arrays:
        raise ValueError("at least one umbrella stream is required")
    if np.ndim(beta) != 0 or not np.isfinite(beta) or beta <= 0:
        raise ValueError("UI beta must be finite and positive")
    centers = np.asarray(centers, float)
    if centers.shape not in ((len(arrays),), (len(arrays), 1)):
        raise ValueError("one scalar center per umbrella stream is required")
    centers = centers.reshape(-1)
    kappa = np.asarray(kappa, float)
    if kappa.size == 1 and kappa.ndim <= 2:
        kappa = np.full(len(arrays), float(kappa.reshape(-1)[0]))
    elif kappa.shape in ((len(arrays),), (len(arrays), 1)):
        kappa = kappa.reshape(-1)
    else:
        raise ValueError("UI kappa must be scalar or one scalar per stream")
    grid = np.asarray(grid, float)
    if (
        not np.isfinite(centers).all()
        or not np.isfinite(kappa).all()
        or np.any(kappa <= 0)
        or grid.ndim != 1
        or len(grid) < 2
        or not np.isfinite(grid).all()
        or np.any(np.diff(grid) <= 0)
    ):
        raise ValueError("invalid umbrella centers, stiffness, or increasing UI grid")
    means = np.array([x.mean() for x in arrays])
    variances = np.array([x.var() for x in arrays])
    # An absolute variance cutoff depends on the chosen CV unit: the same
    # physical distribution must remain valid after a linear coordinate change.
    if not np.isfinite(variances).all() or np.any(variances <= 0):
        raise ValueError("zero/nonfinite-variance umbrella stream")
    logs = (
        np.log([len(x) for x in arrays])[None]
        - 0.5 * np.log(2 * np.pi * variances)[None]
    )
    logs = logs - 0.5 * (grid[:, None] - means[None]) ** 2 / variances[None]
    weights = np.exp(logs - logsumexp(logs, axis=1)[:, None])
    gradients = (grid[:, None] - means[None]) / (beta * variances[None]) - kappa[
        None
    ] * (grid[:, None] - centers[None])
    derivative = np.sum(weights * gradients, axis=1)
    f = np.zeros_like(grid)
    f[1:] = np.cumsum(0.5 * np.diff(grid) * (derivative[:-1] + derivative[1:]))
    f -= f.min()
    if not np.isfinite(f).all() or not np.isfinite(derivative).all():
        raise FloatingPointError("nonfinite Gaussian UI curve")
    return f, derivative

histogram = _histogram
