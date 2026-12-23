"""Pure NumPy time-series correlation and rate-support constants/helpers."""

from __future__ import annotations

import math

import numpy as np

DEFAULT_MIN_WEIGHT_ESS = 2.0
DEFAULT_MIN_ENDPOINT_ESS = 2.0
DEFAULT_MAX_CENTER_DISPLACEMENT_SIGMA = 20.0


def histogram_centers(edges):
    edges = np.asarray(edges, float)
    return 0.5 * (edges[1:] + edges[:-1])


def uniform_edges(bins, ranges):
    lower, upper = (float(v) for v in ranges)
    return np.linspace(lower, upper, int(bins) + 1)


def preflight_message(name, point, edges, *, option):
    """Return an actionable error when ``point`` lies outside bin centers."""
    centers = histogram_centers(edges)
    if centers[0] - 1e-12 <= point <= centers[-1] + 1e-12:
        return None
    width = float(edges[1] - edges[0])
    side = "below the first" if point < centers[0] else "above the last"
    if point > centers[-1]:
        needed = point + 0.5 * width
        fix = (f"extend the upper histogram edge to at least {needed:.10g} "
               f"(keeping the bin width {width:.6g} requires "
               f"{math.ceil((needed - edges[0]) / width - 1e-9)} bins) or lower the endpoint "
               f"to the last center {centers[-1]:.10g}")
    else:
        needed = point - 0.5 * width
        fix = (f"extend the lower histogram edge to at most {needed:.10g} "
               f"(keeping the bin width {width:.6g} requires "
               f"{math.ceil((edges[-1] - needed) / width - 1e-9)} bins) or raise the endpoint "
               f"to the first center {centers[0]:.10g}")
    return (
        f"{name}={point:.10g} lies {side} histogram bin center: {option} gives "
        f"{len(centers)} bins on [{edges[0]:.10g}, {edges[-1]:.10g}] whose centers span "
        f"[{centers[0]:.10g}, {centers[-1]:.10g}]. A histogram PMF is defined only at "
        f"bin centers and is never clipped or extrapolated; {fix}."
    )


def statistical_inefficiency(series):
    """Initial-positive-sequence estimate; a diagnostic, not proof of mixing."""
    x = np.asarray(series, float)
    if x.ndim == 2:
        return max(statistical_inefficiency(x[:, i]) for i in range(x.shape[1]))
    n = len(x)
    if n < 4:
        return 1.0
    x = x - x.mean()
    var = float(x @ x / n)
    if var <= np.finfo(float).tiny:
        return float(n)
    nfft = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(x, nfft)
    ac = np.fft.irfft(spec * spec.conj(), nfft)[:n]
    ac = ac / (np.arange(n, 0, -1) * var)
    total = 0.0
    for lag in range(1, n - 1, 2):
        pair = ac[lag] + ac[lag + 1]
        if not np.isfinite(pair) or pair <= 0:
            break
        total += pair
    return float(np.clip(1 + 2 * total, 1, n))


def cv_statistical_inefficiency(values, periods=None):
    """Estimate the slowest resolved linear/amplitude CV correlation."""
    values = np.asarray(values, float)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or min(values.shape) == 0 or not np.isfinite(values).all():
        raise ValueError("CV correlation requires finite nonempty [N,D] values")
    periods = (None,) * values.shape[1] if periods is None else tuple(periods)
    if len(periods) != values.shape[1] or any(
        p is not None and (not np.isscalar(p) or not np.isfinite(p) or p <= 0)
        for p in periods
    ):
        raise ValueError("periods must contain one positive finite number or None per CV")
    gs = []
    for j, period in enumerate(periods):
        if period is None:
            coordinate = values[:, j]
            gs.append(statistical_inefficiency(coordinate))
            square = (coordinate - coordinate.mean())**2
            if (np.ptp(square) > 16 * np.finfo(float).eps * np.max(square)
                    and np.var(square) > np.finfo(float).tiny):
                gs.append(statistical_inefficiency(square))
        else:
            angle = 2 * np.pi * (values[:, j] % period) / period
            traces = (np.sin(angle), np.cos(angle), np.sin(2 * angle), np.cos(2 * angle))
            varying = [trace for trace in traces if np.ptp(trace) > 16 * np.finfo(float).eps]
            gs.extend(statistical_inefficiency(trace) for trace in varying)
            if not varying:
                gs.append(statistical_inefficiency(np.zeros(len(values))))
    return float(max(gs))
