"""Periodic Gaussian links with bounded image-sum truncation.

For a row lattice B and alpha > 0 this module evaluates
``sum_n exp(-alpha * |d + n B|**2)`` and the first two displacement
moments of that sum.  These are different from derivatives of a quadratic
minimum-image spring.  Orthogonal periodic directions are separable; broad
Gaussians use the Poisson-dual sum, including the small-volume limit.

The reported bounds concern omitted terms, not floating-point roundoff.
Their scope is one link: relative kernel error, absolute first-moment error
in units alpha**(-1/2), and Frobenius second-moment error divided by
``alpha**(-1) + ||second_moment||``.  A uniform bound over the fractional
cell determines a fixed cutoff, so differentiating the retained sum does
not differentiate a position-dependent cutoff.  General skew cells may
exhaust the explicit summation budget and then fail rather than silently
switching to a minimum-image approximation.

See Higer, Feldman and Hirshberg (2025), arXiv:2501.17618, for periodic
bosonic link factorization.  Poisson duality is applied to the same links.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math

import numpy as np
from scipy.special import log_ndtr


DEFAULT_WINDING_TOLERANCE = 1e-12
DEFAULT_WINDING_MAX_TERMS = 100000
_MAX_CACHED_TERMS = 1000000
_PAIR_CHUNK = 262144
_LOG_TWO = math.log(2.0)
_LOG_PI = math.log(math.pi)
_NEG_INF = float("-inf")


def validate_winding_options(tolerance, max_terms, periodic_mode=None):
    """Validate numerical controls, including controls supplied to old modes."""
    if (isinstance(tolerance, (bool, np.bool_)) or not np.isscalar(tolerance)
            or not isinstance(tolerance, (int, float, np.integer, np.floating))):
        raise ValueError("winding_tolerance must be a finite real number in (0,1)")
    tolerance = float(tolerance)
    if not math.isfinite(tolerance) or not 0 < tolerance < 1:
        raise ValueError("winding_tolerance must be a finite real number in (0,1)")
    if (isinstance(max_terms, (bool, np.bool_))
            or not isinstance(max_terms, (int, np.integer))
            or not 1 <= max_terms <= _MAX_CACHED_TERMS):
        raise ValueError(f"winding_max_terms must be an integer in [1,{_MAX_CACHED_TERMS}]")
    max_terms = int(max_terms)
    if periodic_mode != "full_winding" and (
            tolerance != DEFAULT_WINDING_TOLERANCE or max_terms != DEFAULT_WINDING_MAX_TERMS):
        raise ValueError("winding controls require periodic_mode='full_winding'")
    return tolerance, max_terms


def _logadd(*values):
    out = _NEG_INF
    for value in values:
        out = float(np.logaddexp(out, value))
    return out


def _log_zero_tail(c, cutoff, shift):
    """Two-sided Gaussian tail <= twice (first term + tail integral)."""
    x = cutoff + 1 - shift
    z = math.sqrt(c) * x
    exponent = -(z * z)
    log_erfc = _LOG_TWO + float(log_ndtr(-math.sqrt(2.0) * z))
    integral = 0.5 * _LOG_PI - _LOG_TWO - 0.5 * math.log(c) + log_erfc
    return _LOG_TWO + _logadd(exponent, integral)


def _log_square_tail(c, cutoff):
    """Two-sided n**2 exp(-c n**2) tail, for c >= pi and cutoff >= 0."""
    x = cutoff + 1
    z = math.sqrt(c) * x
    exponent = -(z * z)
    log_erfc = _LOG_TWO + float(log_ndtr(-math.sqrt(2.0) * z))
    return _LOG_TWO + _logadd(2 * math.log(x) + exponent,
        math.log(x) + exponent - _LOG_TWO - math.log(c),
        0.5 * _LOG_PI - 2 * _LOG_TWO - 1.5 * math.log(c) + log_erfc)


def _cube_tails(k, log_s0, log_s2, log_t0, log_t2):
    log_r0 = math.log(k) + log_t0 + (k - 1) * log_s0
    first = log_t2 + (k - 1) * log_s0
    second = (math.log(k - 1) + log_t0 + log_s2 + (k - 2) * log_s0
              if k > 1 else _NEG_INF)
    return log_r0, math.log(k) + _logadd(first, second)


def _bound_float(value):
    # Positive subnormal output remains conservative when exp underflows.
    return max(float(np.exp(value)), float(np.nextafter(0.0, 1.0)))


@dataclass(frozen=True)
class WindingMoments:
    log_kernel: np.ndarray
    mean_displacement: np.ndarray
    second_moment: np.ndarray


_TRI_I = (0, 0, 0, 1, 1, 2)
_TRI_J = (0, 1, 2, 1, 2, 2)


def _expand_sym3(tri):
    out = np.empty((tri.shape[0], 3, 3), dtype=np.float64)
    out[:, 0, 0] = tri[:, 0]
    out[:, 0, 1] = out[:, 1, 0] = tri[:, 1]
    out[:, 0, 2] = out[:, 2, 0] = tri[:, 2]
    out[:, 1, 1] = tri[:, 3]
    out[:, 1, 2] = out[:, 2, 1] = tri[:, 4]
    out[:, 2, 2] = tri[:, 5]
    return out


class _LatticePlan:
    """One k-dimensional periodic subspace, in dimensionless coordinates."""

    def __init__(self, basis, alpha, tolerance, max_terms):
        self.basis = np.array(basis, dtype=float, copy=True)
        self.alpha = alpha
        self.sqrt_alpha = math.sqrt(alpha)
        self.k = len(basis)
        u, singular, vt = np.linalg.svd(self.basis, full_matrices=False)
        self.u, self.singular, self.vt = u, singular, vt
        self.projector = vt.T @ vt
        log_c = math.log(alpha) + 2 * math.log(singular[-1])
        log_C = math.log(alpha) + 2 * math.log(singular[0])
        log_dual_c = 2 * _LOG_PI - log_C
        self.representation = "reciprocal" if log_dual_c >= _LOG_PI else "direct"
        if self.representation == "reciprocal":
            self.log_c, self.log_C = log_dual_c, 2 * _LOG_PI - log_c
            # A smaller c gives a conservative tail bound even when the true
            # dimensionless reciprocal spacing overflows a floating scalar.
            self.c = math.exp(min(self.log_c, math.log(1e6)))
            self.log_prefactor = 0.5 * self.k * (_LOG_PI - math.log(alpha)) - float(np.log(singular).sum())
            self.log_s0 = _logadd(0.0, _log_zero_tail(self.c, 0, 0.0))
            self.log_s2 = _log_square_tail(self.c, 0)
            off_diagonal = math.expm1(self.k * self.log_s0)
            if off_diagonal >= 1:
                raise ValueError("reciprocal winding denominator has no positive certified bound")
            self.log_lower = math.log1p(-off_diagonal)
        else:
            if not math.isfinite(log_c) or log_c < math.log(np.finfo(float).tiny):
                raise ValueError("periodic Gaussian is too anisotropic for a reliable direct winding sum")
            if log_C > math.log(np.finfo(float).max) - 8:
                raise ValueError("periodic Gaussian spring scale overflows float64")
            self.c = math.exp(log_c)
            self.log_c, self.log_C = log_c, log_C
            self.log_s0 = _logadd(0.0, _log_zero_tail(self.c, 0, 0.5))
            log_coefficient = _logadd(math.log(4.0) - 1 - log_c, _LOG_TWO)
            self._log_square_coefficient = log_coefficient
            self.log_s2 = log_coefficient + _logadd(0.0, _log_zero_tail(self.c / 2, 0, 0.5))
            corners = np.array(list(itertools.product((-0.5, 0.5), repeat=self.k)))
            scaled = self.sqrt_alpha * (corners @ self.basis)
            self.log_lower = -float(np.max(np.sum(scaled * scaled, axis=1)))
        cutoff = 0
        while (2 * cutoff + 1) ** self.k <= max_terms:
            logs = self._error_logs(cutoff)
            if max(logs) <= math.log(tolerance):
                break
            cutoff += 1
        else:
            raise ValueError("full_winding sum exceeds winding_max_terms before its truncation bounds reach winding_tolerance")
        self.cutoff = cutoff
        self.terms = (2 * cutoff + 1) ** self.k
        self.error_bounds = tuple(_bound_float(value) for value in logs)
        self.indices = np.asarray(list(itertools.product(range(-cutoff, cutoff + 1), repeat=self.k)), dtype=float)
        self._frac_matrix = np.ascontiguousarray((vt.T / singular) @ u.T)
        self._scaled_basis = np.ascontiguousarray(self.sqrt_alpha * self.basis)
        if self.representation == "direct":
            self.vectors = np.ascontiguousarray(self.indices @ self._scaled_basis)
            self._vec_sq = np.ascontiguousarray(np.sum(self.vectors * self.vectors, axis=1))
            self._vec_outer_tri = np.ascontiguousarray(
                self.vectors[:, _TRI_I] * self.vectors[:, _TRI_J]
            )
            self._n_1d = np.arange(-cutoff, cutoff + 1, dtype=np.float64) if self.k == 1 else None
        elif cutoff:
            # Dimensionless reciprocal vectors g/(2 sqrt(alpha)).
            self.vectors = np.ascontiguousarray((self.indices @ u / singular) @ vt * (math.pi / self.sqrt_alpha))
            exponent = np.sum(self.vectors * self.vectors, axis=1)
            self.weights = np.exp(-exponent)
            mid = self.terms // 2
            self._pos_indices = np.ascontiguousarray(self.indices[mid + 1:])
            self._pos_vectors = np.ascontiguousarray(self.vectors[mid + 1:])
            self._pos_w2 = np.ascontiguousarray(2.0 * self.weights[mid + 1:])
            self._pos_w2_outer_tri = np.ascontiguousarray(
                self._pos_vectors[:, _TRI_I] * self._pos_vectors[:, _TRI_J] * self._pos_w2[:, None]
            )
            self._pos_w2_vec = np.ascontiguousarray(self._pos_vectors * self._pos_w2[:, None])
            if self.k == 1:
                self._n_pos_1d = np.arange(1, cutoff + 1, dtype=np.float64)
                g_pos = self._n_pos_1d * (math.pi / (float(singular[0]) * self.sqrt_alpha))
                self._w2_1d = 2.0 * np.exp(-(g_pos * g_pos))
                self._w2_g_1d = self._w2_1d * g_pos
                self._w2_g2_1d = self._w2_1d * (g_pos * g_pos)
        else:
            self.vectors = np.zeros((1, 3))
            self.weights = np.ones(1)

    def evaluate_1d(self, scalar_x):
        """Exact 1D scalar path for separable orthogonal periodic axes."""
        length = float(self.singular[0])
        fractional = scalar_x / length
        if not np.isfinite(fractional).all() or np.any(np.abs(fractional) > 2 ** 48):
            raise ValueError("displacement is too large for reliable winding fractional coordinates")
        fractional -= np.rint(fractional)
        count = len(scalar_x)
        if self.representation == "reciprocal" and self.cutoff == 0:
            return (
                np.full(count, self.log_prefactor),
                np.zeros(count),
                np.full(count, 0.5 / self.alpha),
            )
        log_k = np.empty(count)
        mu = np.empty(count)
        s2 = np.empty(count)
        n_terms = self.terms if self.representation == "direct" else self.cutoff
        chunk = max(1, _PAIR_CHUNK // max(1, n_terms))
        if self.representation == "direct":
            scale_l = self.sqrt_alpha * length
            n_1d = self._n_1d
            inv_sq_a = 1.0 / self.sqrt_alpha
            inv_a = 1.0 / self.alpha
            for first in range(0, count, chunk):
                stop = min(count, first + chunk)
                v = scale_l * (fractional[first:stop, None] + n_1d[None, :])
                exp_arg = v * v
                offset = np.min(exp_arg, axis=1)
                w = np.exp(-(exp_arg - offset[:, None]))
                tot = w.sum(axis=1)
                w /= tot[:, None]
                log_k[first:stop] = -offset + np.log(tot)
                mu[first:stop] = np.sum(w * v, axis=1) * inv_sq_a
                s2[first:stop] = np.sum(w * exp_arg, axis=1) * inv_a
        else:
            two_pi = 2.0 * math.pi
            n_pos = self._n_pos_1d
            w2 = self._w2_1d
            w2_g = self._w2_g_1d
            w2_g2 = self._w2_g2_1d
            inv_sq_a = 1.0 / self.sqrt_alpha
            inv_a = 1.0 / self.alpha
            for first in range(0, count, chunk):
                stop = min(count, first + chunk)
                phase = (two_pi * fractional[first:stop, None]) * n_pos[None, :]
                c = np.cos(phase)
                denom = 1.0 + np.einsum("bt,t->b", c, w2, optimize=False)
                if not np.isfinite(denom).all() or np.any(denom <= 0):
                    raise ValueError("reciprocal winding kernel lost its positive denominator")
                s = np.sin(phase)
                log_k[first:stop] = self.log_prefactor + np.log(denom)
                mu[first:stop] = (np.einsum("bt,t->b", s, w2_g, optimize=False) / denom) * inv_sq_a
                s2[first:stop] = (0.5 - np.einsum("bt,t->b", c, w2_g2, optimize=False) / denom) * inv_a
        return log_k, mu, s2

    def _error_logs(self, cutoff):
        if self.representation == "direct":
            log_t0 = _log_zero_tail(self.c, cutoff, 0.5)
            log_t2 = self._log_square_coefficient + _log_zero_tail(self.c / 2, cutoff, 0.5)
            r0, rsq = _cube_tails(self.k, self.log_s0, self.log_s2, log_t0, log_t2)
            r0 -= self.log_lower
            r2 = self.log_C + rsq - self.log_lower
            log_inside_radius2 = self.log_C + math.log(self.k) + 2 * math.log(cutoff + 0.5)
            e1 = _logadd(0.5 * (r0 + r2), 0.5 * log_inside_radius2 + r0)
            e2 = _logadd(r2, log_inside_radius2 + r0)
        else:
            log_t0 = _log_zero_tail(self.c, cutoff, 0.0)
            log_t2 = _log_square_tail(self.c, cutoff)
            r0, rsq = _cube_tails(self.k, self.log_s0, self.log_s2, log_t0, log_t2)
            total_sq = math.log(self.k) + self.log_s2 + (self.k - 1) * self.log_s0
            tail_first = 0.5 * (self.log_C + r0 + rsq)
            total_first = 0.5 * (self.log_C + self.k * self.log_s0 + total_sq)
            total_second = self.log_C + total_sq
            e1 = _logadd(tail_first, total_first - self.log_lower + r0) - self.log_lower
            e2 = _logadd(self.log_C + rsq, total_second - self.log_lower + r0) - self.log_lower
            r0 -= self.log_lower
        # Adding a deterministic perpendicular vector introduces cross terms.
        # 2|perp|/(1+|perp|^2) <= 1 controls their normalized matrix error.
        return r0, e1, _logadd(e2, e1)

    def evaluate(self, flat):
        fractional = np.einsum("bi,ij->bj", flat, self._frac_matrix, optimize=False)
        if not np.isfinite(fractional).all() or np.any(np.abs(fractional) > 2 ** 48):
            raise ValueError("displacement is too large for reliable winding fractional coordinates")
        fractional -= np.rint(fractional)
        has_perp = self.k < 3
        if has_perp:
            proj = np.einsum("bi,ji->bj", flat, self.vt, optimize=False)
            perpendicular = flat - np.einsum("bk,kj->bj", proj, self.vt, optimize=False)
            perp_scaled = self.sqrt_alpha * perpendicular
        count = len(flat)
        log_kernel = np.empty(count)
        mean = np.empty((count, 3))
        second = np.empty((count, 3, 3))
        n_terms = self.terms if self.representation == "direct" else max(1, self.terms // 2)
        chunk = max(1, _PAIR_CHUNK // n_terms)
        inv_sq_a = 1.0 / self.sqrt_alpha
        inv_a = 1.0 / self.alpha
        for first in range(0, count, chunk):
            stop = min(count, first + chunk)
            t = fractional[first:stop]
            if self.representation == "direct":
                r0 = np.einsum("bk,kj->bj", t, self._scaled_basis, optimize=False)
                r0_sq = np.sum(r0 * r0, axis=1, keepdims=True)
                dot_rv = np.einsum("bj,tj->bt", r0, self.vectors, optimize=False)
                exponent = r0_sq + self._vec_sq[None, :] + 2.0 * dot_rv
                offset = np.min(exponent, axis=1)
                weights = np.exp(-(exponent - offset[:, None]))
                total = weights.sum(axis=1)
                weights /= total[:, None]
                v_mean = np.einsum("bt,tj->bj", weights, self.vectors, optimize=False)
                parallel_mean = r0 + v_mean
                v_second = _expand_sym3(
                    np.einsum("bt,tj->bj", weights, self._vec_outer_tri, optimize=False)
                )
                cross = r0[:, :, None] * v_mean[:, None, :]
                parallel_second = (
                    r0[:, :, None] * r0[:, None, :]
                    + (cross + cross.swapaxes(1, 2))
                    + v_second
                )
                logarithm = -offset + np.log(total)
            elif self.cutoff == 0:
                parallel_mean = np.zeros((stop - first, 3))
                parallel_second = np.broadcast_to(0.5 * self.projector, (stop - first, 3, 3))
                logarithm = np.full(stop - first, self.log_prefactor)
            else:
                phase = (2.0 * math.pi) * np.einsum("bk,tk->bt", t, self._pos_indices, optimize=False)
                c = np.cos(phase)
                denominator = 1.0 + np.einsum("bt,t->b", c, self._pos_w2, optimize=False)
                if not np.isfinite(denominator).all() or np.any(denominator <= 0):
                    raise ValueError("reciprocal winding kernel lost its positive denominator")
                s = np.sin(phase)
                inv_denom = 1.0 / denominator
                parallel_mean = (
                    np.einsum("bt,tj->bj", s, self._pos_w2_vec, optimize=False)
                    * inv_denom[:, None]
                )
                parallel_second = (
                    0.5 * self.projector
                    - _expand_sym3(
                        np.einsum("bt,tj->bj", c, self._pos_w2_outer_tri, optimize=False)
                    ) * inv_denom[:, None, None]
                )
                logarithm = self.log_prefactor + np.log(denominator)
            if has_perp:
                perp = perp_scaled[first:stop]
                log_kernel[first:stop] = logarithm - np.sum(perp * perp, axis=1)
                mean[first:stop] = (parallel_mean + perp) * inv_sq_a
                second[first:stop] = (
                    parallel_second
                    + perp[:, :, None] * perp[:, None, :]
                    + perp[:, :, None] * parallel_mean[:, None, :]
                    + parallel_mean[:, :, None] * perp[:, None, :]
                ) * inv_a
            else:
                log_kernel[first:stop] = logarithm
                mean[first:stop] = parallel_mean * inv_sq_a
                second[first:stop] = parallel_second * inv_a
        return WindingMoments(log_kernel, mean, second)


class GaussianWindingKernel:
    """Cached full-winding link evaluator with a fixed per-link term budget.

    In an orthogonal cell the budget counts the sum of evaluated 1D terms;
    for a skew cell it counts the k-dimensional vector terms. Link batches
    target at most 262144 link/term pairs; a single link with more terms is
    evaluated on its own. The actual upper bound is reported in metadata.
    At most one million vector terms may be cached, independently of the
    requested numerical tolerance, which also bounds the largest pair batch.
    """

    def __init__(self, geometry, alpha, *, tolerance=DEFAULT_WINDING_TOLERANCE,
                 max_terms=DEFAULT_WINDING_MAX_TERMS):
        self.tolerance, self.max_terms = validate_winding_options(tolerance, max_terms, "full_winding")
        if (isinstance(alpha, (bool, np.bool_)) or not np.isscalar(alpha)
                or not isinstance(alpha, (int, float, np.integer, np.floating))
                or not np.isfinite(alpha) or alpha <= 0):
            raise ValueError("periodic Gaussian alpha must be finite and positive")
        self.alpha = float(alpha)
        if not geometry.pbc.any():
            raise ValueError("full_winding requires at least one periodic direction")
        self.geometry = geometry
        # The MIC geometry deliberately tolerates a small angular error in its
        # orthogonal fast path. A full Gaussian must not discard a real shear:
        # alpha can amplify that error beyond the declared truncation bound.
        # Rotated floating-point cells with nonzero cross products use the
        # general lattice sum; exactly orthogonal rows retain separability.
        gram = geometry.basis @ geometry.basis.T
        self.separable = np.array_equal(gram, np.diag(np.diag(gram)))
        k = len(geometry.basis)
        if self.separable:
            self.plans = tuple(_LatticePlan(row[None], self.alpha,
                self.tolerance / (16 * k), self.max_terms) for row in geometry.basis)
        else:
            self.plans = (_LatticePlan(geometry.basis, self.alpha, self.tolerance, self.max_terms),)
        self.terms = sum(plan.terms for plan in self.plans)
        if self.terms > self.max_terms:
            raise ValueError("separable full_winding sum exceeds winding_max_terms")
        if self.separable:
            errors = np.asarray([plan.error_bounds for plan in self.plans])
            relative = math.expm1(float(np.log1p(errors[:, 0]).sum()))
            first = math.hypot(*errors[:, 1])
            second = float(errors[:, 2].sum()) + 2 * first + 2 * first * first
            self.error_bounds = (relative, first, second)
            self.unit = geometry.basis / np.sqrt(geometry.squared_lengths)[:, None]
            self._unit_outer = np.ascontiguousarray(
                (self.unit[:, :, None] * self.unit[:, None, :]).reshape(len(self.unit), 9)
            )
        else:
            self.error_bounds = self.plans[0].error_bounds
        if max(self.error_bounds) > self.tolerance:
            raise ValueError("combined winding truncation error exceeds winding_tolerance")
        self.metadata = {
            "target": "infinite_periodic_Gaussian_image_sum",
            "method": "orthogonal_separable" if self.separable else "reduced_skew_lattice",
            "representations": [plan.representation for plan in self.plans],
            "cutoffs": [plan.cutoff for plan in self.plans],
            "terms_per_link": self.terms,
            "term_budget_per_link": self.max_terms,
            "working_pair_budget": max(_PAIR_CHUNK, max(plan.terms for plan in self.plans)),
            "link_batch_pair_target": _PAIR_CHUNK,
            "tolerance": self.tolerance,
            "relative_kernel_truncation_bound": self.error_bounds[0],
            "dimensionless_first_moment_truncation_bound": self.error_bounds[1],
            "scaled_second_moment_truncation_bound": self.error_bounds[2],
            "bound_scope": "one_link_uniform_fractional_cell_excluding_float64_roundoff",
            "second_moment_scale": "alpha_inverse_plus_frobenius_norm_of_computed_second_moment",
        }

    def evaluate(self, displacements):
        value = np.asarray(displacements)
        if value.ndim < 1 or value.shape[-1] != 3 or value.dtype.kind not in "iuf":
            raise ValueError("winding displacements must be real arrays ending in 3")
        flat = np.asarray(value, dtype=float).reshape(-1, 3)
        if not np.isfinite(flat).all():
            raise ValueError("winding displacements must be finite")
        shape = value.shape[:-1]
        if not self.separable:
            result = self.plans[0].evaluate(flat)
        else:
            components = np.einsum("bj,kj->bk", flat, self.unit, optimize=False)
            k = len(self.unit)
            if k < 3:
                perpendicular = flat - np.einsum("bk,kj->bj", components, self.unit, optimize=False)
                logarithm = -self.alpha * np.sum(perpendicular * perpendicular, axis=1)
            else:
                perpendicular = None
                logarithm = np.zeros(len(flat), dtype=np.float64)
            mu_all = np.empty((len(flat), k), dtype=np.float64)
            var_all = np.empty((len(flat), k), dtype=np.float64)
            for index, plan in enumerate(self.plans):
                lk, mu_a, s2_a = plan.evaluate_1d(components[:, index])
                logarithm += lk
                mu_all[:, index] = mu_a
                var_all[:, index] = s2_a - mu_a * mu_a
            mean = np.einsum("bk,kj->bj", mu_all, self.unit, optimize=False)
            if perpendicular is not None:
                mean += perpendicular
            second = (
                mean[:, :, None] * mean[:, None, :]
                + np.einsum("bk,km->bm", var_all, self._unit_outer, optimize=False).reshape(-1, 3, 3)
            )
            result = WindingMoments(logarithm, mean, second)
        if (not np.isfinite(result.log_kernel).all()
                or not np.isfinite(result.mean_displacement).all()
                or not np.isfinite(result.second_moment).all()):
            raise ValueError("periodic Gaussian kernel or moments overflow float64")
        return WindingMoments(result.log_kernel.reshape(shape),
            result.mean_displacement.reshape(shape + (3,)),
            result.second_moment.reshape(shape + (3, 3)))


__all__ = ["GaussianWindingKernel", "WindingMoments"]
