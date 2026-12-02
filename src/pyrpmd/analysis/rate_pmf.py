"""Histogram-MBAR rate barriers and paired uncertainty diagnostics.

The estimator consumes samples already drawn in the rate-flux measure.
It never changes the sampling measure or infers physical convergence.
"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import copy
import hashlib
from itertools import islice
import os
from pathlib import Path
import warnings as _warnings

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree
from threadpoolctl import threadpool_limits

from .fes_statistics import (
    CV_CORRELATION_OBSERVABLES,
    _block_resample,
    _bootstrap_block_plan,
    cv_statistical_inefficiency,
)
from .mbar import _finite_logsumexp, _identical_rows, solve_mbar
from .mbar_problem import umbrella_problem
from .rate_support import (
    DEFAULT_MAX_CENTER_DISPLACEMENT_SIGMA,
    DEFAULT_MIN_ENDPOINT_ESS,
    DEFAULT_MIN_WEIGHT_ESS,
    classify_point,
    fit_log_weights,
    histogram_report,
    kish_ess,
    log_histogram,
    masked_runs,
    weight_diagnostics,
    window_anomalies,
)
from .umbrella import umbrella_integration


def _ordered_thread_map(function, tasks, max_workers):
    """Run independent analysis tasks with bounded, input-ordered results.

    ``Executor.map`` eagerly consumes its iterable. Bootstrap tasks can carry
    large index arrays, so eager submission would retain every draw in memory.
    Keep at most one task per worker in flight while still returning results in
    draw order. This also lets the coordinator start consuming results before
    all requested draws have been generated.
    """
    iterator = iter(tasks)
    results = []
    pending = {}
    next_index = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        try:
            while len(pending) < max_workers:
                try:
                    task = next(iterator)
                except StopIteration:
                    break
                pending[pool.submit(function, task)] = next_index
                next_index += 1
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                completed = sorted(done, key=pending.__getitem__)
                for future in completed:
                    index = pending.pop(future)
                    while len(results) <= index:
                        results.append(None)
                    results[index] = future.result()
                    try:
                        task = next(iterator)
                    except StopIteration:
                        continue
                    pending[pool.submit(function, task)] = next_index
                    next_index += 1
        except BaseException:
            for future in pending:
                future.cancel()
            raise
    return results


_SPARSE_PROB_EPS = 1e-25
_TREE_PAIR_EPS = 1e-30
_MAX_DF_SPAN = 12.0
_MAX_CHORD_ITERS = 25
_MAX_CACHE_BYTES_HARD = 256 * 1024 * 1024
_WORKER_ACCELERATOR_CACHE = (None, None)


def _advance_block_rng(counts, blocks, rng):
    """Advance ``rng`` identically to ``_block_resample`` without allocating indices."""
    for n, block in zip(counts, blocks):
        n_int = int(n)
        b = max(1, min(int(block), n_int))
        rng.integers(0, n_int, size=int(np.ceil(n_int / b)))


def _block_resample_indices(counts, blocks, offsets, rng):
    """Build circular-block resampled indices identically to ``_block_resample``."""
    parts = []
    for n, block, start in zip(counts, blocks, offsets[:-1]):
        n_int = int(n)
        b = max(1, min(int(block), n_int))
        starts = rng.integers(0, n_int, size=int(np.ceil(n_int / b)))
        ix = ((starts[:, None] + np.arange(b)) % n_int).reshape(-1)[:n_int]
        parts.append(ix + int(start))
    return np.concatenate(parts)


def _resample_indices_from_state(state, counts, blocks, offsets, resample):
    rng = np.random.Generator(getattr(np.random, state["bit_generator"])())
    rng.bit_generator.state = state
    if resample is _block_resample:
        return _block_resample_indices(counts, blocks, offsets, rng)
    return np.concatenate([
        resample(np.arange(n), block, rng) + start
        for n, block, start in zip(counts, blocks, offsets[:-1])
    ])


def _precompute_histogram_bins(x, edges):
    nbins = len(edges) - 1
    bin_idx = (np.searchsorted(edges, x, side="right") - 1).astype(np.int32)
    bin_idx[x == edges[-1]] = nbins - 1
    inside_mask = (bin_idx >= 0) & (bin_idx < nbins)
    all_inside = bool(inside_mask.all())
    log_widths = np.log(np.diff(edges))
    return bin_idx, inside_mask, all_inside, log_widths, nbins


def _weighted_log_free_energy(
    bin_idx, inside_mask, all_inside, log_widths, nbins,
    nz_idx, m_nz, lw_nz, beta, min_count,
):
    """Exact log-domain histogram free energy from sample multiplicities."""
    finite = np.isfinite(lw_nz)
    if all_inside:
        b = bin_idx[nz_idx]
        count = np.bincount(b, weights=m_nz, minlength=nbins).astype(float)
        if finite.all():
            bf, mf, lwf = b, m_nz, lw_nz
        else:
            bf, mf, lwf = b[finite], m_nz[finite], lw_nz[finite]
        if len(bf):
            peak = np.full(nbins, -np.inf)
            np.maximum.at(peak, bf, lwf)
            total = np.bincount(bf, weights=mf * np.exp(lwf - peak[bf]), minlength=nbins)
            has_mass = total > 0.0
            log_mass_unnorm = np.full(nbins, -np.inf)
            log_mass_unnorm[has_mass] = peak[has_mass] + np.log(total[has_mass])
            log_z = float(_finite_logsumexp(log_mass_unnorm[has_mass])) if has_mass.any() else 0.0
            log_mass = np.where(has_mass, log_mass_unnorm - log_z, -np.inf)
        else:
            log_mass = np.full(nbins, -np.inf)
    else:
        in_nz = inside_mask[nz_idx]
        b_in = bin_idx[nz_idx[in_nz]]
        m_in = m_nz[in_nz]
        lw_in = lw_nz[in_nz]
        count = np.bincount(b_in, weights=m_in, minlength=nbins).astype(float)
        in_fin = np.isfinite(lw_in)
        bf, mf, lwf = b_in[in_fin], m_in[in_fin], lw_in[in_fin]
        has_mass = np.zeros(nbins, dtype=bool)
        log_mass_unnorm = np.full(nbins, -np.inf)
        log_z_in = -np.inf
        if len(bf):
            peak = np.full(nbins, -np.inf)
            np.maximum.at(peak, bf, lwf)
            total = np.bincount(bf, weights=mf * np.exp(lwf - peak[bf]), minlength=nbins)
            has_mass = total > 0.0
            log_mass_unnorm[has_mass] = peak[has_mass] + np.log(total[has_mass])
            if has_mass.any():
                log_z_in = float(_finite_logsumexp(log_mass_unnorm[has_mass]))
        out_sel = (~in_nz) & finite
        log_z_out = -np.inf
        if np.any(out_sel):
            lw_out = lw_nz[out_sel]
            m_out = m_nz[out_sel]
            out_max = float(lw_out.max())
            log_z_out = out_max + float(np.log(np.dot(m_out, np.exp(lw_out - out_max))))
        if np.isfinite(log_z_in) or np.isfinite(log_z_out):
            log_z = float(np.logaddexp(log_z_in, log_z_out))
        else:
            log_z = 0.0
        log_mass = np.where(has_mass, log_mass_unnorm - log_z, -np.inf)
    log_density = log_mass - log_widths
    mask = (count < min_count) | ~np.isfinite(log_mass)
    absolute = np.full(nbins, np.nan)
    absolute[~mask] = -log_density[~mask] / beta
    return absolute, mask


def _indexed_log_free_energy(indices, fit, bin_idx, inside_mask, all_inside, log_widths, nbins, beta, min_count):
    """Fast exact log-domain histogram using precomputed original-sample bin indices."""
    lw = getattr(fit, "log_weights", None)
    if lw is None:
        lw = fit_log_weights(fit)
    else:
        lw = np.asarray(lw, float)
        finite_all = np.isfinite(lw)
        if np.any(finite_all):
            lw = lw - _finite_logsumexp(lw[finite_all])
    b = bin_idx[indices]
    if not all_inside:
        inside = inside_mask[indices]
        b = b[inside]
        lw = lw[inside]
    count = np.bincount(b, minlength=nbins).astype(float)
    finite = np.isfinite(lw)
    bf = b if finite.all() else b[finite]
    lwf = lw if finite.all() else lw[finite]
    if len(bf):
        peak = np.full(nbins, -np.inf)
        np.maximum.at(peak, bf, lwf)
        total = np.bincount(bf, weights=np.exp(lwf - peak[bf]), minlength=nbins)
        has_mass = total > 0.0
        log_mass = np.full(nbins, -np.inf)
        log_mass[has_mass] = peak[has_mass] + np.log(total[has_mass])
    else:
        log_mass = np.full(nbins, -np.inf)
    log_density = log_mass - log_widths
    mask = (count < min_count) | ~np.isfinite(log_mass)
    absolute = np.full(nbins, np.nan)
    absolute[~mask] = -log_density[~mask] / beta
    return absolute, mask


def _accelerator_cache_key(u, fit_counts, f_star, logw_star, edges, overlap_threshold, tolerance, max_iterations):
    digest = hashlib.sha256()
    digest.update(str(u.shape).encode("ascii"))
    for arr in (u.values, u.centers, u.stiffness, u.periods, u.rows, fit_counts, f_star, logw_star, edges):
        c = np.ascontiguousarray(arr)
        digest.update(str(c.shape).encode("ascii"))
        digest.update(memoryview(c).cast("B"))
    digest.update(f"{float(u.beta).hex()}|{float(overlap_threshold).hex()}|{float(tolerance).hex()}|{int(max_iterations)}".encode("ascii"))
    return digest.hexdigest()


def _rebuild_accelerator_cached(
    cache_key, u, fit_counts, f_star, logw_star, overlap_star, edges,
    overlap_threshold, tolerance, max_iterations, max_cache_bytes,
):
    global _WORKER_ACCELERATOR_CACHE
    cached_key, cached_obj = _WORKER_ACCELERATOR_CACHE
    if cached_key == cache_key and cached_obj is not None:
        return cached_obj
    accel = _BootstrapAccelerator.build(
        u, fit_counts, f_star, logw_star, overlap_star, edges,
        overlap_threshold, tolerance, max_iterations, max_cache_bytes,
        cache_key=cache_key,
    )
    _WORKER_ACCELERATOR_CACHE = (cache_key, accel)
    return accel


class _BootstrapAccelerator:
    """Exact base-probability Chord-Newton solver for MBAR bootstrap draws.

    Uses the exact MBAR perturbation identity around the converged full-sample
    solution ``f*``:

        p_{k,n}(f* + df) = p*_{k,n} exp(df_k) / sum_l p*_{l,n} exp(df_l)

    with the exact pre-factored full-sample Hessian ``H* = diag(N) - N * O*``
    and a maximum-weight spanning-tree connectedness certificate. Any draw
    whose perturbation approaches the truncation guard, fails to converge
    strictly below ``tolerance``, or loses any spanning-tree overlap margin
    falls back seamlessly to the full ``solve_mbar`` path.
    """

    def __init__(
        self, *, cache_key, u, fit_counts, f_star, logw_star, overlap_star,
        edges, overlap_threshold, tolerance, max_iterations, max_cache_bytes,
        bin_idx, inside_mask, all_inside, log_widths, nbins,
        p_csr=None, h_chol=None, tree_pairs=None, trunc_coeff=0.0,
    ):
        self._cache_key = cache_key
        self._u = u
        self._fit_counts = fit_counts
        self._counts_f = np.asarray(fit_counts, dtype=np.float64)
        self._f_star = f_star
        self._logw_star = logw_star
        self._overlap_star = overlap_star
        self._edges = edges
        self._overlap_threshold = float(overlap_threshold)
        self._tolerance = float(tolerance)
        self._max_iterations = int(max_iterations)
        self._max_cache_bytes = int(max_cache_bytes)
        self._k, self._n = u.shape
        self._bin_idx = bin_idx
        self._inside_mask = inside_mask
        self._all_inside = all_inside
        self._log_widths = log_widths
        self._nbins = nbins
        self._p_csr = p_csr
        self._h_chol = h_chol
        self._tree_pairs = tree_pairs
        self._trunc_coeff = float(trunc_coeff)
        self._trunc_limit = min(1e-14, 1e-3 * self._tolerance)

    def __reduce__(self):
        return (
            _rebuild_accelerator_cached,
            (
                self._cache_key,
                self._u,
                self._fit_counts,
                self._f_star,
                self._logw_star,
                self._overlap_star,
                self._edges,
                self._overlap_threshold,
                self._tolerance,
                self._max_iterations,
                self._max_cache_bytes,
            ),
        )

    @classmethod
    def build(
        cls, u, fit_counts, f_star, logw_star, overlap_star, edges,
        overlap_threshold, tolerance, max_iterations, max_cache_bytes,
        cache_key=None,
    ):
        k, n = u.shape
        if (
            n < 1
            or k < 1
            or max_cache_bytes <= 0
            or len(u.indices)
            or not len(u.centers)
            or u.values.shape[1] != 1
        ):
            return None
        base_bytes = 13 * n
        if base_bytes > max_cache_bytes:
            return None
        if k > 1:
            counts_min = float(np.min(fit_counts))
            if counts_min <= 0.0:
                return None
            trunc_coeff_check = (float(n) / counts_min) * float(k) * _SPARSE_PROB_EPS
            if trunc_coeff_check > min(1e-14, 1e-3 * float(tolerance)):
                return None
        x_1d = u.values[:, 0]
        bin_idx, inside_mask, all_inside, log_widths, nbins = _precompute_histogram_bins(x_1d, edges)
        if cache_key is None:
            cache_key = _accelerator_cache_key(
                u, fit_counts, f_star, logw_star, edges,
                overlap_threshold, tolerance, max_iterations,
            )
        if k == 1:
            return cls(
                cache_key=cache_key, u=u, fit_counts=fit_counts, f_star=f_star,
                logw_star=logw_star, overlap_star=overlap_star, edges=edges,
                overlap_threshold=overlap_threshold, tolerance=tolerance,
                max_iterations=max_iterations, max_cache_bytes=max_cache_bytes,
                bin_idx=bin_idx, inside_mask=inside_mask, all_inside=all_inside,
                log_widths=log_widths, nbins=nbins,
            )

        counts_f = np.asarray(fit_counts, dtype=np.float64)
        h_star = np.diag(counts_f) - counts_f[:, None] * overlap_star
        try:
            h_chol = cho_factor(h_star[1:, 1:], lower=True)
        except np.linalg.LinAlgError:
            return None

        o_sym = np.maximum(overlap_star, overlap_star.T)
        valid_edges = o_sym > overlap_threshold
        mst = minimum_spanning_tree(-np.where(valid_edges, o_sym, 0.0))
        tree_u, tree_v = mst.nonzero()
        if len(tree_u) != k - 1:
            return None

        logn_plus_f = np.log(counts_f) + f_star
        chunk = max(256, min(4096, 131072 // max(1, k)))
        row_counts_parts = []
        col_parts = []
        val_parts = []
        tree_idx_parts = [[] for _ in range(len(tree_u))]
        tree_val_parts = [[] for _ in range(len(tree_u))]
        total_nnz = 0
        tree_nnz = 0

        for start in range(0, n, chunk):
            stop = min(n, start + chunk)
            ub = u.block(start, stop)
            if not np.isfinite(ub).all():
                return None
            ub -= ub.min(axis=0)
            arg = logn_plus_f[:, None] - ub
            mx = arg.max(axis=0)
            ea = np.exp(arg - mx)
            p_c = (ea / ea.sum(axis=0)).T  # shape (c, k)
            mask = p_c > _SPARSE_PROB_EPS
            rows_c, cols_c = np.nonzero(mask)
            vals_c = p_c[rows_c, cols_c]
            row_counts_parts.append(mask.sum(axis=1, dtype=np.int64))
            col_parts.append(cols_c.astype(np.int32, copy=False))
            val_parts.append(vals_c)
            total_nnz += len(vals_c)

            for e_idx, (eu, ev) in enumerate(zip(tree_u, tree_v)):
                prod = p_c[:, eu] * p_c[:, ev]
                nz_e = np.flatnonzero(prod > _TREE_PAIR_EPS)
                if len(nz_e):
                    tree_idx_parts[e_idx].append((nz_e + start).astype(np.int32, copy=False))
                    tree_val_parts[e_idx].append(prod[nz_e])
                    tree_nnz += len(nz_e)

            est_bytes = base_bytes + 4 * (n + 1) + 12 * total_nnz + 12 * tree_nnz
            if est_bytes > max_cache_bytes:
                return None

        idx_dtype = np.int32 if (total_nnz < 2**31 - 1 and k < 2**31 - 1) else np.int64
        indptr = np.empty(n + 1, dtype=idx_dtype)
        indptr[0] = 0
        np.cumsum(np.concatenate(row_counts_parts), out=indptr[1:])
        data = np.concatenate(val_parts) if val_parts else np.empty(0, dtype=np.float64)
        indices = (
            np.concatenate(col_parts).astype(idx_dtype, copy=False)
            if col_parts else np.empty(0, dtype=idx_dtype)
        )
        p_csr = csr_matrix((data, indices, indptr), shape=(n, k), copy=False)
        p_csr.has_canonical_format = True

        tree_pairs = []
        for e_idx, (eu, ev) in enumerate(zip(tree_u, tree_v)):
            if tree_idx_parts[e_idx]:
                e_indices = np.concatenate(tree_idx_parts[e_idx])
                e_vals = np.concatenate(tree_val_parts[e_idx])
            else:
                e_indices = np.empty(0, dtype=np.int32)
                e_vals = np.empty(0, dtype=np.float64)
            tree_pairs.append((int(eu), int(ev), e_indices, e_vals))

        trunc_coeff = (float(n) / float(counts_f.min())) * float(k) * _SPARSE_PROB_EPS
        return cls(
            cache_key=cache_key, u=u, fit_counts=fit_counts, f_star=f_star,
            logw_star=logw_star, overlap_star=overlap_star, edges=edges,
            overlap_threshold=overlap_threshold, tolerance=tolerance,
            max_iterations=max_iterations, max_cache_bytes=max_cache_bytes,
            bin_idx=bin_idx, inside_mask=inside_mask, all_inside=all_inside,
            log_widths=log_widths, nbins=nbins, p_csr=p_csr, h_chol=h_chol,
            tree_pairs=tree_pairs, trunc_coeff=trunc_coeff,
        )

    def solve_draw(self, indices, beta, min_count):
        """Return ``(residual, execution_dict, absolute, mask)`` or ``None`` to fall back."""
        m = np.bincount(indices, minlength=self._n).astype(np.float64)
        nz_idx = np.flatnonzero(m > 0.0)
        m_nz = m[nz_idx]
        if self._k == 1:
            lw_nz = self._logw_star[nz_idx]
            absolute, maskb = _weighted_log_free_energy(
                self._bin_idx, self._inside_mask, self._all_inside,
                self._log_widths, self._nbins, nz_idx, m_nz, lw_nz, beta, min_count,
            )
            execution = {
                "backend": "sparse_chord_newton",
                "native_calls": 0,
                "threads_used": 1,
                "newton_iterations": 0,
                "polish_iterations": 0,
            }
            return 0.0, execution, absolute, maskb

        df = np.zeros(self._k, dtype=np.float64)
        tol = self._tolerance
        max_it = min(_MAX_CHORD_ITERS, self._max_iterations)
        best_res = np.inf
        converged = False
        r = None
        s_nz = None
        w = None
        iters = 0

        # Iteration 1: df == 0 => r == 1, s == 1 identically, w == m.
        totals = m @ self._p_csr
        if not np.isfinite(totals).all() or np.any(totals <= 1e-290):
            return None
        g = totals - self._counts_f
        delta_new = -np.log1p(g / self._counts_f)
        residual = float(np.max(np.abs(delta_new - delta_new[0])))
        iters = 1
        if residual < tol:
            converged = True
            r = np.ones(self._k, dtype=np.float64)
            w = m
        else:
            best_res = residual
            step = cho_solve(self._h_chol, g[1:])
            if not np.isfinite(step).all():
                return None
            df[1:] -= step

        if not converged:
            w_buf = np.zeros(self._n, dtype=np.float64)
            for iters in range(2, max_it + 1):
                span = float(df.max() - df.min())
                if (not np.isfinite(span) or span > _MAX_DF_SPAN
                        or self._trunc_coeff * np.exp(span) > self._trunc_limit):
                    return None
                mu = float(df.max())
                r = np.exp(df - mu)
                s = self._p_csr @ r
                s_nz = s[nz_idx]
                if not np.isfinite(s_nz).all() or np.any(s_nz <= 1e-200):
                    return None
                w_buf[nz_idx] = m_nz / s_nz
                w = w_buf
                totals = r * (w @ self._p_csr)
                if not np.isfinite(totals).all() or np.any(totals <= 1e-290):
                    return None
                g = totals - self._counts_f
                delta_new = -np.log1p(g / self._counts_f)
                residual = float(np.max(np.abs(delta_new - delta_new[0])))
                if residual < tol:
                    converged = True
                    break
                if iters > 3 and residual > 10.0 * best_res:
                    return None
                if residual < best_res:
                    best_res = residual
                step = cho_solve(self._h_chol, g[1:])
                if not np.isfinite(step).all():
                    return None
                df[1:] -= step

        if not converged:
            return None

        # Exact spanning-tree connectedness certificate with relative margin.
        if s_nz is None:
            a = m
        else:
            a = np.zeros(self._n, dtype=np.float64)
            a[nz_idx] = w[nz_idx] / s_nz
        safe_thresh = self._overlap_threshold * (1.0 + 1e-9)
        for eu, ev, nz_e, prod_nz in self._tree_pairs:
            val = float(np.dot(a[nz_e], prod_nz)) * float(r[eu]) * float(r[ev])
            if max(val / self._counts_f[eu], val / self._counts_f[ev]) <= safe_thresh:
                return None

        lw_nz = self._logw_star[nz_idx] if s_nz is None else self._logw_star[nz_idx] - np.log(s_nz)
        absolute, maskb = _weighted_log_free_energy(
            self._bin_idx, self._inside_mask, self._all_inside,
            self._log_widths, self._nbins, nz_idx, m_nz, lw_nz, beta, min_count,
        )
        execution = {
            "backend": "sparse_chord_newton",
            "native_calls": 0,
            "threads_used": 1,
            "newton_iterations": iters,
            "polish_iterations": 0,
        }
        return residual, execution, absolute, maskb


def _mbar_bootstrap_draw(task):
    """Evaluate one rate-PMF bootstrap draw.

    The task is intentionally a module-level function so the hot loop has a
    single implementation for serial and threaded execution. All large arrays
    live in the shared context and are never copied between worker threads.
    """
    draw, indices, context = task
    if isinstance(indices, dict):
        indices = _resample_indices_from_state(
            indices, context["counts"], context["blocks"], context["offsets"], context["resample"]
        )
    u = context["u"]
    x = context["x"]
    counts = context["fit_counts"]
    record = {"draw": draw, "valid": False, "reason": None}
    endpoints = barrier = curve = ui_barrier = None
    ui_failure = None
    try:
        fast = None
        accelerator = context.get("accelerator")
        if accelerator is not None and context["solve_mbar"] is solve_mbar:
            fast = accelerator.solve_draw(indices, context["beta"], context["min_count"])

        if fast is not None:
            residual, execution, absolute, maskb = fast
            record["solver_residual"] = float(residual)
            record["solver_execution"] = execution
            solved = True
        else:
            mb = context["solve_mbar"](
                u[:, indices],
                counts,
                overlap_threshold=context["overlap_threshold"],
                initial_free_energies=context["initial_free_energies"],
                return_state_weights=False,
                **context["solver_options"],
            )
            record["solver_residual"] = float(mb.residual)
            execution = getattr(mb, "diagnostics", None) or {}
            record["solver_execution"] = {key: execution[key] for key in (
                "backend", "native_calls", "threads_used", "newton_iterations", "polish_iterations"
            ) if key in execution}
            if not mb.converged:
                record["reason"] = "mbar_not_converged"
                solved = False
            elif len(np.unique(mb.components)) != 1:
                record["reason"] = "disconnected_overlap"
                solved = False
            else:
                if "bin_idx" in context:
                    absolute, maskb = _indexed_log_free_energy(
                        indices, mb, context["bin_idx"], context["inside_mask"],
                        context["all_inside"], context["log_widths"], context["nbins"],
                        context["beta"], context["min_count"],
                    )
                else:
                    absolute, _, _, _, maskb = _log_free_energy(
                        x[indices],
                        mb,
                        context["edges"],
                        context["beta"],
                        context["min_count"],
                    )
                solved = True

        if solved:
            rb, sb, record["reason"] = _rate_support(
                context["grid"], maskb, context["reference"], context["xi_star"]
            )
            if record["reason"] is None:
                rv, sv = _rate_value(absolute, rb), _rate_value(absolute, sb)
                barrier = sv - rv
                endpoints = [rv, sv]
                curve = absolute - rv
                record.update(
                    valid=True,
                    reference_free_energy_hartree=rv,
                    surface_free_energy_hartree=sv,
                    barrier_hartree=barrier,
                )
                if context["ui_ready"]:
                    try:
                        xb = x[indices]
                        ui_curve, _ = context["integrate_ui"](
                            [
                                xb[start:stop]
                                for start, stop in zip(
                                    context["offsets"][:-1], context["offsets"][1:]
                                )
                            ],
                            context["centers"],
                            context["stiffness"],
                            context["beta"],
                            context["ui_grid"],
                        )
                        ui_barrier = float(
                            np.interp(context["xi_star"], context["ui_grid"], ui_curve)
                            - np.interp(context["reference"], context["ui_grid"], ui_curve)
                        )
                        record["ui_barrier_hartree"] = ui_barrier
                    except (ValueError, FloatingPointError) as exc:
                        ui_failure = {
                            "draw": draw,
                            "reason": "ui_fit_failed",
                            "message": str(exc),
                        }
    except (FloatingPointError, np.linalg.LinAlgError, RuntimeError) as exc:
        record["reason"] = "mbar_solver_error"
        record["message"] = str(exc)
    return {
        "record": record,
        "endpoints": endpoints,
        "barrier": None if not record["valid"] else record["barrier_hartree"],
        "curve": curve,
        "ui_barrier": ui_barrier,
        "ui_difference": (
            None
            if ui_barrier is None or not record["valid"]
            else record["barrier_hartree"] - ui_barrier
        ),
        "ui_failure": ui_failure,
    }


def _resolve_bootstrap_workers(requested, bootstrap):
    """Validate and resolve the configured worker count.

    ``None`` deliberately means one worker. Parallel dispatch is opt-in so
    existing workflows keep their serial behavior unless they configure an
    explicit worker count.
    """
    if requested is not None:
        if (
            isinstance(requested, (bool, np.bool_))
            or not isinstance(requested, (int, np.integer))
            or requested < 1
        ):
            raise ValueError("bootstrap_workers must be a positive integer or None")
        return int(requested)
    return 1


def _available_memory_bytes():
    """Use reclaimable host memory, bounded by finite cgroup headroom."""
    available = None
    try:
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    available = int(line.split()[1]) * 1024
                    break
    except (OSError, ValueError, IndexError):
        pass
    if available is None:
        try:
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            available_pages = int(os.sysconf("SC_AVPHYS_PAGES"))
            if page_size > 0 and available_pages > 0:
                available = page_size * available_pages
        except (AttributeError, OSError, TypeError, ValueError):
            pass
    try:
        memberships = Path("/proc/self/cgroup").read_text().splitlines()
    except OSError:
        memberships = []
    for membership in memberships:
        hierarchy, controllers, relative = membership.split(":", 2)
        if hierarchy == "0":
            root = Path("/sys/fs/cgroup")
            limit_name, usage_name = "memory.max", "memory.current"
        elif "memory" in controllers.split(","):
            root = Path("/sys/fs/cgroup/memory")
            limit_name, usage_name = "memory.limit_in_bytes", "memory.usage_in_bytes"
        else:
            continue
        directory = root / relative.lstrip("/")
        # A parent slice can impose a tighter limit than the process's group.
        while directory == root or root in directory.parents:
            try:
                limit = int((directory / limit_name).read_text())
                usage = int((directory / usage_name).read_text())
                if limit < 2**60:  # v1's effectively unlimited sentinel
                    headroom = max(0, limit - usage)
                    available = headroom if available is None else min(available, headroom)
            except (OSError, ValueError):  # missing controller or v2's "max"
                pass
            if directory == root:
                break
            directory = directory.parent
    return available


def _cap_bootstrap_workers(requested, bootstrap, u_nbytes, available_memory=None):
    """Apply a conservative memory cap to the configured worker count.

    The supplied size estimates per-draw vectors and solver scratch. A lazy
    umbrella problem never materializes a K-by-N potential matrix.
    Half of available memory is reserved for those copies and the rest of the
    analysis process.
    """
    configured = min(int(requested), int(bootstrap)) if bootstrap else 1
    if configured <= 1 or u_nbytes <= 0:
        return configured
    if available_memory is None:
        available_memory = _available_memory_bytes()
    if available_memory is None:
        return configured
    budget = max(1, int(available_memory) // 2)
    per_draw = max(1, int(4 * u_nbytes))
    memory_workers = max(1, budget // per_draw)
    return min(configured, memory_workers)


def _log_free_energy(x, fit, edges, beta, min_count):
    """Absolute histogram free energy from log-domain weighted bin mass."""
    _, log_density, count, mask = log_histogram(x, fit_log_weights(fit), edges, min_count)
    absolute = np.full(len(count), np.nan)
    absolute[~mask] = -log_density[~mask] / beta
    with np.errstate(over="ignore", under="ignore"):
        density = np.exp(log_density)
    return absolute, density, log_density, count, mask


def _rate_bracket(grid, mask, point, name):
    exact = np.flatnonzero(np.isclose(grid, point, rtol=0, atol=1e-14))
    if len(exact):
        i = int(exact[0])
        return ((i, i, 0.0), None) if not mask[i] else (None, name + "_masked")
    right = int(np.searchsorted(grid, point))
    if right == 0 or right == len(grid):
        return None, name + "_outside_histogram_centers"
    left = right - 1
    if mask[left] or mask[right]:
        return None, name + "_masked"
    return (left, right, float((point - grid[left]) / (grid[right] - grid[left]))), None


def _rate_value(values, bracket):
    left, right, fraction = bracket
    return float((1 - fraction) * values[left] + fraction * values[right])


def _rate_support(grid, mask, reference, surface):
    ref, reason = _rate_bracket(grid, mask, reference, "reference")
    if reason:
        return ref, None, reason
    target, reason = _rate_bracket(grid, mask, surface, "dividing_surface")
    if reason:
        return ref, target, reason
    lo, hi = min(ref[0], target[0]), max(ref[1], target[1])
    if mask[lo : hi + 1].any():
        return ref, target, "masked_interval_between_endpoints"
    return ref, target, None


def _rate_draw_statistics(values):
    values = np.asarray(values, float)
    return {
        "valid": len(values),
        "standard_error_hartree": (
            float(values.std(ddof=1)) if len(values) >= 2 else None
        ),
        "percentile_95_ci_hartree": (
            np.quantile(values, [0.025, 0.975]).tolist() if len(values) >= 2 else None
        ),
    }


def _rate_bootstrap_statistics(values, *, requested, attempted, block_status):
    """Separate complete-draw uncertainty from a selected subset of draws.

    A failed PMF fit or a missing histogram bin is part of the bootstrap
    experiment. Discarding that draw cannot establish an unconditional error
    bar. Keep the surviving distribution for explicitly conditional diagnostics.
    """
    supported = _rate_draw_statistics(values)
    rejected = max(0, attempted - supported["valid"])
    reasons = []
    if not requested:
        reasons.append("bootstrap_disabled")
    elif supported["valid"] < 2:
        reasons.append("fewer_than_two_valid_bootstrap_draws")
    if block_status in ("limited_blocks", "unavailable"):
        reasons.append("pmf_bootstrap_" + block_status)
    if block_status == "unavailable":
        supported["standard_error_hartree"] = None
        supported["percentile_95_ci_hartree"] = None
    primary = dict(supported)
    if rejected:
        reasons.append("pmf_bootstrap_contains_unsupported_draws")
        primary["standard_error_hartree"] = None
        primary["percentile_95_ci_hartree"] = None
    diagnostics = {
        "available": primary["standard_error_hartree"] is not None,
        "block_status": block_status,
        "reasons": reasons,
        "bootstrap_requested": int(requested),
        "bootstrap_attempted": int(attempted),
        "bootstrap_valid": supported["valid"],
        "bootstrap_rejected": rejected,
        "surface_held_fixed": True,
        "selection_uncertainty_included": False,
    }
    if rejected:
        diagnostics["supported_draw_condition"] = (
            "conditional on the bootstrap draw having complete PMF support "
            "and a valid estimator fit"
        )
    return primary, supported, diagnostics


def mbar_rate_pmf(
    samples,
    centers,
    stiffness,
    beta,
    *,
    xi_star=None,
    reference=0.0,
    bins=100,
    ranges=None,
    search_range=None,
    bootstrap=40,
    seed=0,
    min_count=5,
    overlap_threshold=1e-6,
    measure="rate_flux",
    compare_ui=False,
    ui_points=401,
    solver_options=None,
    bootstrap_workers=None,
    bootstrap_workers_source="default",
    bootstrap_total_cores=None,
    bootstrap_executor=None,
    require_block_support=False,
    min_weight_ess=DEFAULT_MIN_WEIGHT_ESS,
    min_endpoint_ess=DEFAULT_MIN_ENDPOINT_ESS,
    max_center_displacement_sigma=DEFAULT_MAX_CENTER_DISPLACEMENT_SIGMA,
    _solve_mbar=solve_mbar,
    _resample=_block_resample,
    _integrate_ui=umbrella_integration,
):
    """Histogram-MBAR rate PMF in the *already sampled* rate-flux measure.

    Samples are independent time streams, each [N] or [N,1], in the common
    ensemble exp(-beta*H_P/P)*f_xi*exp(-beta*W_i). Only beta*W_i is removed:
    no additional P, metric, radial Jacobian, or physical-energy factor occurs.
    Identical umbrella Hamiltonians are merged exactly for the MBAR equations;
    circular block resampling remains independent within every original stream.

    Endpoints are linearly interpolated in log histogram density between
    neighboring supported bin centers. A masked gap anywhere between reference
    and surface is rejected. Bin masses are accumulated from log weights, so
    tiny but nonzero weights are never lost to underflow. The search range and
    endpoints must lie within the histogram *centers*; they are never clipped
    to the last center. With xi_star=None, select the unsmoothed maximum
    bin center in search_range (default [reference,max(centers)]), requiring the
    entire search interval to be supported. Each bootstrap keeps that surface
    fixed; its uncertainty is conditional on this selection, not peak-location
    uncertainty. Unsupported point estimates return ready=False; invalid input
    raises ValueError. Missing uncertainties remain None/NaN, never zero. If
    any bootstrap draw fails, primary errors are unavailable; surviving-draw
    errors are retained only under explicit supported_draw labels.

    Hard rate gates are separate from support: a Kish weight ESS below
    ``min_weight_ess`` (evaluated PMF domain; global when no domain is
    bracketed) or ``min_endpoint_ess`` (reference and dividing-surface bins),
    or a stream whose mean lies more than ``max_center_displacement_sigma``
    bias widths from its umbrella center, returns ready=False. The supported
    curve and its would-be barrier remain available as explicitly diagnostic
    values. Pass None to disable a gate.

    compare_ui adds a cheap Gaussian-UI calculation on the *same* bootstrap
    draws, exposing paired estimator differences without a second MBAR solve.
    ``require_block_support`` (bool or integer minimum uncapped block count
    >= 2; ``True`` uses the legacy 20-block floor) defers draws on short
    correlated streams. The point estimate is unchanged, but uncertainty
    remains unavailable; auto uses this to allocate more dynamics before
    attempting a reliable error.
    ``bootstrap_workers`` bounds a thread pool used for the independent MBAR
    draws. The analysis API treats ``None`` (the default) and ``1`` as serial;
    the workflow resolves an omitted input setting from
    ``parallel.trajectory_workers`` before calling this function. An explicit
    value greater than one opts into parallel dispatch. Umbrella parameters
    and samples are shared between threads; each draw retains only indices,
    target weights and bounded solver workspace. With ``bootstrap_executor``,
    reuse an existing trajectory pool instead of starting local threads.
    CPU affinity and a conservative memory estimate bound local workers;
    an external executor owns its worker placement. The coordinator generates
    circular-block indices in the original seeded order, so serial and
    parallel runs consume identical resamples. Numerical convergence is not
    physical or sampling convergence.
    """
    if measure != "rate_flux":
        raise ValueError("mbar_rate_pmf requires samples in the rate_flux measure")
    arrays = []
    for sample in samples:
        a = np.asarray(sample, float)
        if a.ndim == 2 and a.shape[1] == 1:
            a = a[:, 0]
        if a.ndim != 1 or len(a) < 2 or not np.isfinite(a).all():
            raise ValueError(
                "rate PMF samples must be finite scalar streams with >=2 points"
            )
        arrays.append(a)
    if not arrays:
        raise ValueError("at least one sampling stream is required")
    centers = np.asarray(centers, float)
    if centers.shape not in ((len(arrays),), (len(arrays), 1)):
        raise ValueError("one scalar center per time stream is required")
    centers = centers.reshape(-1)
    stiffness = np.asarray(stiffness, float)
    if stiffness.shape not in (
        (),
        (1,),
        (1, 1),
        (len(arrays),),
        (len(arrays), 1),
        (len(arrays), 1, 1),
    ):
        raise ValueError("stiffness must be scalar or one scalar matrix per stream")
    if stiffness.size == 1:
        stiffness = np.full(len(arrays), float(stiffness.reshape(-1)[0]))
    else:
        stiffness = stiffness.reshape(-1)
    if (
        centers.shape != (len(arrays),)
        or stiffness.shape != centers.shape
        or not np.isfinite(centers).all()
        or not np.isfinite(stiffness).all()
        or np.any(stiffness <= 0)
        or not np.isfinite(beta)
        or beta <= 0
        or not np.isfinite(reference)
    ):
        raise ValueError(
            "invalid scalar umbrella centers, stiffness, beta, or reference"
        )
    for value, minimum, name in [
        (bootstrap, 0, "bootstrap"),
        (min_count, 1, "min_count"),
        (ui_points, 2, "ui_points"),
    ]:
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or value < minimum
        ):
            raise ValueError(name + " must be an integer >= " + str(minimum))
    if bootstrap == 1:
        raise ValueError("bootstrap must be zero or >=2")
    workers_requested = _resolve_bootstrap_workers(bootstrap_workers, bootstrap)
    if bootstrap_total_cores is None:
        total_cores = workers_requested
    elif (
        isinstance(bootstrap_total_cores, (bool, np.bool_))
        or not isinstance(bootstrap_total_cores, (int, np.integer))
        or bootstrap_total_cores < 1
    ):
        raise ValueError("bootstrap_total_cores must be a positive integer or None")
    else:
        total_cores = int(bootstrap_total_cores)
    if bootstrap_workers_source not in {"analysis", "parallel", "default", "mpi"}:
        raise ValueError(
            "bootstrap_workers_source must be analysis, parallel, default, or mpi"
        )
    bootstrap_workers = min(workers_requested, int(bootstrap)) if bootstrap else 1
    memory_capped = False
    warnings = []
    if xi_star is not None and not np.isfinite(xi_star):
        raise ValueError("xi_star must be finite")
    for value, name in ((min_weight_ess, "min_weight_ess"),
                        (min_endpoint_ess, "min_endpoint_ess"),
                        (max_center_displacement_sigma, "max_center_displacement_sigma")):
        if value is not None and (isinstance(value, (bool, np.bool_))
                                  or not np.isfinite(value) or value <= 0):
            raise ValueError(name + " must be positive and finite, or None")
    if isinstance(require_block_support, (bool, np.bool_)):
        defer_on_limited_blocks = bool(require_block_support)
        block_min_blocks = 20
        group_replicas_for_block_support = False
    elif isinstance(require_block_support, (int, np.integer)) and int(require_block_support) >= 2:
        defer_on_limited_blocks = True
        block_min_blocks = int(require_block_support)
        group_replicas_for_block_support = True
    else:
        raise ValueError("require_block_support must be a boolean or an integer >= 2")
    options = dict(solver_options or {})
    if set(options) - {"tolerance", "max_iterations", "method", "backend", "threads"}:
        raise ValueError(
            "solver_options supports tolerance, max_iterations, method, backend and threads"
        )
    counts = np.asarray([len(a) for a in arrays])
    offsets = np.concatenate(([0], np.cumsum(counts)))
    x = np.concatenate(arrays)
    raw_bins = np.asarray(bins)
    if raw_bins.ndim == 2 and raw_bins.shape[0] == 1:
        bins = raw_bins[0]
    elif raw_bins.ndim == 1 and raw_bins.size == 1:
        bins = raw_bins[0]
    if np.isscalar(bins):
        if (
            isinstance(bins, (bool, np.bool_))
            or not isinstance(bins, (int, np.integer))
            or bins < 3
        ):
            raise ValueError("bins must be an integer >=3 or explicit edges")
        limits = np.asarray(
            [x.min(), x.max()] if ranges is None else ranges, float
        ).reshape(-1)
        if (
            limits.shape != (2,)
            or not np.isfinite(limits).all()
            or limits[1] <= limits[0]
        ):
            raise ValueError("ranges must contain one finite increasing interval")
        edges = np.linspace(*limits, int(bins) + 1)
    else:
        edges = np.asarray(bins, float)
        if (
            edges.ndim != 1
            or len(edges) < 4
            or not np.isfinite(edges).all()
            or np.any(np.diff(edges) <= 0)
        ):
            raise ValueError("explicit bins must contain >=4 increasing finite edges")
    grid = 0.5 * (edges[1:] + edges[:-1])
    representatives, state_map = _identical_rows(np.column_stack((centers, stiffness)))
    fit_counts = np.bincount(state_map, weights=counts).astype(int)
    u = umbrella_problem(
        x[:, None],
        centers[representatives, None],
        stiffness[representatives, None, None],
        beta,
    )
    baseline_workers = bootstrap_workers
    available_memory = (
        _available_memory_bytes() if baseline_workers > 1 else None
    )
    bootstrap_workers = _cap_bootstrap_workers(
        workers_requested,
        bootstrap,
        u.nbytes,
        available_memory=available_memory,
    )
    memory_capped = bootstrap_workers < baseline_workers and available_memory is not None
    if bootstrap_workers < baseline_workers and available_memory is not None:
        per_draw = max(1, int(4 * u.nbytes))
        reserved_memory = max(1, int(available_memory) // 2)
        worker_warning = (
            "MBAR bootstrap workers reduced from "
            f"{baseline_workers} to {bootstrap_workers} by the estimated "
            f"memory budget ({per_draw} bytes per draw; "
            f"{reserved_memory} bytes reserved)."
        )
        warnings.append(worker_warning)
        _warnings.warn(worker_warning, RuntimeWarning, stacklevel=2)
    if bootstrap_executor is None:
        affinity_cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        bootstrap_workers = min(bootstrap_workers, total_cores, affinity_cores)
    # An explicit resource budget also parallelizes the full-data fit. Keep
    # the analysis API's implicit serial fit and explicitly requested threads.
    options.setdefault("threads", total_cores if bootstrap_total_cores is not None else 1)
    options["threads"] = min(options["threads"], total_cores)
    fit = _solve_mbar(u, fit_counts, overlap_threshold=overlap_threshold,
                     return_state_weights=False, **options)
    connected = len(np.unique(fit.components)) == 1
    absolute, density, log_density, count, mask = _log_free_energy(
        x, fit, edges, beta, min_count
    )
    free = absolute.copy()
    reason = None
    search_endpoints = None
    if not fit.converged:
        reason = "mbar_not_converged"
    elif not connected:
        reason = "disconnected_overlap"
    selection = "fixed" if xi_star is not None else "maximum_supported_bin_center"
    auto_range = None
    search_boundary_hit = False
    if xi_star is None:
        auto_range = np.asarray(
            [reference, centers.max()] if search_range is None else search_range, float
        )
        if (
            auto_range.shape != (2,)
            or not np.isfinite(auto_range).all()
            or auto_range[1] <= auto_range[0]
        ):
            raise ValueError("search_range must be one finite increasing interval")
        low, low_reason = _rate_bracket(grid, mask, auto_range[0], "search_lower")
        high, high_reason = _rate_bracket(grid, mask, auto_range[1], "search_upper")
        search_endpoints = {
            "lower": classify_point(grid, mask, auto_range[0]),
            "upper": classify_point(grid, mask, auto_range[1]),
            "masked_intervals": masked_runs(grid, mask, *auto_range),
        }
        search_reason = low_reason or high_reason
        if search_reason is None and mask[low[0] : high[1] + 1].any():
            search_reason = "masked_search_interval"
        eligible = np.flatnonzero(
            (grid >= auto_range[0]) & (grid <= auto_range[1]) & ~mask
        )
        if not len(eligible):
            search_reason = search_reason or "no_supported_search_centers"
        reason = reason or search_reason
        if reason is None:
            selected = int(eligible[np.argmax(absolute[eligible])])
            xi_star = float(grid[selected])
            if selected in (eligible[0], eligible[-1]):
                search_boundary_hit = True
                warnings.append(
                    "The unsmoothed maximum is at an edge of the search centers; inspect or extend the search range."
                )
    reference_bracket = surface_bracket = None
    if xi_star is not None:
        reference_bracket, surface_bracket, endpoint_reason = _rate_support(
            grid, mask, reference, xi_star
        )
        reason = reason or endpoint_reason
    supported = reason is None and xi_star is not None
    log_weights = fit_log_weights(fit)
    unmasked = np.zeros(len(grid), dtype=bool)
    domain_points = [
        float(pt)
        for pt in (
            reference,
            xi_star,
            None if auto_range is None else float(auto_range[0]),
            None if auto_range is None else float(auto_range[1]),
        )
        if pt is not None
    ]
    domain_bins = None
    if domain_points:
        dom_lo, dom_hi = min(domain_points), max(domain_points)
        if dom_lo <= float(edges[-1]) and dom_hi >= float(edges[0]):
            lo_pt = max(dom_lo, float(grid[0]))
            hi_pt = min(dom_hi, float(grid[-1]))
            if lo_pt <= hi_pt:
                br_lo, _ = _rate_bracket(grid, unmasked, lo_pt, "domain")
                br_hi, _ = _rate_bracket(grid, unmasked, hi_pt, "domain")
                if br_lo is not None and br_hi is not None:
                    domain_bins = (int(br_lo[0]), int(br_hi[1]))
    weights_report = weight_diagnostics(
        log_weights, x, offsets, edges,
        {"reference": None if reference_bracket is None else reference_bracket[:2],
         "dividing_surface": None if surface_bracket is None else surface_bracket[:2]},
        domain_bins=domain_bins,
        center_range=(float(centers.min()), float(centers.max())),
    )
    anomalies = window_anomalies(arrays, centers, stiffness, beta,
                                 max_center_displacement_sigma)
    endpoint_ess = [item["minimum_kish_ess"]
                    for item in weights_report["endpoints"].values() if item is not None]
    effective_weight_ess = (
        weights_report["evaluated_domain_kish_ess"]
        if weights_report["evaluated_domain_kish_ess"] is not None
        else weights_report["global_kish_ess"]
    )
    weight_ess_scope = (
        "evaluated_domain"
        if weights_report["evaluated_domain_bins"] is not None
        else "global"
    )
    gates = [
        {"name": "umbrella_stream_consistency",
         "passed": not anomalies,
         "threshold_sigma": max_center_displacement_sigma,
         "anomalous_streams": [a["stream"] for a in anomalies]},
        {"name": "global_weight_ess",
         "passed": bool(min_weight_ess is None
                        or effective_weight_ess >= min_weight_ess),
         "value": effective_weight_ess,
         "global_value": weights_report["global_kish_ess"],
         "scope": weight_ess_scope,
         "minimum": min_weight_ess},
        {"name": "endpoint_weight_ess",
         "passed": bool(min_endpoint_ess is None or not supported
                        or min(endpoint_ess, default=0.0) >= min_endpoint_ess),
         "value": min(endpoint_ess) if endpoint_ess else None,
         "minimum": min_endpoint_ess, "evaluated": supported},
    ]
    gate_reason = None
    if anomalies:
        gate_reason = "umbrella_stream_anomaly"
    elif not gates[1]["passed"]:
        gate_reason = "weight_ess_collapse"
    elif not gates[2]["passed"]:
        gate_reason = "endpoint_weight_ess_collapse"
    if anomalies or (gate_reason and fit.converged and connected):
        # A displaced stream is a state failure and the likely root cause of
        # any overlap, weight or support failure; weight gates are reported
        # ahead of the support failures they usually produce.
        reason = gate_reason
    ready = supported and reason is None
    barrier = diagnostic_barrier = None
    if reference_bracket is not None:
        free = absolute - _rate_value(absolute, reference_bracket)
    if supported:
        diagnostic_barrier = _rate_value(absolute, surface_bracket) - _rate_value(
            absolute, reference_bracket
        )
    if ready:
        barrier = diagnostic_barrier
    if not fit.converged or not connected:
        free[:] = np.nan
        mask[:] = True
    gs = np.asarray([cv_statistical_inefficiency(a) for a in arrays])
    block_plan = _bootstrap_block_plan(
        counts,
        gs,
        min_blocks=block_min_blocks,
        stream_groups=state_map if group_replicas_for_block_support else None,
    )
    block_plan["observables"] = CV_CORRELATION_OBSERVABLES
    defer_bootstrap = defer_on_limited_blocks and block_plan["status"] != "finite_block_estimate"
    blocks = block_plan["block_lengths"]
    warnings.extend(block_plan["warnings"])
    moments = []
    for i, a in enumerate(arrays):
        mean, std = float(a.mean()), float(a.std())
        z = (a - mean) / std if std else None
        moments.append(
            {
                "stream": i,
                "center": float(centers[i]),
                "samples": len(a),
                "mean": mean,
                "standard_deviation": std,
                "skewness": float(np.mean(z**3)) if z is not None else None,
                "excess_kurtosis": float(np.mean(z**4) - 3) if z is not None else None,
                "statistical_inefficiency": float(gs[i]),
                "block_length": int(blocks[i]),
                "estimated_effective_samples": float(counts[i] / gs[i]),
            }
        )

    def endpoint_details(bracket):
        if bracket is None:
            return None
        items = []
        for index in sorted(set(bracket[:2])):
            selected = (x >= edges[index]) & (x < edges[index + 1])
            lw = log_weights[selected]
            items.append(
                {
                    "bin": index,
                    "center": float(grid[index]),
                    "raw_count": int(count[index]),
                    "density": float(density[index]),
                    "weighted_effective_samples_without_time_correction": kish_ess(lw),
                    "contributing_streams": sum(
                        bool(selected[start:stop].any())
                        for start, stop in zip(offsets[:-1], offsets[1:])
                    ),
                }
            )
        return {"bracket": list(bracket), "bins": items}

    ui = {"requested": bool(compare_ui), "ready": False, "reason": None}
    ui_grid = None
    if compare_ui and ready:
        lower, upper = min(reference, xi_star), max(reference, xi_star, centers.max())
        if lower == upper:
            lower, upper = grid[0], grid[-1]
        ui_grid = np.linspace(lower, upper, ui_points)
        try:
            ui_curve, _ = _integrate_ui(
                arrays, centers, stiffness, beta, ui_grid
            )
            ui_barrier = float(
                np.interp(xi_star, ui_grid, ui_curve)
                - np.interp(reference, ui_grid, ui_curve)
            )
            ui.update(
                ready=True,
                xi_star=xi_star,
                reference=reference,
                free_energy_barrier_hartree=ui_barrier,
                mbar_minus_ui_hartree=barrier - ui_barrier,
                xi=ui_grid,
                free_energy=ui_curve - np.interp(reference, ui_grid, ui_curve),
            )
        except (ValueError, FloatingPointError) as exc:
            ui["reason"] = "ui_fit_failed: " + str(exc)
    draws, endpoints, curves, records, failures = [], [], [], [], []
    ui_draws, paired_mbar, differences, ui_failures = [], [], [], []
    rng = np.random.default_rng(seed)
    if ready and not defer_bootstrap:
        cache_mem = (
            available_memory if available_memory is not None
            else _available_memory_bytes()
        )
        # Multi-process executors keep a CSR copy in the parent plus one per
        # worker process, so bound the per-process budget by total copies.
        cache_copies = (
            int(bootstrap_workers) + 1
            if bootstrap_executor is not None and bootstrap_workers > 1
            else 1
        )
        max_cache_bytes = (
            min(_MAX_CACHE_BYTES_HARD, max(0, int(cache_mem) // (8 * cache_copies)))
            if cache_mem is not None
            else _MAX_CACHE_BYTES_HARD // (2 * cache_copies)
        )
        accelerator = None
        if (
            int(bootstrap) > 0
            and _solve_mbar is solve_mbar
            and options.get("method", "auto") == "auto"
            and options.get("backend", "auto") != "native"
        ):
            accelerator = _BootstrapAccelerator.build(
                u,
                fit_counts,
                fit.free_energies,
                log_weights,
                fit.overlap,
                edges,
                overlap_threshold,
                options.get("tolerance", 1e-9),
                options.get("max_iterations", 10000),
                max_cache_bytes,
            )
        base_indices = None if _resample is _block_resample else [np.arange(n) for n in counts]
        context = {
            "u": u,
            "x": x,
            "fit_counts": fit_counts,
            "overlap_threshold": overlap_threshold,
            "initial_free_energies": fit.free_energies,
            "solver_options": {**options, "threads": min(options.get("threads", 1),
                                                          max(1, total_cores // bootstrap_workers))},
            "edges": edges,
            "beta": beta,
            "min_count": min_count,
            "grid": grid,
            "reference": reference,
            "xi_star": xi_star,
            "offsets": offsets,
            "centers": centers,
            "stiffness": stiffness,
            "ui_ready": ui["ready"],
            "ui_grid": ui_grid,
            "solve_mbar": _solve_mbar,
            "integrate_ui": _integrate_ui,
            "resample": _resample,
            "counts": counts,
            "blocks": blocks,
            "accelerator": accelerator,
        }
        if accelerator is None and int(bootstrap) > 0 and 5 * len(x) <= max_cache_bytes:
            b_idx, in_mask, all_in, l_widths, n_bins = _precompute_histogram_bins(x, edges)
            context.update(
                bin_idx=b_idx,
                inside_mask=in_mask,
                all_inside=all_in,
                log_widths=l_widths,
                nbins=n_bins,
            )

        def tasks(compact=False):
            # Keep the existing single coordinator RNG stream and draw order.
            # Only the expensive solve/histogram/UI work leaves the coordinator;
            # at most one large index vector per worker is retained in memory.
            for draw in range(int(bootstrap)):
                if compact:
                    state = copy.deepcopy(rng.bit_generator.state)
                    if _resample is _block_resample:
                        _advance_block_rng(counts, blocks, rng)
                    else:
                        for base, block in zip(base_indices, blocks):
                            _resample(base, block, rng)
                    yield draw, state, context
                else:
                    if _resample is _block_resample:
                        indices = _block_resample_indices(counts, blocks, offsets, rng)
                    else:
                        indices = np.concatenate(
                            [
                                _resample(base, block, rng) + start
                                for base, block, start in zip(base_indices, blocks, offsets[:-1])
                            ]
                        )
                    yield draw, indices, context

        if bootstrap_executor is not None and bootstrap_workers > 1:
            # Reuse already allocated trajectory workers, including a managed
            # pool whose coordinator is pinned to just one CPU. Submit compact
            # RNG states; do not retain bootstrap*N sample indices.
            from ..parallel.execution import TaskExecutor, execution_plan

            if type(bootstrap_executor) is TaskExecutor:
                plan = execution_plan(bootstrap_executor.config)
                if plan.backend == "process" and plan.trajectory_workers > bootstrap_workers:
                    # Bootstrap analysis is CPU-only; scope oversized process
                    # pools (including bead/gpu trajectory configs) to the
                    # capped worker count rather than spawning extra workers.
                    compact_tasks = list(tasks(compact=True))
                    scoped = TaskExecutor(
                        {
                            "backend": "process",
                            "mode": "serial",
                            "trajectory_workers": int(bootstrap_workers),
                            "threads_per_rank": int(plan.threads),
                            "scheduling": plan.scheduling,
                        }
                    )
                    results = scoped.map(_mbar_bootstrap_draw, compact_tasks)
                elif plan.backend != "mpi" or plan.trajectory_workers <= bootstrap_workers:
                    compact_tasks = list(tasks(compact=True))
                    results = bootstrap_executor.map(_mbar_bootstrap_draw, compact_tasks)
                else:
                    iterator = tasks(compact=True)
                    results = []
                    while batch := list(islice(iterator, bootstrap_workers)):
                        results.extend(bootstrap_executor.map(_mbar_bootstrap_draw, batch))
            else:
                iterator = tasks(compact=True)
                results = []
                while batch := list(islice(iterator, bootstrap_workers)):
                    results.extend(bootstrap_executor.map(_mbar_bootstrap_draw, batch))
        elif bootstrap_workers == 1:
            if accelerator is not None:
                with threadpool_limits(limits=1, user_api="blas"):
                    results = [_mbar_bootstrap_draw(task) for task in tasks()]
            else:
                results = [_mbar_bootstrap_draw(task) for task in tasks()]
        else:
            blas_threads = max(1, total_cores // bootstrap_workers)
            with threadpool_limits(limits=blas_threads, user_api="blas"):
                results = _ordered_thread_map(
                    _mbar_bootstrap_draw,
                    tasks(compact=_resample is _block_resample),
                    bootstrap_workers,
                )
        for result in results:
            record = result["record"]
            records.append(record)
            if record["valid"]:
                endpoints.append(result["endpoints"])
                draws.append(result["barrier"])
                curves.append(result["curve"])
                if result["ui_barrier"] is not None:
                    ui_draws.append(result["ui_barrier"])
                    paired_mbar.append(result["barrier"])
                    differences.append(result["ui_difference"])
            if result["ui_failure"] is not None:
                ui_failures.append(result["ui_failure"])
            if not record["valid"]:
                failures.append(
                    {key: value for key, value in record.items() if key != "valid"}
                )
    curve_se = np.full_like(free, np.nan)
    curve_valid = np.zeros(len(grid), int)
    if curves:
        bcurves = np.asarray(curves)
        curve_valid = np.isfinite(bcurves).sum(axis=0)
    if len(curves) >= 2:
        mean = np.divide(
            np.nansum(bcurves, axis=0),
            curve_valid,
            out=np.zeros_like(free),
            where=curve_valid > 0,
        )
        square = np.nansum((bcurves - mean) ** 2, axis=0)
        variance = np.divide(
            square,
            curve_valid - 1,
            out=np.full_like(free, np.nan),
            where=curve_valid > 1,
        )
        curve_se = np.sqrt(variance)
    # A bootstrap can promote an originally masked bin above min_count. It
    # must not turn that unsupported point estimate into a reported error bar.
    curve_se[mask] = np.nan
    curve_valid[mask] = 0
    if block_plan["status"] == "unavailable":
        curve_se[:] = np.nan
    supported_curve_se = curve_se.copy()
    stats, supported_stats, uncertainty = _rate_bootstrap_statistics(
        draws, requested=bootstrap, attempted=len(records),
        block_status=block_plan["status"],
    )
    incomplete_curve_support = (~mask) & (curve_valid < bootstrap)
    curve_se[incomplete_curve_support] = np.nan
    failure_counts = {}
    for failure in failures:
        failure_counts[failure["reason"]] = failure_counts.get(failure["reason"], 0) + 1
    if reason:
        warnings.append("Rate PMF unavailable: " + reason)
    if anomalies:
        warnings.append(
            "Umbrella stream(s) " + ", ".join(str(a["stream"]) for a in anomalies)
            + " have means far outside their umbrella centers; this is a CV/state/propagation "
            "failure, not thermal fluctuation. No rate is reported."
        )
    if not gates[1]["passed"]:
        warnings.append(
            f"Reweighting collapsed: {weight_ess_scope} Kish weight ESS "
            f"{effective_weight_ess:.3g} < {min_weight_ess:g}; "
            "the log-domain curve is diagnostic only."
        )
    elif (
        min_weight_ess is not None
        and weights_report["global_kish_ess"] < min_weight_ess
    ):
        warnings.append(
            f"Global Kish weight ESS ({weights_report['global_kish_ess']:.3g}) is below "
            f"{min_weight_ess:g} due to outer-tail frames outside the evaluated PMF domain; "
            f"evaluated-domain Kish ESS is {effective_weight_ess:.3g}."
        )
    if bootstrap and len(draws) < 2:
        warnings.append(
            "Fewer than two valid bootstrap draws; the barrier uncertainty is unavailable."
        )
    if failures:
        warnings.append(
            "Some bootstrap draws failed; primary PMF uncertainty is unavailable. "
            "Supported-draw errors are conditional on complete PMF support and a "
            "valid estimator fit; inspect each recorded reason and the valid fraction."
        )
    elif np.any(incomplete_curve_support):
        warnings.append(
            "Some PMF curve bins lack support in every requested bootstrap draw; "
            "their primary errors are unavailable. Supported-draw errors are "
            "conditional on bin support."
        )
    if np.any(counts / gs < 20):
        warnings.append(
            "Some streams have fewer than 20 estimated independent samples; overlap alone does not establish mixing."
        )
    warnings.append(
        "Histogram PMF retains bin-width bias; uncertainty holds the selected surface fixed and is not proof of physical convergence."
    )
    ui.update(
        paired_ui_bootstrap_barriers=ui_draws,
        paired_mbar_bootstrap_barriers=paired_mbar,
        paired_difference_bootstrap_hartree=differences,
        paired_difference_statistics=_rate_draw_statistics(differences),
        ui_barrier_statistics=_rate_draw_statistics(ui_draws),
        failures=ui_failures,
    )
    if ui["ready"]:
        for key, values in (("paired_difference_statistics", differences),
                            ("ui_barrier_statistics", ui_draws)):
            primary, supported, paired_uncertainty = _rate_bootstrap_statistics(
                values, requested=bootstrap, attempted=len(records),
                block_status=block_plan["status"],
            )
            ui[key] = primary
            if paired_uncertainty["bootstrap_rejected"]:
                ui["supported_draw_" + key] = supported
        ui["uncertainty"] = paired_uncertainty
    return {
        "ready": ready,
        "status": "ready" if ready else reason,
        "xi_star": xi_star,
        "reference": float(reference),
        "free_energy_barrier_hartree": barrier,
        "diagnostic_free_energy_barrier_hartree": None if ready else diagnostic_barrier,
        "barrier_standard_error_hartree": stats["standard_error_hartree"],
        "barrier_percentile_95_ci_hartree": stats["percentile_95_ci_hartree"],
        "barrier_uncertainty": uncertainty,
        **({
            "supported_draw_barrier_standard_error_hartree": supported_stats["standard_error_hartree"],
            "supported_draw_barrier_percentile_95_ci_hartree": supported_stats["percentile_95_ci_hartree"],
        } if failures else {}),
        **({"supported_draw_standard_error": supported_curve_se}
           if np.any(incomplete_curve_support) else {}),
        "pmf_bootstrap_barriers": draws,
        "xi": grid,
        "free_energy": free,
        "standard_error": curve_se,
        "mask": mask,
        "edges": edges,
        "density": density,
        "log_density": log_density,
        "raw_count": count,
        "overlap_connected": connected,
        "overlap": fit.overlap,
        "components": fit.components,
        "window_free_energies": fit.free_energies[state_map],
        "weights": fit.weights,
        "statistical_inefficiency": gs,
        "effective_samples_per_stream": counts / gs,
        "weight_ess": weights_report["global_kish_ess"],
        "weight_diagnostics": weights_report,
        "window_moments": moments,
        "window_anomalies": anomalies,
        "gates": gates,
        "support": {
            "reference": endpoint_details(reference_bracket),
            "dividing_surface": endpoint_details(surface_bracket),
            "reference_endpoint": classify_point(grid, mask, reference),
            "dividing_surface_endpoint": (
                classify_point(grid, mask, xi_star) if xi_star is not None else None
            ),
            "search_range": auto_range.tolist() if auto_range is not None else None,
            "search_endpoints": search_endpoints,
            "search_boundary_hit": search_boundary_hit,
            "histogram": histogram_report(edges),
            "histogram_accumulation": "log_sum_exp",
            "continuous_interval": supported,
            "selection": selection,
            "smoothing": "none",
            "failure_reason": reason,
        },
        "solver": {
            "converged": fit.converged,
            "residual": float(fit.residual),
            "unique_umbrella_hamiltonians": len(representatives),
            "stream_to_state": state_map,
            "overlap_indexing": "unique umbrella Hamiltonians",
            "details": fit.diagnostics,
        },
        "bootstrap": {
            "requested": int(bootstrap),
            "workers_requested": int(workers_requested),
            "workers": int(bootstrap_workers),
            "workers_source": bootstrap_workers_source,
            "memory_capped": bool(memory_capped),
            "backend": ("executor" if bootstrap_executor is not None else "thread") if bootstrap_workers > 1 else "serial",
            "attempted": len(records),
            "valid": len(draws),
            "valid_fraction": len(draws) / bootstrap if bootstrap else None,
            "failures": failures,
            "failure_counts": failure_counts,
            "draws": records,
            "skipped_reason": (reason if not ready else
                               "insufficient_correlated_blocks" if defer_bootstrap else None),
            "endpoint_values_hartree": np.asarray(endpoints).reshape(-1, 2),
            "endpoint_covariance_hartree_squared": (
                np.cov(np.asarray(endpoints).T, ddof=1) if len(endpoints) >= 2 else None
            ),
            "curve_valid_draws": curve_valid,
            "surface_held_fixed": True,
            "block_lengths": blocks,
            "block_plan": block_plan,
        },
        "ui_comparison": ui,
        "warnings": warnings,
        "measure": "rate_flux",
        "energy_unit": "hartree",
        "estimator": "histogram_mbar",
        "converged": False,
    }
