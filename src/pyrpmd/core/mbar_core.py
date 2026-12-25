"""Core bounded-workspace MBAR solver and lazy umbrella problem representation."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import os

import numpy as np
from scipy.optimize import minimize
from scipy.sparse.csgraph import connected_components
from scipy.special import logsumexp


def _finite_logsumexp(values, axis=None):
    """Stable real reduction for the solver's checked finite arrays."""
    maximum = np.max(values, axis=axis, keepdims=True)
    if not np.isfinite(maximum).all():
        return logsumexp(values, axis=axis)
    total = np.exp(values - maximum).sum(axis=axis, keepdims=True)
    return np.squeeze(maximum + np.log(total), axis=axis)


def _identical_rows(rows):
    """Exact row groups in first-occurrence order; verify hash collisions."""
    representatives, inverse, buckets = [], [], {}
    for i, row in enumerate(rows):
        key = hash(np.ascontiguousarray(row).tobytes())
        group = next(
            (
                g
                for g in buckets.get(key, ())
                if np.array_equal(row, rows[representatives[g]])
            ),
            None,
        )
        if group is None:
            group = len(representatives)
            representatives.append(i)
            buckets.setdefault(key, []).append(group)
        inverse.append(group)
    return np.asarray(representatives), np.asarray(inverse)


identical_rows = _identical_rows


@dataclass
class MBARResult:
    free_energies: np.ndarray
    weights: np.ndarray
    state_weights: np.ndarray | None
    overlap: np.ndarray
    components: np.ndarray
    converged: bool
    residual: float
    diagnostics: dict | None = None
    log_weights: np.ndarray | None = None


class ReducedPotentials:
    """A dense input view or harmonic umbrellas without allocating K x N."""

    def __init__(self, values, *, centers=None, stiffness=None, beta=1., periods=None,
                 rows=None, indices=None):
        self.values = np.ascontiguousarray(values, dtype=np.float64)
        self.beta = float(beta)
        self.centers = np.empty((0, 0)) if centers is None else np.ascontiguousarray(centers, dtype=float)
        self.stiffness = np.empty((0, 0, 0)) if stiffness is None else np.ascontiguousarray(stiffness, dtype=float)
        self.periods = np.empty(0) if centers is None else np.array(
            [0. if p is None else p for p in ((None,) * self.values.shape[1] if periods is None else periods)], dtype=float)
        states = self.values.shape[0] if centers is None else len(self.centers)
        samples = self.values.shape[1] if centers is None else len(self.values)
        self.rows = np.arange(states, dtype=np.int64) if rows is None else np.ascontiguousarray(rows, dtype=np.int64)
        self.indices = np.empty(0, dtype=np.int64) if indices is None else np.ascontiguousarray(indices, dtype=np.int64)
        self.shape = (len(self.rows), len(self.indices) if indices is not None else samples)
        self.ndim = 2

    def __len__(self):
        return self.shape[0]

    def block(self, start, stop):
        ix = self.indices[start:stop] if len(self.indices) else slice(start, stop)
        if not len(self.centers):
            columns = self.indices[start:stop] if len(self.indices) else np.arange(start, stop)
            return self.values[np.ix_(self.rows, columns)]
        x = self.values[ix]
        if self.values.shape[1] == 1 and self.periods[0] == 0.0:
            delta = x[:, 0][None, :] - self.centers[self.rows, 0:1]
            return (0.5 * self.beta * self.stiffness[self.rows, 0, 0])[:, None] * (delta * delta)
        delta = x[None] - self.centers[self.rows, None]
        for axis, period in enumerate(self.periods):
            if period:
                delta[:, :, axis] = (delta[:, :, axis] + period / 2) % period - period / 2
        return .5 * self.beta * np.einsum("kni,kij,knj->kn", delta, self.stiffness[self.rows], delta)

    def select(self, rows=None, indices=None):
        state_rows = self.rows if rows is None else self.rows[rows]
        sample_indices = (self.indices if len(self.indices) else None)
        if indices is not None:
            sample_indices = indices if sample_indices is None else sample_indices[indices]
        return ReducedPotentials(self.values, centers=self.centers if len(self.centers) else None,
                                 stiffness=self.stiffness, beta=self.beta,
                                 periods=tuple(None if p == 0 else p for p in self.periods),
                                 rows=state_rows, indices=sample_indices)

    def __getitem__(self, key):
        rows, columns = key
        if isinstance(rows, slice) and rows == slice(None):
            return self.select(indices=columns)
        return np.asarray(self)[key]

    def __array__(self, dtype=None, copy=None):
        result = np.empty(self.shape, dtype=float)
        for start in range(0, self.shape[1], 4096):
            result[:, start:start+4096] = self.block(start, min(start+4096, self.shape[1]))
        return result.astype(dtype, copy=False) if dtype is not None else result

    def representatives(self):
        if len(self.centers):
            return _identical_rows(np.column_stack((self.centers[self.rows],
                                                   self.stiffness[self.rows].reshape(len(self.rows), -1))))
        return _identical_rows([self.values[row] for row in self.rows])

    @property
    def nbytes(self):
        k, n = self.shape
        return 8 * (8 * n + 4 * k * k + 2 * k * min(n, 1024))


def umbrella_problem(samples, centers, stiffness, beta, periods=None):
    """Build a lazy umbrella problem after the caller validates the CV data."""
    centers = np.asarray(centers, float)
    k = np.asarray(stiffness, float)
    if k.ndim == 2:
        k = np.broadcast_to(k, (len(centers), *k.shape))
    return ReducedPotentials(samples, centers=centers, stiffness=k, beta=beta, periods=periods)


def _reweighting_signature(reduced_potentials, counts, overlap_threshold):
    """Bind reusable target weights to the exact ordered bias problem."""
    digest = hashlib.sha256()
    for value, dtype in ((reduced_potentials, np.float64), (counts, np.int64)):
        if isinstance(value, ReducedPotentials):
            digest.update(str(value.shape).encode("ascii"))
            for row in range(value.shape[0]):
                selected = value.select(rows=[row])
                for start in range(0, value.shape[1], 4096):
                    array = np.ascontiguousarray(selected.block(start, min(start+4096, value.shape[1])))
                    digest.update(memoryview(array).cast("B"))
            continue
        array = np.ascontiguousarray(value, dtype=dtype)
        digest.update(str(array.shape).encode("ascii"))
        digest.update(memoryview(array).cast("B"))
    digest.update(float(overlap_threshold).hex().encode("ascii"))
    return digest.hexdigest()


@dataclass(frozen=True)
class UmbrellaReweighting:
    """Compact MBAR result reusable across histogram/binning choices."""

    signature: str
    free_energies: np.ndarray
    weights: np.ndarray
    overlap: np.ndarray
    components: np.ndarray
    converged: bool
    residual: float
    diagnostics: dict | None
    log_weights: np.ndarray | None = None

    def __post_init__(self):
        for name in ("free_energies", "weights", "overlap", "components", "log_weights"):
            raw = getattr(self, name)
            if raw is None:
                continue
            value = np.ascontiguousarray(raw)
            snapshot = np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)
            object.__setattr__(self, name, snapshot)
        object.__setattr__(self, "diagnostics", copy.deepcopy(self.diagnostics))

    def __reduce__(self):
        return (type(self), (self.signature, self.free_energies, self.weights,
                            self.overlap, self.components, self.converged,
                            self.residual, self.diagnostics, self.log_weights))

    @classmethod
    def from_result(cls, result, reduced_potentials, counts, overlap_threshold):
        return cls(_reweighting_signature(reduced_potentials, counts, overlap_threshold),
                   result.free_energies, result.weights, result.overlap, result.components,
                   result.converged, result.residual, result.diagnostics,
                   getattr(result, "log_weights", None))

    def validate_problem(self, reduced_potentials, counts, overlap_threshold):
        if self.signature != _reweighting_signature(reduced_potentials, counts, overlap_threshold):
            raise ValueError("MBAR reweighting belongs to different samples, umbrellas or overlap settings")


class Reduction:
    def __init__(self, problem, counts, target, backend, threads, *, logsumexp_fn=None):
        self.problem, self.counts, self.target = problem, np.asarray(counts, dtype=float), target
        self._logsumexp = _finite_logsumexp if logsumexp_fn is None else logsumexp_fn
        self.native = None
        if backend != "numpy":
            try:
                from .. import _mbar
                self.native = _mbar
            except ImportError:
                if backend == "native":
                    raise RuntimeError("native MBAR extension is unavailable; build pyrpmd._mbar") from None
        available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        self.threads = min(threads, available)
        self.observed_threads = 1
        self.calls = 0

    def __call__(self, free, mode=0):
        self.calls += 1
        p = self.problem
        k, n = p.shape
        if self.native is not None:
            result = self.native.reduce(p.values, p.centers, p.stiffness, p.periods,
                                        p.rows, p.indices, np.ascontiguousarray(free), self.counts,
                                        self.target, p.beta, mode, self.threads)
            new, gradient, matrix, logweights, state_weights = [
                np.frombuffer(value, dtype=np.float64) for value in result[:5]]
            self.observed_threads = max(self.observed_threads, result[6])
            return (new, result[5], gradient, matrix.reshape((k, k)) if mode else None,
                    logweights, state_weights.reshape((n, k)) if mode == 3 else None)
        logn = np.log(self.counts)
        totals = np.zeros(k)
        matrix = np.zeros((k, k)) if mode else None
        logweights = np.empty(n) if mode >= 2 else None
        state_weights = np.empty((n, k)) if mode == 3 else None
        objective = 0.
        block_size = max(256, min(4096, 131072 // max(1, k)))
        for start in range(0, n, block_size):
            stop = min(n, start + block_size)
            u = p.block(start, stop)
            if not np.isfinite(u).all():
                raise ValueError("nonfinite MBAR reduced potentials")
            common = u.min(axis=0)
            u -= common
            logd = self._logsumexp(logn[:, None] + free[:, None] - u, axis=0)
            probabilities = np.exp(logn[:, None] + free[:, None] - u - logd)
            totals += probabilities.sum(axis=1)
            objective += logd.sum()
            if mode:
                if mode >= 2:
                    probabilities /= self.counts[:, None]
                    logweights[start:stop] = -self.target[start:stop] + common - logd
                matrix += probabilities @ probabilities.T
                if mode == 3:
                    state_weights[start:stop] = probabilities.T
        if np.all(totals > 1e-290):
            # Exact MBAR identity: sum_n exp(-(u_kn - c_n) - logd_n) = totals_k / (N_k * exp(f_k)).
            new = free + logn - np.log(totals)
        else:
            logsum = np.full(k, -np.inf)
            for start in range(0, n, block_size):
                stop = min(n, start + block_size)
                u = p.block(start, stop)
                u -= u.min(axis=0)
                logd = self._logsumexp(logn[:, None] + free[:, None] - u, axis=0)
                logsum = np.logaddexp(logsum, self._logsumexp(-u - logd, axis=1))
            new = -logsum
        new -= new[0]
        if mode == 1:
            matrix = np.diag(totals) - matrix
        return new, float(objective-self.counts@free), totals-self.counts, matrix, logweights, state_weights


def solve(problem, counts, target, initial, *, tolerance, max_iterations,
          overlap_threshold, combine_identical_states, return_state_weights, backend, threads,
          warm_start=False, logsumexp_fn=None):
    from scipy.linalg import cho_factor, cho_solve
    if not isinstance(problem, ReducedPotentials):
        problem = ReducedPotentials(problem)
    representatives, state_map = (problem.representatives() if combine_identical_states else
                                   (np.arange(len(counts)), np.arange(len(counts))))
    original_counts = counts
    counts = np.bincount(state_map, weights=counts).astype(int)
    reduced = problem.select(rows=representatives)
    f = initial[representatives].copy()
    f -= f[0]
    reduce_log = _finite_logsumexp if logsumexp_fn is None else logsumexp_fn
    evaluate = Reduction(reduced, counts, target, backend, threads, logsumexp_fn=reduce_log)
    k = len(counts)
    warm_steps = 0 if (k == 1 or warm_start) else min(4, max_iterations)
    residual = 0.0 if k == 1 else np.inf
    for _ in range(warm_steps):
        new = evaluate(f)[0]
        residual = float(np.max(abs(new - f)))
        if residual < tolerance:
            break
        f = new
    newton_iterations = lbfgs_iterations = 0
    fallback = False
    if k > 1 and residual >= tolerance:
        for _ in range(min(80, max_iterations)):
            new, value, gradient, hessian, _, _ = evaluate(f, 1)
            residual = float(np.max(abs(new - f)))
            if residual < tolerance:
                break
            h_sub = hessian[1:, 1:]
            h_factor = None
            try:
                h_factor = cho_factor(h_sub, lower=True)
                step = cho_solve(h_factor, gradient[1:])
            except np.linalg.LinAlgError:
                try:
                    step = np.linalg.solve(h_sub, gradient[1:])
                except np.linalg.LinAlgError:
                    fallback = True
                    break
            descent = float(gradient[1:] @ step)
            if not np.isfinite(step).all() or descent <= 0:
                fallback = True
                break
            alpha = min(1., 20./max(float(np.max(abs(step))), 1e-30))
            rounding = 16*np.finfo(float).eps*max(1., abs(value))
            accepted = False
            for _ in range(24):
                candidate = f.copy()
                candidate[1:] -= alpha*step
                proposal, candidate_value, candidate_grad, _, _, _ = evaluate(candidate)
                cand_residual = float(np.max(abs(proposal - candidate)))
                better = candidate_value <= value - 1e-4*alpha*descent
                near = candidate_value <= value+rounding and cand_residual < residual
                if np.isfinite(candidate_value) and (better or near):
                    f = candidate
                    prev_residual = residual
                    residual = cand_residual
                    value = candidate_value
                    gradient = candidate_grad
                    accepted = True
                    break
                alpha *= .5
            if not accepted:
                fallback = True
                break
            newton_iterations += 1
            if residual < tolerance:
                break
            # Chord-Newton reuse: when the cached Hessian contracts rapidly
            # (typical near convergence or warm starts), take up to 2 cheap
            # mode=0 steps before recomputing a fresh K x K Hessian.
            if h_factor is not None and residual < 0.25 * prev_residual:
                for _ in range(2):
                    chord_step = cho_solve(h_factor, gradient[1:])
                    chord_descent = float(gradient[1:] @ chord_step)
                    if (not np.isfinite(chord_step).all()
                            or float(np.max(abs(chord_step))) > 20.0
                            or chord_descent <= 0):
                        break
                    chord_cand = f.copy()
                    chord_cand[1:] -= chord_step
                    chord_prop, chord_val, chord_grad, _, _, _ = evaluate(chord_cand)
                    chord_res = float(np.max(abs(chord_prop - chord_cand)))
                    chord_round = 16*np.finfo(float).eps*max(1., abs(value))
                    if (np.isfinite(chord_val)
                            and chord_val <= value + chord_round
                            and chord_res < 0.5 * residual):
                        f = chord_cand
                        residual = chord_res
                        value = chord_val
                        gradient = chord_grad
                        if residual < tolerance:
                            break
                    else:
                        break
                if residual < tolerance:
                    break
        if residual >= tolerance:
            fallback = True
    if k > 1 and fallback and residual >= tolerance:
        def objective(x):
            result = evaluate(np.r_[0., x])
            return result[1], result[2][1:]
        fit = minimize(objective, f[1:], method="L-BFGS-B", jac=True,
                       options={"ftol": 1e-14, "gtol": tolerance, "maxiter": max_iterations, "maxls": 40})
        f = np.r_[0., fit.x]
        lbfgs_iterations = int(fit.nit)
        residual = np.inf
    polish_iterations = 0
    if k > 1 and residual >= tolerance:
        for _ in range(max_iterations):
            new = evaluate(f)[0]
            residual = float(np.max(abs(new - f)))
            if residual < tolerance:
                break
            f = new
            polish_iterations += 1
    new, _, _, gram, logw, states = evaluate(f, 3 if return_state_weights else 2)
    residual = float(np.max(abs(new - f)))
    logw = logw - reduce_log(logw)
    weights = np.exp(logw)
    overlap = gram[np.ix_(state_map,state_map)] * original_counts[None]
    _, components = connected_components(np.maximum(overlap,overlap.T)>overlap_threshold, directed=False)
    diagnostics = {
        "method": "single_state" if k==1 else "lbfgs_fixed_point" if fallback else "damped_newton",
        "unique_states": k, "original_states": len(original_counts), "state_to_unique": state_map,
        "newton_iterations": newton_iterations, "lbfgs_iterations": lbfgs_iterations,
        "polish_iterations": polish_iterations,
        "warm_steps": warm_steps,
        "backend": "native" if evaluate.native is not None else "numpy_blocked",
        "threads_requested": threads, "threads_used": evaluate.observed_threads,
        "native_calls": evaluate.calls if evaluate.native is not None else 0,
        "potential_storage": "harmonic_on_demand" if len(problem.centers) else "dense_input_view",
        "state_weights_materialized": bool(return_state_weights),
        "workspace_scaling": "O(N + threads*K*K); excludes requested N*K state_weights and caller input",
    }
    return MBARResult(f[state_map], weights, states[:, state_map] if return_state_weights else None,
                      overlap, components, residual<tolerance, residual, diagnostics, logw)


def solve_mbar(
    u_kn,
    counts,
    target_u=None,
    tolerance=1e-9,
    max_iterations=10000,
    overlap_threshold=1e-6,
    *,
    initial_free_energies=None,
    combine_identical_states=True,
    method="auto",
    return_state_weights=True,
    backend="auto",
    threads=1,
):
    """Return MBAR target weights, state overlap and identifiability diagnostics.

    u_kn[K,N] are dimensionless potentials, counts[K] sum to N; only sampled
    states are passed. target_u[N] defaults to zero after cancelling the same
    physical Hamiltonian from every sampling/target reduced potential. Exact
    duplicate rows are combined internally, then all state-shaped outputs are
    expanded to the original order. Time streams are never combined here.
    ``return_state_weights=False`` streams the overlap accumulation and omits
    every [N,K] state-weight array. ``backend='auto'`` uses the optional native
    C++ kernel, releasing the GIL, or bounded NumPy blocks when unavailable.
    ``threads`` controls one native solve and is capped by CPU affinity.
    The default preserves the full public state-weight result when requested.

    ``method='auto'`` uses a gauge-constrained damped Newton solve, with the original
    L-BFGS/fixed-point procedure as fallback. ``method='legacy'`` is retained for
    independent numerical comparisons. Both require the same final fixed-point
    residual, regardless of optimizer termination. A warm start changes only
    convergence speed, not the reduced potentials or target distribution.
    """
    u = u_kn if isinstance(u_kn, ReducedPotentials) else np.asarray(u_kn, float)
    raw_counts = np.asarray(counts)
    if raw_counts.dtype.kind not in "iuf" or not np.isfinite(raw_counts).all():
        raise ValueError("MBAR counts must be finite positive integers")
    counts = raw_counts.astype(int)
    if (
        u.ndim != 2
        or min(u.shape) == 0
        or counts.shape != (len(u),)
        or np.any(counts <= 0)
        or counts.sum() != u.shape[1]
        or not np.array_equal(counts, raw_counts)
    ):
        raise ValueError("MBAR requires u[K,N], positive counts[K] summing to N")
    if isinstance(u, ReducedPotentials):
        finite = all(np.isfinite(a).all() for a in (u.values,u.centers,u.stiffness,u.periods))
    else:
        finite = all(np.isfinite(row).all() for row in u)
    if not finite:
        raise ValueError("MBAR energies must be finite")
    if target_u is None:
        target = np.zeros(u.shape[1])
    else:
        target = np.asarray(target_u, float)
        if target.shape != (u.shape[1],) or not np.isfinite(target).all():
            raise ValueError("target reduced potential must be finite [N]")
    if (
        not np.isfinite(tolerance)
        or tolerance <= 0
        or isinstance(max_iterations, (bool, np.bool_))
        or not isinstance(max_iterations, (int, np.integer))
        or max_iterations < 1
        or not np.isfinite(overlap_threshold)
        or overlap_threshold < 0
        or method not in ("auto", "legacy")
        or backend not in ("auto", "native", "numpy")
        or isinstance(threads, (bool, np.bool_))
        or not isinstance(threads, (int, np.integer)) or threads < 1
    ):
        raise ValueError("invalid MBAR solver options")
    original_counts = counts
    initial = (
        np.zeros(len(counts))
        if initial_free_energies is None
        else np.asarray(initial_free_energies, float)
    )
    if initial.shape != counts.shape or not np.isfinite(initial).all():
        raise ValueError("initial_free_energies must be finite [K]")
    if method != "legacy":
        result = solve(u, counts, np.ascontiguousarray(target), initial, tolerance=tolerance,
                       max_iterations=max_iterations, overlap_threshold=overlap_threshold,
                       combine_identical_states=combine_identical_states,
                       return_state_weights=return_state_weights, backend=backend, threads=int(threads),
                       warm_start=initial_free_energies is not None)
        result.diagnostics["warm_start"] = initial_free_energies is not None
        return result
    u = np.asarray(u)
    if combine_identical_states:
        representatives, state_map = _identical_rows(u)
    else:
        representatives = state_map = np.arange(len(counts))
    counts = np.bincount(state_map, weights=counts).astype(int)
    u = u[representatives]
    f = initial[representatives].copy()
    f -= f[0]
    logn = np.log(counts)
    # A per-frame common offset improves conditioning without changing weights.
    common = np.min(u, axis=0)
    u = u - common[None]
    target = target - common
    k = len(counts)
    reduce_log = logsumexp if method == "legacy" else _finite_logsumexp

    def equations(z):
        logd = reduce_log(logn[:, None] + z[:, None] - u, axis=0)
        new = -reduce_log(-u - logd[None], axis=1)
        new -= new[0]
        return new, logd, float(np.max(np.abs(new - z)))

    # A short initialization is followed by Newton; long fixed-point mixing
    # across narrow umbrellas was the principal cost in the previous solver.
    warm_default = 200 if method == "legacy" else (8 if initial_free_energies is None else 2)
    warm_steps = min(warm_default, max_iterations)
    for _ in range(warm_steps):
        new, _, residual = equations(f)
        if residual < tolerance:
            break
        f = new
    lbfgs_iterations = 0
    if k > 1 and equations(f)[2] >= tolerance:

        def objective(x):
            z = np.concatenate(([0.0], x))
            logd = reduce_log(logn[:, None] + z[:, None] - u, axis=0)
            memberships = np.exp(logn[:, None] + z[:, None] - u - logd)
            value = float(logd.sum() - counts @ z)
            grad = memberships.sum(axis=1) - counts
            return value, grad[1:]

        fit = minimize(
            objective,
            f[1:],
            method="L-BFGS-B",
            jac=True,
            options={
                "ftol": 1e-14,
                "gtol": tolerance,
                "maxiter": max_iterations,
                "maxls": 40,
            },
        )
        f = np.concatenate(([0.0], fit.x))
        lbfgs_iterations = int(fit.nit)
    # Independently certify the exact MBAR equations, including fallback cases.
    polish_iterations = 0
    for _ in range(max_iterations):
        new, _, residual = equations(f)
        if residual < tolerance:
            break
        f = new
        polish_iterations += 1
    _, logd, residual = equations(f)
    unique_weights = np.exp(f[:, None] - u - logd[None]).T
    logw = -target - logd
    logw = logw - reduce_log(logw)
    weights = np.exp(logw)
    gram = unique_weights.T @ unique_weights
    overlap = gram[state_map[:, None], state_map[None, :]] * original_counts[None, :]
    graph = np.maximum(overlap, overlap.T) > overlap_threshold
    _, components = connected_components(graph, directed=False)
    return MBARResult(
        f[state_map],
        weights,
        unique_weights[:, state_map] if return_state_weights else None,
        overlap,
        components,
        residual < tolerance,
        residual,
        {
            "method": "single_state" if k == 1 else "lbfgs_fixed_point",
            "unique_states": k,
            "original_states": len(original_counts),
            "state_to_unique": state_map,
            "newton_iterations": 0,
            "lbfgs_iterations": lbfgs_iterations,
            "polish_iterations": polish_iterations,
            "warm_start": initial_free_energies is not None,
        },
        logw,
    )

finite_logsumexp = _finite_logsumexp
reweighting_signature = _reweighting_signature
