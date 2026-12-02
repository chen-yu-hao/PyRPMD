"""Bounded-workspace MBAR solve, using native or NumPy block reductions."""
from __future__ import annotations

import os
import numpy as np
from scipy.optimize import minimize
from scipy.sparse.csgraph import connected_components

from .mbar_problem import ReducedPotentials
from .mbar import _finite_logsumexp


class Reduction:
    def __init__(self, problem, counts, target, backend, threads):
        self.problem, self.counts, self.target = problem, np.asarray(counts, dtype=float), target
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
            logd = _finite_logsumexp(logn[:, None] + free[:, None] - u, axis=0)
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
                logd = _finite_logsumexp(logn[:, None] + free[:, None] - u, axis=0)
                logsum = np.logaddexp(logsum, _finite_logsumexp(-u - logd, axis=1))
            new = -logsum
        new -= new[0]
        if mode == 1:
            matrix = np.diag(totals) - matrix
        return new, float(objective-self.counts@free), totals-self.counts, matrix, logweights, state_weights


def solve(problem, counts, target, initial, *, tolerance, max_iterations,
          overlap_threshold, combine_identical_states, return_state_weights, backend, threads,
          warm_start=False):
    from .mbar import MBARResult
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
    evaluate = Reduction(reduced, counts, target, backend, threads)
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
        for newton_iterations in range(1, min(80, max_iterations) + 1):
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
        for polish_iterations in range(max_iterations):
            new = evaluate(f)[0]
            residual = float(np.max(abs(new - f)))
            if residual < tolerance:
                break
            f = new
    new, _, _, gram, logw, states = evaluate(f, 3 if return_state_weights else 2)
    residual = float(np.max(abs(new - f)))
    logw = logw - _finite_logsumexp(logw)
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
