"""Bounded AUS → frozen PMF → recrossing feedback for an automatic rate.

Production extensions keep the original stream identities. A change to the
window Hamiltonians starts a new, independent production generation instead.
The durable next budget is written before sampling, so resume never requests
a shorter prefix from an already extended checkpoint.
"""

from __future__ import annotations

import copy
from functools import partial
import json
from pathlib import Path

import numpy as np

from ..config.input import rate_pmf_stage
from ..core.io import file_sha256, write_report_json
from ..parallel.execution import stage_executor
from ..parallel import root_call
from .common import _fingerprint
from ._umbrella_core import resolve_umbrellas
from .fes import sample_umbrellas
from .rate_analysis import _aggregate
from .rate_options import _recrossing_options
from .rate_pmf import _pmf_and_parent_tasks, _prepare

_DEFAULT_PREPARE = _prepare
_WEIGHT_COLLAPSE_REASONS = {"weight_ess_collapse", "endpoint_weight_ess_collapse"}


MIN_GROWTH_FACTOR = 1.25
MAX_GROWTH_FACTOR = 2.0


def _bounded_growth_factor(relative, target, *, fallback=MAX_GROWTH_FACTOR):
    """Choose a bounded budget multiplier from the observed relative error."""
    if (relative is None or target is None or not np.isfinite(relative)
            or not np.isfinite(target) or relative <= 0 or target <= 0):
        return MAX_GROWTH_FACTOR if fallback is None else float(fallback)
    return float(np.clip((relative / target) ** 2,
                         MIN_GROWTH_FACTOR, MAX_GROWTH_FACTOR))


def _state_path(output):
    return Path(output) / "auto-rate" / "state.json"


def _resolve_sampling_dir(output, state):
    root = Path(output).resolve()
    candidate = state.get("sampling_directory")
    if isinstance(candidate, str) and candidate:
        resolved = (
            Path(candidate).resolve()
            if Path(candidate).is_absolute()
            else (root / candidate).resolve()
        )
        if (resolved == root or root in resolved.parents) and resolved.is_dir():
            return resolved
        fallback = root / Path(candidate).name
        if fallback.is_dir():
            return fallback
    return root / "umbrella"


def _aus_plan_status(output, state):
    path = _resolve_sampling_dir(output, state) / "adaptive-plan.json"
    if not path.is_file():
        return None, None
    try:
        plan = json.loads(path.read_text())
    except (OSError, ValueError):
        return None, None
    if not isinstance(plan, dict):
        return None, None
    return plan.get("status"), plan.get("failure_reason")


def _aus_failure_classification(failure_reason):
    if isinstance(failure_reason, str) and "stiffness_limit" in failure_reason:
        return (
            "stiffness_limit",
            f"AUS stiffness limit reached ({failure_reason}); production and recrossing were not started.",
        )
    detail = f" ({failure_reason})" if failure_reason else ""
    return (
        "aus_budget_exhausted",
        f"AUS pilot budget exhausted{detail}; production and recrossing were not started.",
    )


def _prepare_auto_rate(config, system, output):
    """Reuse a verified cached preparation.json on resume instead of re-evaluating the PES."""
    raw_fp = _fingerprint(config, system, {"auto_rate_preparation": 1})
    prep_path = Path(output) / "preparation.json"
    state_path = _state_path(output)
    if (_prepare is _DEFAULT_PREPARE
            and (config.get("resume") or state_path.is_file())
            and prep_path.is_file() and state_path.is_file()):
        try:
            saved_state = json.loads(state_path.read_text())
            if not isinstance(saved_state, dict):
                raise ValueError("invalid auto-rate state")
            saved_prep_fp = saved_state.get("preparation_fingerprint")
            if saved_prep_fp is not None and saved_prep_fp != raw_fp:
                raise ValueError("preparation input fingerprint mismatch")
            prep_sha = file_sha256(prep_path)
            saved_prep_sha = saved_state.get("preparation_sha256")
            if saved_prep_sha is not None and prep_sha != saved_prep_sha:
                raise ValueError("preparation.json digest mismatch")
            prepared = json.loads(prep_path.read_text())
            if not isinstance(prepared, dict) or prepared.get("ready") is not True:
                raise ValueError("cached preparation is not ready")
            cand_config, cand_system = _prepare(
                config, system, str(output), True,
                _preparation=prepared, _write=False,
            )
            if _fingerprint(cand_config, cand_system, {"auto_rate_schema": 1}) != saved_state.get("fingerprint"):
                raise ValueError("cached preparation does not match saved auto-rate state")
            return cand_config, cand_system, raw_fp, prep_sha
        except (OSError, ValueError, TypeError, KeyError):
            pass
    prepared_config, prepared_system = _prepare(config, system, str(output), True)
    prep_sha = file_sha256(prep_path) if prep_path.is_file() else None
    return prepared_config, prepared_system, raw_fp, prep_sha


def _open_state(config, system, sampling, output, *,
                preparation_fingerprint=None, preparation_sha256=None):
    path = _state_path(output)
    identity = _fingerprint(config, system, {"auto_rate_schema": 1})
    if path.exists():
        state = json.loads(path.read_text())
        if state.get("fingerprint") != identity:
            raise ValueError("automatic rate settings differ; use a fresh output directory")
        # Resume can change execution resources without changing a stream's
        # scientific identity or its saved adaptation/sampling budgets.
        for stored in (state["sampling_config"], state.get("frozen_config")):
            if stored is None:
                continue
            stored["parallel"] = copy.deepcopy(sampling.get("parallel", {}))
            for key in ("loop_backend", "block_steps"):
                if key in sampling.get("dynamics", {}):
                    stored.setdefault("dynamics", {})[key] = sampling["dynamics"][key]
        if (state.get("result") is None and preparation_fingerprint is not None
                and preparation_sha256 is not None
                and (state.get("preparation_fingerprint") != preparation_fingerprint
                     or state.get("preparation_sha256") != preparation_sha256)):
            state["preparation_fingerprint"] = preparation_fingerprint
            state["preparation_sha256"] = preparation_sha256
            write_report_json(path, state)
        return state
    state = {
        "schema_version": 1, "fingerprint": identity, "phase": "pmf",
        "round": 0, "generation": 0, "history": [],
        "sampling_config": sampling, "sampling_directory": str(Path(output) / "umbrella"),
        "production_steps": sampling["sampling"]["production_steps"],
        "replicas": sampling["sampling"].get("replicas", 2),
    }
    if preparation_fingerprint is not None:
        state["preparation_fingerprint"] = preparation_fingerprint
    if preparation_sha256 is not None:
        state["preparation_sha256"] = preparation_sha256
    write_report_json(path, state)
    return state


def _production_hook(state, system):
    from .adaptive_umbrella import _annotate, _open_plan, adaptive_options

    sampling = state["sampling_config"]
    cv, _, centers, stiffness = resolve_umbrellas(sampling, system)
    plan = _open_plan(sampling, system, state["sampling_directory"], centers,
                      stiffness, adaptive_options(sampling), create=False)
    return partial(_annotate, plan=plan, output=state["sampling_directory"],
                   periods=cv.periods, production_steps=state["production_steps"],
                   beta=sampling["beta"])


def _weight_collapse_candidates(pmf, centers, grid, *, reason):
    """Propose targeted refinement centers around collapsed MBAR weight regions."""
    candidates = []
    wd = pmf.get("weight_diagnostics") or {}
    support = pmf.get("support") or {}
    gates = pmf.get("gates") or []
    min_ep = next(
        (g.get("minimum") for g in gates
         if isinstance(g, dict) and g.get("name") == "endpoint_weight_ess"),
        None,
    )
    for name, endpoint in (wd.get("endpoints") or {}).items():
        if not isinstance(endpoint, dict):
            continue
        ep_ess = endpoint.get("minimum_kish_ess")
        if ep_ess is None or (min_ep is not None and ep_ess >= min_ep):
            continue
        for b in endpoint.get("bins") or []:
            idx = b.get("bin")
            if isinstance(idx, int) and 0 <= idx < len(grid):
                candidates.append(float(grid[idx]))
        ep_info = support.get(f"{name}_endpoint")
        if isinstance(ep_info, dict) and "coordinate" in ep_info:
            candidates.append(float(ep_info["coordinate"]))

    dominant = wd.get("dominant_frame")
    if (isinstance(dominant, dict)
            and dominant.get("in_evaluated_domain") is False
            and reason != "endpoint_weight_ess_collapse"):
        # An out-of-domain tail excursion cannot be repaired by interior bisection.
        return candidates

    if isinstance(dominant, dict) and dominant.get("in_evaluated_domain", True):
        coord = dominant.get("coordinate", dominant.get("xi"))
        if coord is not None and np.isfinite(coord):
            candidates.append(float(coord))

    order = np.argsort(centers)
    sorted_centers = centers[order]
    per_stream = wd.get("per_stream") or []
    if per_stream and len(sorted_centers) >= 2:
        worst = max(
            (s for s in per_stream if isinstance(s, dict)),
            key=lambda s: (float(s.get("max_normalized_weight", 0.0)),
                           float(s.get("weight_fraction", 0.0))),
            default=None,
        )
        if worst is not None and float(worst.get("max_normalized_weight", 0.0)) > 0:
            stream_idx = worst.get("stream")
            moments = pmf.get("window_moments") or []
            center_val = None
            if isinstance(stream_idx, int) and 0 <= stream_idx < len(moments):
                center_val = moments[stream_idx].get("center")
            elif isinstance(stream_idx, int):
                if len(per_stream) == len(centers):
                    center_val = float(centers[stream_idx])
                elif len(centers) and len(per_stream) % len(centers) == 0:
                    replicas = len(per_stream) // len(centers)
                    center_val = float(centers[stream_idx // replicas])
            if center_val is not None and np.isfinite(center_val):
                pos = int(np.argmin(np.abs(sorted_centers - float(center_val))))
                if pos > 0:
                    candidates.append(float(0.5 * (sorted_centers[pos - 1] + sorted_centers[pos])))
                if pos + 1 < len(sorted_centers):
                    candidates.append(float(0.5 * (sorted_centers[pos] + sorted_centers[pos + 1])))
    return candidates


def _group_stream_ess(ess, pmf, n_windows):
    """Group per-stream ESS values by umbrella window when replicas > 1."""
    ess = np.asarray(ess, float).reshape(-1)
    if not len(ess):
        return []
    solver = pmf.get("solver")
    if isinstance(solver, dict):
        state_map = solver.get("stream_to_state")
        if state_map is not None and len(state_map) == len(ess):
            buckets = {}
            for idx, state_id in enumerate(state_map):
                buckets.setdefault(int(state_id), []).append(float(ess[idx]))
            return [np.asarray(vals, float) for vals in buckets.values()]
    if n_windows > 0 and len(ess) >= n_windows and len(ess) % n_windows == 0:
        replicas = len(ess) // n_windows
        return [ess[w * replicas : (w + 1) * replicas] for w in range(n_windows)]
    return [np.asarray([float(v)], float) for v in ess]


def _correlated_stream_ess_sufficient(ess, pmf, n_windows, *, min_ess=20.0):
    """Check correlated ESS per window so 1-in-K*R dips do not double all streams.

    Single-replica runs keep the exact per-stream ``min(ess) >= min_ess`` gate.
    Multi-replica windows (``R > 1``) require every window's median replica ESS
    ``>= min_ess``, pooled window ESS ``>= 0.5 * min_ess * R``, and a hard
    per-stream floor ``max(5.0, 0.5 * min_ess)`` to catch stuck replicas.
    """
    ess = np.asarray(ess, float).reshape(-1)
    if not len(ess) or not np.isfinite(ess).all():
        return False
    groups = _group_stream_ess(ess, pmf, n_windows)
    if not groups or all(len(g) <= 1 for g in groups):
        return bool(float(ess.min()) >= min_ess)
    hard_floor = max(5.0, 0.5 * float(min_ess))
    for group in groups:
        r = len(group)
        if r == 1:
            if float(group[0]) < min_ess:
                return False
        else:
            if float(group.min()) < hard_floor:
                return False
            if float(np.median(group)) < min_ess:
                return False
            if float(group.sum()) < 0.5 * float(min_ess) * r:
                return False
    return True


def _pmf_decision(pmf, state, config):
    """Distinguish missing spatial support, correlated time and sample count."""
    error = pmf.get("barrier_standard_error_hartree")
    log_error = (float(config["beta"] * error)
                 if error is not None and np.isfinite(error) and error >= 0 else None)
    # Reserve half the variance for each Bennett--Chandler factor. The final
    # joint bootstrap, rather than this allocation, decides rate acceptance.
    target = config["rate"]["auto"]["target_relative_error"] / np.sqrt(2.)
    decision = {"pmf_log_standard_error": log_error, "target": float(target)}
    uncertainty = pmf.get("uncertainty", {})
    supported = uncertainty.get("available") and not uncertainty.get("reasons")
    barriers = np.asarray(pmf.get("pmf_bootstrap_barriers", []), float)
    barrier = pmf.get("free_energy_barrier_hartree")
    barrier_relative = (float(error / abs(barrier))
                        if log_error is not None and barrier is not None
                        and np.isfinite(barrier) and barrier != 0 else None)
    barrier_target = config["rate"]["auto"].get("pmf_relative_error", .01)
    decision.update(pmf_relative_standard_error=barrier_relative,
                    target_pmf_relative_standard_error=barrier_target)
    relative = None
    if len(barriers) >= 2 and np.isfinite(barriers).all() and barrier is not None:
        # Use the actual nonlinear QTST bootstrap; beta*sigma(W) alone can
        # underestimate the error for an asymmetric barrier distribution.
        with np.errstate(over="ignore", invalid="ignore"):
            relative = float(np.std(np.exp(-config["beta"] * (barriers - barrier)), ddof=1))
        if not np.isfinite(relative):
            relative = None
    decision["qtst_relative_standard_error"] = relative
    if (pmf.get("window_anomalies") or
            any(not check["passed"] for check in pmf.get("stream_state_checks", []))):
        return {**decision, "action": "stop", "reason": "umbrella_stream_anomaly"}

    adaptive = pmf.get("adaptive_umbrella", {})
    frozen = state["frozen_config"]
    centers = np.asarray(frozen["umbrella"]["centers_au"], float)[:, 0]
    springs_raw = np.asarray(frozen["umbrella"].get("stiffness_au", [[1.0]]), float)
    if springs_raw.ndim == 3 and len(springs_raw) == len(centers):
        window_k = springs_raw[:, 0, 0]
    elif springs_raw.ndim == 2:
        window_k = np.full(len(centers), float(springs_raw[0, 0]), dtype=float)
    else:
        window_k = np.full(len(centers), float(springs_raw.reshape(-1)[0]), dtype=float)
    candidates = []
    support = pmf.get("support") or {}
    histogram = support.get("histogram", {})
    grid = np.asarray(histogram.get("centers", []))
    search_boundary_hit = bool(support.get("search_boundary_hit"))
    gates = pmf.get("gates") or []
    failed_weight_gates = [
        g for g in gates
        if isinstance(g, dict) and g.get("passed") is False
        and "weight_ess" in str(g.get("name", ""))
    ]
    failure_reason = (
        pmf.get("failure_reason")
        or support.get("failure_reason")
        or (pmf.get("status") if pmf.get("status") not in ("ready", "unsupported_pmf", None) else None)
    )
    weight_ess_failed = bool(failed_weight_gates) or (failure_reason in _WEIGHT_COLLAPSE_REASONS)
    weight_ess_reason = None
    if weight_ess_failed:
        if failure_reason in _WEIGHT_COLLAPSE_REASONS:
            weight_ess_reason = failure_reason
        elif any("endpoint" in str(g.get("name", "")) for g in failed_weight_gates):
            weight_ess_reason = "endpoint_weight_ess_collapse"
        else:
            weight_ess_reason = "weight_ess_collapse"
    for interval in (support.get("search_endpoints") or {}).get("masked_intervals", []):
        first = int(interval["first_bin"])
        last = int(interval["last_bin"])
        if 0 <= first <= last < len(grid):
            # Insert a representative midpoint per masked run instead of flooding
            # max_windows with every adjacent empty histogram bin at once.
            candidates.append(float(0.5 * (grid[first] + grid[last])))
    for endpoint in (support.get("reference_endpoint"),
                     support.get("dividing_surface_endpoint"),
                     *support.get("observed_histogram", {}).values()):
        if endpoint and (endpoint.get("status") == "masked" or endpoint.get("supported") is False):
            candidates.extend(endpoint.get("bracket_centers", [endpoint["coordinate"]]))
    ui_comparison = pmf.get("ui_mbar_comparison")
    ui_discrepant = isinstance(ui_comparison, dict) and ui_comparison.get("status") == "discrepant"
    if (not candidates and not ui_discrepant and not weight_ess_failed
            and pmf.get("ready") and supported
            and relative is not None and relative <= target
            and barrier_relative is not None and barrier_relative <= barrier_target):
        if search_boundary_hit:
            xi_star = pmf.get("xi_star")
            search_range = support.get("search_range")
            return {
                **decision,
                "action": "stop",
                "reason": "search_boundary_hit",
                "search_boundary_hit": True,
                "message": (
                    f"PMF maximum (xi*={xi_star}) lies on the edge of "
                    f"rate.pmf_search_range={search_range}; recrossing was not started. "
                    "Widen rate.pmf_search_range (and ensure umbrella centers span it) "
                    "in a fresh output directory."
                ),
            }
        return {**decision, "action": "recrossing"}
    labels = adaptive.get("production_overlap_components", [])
    if len(labels) == len(centers) and len(set(labels)) > 1:
        order = np.argsort(centers)
        candidates.extend(float((centers[i] + centers[j]) / 2)
                          for i, j in zip(order[:-1], order[1:], strict=False) if labels[i] != labels[j])
    coverage = adaptive.get("production_coverage", {})
    if coverage and not coverage["target_met"]:
        lo, hi = coverage["ranges"][0]
        edges = np.linspace(lo, hi, coverage["bins"][0] + 1)
        candidates.extend(float((edges[i] + edges[i + 1]) / 2)
                          for i, ess in enumerate(coverage["effective_samples"])
                          if ess < coverage["min_bin_effective_samples"])
    prior_weight_refinements = sum(
        1 for entry in (state.get("history") or [])
        if (entry.get("decision") or {}).get("action") == "refine_windows"
        and (entry.get("decision") or {}).get("reason") in _WEIGHT_COLLAPSE_REASONS
    )
    if weight_ess_failed and not candidates and prior_weight_refinements < 2:
        candidates.extend(_weight_collapse_candidates(pmf, centers, grid, reason=weight_ess_reason))
    if ui_discrepant and not candidates:
        # Narrower umbrella spacing reduces Gaussian-window bias in UI.
        order = np.argsort(centers)
        if len(order) >= 2:
            gaps = [(float(centers[j] - centers[i]), float(0.5 * (centers[i] + centers[j])))
                    for i, j in zip(order[:-1], order[1:], strict=False)]
            gaps.sort(key=lambda item: item[0], reverse=True)
            candidates.extend(mid for _, mid in gaps[: max(2, len(gaps) // 4)])
    limit = state["sampling_config"].get("adaptive_umbrella", {}).get("max_windows", 128)
    min_spacing = float(state["sampling_config"].get("adaptive_umbrella", {}).get("min_spacing", 0.05))
    new_centers = centers.tolist()
    new_k = window_k.tolist()
    for center in candidates:
        if len(new_centers) >= limit:
            break
        existing = np.asarray(new_centers, float)
        deltas = np.abs(center - existing)
        nearest = int(np.argmin(deltas))
        local_k = max(float(new_k[nearest]), 1e-12)
        if float(deltas[nearest]) > 1e-6 and float(deltas[nearest] * np.sqrt(local_k)) > min_spacing:
            new_centers.append(float(center))
            new_k.append(local_k)
    if len(new_centers) > len(centers):
        reason = (
            "ui_mbar_discrepancy" if ui_discrepant
            else weight_ess_reason if weight_ess_failed
            else "frozen_production_spatial_support"
        )
        return {**decision, "action": "refine_windows", "centers": sorted(new_centers),
                "reason": reason}
    if ui_discrepant:
        return {**decision, "action": "stop", "reason": "ui_mbar_discrepancy"}
    if weight_ess_failed:
        wd = pmf.get("weight_diagnostics") or {}
        return {
            **decision,
            "action": "stop",
            "reason": weight_ess_reason,
            "message": (
                f"MBAR reweighting collapsed ({weight_ess_reason}; "
                f"global_kish_ess={wd.get('global_kish_ess')}, "
                f"evaluated_domain_kish_ess={wd.get('evaluated_domain_kish_ess')}); "
                "extending trajectory length cannot cure extreme umbrella weight dominance. "
                "Inspect umbrella stiffness, spacing, and rate.pmf_search_range in a fresh output directory."
            ),
        }

    # More replicas cannot create a time series long enough for a correlated
    # block bootstrap. First lengthen short streams; once these mix, add truly
    # independent trajectories to reduce the barrier variance.
    ess = np.asarray(pmf.get("effective_samples_per_stream", []), float)
    if (not supported or relative is None
            or not _correlated_stream_ess_sufficient(ess, pmf, len(centers))):
        return {**decision, "action": "extend_time", "reason": "correlated_sample_support",
                "growth_factor": MAX_GROWTH_FACTOR}
    ratios = []
    if relative is not None and np.isfinite(relative) and target > 0:
        ratios.append(relative / target)
    if barrier_relative is not None and np.isfinite(barrier_relative) and barrier_target > 0:
        ratios.append(barrier_relative / barrier_target)
    worst_ratio = max(ratios) if ratios else None
    return {**decision, "action": "add_replicas", "reason": "pmf_precision",
            "growth_factor": _bounded_growth_factor(worst_ratio, 1.0)}


def _advance(state, decision):
    state["round"] += 1
    if decision["action"] == "refine_windows":
        from .adaptive_umbrella import interpolate_stiffness

        state["generation"] += 1
        sampling = copy.deepcopy(state.pop("frozen_config"))
        old_centers = sampling["umbrella"]["centers_au"]
        springs = sampling["umbrella"]["stiffness_au"]
        sampling["umbrella"]["stiffness_au"] = interpolate_stiffness(
            old_centers, springs, [[x] for x in decision["centers"]], (None,),
        ).tolist()
        sampling["umbrella"]["centers_au"] = [[x] for x in decision["centers"]]
        sampling["adaptive_umbrella"] = copy.deepcopy(state["sampling_config"]["adaptive_umbrella"])
        sampling["seed"] = int(np.random.SeedSequence(
            [state["sampling_config"]["seed"], 947, state["generation"]]).generate_state(1)[0])
        sampling["sampling"].update(production_steps=state["production_steps"], replicas=state["replicas"])
        state["sampling_config"] = sampling
        state["sampling_directory"] = str(Path(state["sampling_directory"]).parents[0] /
                                           f"umbrella-generation-{state['generation']:03d}")
    elif decision["action"] == "extend_time":
        factor = float(np.clip(decision.get("growth_factor", MAX_GROWTH_FACTOR),
                               MIN_GROWTH_FACTOR, MAX_GROWTH_FACTOR))
        state["production_steps"] = max(
            state["production_steps"] + 1,
            int(np.ceil(state["production_steps"] * factor)),
        )
        decision["growth_factor"] = factor
    elif decision["action"] == "add_replicas":
        factor = float(np.clip(decision.get("growth_factor", MAX_GROWTH_FACTOR),
                               MIN_GROWTH_FACTOR, MAX_GROWTH_FACTOR))
        state["replicas"] = max(
            state["replicas"] + 1,
            int(np.ceil(state["replicas"] * factor)),
        )
        decision["growth_factor"] = factor


def _incomplete(pmf, config, output, options, reason, history, *,
                message=None, aus_failure_reason=None):
    result = _aggregate([], pmf, config, output, options)
    auto_meta = {"stage": "pmf", "reason": reason, "history": history}
    if message is not None:
        auto_meta["message"] = message
        warnings = list(result.get("warnings") or [])
        if message not in warnings:
            warnings.append(message)
        result["warnings"] = warnings
    if aus_failure_reason is not None:
        auto_meta["aus_failure_reason"] = aus_failure_reason
    result.update(status="auto_rate_incomplete", sampling_converged=False,
                  automatic_rate=auto_meta)
    write_report_json(Path(output) / "summary.json", result)
    return result


def extend_auto_rate_budget(output, max_rounds):
    """Extend an exhausted or paused automatic rate round budget without mutating input identity."""
    from ..core.validation import checked_integer

    target = checked_integer(max_rounds, "auto_max_rounds")
    path = _state_path(output)
    if not path.is_file():
        raise ValueError(f"No automatic rate state found in {output}")
    state = json.loads(path.read_text())
    if state.get("phase") == "complete":
        raise ValueError("Automatic rate run already converged; no budget extension is needed")
    history = state.get("history") or []
    result = state.get("result") or {}
    auto_meta = result.get("automatic_rate") or {}
    recross_meta = result.get("auto_recrossing") or {}
    reason = auto_meta.get("reason")
    plan_status, plan_failure = _aus_plan_status(output, state)
    if plan_status == "incomplete" or reason in ("aus_budget_exhausted", "stiffness_limit"):
        if plan_status == "adapting":
            # AUS was reopened in the same resume call via --adaptive-budget.
            state["phase"] = "pmf"
            state.pop("result", None)
        else:
            aus_reason, _ = _aus_failure_classification(
                "stiffness_limit" if reason == "stiffness_limit" else plan_failure
            )
            if aus_reason == "stiffness_limit":
                raise ValueError(
                    "Automatic rate halted at the AUS stiffness limit (stiffness_limit) "
                    "before production started; --auto-max-rounds has no effect. "
                    "Inspect adaptive-plan.json and adjust initial stiffness, umbrella spacing, "
                    "or the reaction coordinate in a fresh output directory."
                )
            raise ValueError(
                "Automatic rate halted in the AUS pilot stage (aus_budget_exhausted) "
                "before production started; --auto-max-rounds only extends PMF/recrossing rounds. "
                "Use --adaptive-max-rounds, --adaptive-max-windows, or --adaptive-max-pilot-steps instead."
            )
    current_max = max(
        int(state.get("max_rounds_override", 0)),
        int(state.get("round", 0)) + 1 if history else 0,
        int(recross_meta.get("rounds", 0)),
    )
    if target <= current_max:
        raise ValueError(
            f"auto_max_rounds ({target}) must exceed the current round budget ({current_max})"
        )
    if state.get("phase") == "incomplete" and reason == "pmf_budget_exhausted":
        if not history:
            raise ValueError("Automatic rate PMF state has no saved decision to advance from")
        last_decision = copy.deepcopy(history[-1].get("decision") or {})
        if last_decision.get("action") not in ("refine_windows", "extend_time", "add_replicas"):
            raise ValueError(
                f"Cannot extend PMF round budget after terminal action {last_decision.get('action')!r}"
            )
        _advance(state, last_decision)
        state["phase"] = "pmf"
        state.pop("result", None)
    elif state.get("phase") == "incomplete" and result.get("status") == "auto_rate_budget_exhausted":
        state["phase"] = "recrossing"
        state.pop("result", None)
    elif state.get("phase") == "incomplete":
        raise ValueError(
            f"Automatic rate stopped with non-budget reason {reason or result.get('status')!r}; "
            "resolve the underlying sampling issue instead of raising max_rounds"
        )
    state["max_rounds_override"] = target
    write_report_json(path, state)
    return state


def run_auto_rate(config, system, output, executor=None):
    with stage_executor(config.get("parallel", {}), executor) as stages:
        return _run_auto_rate(config, system, output, stages, executor)


def _run_auto_rate(config, system, output, executor, analysis_executor):
    from . import validate_bond_constraint_workflow
    from .auto_recrossing import run_auto_recrossing
    from .rate_subspace import finish_rate
    from .sampling import validate_andersen_schedule

    config = copy.deepcopy(config)
    validate_bond_constraint_workflow(system, "rate")
    validate_andersen_schedule(config, "rate")
    if any(system.pbc) or system.fixed_atoms:
        raise ValueError("automatic gas-phase rate does not support periodic/fixed-atom systems")
    config, system, prep_fp, prep_sha = root_call(_prepare_auto_rate, config, system, str(output))
    options = _recrossing_options(config)
    controls = config["rate"]["auto"]
    sampling = rate_pmf_stage(config, system) or config
    if config.get("output", {}).get("centroid_path"):
        sampling = copy.deepcopy(sampling)
        sampling.setdefault("output", {})["centroid_path"] = True
    state = root_call(
        _open_state, config, system, sampling, str(output),
        preparation_fingerprint=prep_fp, preparation_sha256=prep_sha,
    )
    if state.get("result") is not None:
        auto_reason = (state["result"].get("automatic_rate") or {}).get("reason")
        if (state.get("phase") == "incomplete"
                and auto_reason in ("aus_budget_exhausted", "stiffness_limit")):
            plan_status, _ = root_call(_aus_plan_status, str(output), state)
            if plan_status == "adapting":
                state["phase"] = "pmf"
                state.pop("result", None)
                root_call(write_report_json, _state_path(output), state)
            else:
                return state["result"]
        else:
            return state["result"]
    effective_max_rounds = int(state.get("max_rounds_override", controls["max_rounds"]))

    while True:
        if "frozen_config" not in state:
            try:
                sampled = sample_umbrellas(
                    state["sampling_config"], system,
                    state["sampling_directory"], executor=executor,
                    _floor_production_to_pilot=True,
                )
            except RuntimeError:
                def aus_incomplete():
                    path = Path(state["sampling_directory"]) / "adaptive-plan.json"
                    if not path.exists():
                        return False, None
                    plan_data = json.loads(path.read_text())
                    if plan_data.get("status") != "incomplete":
                        return False, None
                    return True, plan_data.get("failure_reason")
                is_incomplete, failure_reason = root_call(aus_incomplete)
                if not is_incomplete:
                    raise
                reason, warning = _aus_failure_classification(failure_reason)
                pmf = {
                    "ready": False,
                    "status": "adaptation_incomplete",
                    "failure_reason": failure_reason,
                    "warnings": [warning],
                }
                result = root_call(
                    _incomplete, pmf, config, str(output), options,
                    reason, state["history"],
                    message=warning, aus_failure_reason=failure_reason,
                )
                state.update(phase="incomplete", result=result)
                root_call(write_report_json, _state_path(output), state)
                return result
            state["frozen_config"] = sampled["sampling_config"]
            frozen_steps = sampled["sampling_config"].get("sampling", {}).get("production_steps")
            if isinstance(frozen_steps, (int, np.integer)) and int(frozen_steps) > state["production_steps"]:
                state["production_steps"] = int(frozen_steps)
            root_call(write_report_json, _state_path(output), state)
        else:
            hook = root_call(_production_hook, state, system)
            sampled = sample_umbrellas(
                state["frozen_config"], system, state["sampling_directory"], executor=executor,
                production_steps=state["production_steps"], replicas=state["replicas"],
                _postprocess=hook,
            )
        pmf, parent_tasks = root_call(_pmf_and_parent_tasks, sampled, config, system,
                                     str(output), options, analysis_executor)
        decision = root_call(_pmf_decision, pmf, state, config)
        record = {"round": state["round"], "generation": state["generation"],
                  "production_steps": state["production_steps"], "replicas": state["replicas"],
                  "sampling_directory": state["sampling_directory"], "decision": decision, "pmf": pmf}
        # Replacing the current record after an interruption is deterministic;
        # past budgets are never replayed against longer checkpoints.
        state["history"] = state["history"][:state["round"]] + [record]
        root_call(write_report_json, Path(output) / "auto-rate" / "pmf" /
                  f"round-{state['round']:03d}.json", record)
        if decision["action"] == "recrossing":
            state["phase"] = "recrossing"
            root_call(write_report_json, _state_path(output), state)
            result = run_auto_recrossing(
                config, system, output, pmf, parent_tasks,
                target_relative_error=controls["target_relative_error"],
                max_rounds=effective_max_rounds, executor=executor,
            )
            result.setdefault("automatic_rate", {})["pmf_history"] = state["history"]
            # Optional subspace analysis reads this source summary and binds
            # its identity. Publish it first and keep it immutable afterwards.
            root_call(write_report_json, Path(output) / "summary.json", result)
            result = root_call(finish_rate, config, str(output), result)
            state.update(phase="complete" if result.get("sampling_converged") else "incomplete", result=result)
            root_call(write_report_json, _state_path(output), state)
            return result
        if decision["action"] == "stop" or state["round"] + 1 >= effective_max_rounds:
            reason = decision.get("reason") if decision["action"] == "stop" else "pmf_budget_exhausted"
            message = decision.get("message") if decision["action"] == "stop" else None
            result = root_call(
                _incomplete, pmf, config, str(output), options, reason, state["history"],
                message=message,
            )
            state.update(phase="incomplete", result=result)
            root_call(write_report_json, _state_path(output), state)
            return result
        _advance(state, decision)
        root_call(write_report_json, _state_path(output), state)
