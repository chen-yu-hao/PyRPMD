"""Chunked propagation with native fast paths and faithful Python fallbacks.

Only explicitly recognized, unmodified built-in CV/bias classes are lowered.
Arbitrary Python PES/CV/observables retain their Python execution path. Runtime
PES failures NEVER trigger a retry via another backend. Each completed step,
including its requested observations, is transactional.
"""
from dataclasses import dataclass
import copy
import json
import numbers
import pickle
import sys
from types import SimpleNamespace
import numpy as np

from ..core.errors import NativeUnavailableError, NotNative, PyRPMDError
from ..core.validation import checked_integer
from ..cv.bias import CompositeBias, GridMetadynamicsBias, MetadynamicsBias
from ..cv.lowering import (
    bias_descriptors as _lower_bias_descriptors,
    cv_descriptor as _lower_cv_descriptor,
    cv_descriptors,
)
from ..potentials.native import resolve_native_binding
from ..potentials.native import descriptor_binding


@dataclass
class BlockResult:
    requested: int
    completed: int
    backend: str
    fallback_reason: str | None
    steps: np.ndarray
    times: np.ndarray
    energies: np.ndarray
    centroids: np.ndarray
    centroid_momenta: np.ndarray
    values: np.ndarray
    q: np.ndarray | None
    p: np.ndarray | None
    error: str | None = None
    outcome: dict | None = None
    previous_q: np.ndarray | None = None
    previous_p: np.ndarray | None = None
    previous_step: int | None = None
    previous_time: float | None = None
    diagnostics: dict[str, np.ndarray] | None = None
    # Total ring energy of every completed step (not only observed ones),
    # when requested with record_step_energies=True.
    step_energies: np.ndarray | None = None
    # Number of pre-drawn momentum refreshes that were committed.
    refreshes_completed: int = 0

    @property
    def success(self):
        return self.error is None and (
            self.completed == self.requested
            or self.outcome is not None and (
                self.outcome["resolved"] is not None or self.outcome.get("pending_check", False)
            )
        )


def _picklable_result(result):
    """Preserve BlockResult directly; fall back cleanly for unpicklable stubs."""
    if result is None or isinstance(result, BlockResult):
        return result
    try:
        pickle.dumps(result)
    except Exception:
        return SimpleNamespace(
            backend=getattr(result, "backend", None),
            completed=getattr(result, "completed", None),
            requested=getattr(result, "requested", None),
            error=getattr(result, "error", None),
        )
    return result


class PropagationError(PyRPMDError, RuntimeError):
    def __init__(self, result, message=None):
        if isinstance(result, str):
            self.result = None
            text = result if message is None else str(message)
        else:
            self.result = result
            if message is None:
                text = (
                    f"{result.backend} propagation failed after "
                    f"{result.completed}/{result.requested} steps: {result.error}"
                )
            else:
                text = str(message)
        super().__init__(text)

    def __reduce__(self):
        extra = {k: v for k, v in self.__dict__.items() if k != "result"}
        if self.result is None:
            args = (str(self),)
        else:
            args = (_picklable_result(self.result), str(self))
        if extra:
            return (type(self), args, extra)
        return (type(self), args)


def cv_descriptor(cv, natoms, memo=None):
    """Lower one CV to a ``Coordinate<false>`` dict, raising ``NotNative`` if non-native."""
    return _lower_cv_descriptor(cv, natoms, memo)


def bias_descriptors(bias, dynamics, memo=None):
    """Lower a Bias or CompositeBias for ``dynamics`` into Coordinate<false>/Bias<false> dicts."""
    history_api = getattr(getattr(dynamics.integrator, "_native", None), "NATIVE_HISTORY_BIAS_API", 0)
    return _lower_bias_descriptors(
        bias,
        len(dynamics.masses),
        dynamics.masses,
        dynamics.beta,
        memo=memo,
        history_api=history_api,
    )


def _check_bias_snapshot(bias, descriptors):
    """Reject a history bias that changed while its native block was running."""
    if bias is None:
        if descriptors:
            raise RuntimeError("native bias snapshot has no corresponding bias")
        return
    index = 0

    def visit(current):
        nonlocal index
        if type(current) is CompositeBias:
            for part in current.biases:
                visit(part)
            return
        if index >= len(descriptors):
            raise RuntimeError("native bias snapshot is incomplete")
        descriptor = descriptors[index]
        index += 1
        if type(current) in (MetadynamicsBias, GridMetadynamicsBias):
            if descriptor.get("hill_count") != current.hill_count:
                raise RuntimeError("native bias snapshot expired during block")
            if type(current) is GridMetadynamicsBias:
                current_metadata = json.dumps(current.grid_state()["metadata"],
                                              sort_keys=True, separators=(",", ":"),
                                              allow_nan=False)
                if descriptor.get("grid_metadata") != current_metadata:
                    raise RuntimeError("native grid bias snapshot expired during block")

    visit(bias)
    if index != len(descriptors):
        raise RuntimeError("native bias snapshot has extra descriptors")


def _native_plan(dynamics, bias, cv, constraint, fragment_data, tolerance, record_energy, clock):
    from .plan import _check_dynamics_methods, fixed_descriptor
    _check_dynamics_methods(dynamics)
    if not dynamics.native or not hasattr(dynamics.integrator._native, "advance"):
        raise NotNative(dynamics.integrator.native_fallback_reason or "compiled fused kernel is not available")
    factory = getattr(dynamics.potential, "native_binding", None)
    binding = resolve_native_binding(dynamics.potential, len(dynamics.masses)) if callable(factory) else None
    if binding is None:
        raise NotNative(f"PES {type(dynamics.potential).__name__} has no native binding")
    binding = descriptor_binding(binding)
    if binding.natoms != len(dynamics.masses):
        raise ValueError("invalid native binding or atom count")
    native_constraint = None if constraint is None else cv_descriptor(constraint, len(dynamics.masses))
    if constraint is not None and (getattr(constraint, "estimator", "centroid") != "centroid" or bias is not None or fragment_data):
        raise NotNative("combined constraints/biases require the Python path")
    fragments = []
    for indices, masses, _total, reference in fragment_data:
        weights = np.zeros(len(dynamics.masses));weights[indices] = masses
        fragments.append({"weights": weights.tolist(), "reference": reference.tolist()})
    memo = {}
    return binding, {"beta": dynamics.beta, "time": clock, "cvs": cv_descriptors(cv, len(dynamics.masses), memo),
                     "biases": bias_descriptors(bias, dynamics, memo), "constraint": native_constraint,
                     "constraint_tolerance": tolerance, "fragments": fragments, "record_energy": record_energy,
                     **fixed_descriptor(dynamics)}


def native_outcome_supported(dynamics):
    """Whether plain blocks can evaluate the versioned outcome descriptors.

    The module marker also rejects an older installed extension, whose advance
    entry point would otherwise silently ignore new descriptor fields.
    """
    if getattr(dynamics, "loop_backend", "auto") == "python":
        return False
    native = getattr(dynamics.integrator, "_native", None)
    if getattr(native, "DRPMD_OUTCOMES_API", 0) < 1:
        return False
    try:
        _native_plan(dynamics, None, None, None, (), 1e-10, True, 0.0)
    except (NotNative, NativeUnavailableError):
        return False
    return True


def _refresh_inputs(refresh, steps, dynamics=None, *, projection=None):
    """Normalize a RefreshPlan or a low-level refresh mapping."""
    if refresh is None:
        return None, None, None
    plan = refresh if hasattr(refresh, "as_options") else None
    if plan is not None:
        if not hasattr(plan, "commit") or not hasattr(plan, "steps"):
            raise TypeError("refresh plan must provide steps, as_options and commit")
        if steps > int(plan.steps):
            steps = int(plan.steps)
        selected = plan.projection if projection is None else projection
        options = plan.as_options(selected)
    elif isinstance(refresh, dict):
        options = dict(refresh)
        if projection is not None:
            options["projection"] = projection
    else:
        raise TypeError("refresh must be a RefreshPlan or mapping")
    selected = options.get("projection", "none")
    if selected not in ("none", "centroid_constraint", "fragments"):
        raise ValueError("refresh projection must be none, centroid_constraint or fragments")
    raw_offsets = np.asarray(options.get("offsets"))
    raw_momenta = np.asarray(options.get("momenta"))
    if raw_offsets.dtype != np.dtype(np.int64) or raw_momenta.dtype != np.dtype(np.float64):
        raise ValueError("refresh offsets must be int64 and momenta must be float64")
    offsets = raw_offsets
    momenta = raw_momenta
    expected_shape = None if dynamics is None else tuple(dynamics.integrator.shape)
    if (offsets.ndim != 1 or momenta.ndim != 4 or momenta.shape[0] != offsets.size
            or (expected_shape is not None and tuple(momenta.shape[1:]) != expected_shape)):
        raise ValueError("refresh requires offsets [R] and momenta [R,P,N,3]")
    if offsets.size and (np.any(offsets < 0) or np.any(offsets[1:] <= offsets[:-1])
                         or int(offsets[-1]) >= steps):
        raise ValueError("refresh offsets must be strictly increasing and lie in the block")
    if momenta.size and not np.isfinite(momenta).all():
        raise ValueError("refresh momenta must be finite")
    options["offsets"] = np.ascontiguousarray(offsets, dtype=np.int64)
    options["momenta"] = np.ascontiguousarray(momenta, dtype=np.float64)
    options["projection"] = selected
    return plan, options, steps


def _apply_python_refresh(dynamics, state, momentum, projection, constraint, fragment_data):
    """Apply one pre-drawn refresh using the historical Python projections."""
    if projection == "none":
        state.p[:] = momentum
    elif projection == "centroid_constraint":
        if constraint is None:
            raise ValueError("centroid_constraint refresh requires a constraint CV")
        state.p[:] = momentum
        project_centroid_momenta(state.p, state.q, constraint, dynamics.masses)
    elif projection == "fragments":
        if not fragment_data:
            raise ValueError("fragments refresh requires fragment_data")
        state.p[:] = momentum
        dynamics._project_fragments(state.q, state.p, fragment_data)
    dynamics._project_fixed(state.q, state.p)


def _outcome_options(outcome, state, steps):
    if not isinstance(outcome, dict) or not isinstance(outcome.get("descriptor"), dict):
        raise ValueError("outcome requires a classifier descriptor")
    descriptor = outcome["descriptor"]
    labels = descriptor.get("channel_labels")
    if (not isinstance(labels, (list, tuple))
            or any(not isinstance(label, str) or not label for label in labels)
            or len(set(labels)) != len(labels)):
        raise ValueError("outcome channel_labels must be unique nonempty strings")

    def integer(name, default, minimum):
        return checked_integer(
            outcome.get(name, default), f"outcome {name}", minimum,
            np.iinfo(np.int64).max,
            message="{name} must be an integer >= {minimum}",
        )

    start = integer("start_step", state.step, 0)
    if start > np.iinfo(np.int64).max - steps:
        raise ValueError("outcome step counter overflow")
    check = integer("check_interval", 10, 1)
    persistence = integer("persistence_steps", 3 * check, 0)
    candidate, since = outcome.get("candidate"), outcome.get("candidate_since")
    code = -1
    if candidate is not None:
        if not isinstance(candidate, (tuple, list)) or len(candidate) != 2:
            raise ValueError("outcome candidate must be a normalized (status, channel) pair")
        if candidate[0] == "nonreactive" and candidate[1] is None:
            code = 0
        elif candidate[0] == "product" and candidate[1] in labels:
            code = labels.index(candidate[1]) + 1
        else:
            raise ValueError("outcome candidate is not a declared channel")
        if (isinstance(since, (bool, np.bool_)) or not isinstance(since, numbers.Integral)
                or not 0 <= since <= start):
            raise ValueError("outcome candidate_since must lie in the completed prefix")
        since = int(since)
    elif since is not None:
        raise ValueError("outcome without a candidate must have candidate_since=None")
    return {"descriptor": descriptor, "start_step": start, "check_interval": check,
            "persistence_steps": persistence, "candidate_code": code,
            "candidate_since": -1 if since is None else since}


def _outcome_result(spec, metadata):
    def label(code):
        if code < 0:
            return None
        if code == 0:
            return ("nonreactive", None)
        return ("product", spec["descriptor"]["channel_labels"][code - 1])
    since = metadata.get("candidate_since", spec["candidate_since"])
    return {
        "candidate": label(metadata.get("candidate_code", spec["candidate_code"])),
        "candidate_since": None if since < 0 else since,
        "resolved": label(metadata.get("resolved_code", -1)),
        "checks": int(metadata.get("checks", 0)),
        "pending_check": bool(metadata.get("pending_check", False)),
    }


ENERGY_PARTS = ("potential", "centroid_kinetic", "internal_kinetic", "spring")


def _diagnostic_options(diagnostics, dynamics):
    if diagnostics is None:
        return {}
    if not isinstance(diagnostics, dict) or set(diagnostics) - {"energy_parts", "ring_radii"}:
        raise ValueError("diagnostics must contain only energy_parts and ring_radii flags")
    if any(not isinstance(value, (bool, np.bool_)) for value in diagnostics.values()):
        raise ValueError("diagnostic flags must be boolean")
    selected = {name: True for name, value in diagnostics.items() if value}
    if selected.get("energy_parts"):
        dyn_methods = getattr(type(dynamics), "_BLOCK_DYNAMICS_METHODS", None)
        # Reuse the ordinary energy evaluation without bypassing user-defined
        # energy semantics or silently assigning an energy offset to the PES.
        if dyn_methods is None or getattr(dynamics.energy, "__func__", None) is not dyn_methods["energy"]:
            raise ValueError("energy_parts diagnostics require the original Dynamics.energy method")
    return selected


def _nuclear_energy_terms(dynamics, state):
    q, p = state.q, state.p
    masses = dynamics.masses[None, :, None]
    beads = dynamics.nbeads
    kinetic = float(np.sum(p * p / (2 * masses)))
    if beads == 1:
        # One bead: q - roll(q) and p - mean(p) are exactly zero, and the
        # centroid kinetic energy is the same reduction as the total one.
        return kinetic, 0.0, kinetic, 0.0
    dq = q - np.roll(q, -1, axis=0)
    spring = float(0.5 * (beads / dynamics.beta) ** 2 * np.sum(masses * dq * dq))
    center = p.mean(axis=0, keepdims=True)
    centroid = float(np.sum(center * center / (2 * masses)))
    internal = float(np.sum((p - center) ** 2 / (2 * masses))) / beads
    return kinetic, spring, centroid, internal


def _ring_radii(q, center=None):
    if len(q) == 1:
        return np.zeros(q.shape[1])
    centered = q - (q.mean(axis=0) if center is None else center)
    radii = np.sqrt(np.mean(np.sum(centered * centered, axis=2), axis=0))
    if not np.isfinite(radii).all():
        raise FloatingPointError("nonfinite ring radius diagnostics")
    return radii


# Built-in biases whose energy_force is a pure function of q while a block
# runs (history/centre changes are explicit events between blocks). Keyed by
# the defining module and qualname, so checking never imports optional modules.
_PURE_BIASES = {
    "pyrpmd.cv.bias": {"UmbrellaBias", "FluxMetricBias", "CompositeBias", "WallBias",
                       "MetadynamicsBias", "GridMetadynamicsBias"},
    "pyrpmd.sampling.steered": {"SteeredBias"},
    "pyrpmd.sampling.opes": {"OPESBias", "OPESExploreBias"},
    "pyrpmd.sampling.ves": {"VESBias"},
    "pyrpmd.sampling.abf": {"ABFBias"},
    "pyrpmd.workflows.tempering": {"_ScaledBias"},
}


def _pure_bias(bias):
    """Whether repeated energy_force calls at one q may share one result.

    Only exact, unpatched built-in classes qualify; wrappers qualify when
    every wrapped bias does. Their CVs are evaluated as the same pure
    mathematics. User-defined biases keep the reference call schedule.
    """
    kind = type(bias)
    method = getattr(kind, "energy_force", None)
    if (kind.__qualname__ not in _PURE_BIASES.get(kind.__module__, ())
            or "energy_force" in getattr(bias, "__dict__", {})
            or getattr(method, "__module__", None) not in _PURE_BIASES
            or getattr(method, "__qualname__", "").rpartition(".")[::2]
            not in {(name, "energy_force") for name in _PURE_BIASES[method.__module__]}):
        return False
    if kind.__qualname__ == "CompositeBias":
        return all(_pure_bias(part) for part in bias.biases)
    if kind.__qualname__ == "_ScaledBias":
        return _pure_bias(bias.bias)
    return True


def _fast_python_step_supported(dynamics, bias, constraint, fragment_data, composed):
    """Whether a plain step may reuse its endpoint PES/bias result in this block.

    Only the unmodified Dynamics/CayleyIntegrator mathematics without
    constraint, fragment projection or configured operators qualifies, with
    no bias or a pure built-in bias; it then performs exactly the same kicks,
    free step and projections as Dynamics._propagate. A provider declaring
    itself stateful keeps the reference evaluation schedule, since repeated
    calls may differ.
    """
    if composed or constraint is not None or fragment_data:
        return False
    if bias is not None and not _pure_bias(bias):
        return False
    from .plan import BLOCK_INTEGRATOR_METHODS, CayleyIntegrator, original_methods
    dyn_cls = getattr(type(dynamics), "_IS_STANDARD_DYNAMICS_CLS", None)
    dyn_methods = getattr(type(dynamics), "_BLOCK_DYNAMICS_METHODS", None)
    if (dyn_cls is None or type(dynamics) is not dyn_cls or dynamics.bond_constraints
            or type(dynamics.integrator) is not CayleyIntegrator
            or not original_methods(dynamics, dyn_methods)
            or not original_methods(dynamics.integrator, BLOCK_INTEGRATOR_METHODS)):
        return False
    return _stateless_provider(dynamics)


def _stateless_provider(dynamics):
    """Whether repeated PES calls at identical coordinates are interchangeable."""
    metadata = getattr(dynamics.potential, "metadata", None)
    metadata = metadata if isinstance(metadata, dict) else {}
    capabilities = metadata.get("capabilities", {})
    capabilities = capabilities if isinstance(capabilities, dict) else {}
    return not any(source.get(key) is True for source in (metadata, capabilities)
                   for key in ("stateful", "history_dependent", "time_dependent"))


def _endpoint_force(dynamics, q, force, bias=None):
    """Write the biased physical force into a block-owned buffer.

    Same arithmetic as Dynamics._force. Returns (sum of PES energies, bias
    energy), the bias energy being None without a bias.
    """
    from ..potentials.base import evaluate_checked
    result = evaluate_checked(dynamics.potential, q)
    np.copyto(force, result.forces)
    bias_energy = None
    if bias is not None:
        bias_energy, extra = bias.energy_force(q)
        if np.shape(extra) != q.shape or not np.isfinite(extra).all():
            raise ValueError("bias returned invalid forces")
        force += extra
        bias_energy = float(bias_energy)
    if dynamics.fixed_atoms:
        force[:, dynamics._fixed_indices, :] = 0.0
    return float(np.sum(result.energy)), bias_energy


def centroid_surface_normal(surface, q, masses):
    value, g = surface.centroid_value_gradient(np.mean(q, axis=0))
    metric = float(np.sum(g * g / np.asarray(masses)[:, None]))
    if not np.isfinite(metric) or metric <= 1e-28:
        raise ValueError("singular constrained dividing surface")
    return value, g, metric


def project_centroid_momenta(p, q, surface, masses):
    """Gaussian conditional momentum projection onto the centroid tangent."""
    _, g, z = centroid_surface_normal(surface, q, masses)
    velocity = float(np.sum(g * np.mean(p, axis=0) / np.asarray(masses)[:, None]))
    p -= velocity / z * g[None]
    return p


def centroid_constrained_step(dynamics, state, surface, tolerance=1e-10, max_iterations=50):
    """Symmetric centroid Cayley-RATTLE, transactional on PES/constraint failure."""
    if getattr(dynamics, "_stochastic_propagation", False):
        raise ValueError("constrained_step requires deterministic dynamics; a constrained electronic bath is not implemented")
    dynamics._check_parameters()
    dynamics.integrator._check(state.q, state.p)
    dynamics._check_fixed(state.q, state.p)
    q = state.q.copy()
    p = state.p.copy()
    m = dynamics.masses[:, None]
    dt = dynamics.dt
    initial, g0, _ = centroid_surface_normal(surface, q, dynamics.masses)
    if dynamics.fixed_atoms and np.any(g0[list(dynamics.fixed_atoms)] != 0):
        raise ValueError("constrained surface gradients must exclude fixed atoms")
    if abs(initial) > max(1e-8, 10 * tolerance):
        raise ValueError("parent state is not on the dividing surface")
    dynamics.integrator.kick(p, dynamics._force(q), 0.5 * dt)
    dynamics.integrator.free_step(q, p)
    dynamics._project_fixed(q, p)
    free = q.copy()
    direction = g0 / m
    lam = 0.0
    for _ in range(max_iterations):
        value, g, _ = centroid_surface_normal(surface, q, dynamics.masses)
        if dynamics.fixed_atoms and np.any(g[list(dynamics.fixed_atoms)] != 0):
            raise ValueError("constrained surface gradients must exclude fixed atoms")
        if abs(value) < tolerance:
            break
        derivative = float(np.sum(g * direction))
        if abs(derivative) < 1e-25:
            raise RuntimeError("RATTLE old/new normals became orthogonal")
        lam -= value / derivative
        q[:] = free + lam * direction[None]
    else:
        raise RuntimeError(
            "Cayley-RATTLE constraint failed to converge; reduce timestep"
        )
    p += lam / dt * g0[None]
    dynamics.integrator.kick(p, dynamics._force(q), 0.5 * dt)
    project_centroid_momenta(p, q, surface, dynamics.masses)
    dynamics._project_fixed(q, p)
    if not np.isfinite(q).all() or not np.isfinite(p).all():
        raise FloatingPointError("nonfinite parent state")
    state.q[:] = q
    state.p[:] = p
    state.step += 1
    state.time += dt
    return state


def _fast_python_constrained_supported(dynamics, bias, constraint, fragment_data, composed):
    """Whether Python centroid RATTLE can reuse its endpoint PES force."""
    if composed or constraint is None or bias is not None or fragment_data:
        return False
    from .plan import BLOCK_INTEGRATOR_METHODS, CayleyIntegrator, original_methods
    rate_wf = sys.modules.get("pyrpmd.workflows.rate")
    rc = sys.modules.get("pyrpmd.workflows.rate_constraints")
    if rate_wf is not None and rc is not None:
        if (getattr(rate_wf, "constrained_step", None) is not getattr(rc, "constrained_step", None)
                or getattr(getattr(rc, "constrained_step", None), "__module__", None) != "pyrpmd.workflows.rate_constraints"):
            return False
    dyn_cls = getattr(type(dynamics), "_IS_STANDARD_DYNAMICS_CLS", None)
    dyn_methods = getattr(type(dynamics), "_BLOCK_DYNAMICS_METHODS", None)
    if (dyn_cls is None or type(dynamics) is not dyn_cls or dynamics.bond_constraints
            or type(dynamics.integrator) is not CayleyIntegrator
            or not original_methods(dynamics, dyn_methods)
            or not original_methods(dynamics.integrator, BLOCK_INTEGRATOR_METHODS)):
        return False
    return _stateless_provider(dynamics)


def _fast_python_constrained_step(dynamics, state, surface, tolerance, force, force_valid, max_iterations=50):
    """Centroid Cayley-RATTLE on live arrays with FSAL force reuse; caller owns rollback."""
    from .plan import _state_clock
    step, time = _state_clock(state.step, state.time)
    next_time = time + dynamics.dt
    if not np.isfinite(next_time):
        raise FloatingPointError("nonfinite integration clock")
    q, p = state.q, state.p
    m = dynamics.masses[:, None]
    dt = dynamics.dt
    integrator = dynamics.integrator
    initial, g0, _ = centroid_surface_normal(surface, q, dynamics.masses)
    if dynamics.fixed_atoms and np.any(g0[list(dynamics.fixed_atoms)] != 0):
        raise ValueError("constrained surface gradients must exclude fixed atoms")
    if abs(initial) > max(1e-8, 10 * tolerance):
        raise ValueError("parent state is not on the dividing surface")
    if not force_valid:
        _endpoint_force(dynamics, q, force, None)
    integrator.kick(p, force, 0.5 * dt)
    integrator.free_step(q, p)
    dynamics._project_fixed(q, p)
    free = q.copy()
    direction = g0 / m
    lam = 0.0
    for _ in range(max_iterations):
        value, g, _ = centroid_surface_normal(surface, q, dynamics.masses)
        if dynamics.fixed_atoms and np.any(g[list(dynamics.fixed_atoms)] != 0):
            raise ValueError("constrained surface gradients must exclude fixed atoms")
        if abs(value) < tolerance:
            break
        derivative = float(np.sum(g * direction))
        if abs(derivative) < 1e-25:
            raise RuntimeError("RATTLE old/new normals became orthogonal")
        lam -= value / derivative
        q[:] = free + lam * direction[None]
    else:
        raise RuntimeError(
            "Cayley-RATTLE constraint failed to converge; reduce timestep"
        )
    p += lam / dt * g0[None]
    energies = _endpoint_force(dynamics, q, force, None)
    integrator.kick(p, force, 0.5 * dt)
    project_centroid_momenta(p, q, surface, dynamics.masses)
    dynamics._project_fixed(q, p)
    if not np.isfinite(q).all() or not np.isfinite(p).all():
        raise FloatingPointError("nonfinite parent state")
    state.step, state.time = step + 1, next_time
    return energies


def _fast_python_step(dynamics, state, force, force_valid, bias=None):
    """Dynamics._propagate on the live arrays; the caller owns the rollback.

    Returns (summed PES energy, bias energy) at the new coordinates.
    ``force`` holds the endpoint force afterwards, so a following step of the
    same block may start from it.
    """
    from .plan import _state_clock
    step, time = _state_clock(state.step, state.time)
    next_time = time + dynamics.dt
    if not np.isfinite(next_time):
        raise FloatingPointError("nonfinite integration clock")
    q, p = state.q, state.p
    integrator = dynamics.integrator
    h = 0.5 * dynamics.dt
    if not force_valid:
        _endpoint_force(dynamics, q, force, bias)
    integrator.kick(p, force, h)
    dynamics._project_fixed(q, p)
    integrator.free_step(q, p)
    dynamics._project_fixed(q, p)
    energies = _endpoint_force(dynamics, q, force, bias)
    integrator.kick(p, force, h)
    dynamics._project_fixed(q, p)
    if not np.isfinite(q).all() or not np.isfinite(p).all():
        raise FloatingPointError("nonfinite integration state")
    state.step, state.time = step + 1, next_time
    return energies


def _python_energy_parts(dynamics, state, bias):
    """The same PES call and total-energy convention as Dynamics.energy.

    Internal here means noncentroid *bead* momenta, not molecular vibrations.
    Bias energy belongs to the recorded total but not to these physical parts.
    """
    from ..potentials.base import evaluate_checked
    q = state.q
    return _energy_parts_from_potential(
        dynamics, state, bias, float(np.sum(evaluate_checked(dynamics.potential, q).energy)))


def _energy_parts_from_potential(dynamics, state, bias, potential, bias_energy=None):
    q = state.q
    beads = dynamics.nbeads
    kinetic, spring, centroid, internal = _nuclear_energy_terms(dynamics, state)
    parts = np.array([potential / beads, centroid, internal, spring / beads])
    energy = potential + kinetic + spring
    if bias is not None:
        energy += float(bias.energy_force(q)[0]) if bias_energy is None else bias_energy
    if not np.isfinite(parts).all() or not np.isfinite(energy):
        raise FloatingPointError("nonfinite nuclear energy diagnostics")
    return parts, energy


def state_diagnostics(dynamics, state, diagnostics, *, energy_per_bead=None):
    """Observe a single existing state using the block diagnostic conventions.

    Each selected value has no leading frame axis: energy_parts is shape (4,)
    and ring_radii is shape (natoms,). ``energy_per_bead``, when supplied, must
    be the *unbiased* H_P/P of this exact state. The potential component is then
    recovered by subtracting kinetic and spring energies, subject to floating
    point cancellation, without evaluating the PES. Otherwise energy_parts
    evaluates the PES once; ring_radii alone never evaluates it. This helper
    does not propagate, resample momenta, or mutate the state or RNG.
    """
    spec = _diagnostic_options(diagnostics, dynamics)
    dynamics._check_parameters()
    dynamics.integrator._check(state.q, state.p)
    dynamics._check_fixed(state.q, state.p)
    if energy_per_bead is not None and (
        isinstance(energy_per_bead, (bool, np.bool_))
        or not isinstance(energy_per_bead, numbers.Real)
        or not np.isfinite(energy_per_bead)
    ):
        raise ValueError("energy_per_bead must be a finite unbiased H_P/P")
    result = {}
    if spec.get("energy_parts"):
        if energy_per_bead is None:
            parts, _ = _python_energy_parts(dynamics, state, None)
        else:
            kinetic, spring, centroid, internal = _nuclear_energy_terms(dynamics, state)
            beads = dynamics.nbeads
            parts = np.array([float(energy_per_bead) - kinetic / beads - spring / beads,
                              centroid, internal, spring / beads])
            if not np.isfinite(parts).all():
                raise FloatingPointError("nonfinite nuclear energy diagnostics")
        result["energy_parts"] = parts
    if spec.get("ring_radii"):
        result["ring_radii"] = _ring_radii(state.q)
    return result


def _composed_native_prefix(dynamics, state, steps, mask, record_energy,
                            check_energy, diagnostics, backend, raise_on_error):
    """Use the persistent native operator executor with per-step transactions."""
    component = dynamics._composition
    operators = dynamics._operator_rollback_token()
    initial_step, initial_time = state.step, state.time
    try:
        engine = component._prepare_native(state, backend=backend)
        if engine is None:
            return None
        with np.errstate(over="ignore", invalid="ignore"):
            clocks = np.add.accumulate(np.r_[float(initial_time), np.full(steps, dynamics.dt)])[1:]
        invalid = np.flatnonzero(~np.isfinite(clocks))
        allowed = int(invalid[0]) if len(invalid) else steps
        native = engine.run_prefix(
            allowed, observe=mask[:allowed], record_energy=record_energy,
            check_energy=check_energy,
            energy_parts=bool(diagnostics.get("energy_parts")),
            ring_radii=bool(diagnostics.get("ring_radii")), _outer_transaction=True)
        completed = native["completed"]
        error = native["error"]
        if completed == allowed and allowed < steps and error is None:
            error = "FloatingPointError: nonfinite integration clock"
        accepted = engine._physical_state()
        component._native_state = accepted
        columns, samples = native["columns"], native["samples"]
        selected = mask[:completed].astype(bool)
        energies = samples[:, columns.index("ring_polymer_hamiltonian")]
        centroid_q = native["centroids"]
        centroid_p = native["centroid_momenta"]
        arrays = {}
        if diagnostics.get("energy_parts"):
            arrays["energy_parts"] = native["energy_parts"]
        if diagnostics.get("ring_radii"):
            arrays["ring_radii"] = np.sqrt(native["radii_gyration_squared"])
        used = "native" if native.get("python_step_callbacks", 0) == 0 else "python"
        reason = None if used == "native" else "native operators with Python PES callbacks"
        result = BlockResult(steps, completed, used, reason,
                             initial_step + 1 + np.flatnonzero(selected), clocks[:completed][selected],
                             energies if record_energy else np.full(int(selected.sum()), np.nan),
                             centroid_q, centroid_p,
                             np.empty((int(selected.sum()), 0)), None, None, error,
                             diagnostics=arrays or None)
    except BaseException:
        dynamics._restore_operator_rollback_token(operators)
        raise
    if completed:
        state.q[:], state.p[:] = accepted["q"], accepted["p"]
        state.step, state.time = initial_step + completed, float(clocks[completed-1])
        if dynamics._initial_cell is not None:
            dynamics.cell = accepted["cell"].copy()
    elif error:
        # An unsuccessful first step cannot select/seed a new bath.
        dynamics._restore_operator_rollback_token(operators)
    dynamics.last_step_backend = used
    dynamics.propagation_stats[used + "_steps"] += completed
    if reason:
        reasons = dynamics.propagation_stats["fallback_reasons"]
        reasons[reason] = reasons.get(reason, 0) + completed
    if error and raise_on_error:
        raise PropagationError(result)
    return result


@dataclass(frozen=True)
class BlockOptions:
    """Optional parameters for :func:`propagate_block`."""

    bias: object = None
    cv: object = None
    constraint: object = None
    constraint_tolerance: float = 1e-10
    fragment_data: tuple = ()
    observe: object = None
    record_energy: bool = True
    record_states: bool = False
    backend: str | None = None
    raise_on_error: bool = True
    outcome: dict | None = None
    record_previous: bool = False
    reuse_forces: bool | None = None
    check_energy: bool = False
    diagnostics: dict | None = None
    record_step_energies: bool = False
    refresh: object = None
    _force_cache: dict | None = None


def _build_block_mask(observe, steps, refresh_plan, requested_steps):
    if observe is None:
        return np.ones(steps, dtype=np.uint8)
    values = np.asarray(observe)
    if refresh_plan is not None and values.shape == (requested_steps,) and steps != requested_steps:
        values = values[:steps]
    if values.shape != (steps,) or values.dtype.kind not in "bui" or np.any((values != 0) & (values != 1)):
        raise ValueError("observe must be a boolean/binary mask with length steps")
    return np.array(values, dtype=np.uint8, order="C", copy=True)


def _select_block_backend(dynamics, steps, state, opts: BlockOptions, refresh_options, outcome_spec, composed):
    binding = options = reason = None
    if opts.backend != "python" and not composed:
        try:
            binding, options = _native_plan(
                dynamics, opts.bias, opts.cv, opts.constraint, opts.fragment_data,
                opts.constraint_tolerance, opts.record_energy, state.time,
            )
            native_mod = dynamics.integrator._native
            checks = (
                ((outcome_spec is not None or opts.record_previous), "DRPMD_OUTCOMES_API",
                 "installed native extension lacks outcome/rollback support; rebuild it"),
                (opts.check_energy, "BLOCK_ENERGY_CHECK_API",
                 "installed native extension lacks per-step energy checking; rebuild it"),
                (bool(opts.diagnostics), "BLOCK_DIAGNOSTICS_API",
                 "installed native extension lacks nuclear diagnostics; rebuild it"),
                (opts.record_step_energies, "BLOCK_STEP_ENERGIES_API",
                 "installed native extension lacks per-step energy records; rebuild it"),
                (refresh_options is not None, "MOMENTUM_REFRESH_API",
                 "installed native extension lacks momentum refresh support; rebuild it"),
            )
            for needed, attr, msg in checks:
                if needed and getattr(native_mod, attr, 0) < 1:
                    binding = None
                    raise NotNative(msg)
        except (NotNative, NativeUnavailableError) as exc:
            reason = str(exc)
            if opts.backend == "native":
                raise RuntimeError("native loop required but unsupported: " + reason) from exc
    selected = "native" if binding is not None else "python"
    if outcome_spec is not None and selected != "native":
        raise RuntimeError("native outcomes require a supported native loop: " + (reason or "Python backend selected"))
    return selected, binding, options, reason


def _execute_native_block(dynamics, state, mask, records, snapshots, diagnostic_arrays,
                          step_energies, previous_state, binding, options, opts: BlockOptions,
                          outcome_spec, refresh_plan, refresh_options):
    if opts._force_cache is not None:
        opts._force_cache.clear()
    options.update(outcome=outcome_spec, previous=previous_state, reuse_forces=bool(opts.reuse_forces))
    if opts.check_energy:
        options["check_energy"] = True
    if diagnostic_arrays:
        options["diagnostics"] = diagnostic_arrays
    if step_energies is not None:
        options["step_energies"] = step_energies
    if refresh_options is not None:
        options["refresh"] = refresh_options
    with binding.acquire() as descriptor, dynamics.integrator._lock:
        try:
            native_result = dynamics.integrator._native.advance(
                dynamics.integrator._context, descriptor, state.q, state.p, options, mask, records, snapshots)
        except BaseException:
            if refresh_plan is not None:
                refresh_plan.commit(0)
            raise
    _check_bias_snapshot(opts.bias, options["biases"])
    completed, written, clock, message = native_result[:4]
    metadata = native_result[4] if len(native_result) == 5 else {}
    refreshes_completed = int(metadata.get("refreshes_completed", 0)) if refresh_options is not None else 0
    if refresh_plan is not None:
        refresh_plan.commit(refreshes_completed)
    state.step += completed
    state.time = clock
    return completed, written, message or None, metadata, refreshes_completed, metadata.get("previous_time")


def _update_force_cache(force_cache, state, force, reuse, force_valid, error):
    if force_cache is None:
        return
    if reuse and force_valid and error is None:
        if force_cache.get("q") is None or force_cache["q"].shape != state.q.shape:
            force_cache["q"] = state.q.copy()
        else:
            np.copyto(force_cache["q"], state.q)
        if force_cache.get("force") is None or force_cache["force"].shape != force.shape:
            force_cache["force"] = force.copy()
        else:
            np.copyto(force_cache["force"], force)
        force_cache["valid"] = True
    else:
        force_cache.clear()


def _execute_python_block(dynamics, state, steps, mask, records, snapshots, diagnostic_arrays,
                          step_energies, previous_state, opts: BlockOptions,
                          diagnostic_spec, composed, dimension, refresh_plan, refresh_options):
    cache = {}
    fast = _fast_python_step_supported(dynamics, opts.bias, opts.constraint, opts.fragment_data, composed)
    fast_constrained = (not fast) and _fast_python_constrained_supported(
        dynamics, opts.bias, opts.constraint, opts.fragment_data, composed)
    reuse = (fast or fast_constrained) and bool(opts.reuse_forces)
    force = np.empty_like(state.q) if (fast or fast_constrained) else None
    force_valid = False
    if opts._force_cache is not None:
        fc = opts._force_cache
        if (reuse and fc.get("valid") and fc.get("q") is not None and fc.get("force") is not None
                and fc["q"].shape == state.q.shape and fc["force"].shape == state.q.shape
                and np.array_equal(fc["q"], state.q)):
            np.copyto(force, fc["force"])
            force_valid = True
        fc["valid"] = False
    completed = written = refresh_index = refreshes_completed = 0
    error = previous_time = None
    natoms = len(dynamics.masses)
    nd = natoms * 3
    backup_q = np.empty_like(state.q)
    backup_p = np.empty_like(state.p)
    backup_step = backup_time = None
    for i in range(steps):
        refreshed_this_step = False
        np.copyto(backup_q, state.q)
        np.copyto(backup_p, state.p)
        backup_step, backup_time = state.step, state.time
        operators = dynamics._operator_rollback_token() if composed else None
        previous_stats = copy.deepcopy(dynamics.propagation_stats) if composed else None
        try:
            if (refresh_options is not None and refresh_index < len(refresh_options["offsets"])
                    and int(refresh_options["offsets"][refresh_index]) == i):
                _apply_python_refresh(
                    dynamics, state, refresh_options["momenta"][refresh_index],
                    refresh_options["projection"], opts.constraint, opts.fragment_data)
                if refresh_options["projection"] == "fragments":
                    force_valid = False
                refreshed_this_step = True
            if opts.check_energy and i == 0:
                initial_energy = dynamics.energy(state, opts.bias)
                if not np.isfinite(initial_energy):
                    raise FloatingPointError("nonfinite total ring energy")
            potential = bias_energy = None
            if fast:
                potential, bias_energy = _fast_python_step(dynamics, state, force, force_valid, opts.bias)
                force_valid = reuse
            elif fast_constrained:
                potential, bias_energy = _fast_python_constrained_step(
                    dynamics, state, opts.constraint, opts.constraint_tolerance, force, force_valid)
                force_valid = reuse
            elif composed:
                dynamics._composition.step(state, opts.bias, opts.fragment_data, cache=cache, backend=opts.backend)
            elif opts.constraint is not None:
                rate_wf = sys.modules.get("pyrpmd.workflows.rate")
                if rate_wf is not None and hasattr(rate_wf, "constrained_step"):
                    rate_wf.constrained_step(dynamics, state, opts.constraint, opts.constraint_tolerance)
                else:
                    centroid_constrained_step(dynamics, state, opts.constraint, opts.constraint_tolerance)
            elif opts.fragment_data:
                dynamics._propagate(state, opts.bias, opts.fragment_data)
            elif opts.bias is None:
                dynamics.step(state)
            else:
                dynamics.step(state, opts.bias)
            dynamics._check_fixed(state.q, state.p)
            energy = None
            if diagnostic_spec.get("energy_parts") and mask[i]:
                if potential is None:
                    parts, energy = _python_energy_parts(dynamics, state, opts.bias)
                else:
                    parts, energy = _energy_parts_from_potential(
                        dynamics, state, opts.bias, potential, bias_energy)
                diagnostic_arrays["energy_parts"][written] = parts
            elif opts.check_energy or step_energies is not None or (opts.record_energy and mask[i]):
                if potential is None:
                    energy = dynamics.energy(state, opts.bias)
                else:
                    kinetic, spring, _, _ = _nuclear_energy_terms(dynamics, state)
                    energy = potential + kinetic + spring
                    if bias_energy is not None:
                        energy += bias_energy
                if not np.isfinite(energy):
                    raise FloatingPointError("nonfinite total ring energy")
            if step_energies is not None:
                step_energies[i] = energy
            if mask[i]:
                row = records[written]
                row[0] = state.time
                if opts.record_energy:
                    row[1] = energy
                center = state.q[0] if dynamics.nbeads == 1 else state.q.mean(axis=0)
                row[2:2 + nd] = center.ravel()
                row[2 + nd:2 + 2 * nd] = (state.p[0] if dynamics.nbeads == 1 else state.p.mean(axis=0)).ravel()
                if diagnostic_spec.get("ring_radii"):
                    diagnostic_arrays["ring_radii"][written] = _ring_radii(
                        state.q, row[2:2 + nd].reshape(natoms, 3))
                if opts.cv is not None:
                    value = np.asarray(opts.cv.value(state.q), dtype=float)
                    if value.shape != (dimension,) or not np.isfinite(value).all():
                        raise ValueError("CV returned invalid observation")
                    row[2 + 2 * nd:] = value
                if snapshots is not None:
                    snapshots[written, 0] = state.q
                    snapshots[written, 1] = state.p
        except Exception as exc:
            force_valid = False
            if operators is not None:
                dynamics._restore_operator_rollback_token(operators)
                dynamics.propagation_stats = previous_stats
            state.q[:] = backup_q
            state.p[:] = backup_p
            state.step, state.time = backup_step, backup_time
            error = f"{type(exc).__name__}: {exc}"
            break
        completed += 1
        written += int(mask[i])
        if refreshed_this_step:
            refresh_index += 1
            refreshes_completed += 1
    _update_force_cache(opts._force_cache, state, force, reuse, force_valid, error)
    if refresh_plan is not None:
        refresh_plan.commit(refreshes_completed)
    if previous_state is not None and completed and error is None:
        previous_state[0] = backup_q
        previous_state[1] = backup_p
        previous_time = backup_time
    return completed, written, error, {}, refreshes_completed, previous_time


def propagate_block(dynamics, state, steps, *, options: BlockOptions | None = None, **kwargs):
    """Advance at most 4096 selected-integrator steps, observing in step order.

    ``observe`` is a length-steps boolean mask (default: all steps). A failure
    leaves q/p/clock at the last successfully completed step. Its requested
    observations are part of the same step transaction.
    ``PropagationError.result`` retains the valid prefix. Legacy and Python
    force caches are block-local. A composed native executor refreshes forces
    after q/p edits and requires its bound provider to remain immutable.
    """
    if options is not None:
        if kwargs:
            raise TypeError("pass either options=BlockOptions(...) or keyword options, not both")
        opts = options
    else:
        opts = BlockOptions(**kwargs)

    if getattr(dynamics, "_stochastic_propagation", False):
        raise ValueError("stochastic dynamics require step() or transactional propagate(), not propagate_block()")
    composed = getattr(dynamics, "plan", None) is not None and dynamics.plan.active
    if composed and opts.constraint is not None:
        raise ValueError("configured baths/force splitting with RATTLE require a projected constraint operator")
    if isinstance(steps, (bool, np.bool_)) or not isinstance(steps, (int, np.integer)) or not 0 <= steps <= 4096:
        raise ValueError("steps must be an integer in [0, 4096]")
    steps = int(steps)
    requested_steps = steps
    backend = opts.backend or getattr(dynamics, "loop_backend", "auto")
    if backend not in ("auto", "native", "python"):
        raise ValueError("loop backend must be auto, native or python")
    refresh_plan, refresh_options, planned_steps = _refresh_inputs(opts.refresh, steps, dynamics)
    if refresh_plan is not None and refresh_plan.start_step != state.step:
        raise ValueError("refresh plan start_step must match state.step")
    if planned_steps is not None:
        steps = int(planned_steps)
    if refresh_options is not None:
        projection = refresh_options["projection"]
        if projection == "centroid_constraint" and opts.constraint is None:
            raise ValueError("centroid_constraint refresh requires a constraint CV")
        if projection == "fragments" and not opts.fragment_data:
            raise ValueError("fragments refresh requires fragment_data")
        if composed:
            raise RuntimeError("momentum refresh is incompatible with composed operators")
        if opts.outcome is not None or opts.record_previous:
            raise RuntimeError("momentum refresh is incompatible with outcome/rollback descriptors")
    reuse_forces = _stateless_provider(dynamics) if opts.reuse_forces is None else opts.reuse_forces
    if not isinstance(opts.record_previous, (bool, np.bool_)) or not isinstance(reuse_forces, (bool, np.bool_)):
        raise ValueError("record_previous and reuse_forces must be boolean")
    if not isinstance(opts.check_energy, (bool, np.bool_)):
        raise ValueError("check_energy must be boolean")
    if not isinstance(opts.record_step_energies, (bool, np.bool_)):
        raise ValueError("record_step_energies must be boolean")
    opts = BlockOptions(
        bias=opts.bias, cv=opts.cv, constraint=opts.constraint,
        constraint_tolerance=opts.constraint_tolerance, fragment_data=opts.fragment_data,
        observe=opts.observe, record_energy=opts.record_energy, record_states=opts.record_states,
        backend=backend, raise_on_error=opts.raise_on_error, outcome=opts.outcome,
        record_previous=opts.record_previous, reuse_forces=bool(reuse_forces),
        check_energy=opts.check_energy, diagnostics=opts.diagnostics,
        record_step_energies=opts.record_step_energies, refresh=opts.refresh,
        _force_cache=opts._force_cache,
    )
    if opts.record_step_energies and composed:
        return _composed_with_step_energies(
            dynamics, state, steps, opts.observe, bias=opts.bias, cv=opts.cv, constraint=opts.constraint,
            constraint_tolerance=opts.constraint_tolerance, fragment_data=opts.fragment_data,
            record_energy=opts.record_energy, record_states=opts.record_states, backend=backend,
            raise_on_error=opts.raise_on_error, outcome=opts.outcome, record_previous=opts.record_previous,
            reuse_forces=opts.reuse_forces, check_energy=opts.check_energy, diagnostics=opts.diagnostics)
    diagnostic_spec = _diagnostic_options(opts.diagnostics, dynamics)
    outcome_spec = None if opts.outcome is None else _outcome_options(opts.outcome, state, steps)
    if not np.isfinite(opts.constraint_tolerance) or opts.constraint_tolerance <= 0:
        raise ValueError("constraint tolerance must be positive and finite")
    if opts.constraint is not None and (opts.bias is not None or opts.fragment_data):
        raise ValueError("constraint propagation cannot be combined with bias/fragment projections")
    dynamics._check_parameters()
    dynamics.integrator._check(state.q, state.p)
    dynamics._check_fixed(state.q, state.p)
    mask = _build_block_mask(opts.observe, steps, refresh_plan, requested_steps)
    count = int(mask.sum())
    natoms = len(dynamics.masses)
    nd = natoms * 3
    dimension = 0
    if opts.cv is not None:
        if (isinstance(opts.cv.dimension, (bool, np.bool_))
                or not isinstance(opts.cv.dimension, numbers.Integral) or opts.cv.dimension < 1):
            raise ValueError("observation dimension must be a positive integer")
        dimension = int(opts.cv.dimension)
    width = 2 + 2 * nd + dimension
    diagnostic_width = 4 * diagnostic_spec.get("energy_parts", False) + natoms * diagnostic_spec.get("ring_radii", False)
    memory = (count * (width + diagnostic_width + (2 * state.q.size if opts.record_states else 0))
              + (2 * state.q.size if opts.record_previous else 0)) * 8
    if memory > 256 * 1024 * 1024:
        raise ValueError("block observation buffers exceed 256 MiB; shorten the block")
    records = np.full((count, width), np.nan)
    snapshots = np.empty((count, 2, *state.q.shape)) if opts.record_states else None
    previous_state = np.empty((2, *state.q.shape)) if opts.record_previous else None
    diagnostic_arrays = {
        name: np.empty((count, 4 if name == "energy_parts" else natoms))
        for name in diagnostic_spec
    }
    start_step = state.step
    selected, binding, native_options, reason = _select_block_backend(
        dynamics, steps, state, opts, refresh_options, outcome_spec, composed
    )
    step_energies = np.full(steps, np.nan) if opts.record_step_energies else None
    if (composed and steps and opts.bias is None and opts.cv is None and opts.constraint is None
            and not opts.fragment_data and not opts.record_states and not opts.record_previous and opts.outcome is None):
        result = _composed_native_prefix(dynamics, state, steps, mask, opts.record_energy,
                                         opts.check_energy, diagnostic_spec, backend, opts.raise_on_error)
        if result is not None:
            return result
    if composed and steps and backend == "native":
        raise RuntimeError("native composed prefix does not support these observation/constraint callbacks; use auto/python")
    completed = written = refreshes_completed = 0
    error = previous_time = None
    metadata = {}
    if steps and selected == "native":
        completed, written, error, metadata, refreshes_completed, previous_time = _execute_native_block(
            dynamics, state, mask, records, snapshots, diagnostic_arrays,
            step_energies, previous_state, binding, native_options, opts,
            outcome_spec, refresh_plan, refresh_options,
        )
    elif steps:
        completed, written, error, metadata, refreshes_completed, previous_time = _execute_python_block(
            dynamics, state, steps, mask, records, snapshots, diagnostic_arrays,
            step_energies, previous_state, opts, diagnostic_spec, composed, dimension,
            refresh_plan, refresh_options,
        )
    records = records[:written]
    snapshots = None if snapshots is None else snapshots[:written]
    indices = np.flatnonzero(mask[:completed]) + start_step + 1
    result = BlockResult(
        steps, completed, selected, reason, indices, records[:, 0], records[:, 1],
        records[:, 2:2 + nd].reshape(-1, natoms, 3),
        records[:, 2 + nd:2 + 2 * nd].reshape(-1, natoms, 3), records[:, 2 + 2 * nd:],
        None if snapshots is None else snapshots[:, 0],
        None if snapshots is None else snapshots[:, 1], error,
        outcome=None if outcome_spec is None else _outcome_result(outcome_spec, metadata),
        diagnostics={name: values[:written] for name, values in diagnostic_arrays.items()}
        if diagnostic_arrays else None,
        step_energies=None if step_energies is None else step_energies[:completed],
        refreshes_completed=refreshes_completed,
    )
    if previous_time is not None:
        result.previous_q, result.previous_p = previous_state
        result.previous_step = start_step + completed - 1
        result.previous_time = previous_time
    stats = getattr(dynamics, "loop_stats", None)
    if stats is not None:
        stats[selected + "_steps"] += completed
        if reason:
            stats["fallback_reasons"][reason] = stats["fallback_reasons"].get(reason, 0) + completed
    if error and opts.raise_on_error:
        raise PropagationError(result)
    return result


def _composed_with_step_energies(dynamics, state, steps, observe, **options):
    raise_on_error = options.pop("raise_on_error")
    record_energy = options.pop("record_energy")
    if observe is None:
        keep = np.ones(steps, dtype=bool)
    else:
        keep = np.asarray(observe)
        if keep.shape != (steps,) or keep.dtype.kind not in "bui" or np.any((keep != 0) & (keep != 1)):
            raise ValueError("observe must be a boolean/binary mask with length steps")
        keep = keep.astype(bool)
    result = propagate_block(dynamics, state, steps, observe=None, record_energy=True,
                             raise_on_error=False, **options)
    selected = keep[:result.completed]
    result.step_energies = result.energies.copy()
    if not record_energy:
        result.energies = np.full(int(selected.sum()), np.nan)
    else:
        result.energies = result.energies[selected]
    for name in ("steps", "times", "centroids", "centroid_momenta", "values", "q", "p"):
        value = getattr(result, name)
        if value is not None:
            setattr(result, name, value[selected])
    if result.diagnostics:
        result.diagnostics = {name: value[selected] for name, value in result.diagnostics.items()}
    if result.error and raise_on_error:
        raise PropagationError(result)
    return result


def execution_options(config):
    from .plan import loop_options
    return loop_options(config)


def scientific_config(config):
    """Execution-only choices do not invalidate a physical checkpoint."""
    from ..core.provenance import scientific_config as shared_scientific_config
    return shared_scientific_config(config)


native_plan = _native_plan
stateless_provider = _stateless_provider
fast_python_step_supported = _fast_python_step_supported
endpoint_force = _endpoint_force
pure_bias = _pure_bias
