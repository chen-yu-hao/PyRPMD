"""One- to three-dimensional subspace Hamiltonians for RPMD defect correction.

A subspace model ``H_S = T_S + V_S`` is the object shared by the exact
quantum solver (:mod:`pyrpmd.analysis.subspace_quantum`) and the ring-polymer
solver (:mod:`pyrpmd.analysis.subspace_rpmd`).  The correction factor

    C_S = k_QM(H_S) / k_RPMD(H_S)

measures only the RPMD *method* error inside ``S`` because numerator and
denominator use the same Hamiltonian.  The full-dimensional RPMD rate keeps
the environment (zero-point energy, adiabatic following, recrossing) and is
multiplied by ``C_S``.

Coordinates are mass weighted (``s = sqrt(m) x``, atomic units, hbar = 1), so
every subspace axis of a projected model has unit mass.  Axis 0 is the
reaction coordinate; the dividing surface is ``s_0 = dividing_surface`` and
the product side is ``s_0 > dividing_surface``.

Three constructions are provided:

``model_from_function``
    The Hamiltonian already is one-, two- or three-dimensional.
``project_linear_subspace``
    A linear subspace of a larger system.  The complement is frozen,
    statically relaxed, or treated as a vibrationally adiabatic harmonic bath
    (relaxed energy plus the complement zero-point energy).
``project_path_subspace``
    A curved one-dimensional path (for example a ring-polymer mean path) with
    a normal-cut vibrationally adiabatic bath and arc-length coordinate.

The environment treatment fixes ``H_S``; it is not a claim about the full
system.  The research note's curvature-times-width diagnostic,
:func:`curvature_width_criterion`, indicates when a one-dimensional path
cannot carry the transverse quantum width and a further coordinate belongs in
``S``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence
import warnings

import numpy as np
from scipy.linalg import null_space
from scipy.special import logsumexp

MAX_DIMENSION = 3
_REACTANT_KINDS = ("asymptotic", "well")


def _axis(value: Any, name: str) -> np.ndarray:
    raw = np.asarray(value)
    if raw.ndim != 1 or raw.size < 8 or raw.dtype.kind not in "fiu" or not np.isfinite(raw).all():
        raise ValueError(f"{name} must be a finite one-dimensional grid with at least eight points")
    axis = np.array(raw, dtype=float, copy=True)
    step = np.diff(axis)
    if step[0] <= 0 or not np.allclose(step, step[0], rtol=1e-9, atol=0.0):
        raise ValueError(f"{name} must be strictly increasing and uniformly spaced")
    axis.flags.writeable = False
    return axis


def _positive_vector(value: Any, size: int, name: str) -> np.ndarray:
    raw = np.asarray(value, dtype=float)
    if raw.ndim == 0:
        raw = np.full(size, float(raw))
    if raw.shape != (size,) or not np.isfinite(raw).all() or np.any(raw <= 0):
        raise ValueError(f"{name} must be positive with one value per coordinate")
    out = raw.copy()
    out.flags.writeable = False
    return out


def _snake_indices(shape: Sequence[int]):
    """Boustrophedon order over a tensor grid; neighbours are adjacent points."""
    if len(shape) == 1:
        yield from ((i,) for i in range(shape[0]))
        return
    for i in range(shape[0]):
        inner = list(_snake_indices(shape[1:]))
        if i % 2:
            inner.reverse()
        for rest in inner:
            yield (i, *rest)


class GridPotential:
    """Tensor-product cubic spline of a gridded potential with gradients.

    Outside the grid the potential is continued as a constant along the
    exceeded axes (zero force there): flat in an asymptotic channel, and no
    polynomial blow-up for trajectories that run out of the box.  Such points
    are counted in :attr:`outside_fraction`; a ring polymer that leaves the
    grid is sampling a potential the exact quantum calculation never saw.
    Gradient evaluations are also booked under the current :attr:`stage`
    (:meth:`set_stage`), because an all-stage fraction mixes rejected
    proposals, equilibration and committed trajectories that have left
    through a flat channel end with the samples an estimator actually uses.
    """

    def __init__(self, axes: Sequence[np.ndarray], values: np.ndarray):
        from scipy.interpolate import make_interp_spline

        self.axes = tuple(axes)
        self.dimension = len(self.axes)
        self.lower = np.array([a[0] for a in self.axes])
        self.upper = np.array([a[-1] for a in self.axes])
        self.evaluations = 0
        self.outside = 0
        self.stage = "unassigned"
        self.stages: dict[str, list[int]] = {}
        coefficients = np.asarray(values, dtype=float)
        knots = []
        for index, axis in enumerate(self.axes):
            spline = make_interp_spline(axis, coefficients, k=3, axis=index)
            knots.append(spline.t)
            coefficients = np.moveaxis(spline.c, 0, index)
        self._native_data = (tuple(np.ascontiguousarray(t) for t in knots),
                             np.ascontiguousarray(coefficients))
        self._fallback = None
        try:
            from scipy.interpolate import NdBSpline
        except ImportError:  # pragma: no cover - SciPy < 1.12
            NdBSpline = None
        if NdBSpline is not None:
            self._spline = NdBSpline(tuple(knots), coefficients, 3)
        elif self.dimension == 1:  # pragma: no cover - SciPy < 1.12
            from scipy.interpolate import BSpline

            self._spline = None
            base = BSpline(knots[0], coefficients, 3)
            self._fallback = (base, base.derivative())
        else:  # pragma: no cover - SciPy < 1.12
            from scipy.interpolate import RegularGridInterpolator

            self._spline = None
            self._fallback = RegularGridInterpolator(
                self.axes, np.asarray(values, dtype=float), method="cubic",
                bounds_error=False, fill_value=None,
            )

    @property
    def outside_fraction(self) -> float:
        return float(self.outside / self.evaluations) if self.evaluations else 0.0

    def set_stage(self, name: str) -> None:
        """Book the following gradient evaluations under ``name``."""
        self.stage = str(name)

    def reset_counters(self) -> None:
        self.evaluations = self.outside = 0
        self.stage = "unassigned"
        self.stages = {}

    def record(self, evaluations: int, outside: int) -> None:
        """Add evaluation counts (also used by the native spline) to the current stage."""
        self.evaluations += int(evaluations)
        self.outside += int(outside)
        entry = self.stages.setdefault(self.stage, [0, 0])
        entry[0] += int(evaluations)
        entry[1] += int(outside)

    def stage_report(self) -> dict:
        return {name: {"evaluations": int(n), "outside": int(out),
                       "outside_fraction": float(out / n) if n else 0.0}
                for name, (n, out) in self.stages.items()}

    def outside_mask(self, points: np.ndarray) -> np.ndarray:
        """True where a point ``[..., dimension]`` lies outside the grid (not counted)."""
        points = np.asarray(points, dtype=float)
        return np.any((points < self.lower) | (points > self.upper), axis=-1)

    def _count(self, flat: np.ndarray) -> None:
        self.record(len(flat), int(np.count_nonzero(self.outside_mask(flat))))

    def energy(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=float)
        flat = np.clip(points.reshape(-1, self.dimension), self.lower, self.upper)
        if self._spline is not None:
            value = self._spline(flat)
        elif isinstance(self._fallback, tuple):  # pragma: no cover
            value = self._fallback[0](flat[:, 0])
        else:  # pragma: no cover
            value = self._fallback(flat)
        return np.asarray(value, dtype=float).reshape(points.shape[:-1])

    def energy_and_gradient(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        points = np.asarray(points, dtype=float)
        raw = points.reshape(-1, self.dimension)
        self._count(raw)
        flat = np.clip(raw, self.lower, self.upper)
        clamped = flat != raw
        gradient = np.empty_like(flat)
        if self._spline is not None:
            value = self._spline(flat)
            for axis in range(self.dimension):
                order = [0] * self.dimension
                order[axis] = 1
                gradient[:, axis] = self._spline(flat, nu=tuple(order))
        elif isinstance(self._fallback, tuple):  # pragma: no cover
            value = self._fallback[0](flat[:, 0])
            gradient[:, 0] = self._fallback[1](flat[:, 0])
        else:  # pragma: no cover
            value = self._fallback(flat)
            for axis in range(self.dimension):
                step = 1e-4 * (self.axes[axis][1] - self.axes[axis][0])
                shift = np.zeros(self.dimension)
                shift[axis] = step
                gradient[:, axis] = (self._fallback(flat + shift) - self._fallback(flat - shift)) / (2 * step)
        gradient[clamped] = 0.0
        return (np.asarray(value, dtype=float).reshape(points.shape[:-1]),
                gradient.reshape(points.shape))


@dataclass(frozen=True)
class SubspaceModel:
    """Gridded 1-3D Hamiltonian ``-sum_a d^2/(2 m_a ds_a^2) + V_S(s)``.

    ``values`` is ``V_S`` on the tensor grid ``axes`` (``indexing='ij'``).
    ``function``/``gradient``, when given, are vectorized callables on
    ``[..., dimension]`` arrays used by the ring-polymer solver; otherwise a
    cubic spline of ``values`` is used.  ``reactant='asymptotic'`` normalizes
    rates per unit length of axis 0 at ``reactant_reference`` (a scattering
    reactant); ``reactant='well'`` normalizes by the population on the
    reactant side of the grid.
    """

    axes: tuple
    values: np.ndarray
    masses: np.ndarray
    dividing_surface: float
    reactant: str = "asymptotic"
    reactant_reference: float | None = None
    provenance: Mapping[str, Any] = field(default_factory=dict)
    function: Callable[[np.ndarray], np.ndarray] | None = None
    gradient: Callable[[np.ndarray], np.ndarray] | None = None
    metric: Callable[[np.ndarray], np.ndarray] | np.ndarray | None = None
    bare_values: np.ndarray | None = None

    def __post_init__(self):
        axes = tuple(_axis(a, f"axes[{i}]") for i, a in enumerate(self.axes))
        if not 1 <= len(axes) <= MAX_DIMENSION:
            raise ValueError("a subspace model must have one to three coordinates")
        shape = tuple(len(a) for a in axes)
        values = np.array(self.values, dtype=float, copy=True)
        if values.shape != shape or not np.isfinite(values).all():
            raise ValueError(f"values must be finite with grid shape {shape}")
        values.flags.writeable = False
        bare_values = self.bare_values
        if bare_values is not None:
            bare_values = np.array(bare_values, dtype=float, copy=True)
            if bare_values.shape != shape or not np.isfinite(bare_values).all():
                raise ValueError(f"bare_values must be finite with grid shape {shape}")
            bare_values.flags.writeable = False
        masses = _positive_vector(self.masses, len(axes), "masses")
        surface = float(self.dividing_surface)
        axis0 = axes[0]
        if not axis0[1] < surface < axis0[-2]:
            raise ValueError("dividing_surface must lie inside the reaction-coordinate grid")
        if self.reactant not in _REACTANT_KINDS:
            raise ValueError(f"reactant must be one of {_REACTANT_KINDS}")
        reference = self.reactant_reference
        if reference is None:
            reference = float(axis0[0] + 0.25 * (axis0[-1] - axis0[0]))
        reference = float(reference)
        if not axis0[0] <= reference < surface:
            raise ValueError("reactant_reference must lie on the reactant side of the dividing surface")
        for name in ("function", "gradient"):
            value = getattr(self, name)
            if value is not None and not callable(value):
                raise TypeError(f"{name} must be callable or None")
        metric = self.metric
        if metric is not None and not callable(metric):
            metric = np.asarray(metric, dtype=float)
            if metric.shape != shape or not np.isfinite(metric).all() or np.any(metric <= 0):
                raise ValueError("metric must be a positive finite grid or callable")
            metric.flags.writeable = False
        object.__setattr__(self, "axes", axes)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "bare_values", bare_values)
        object.__setattr__(self, "masses", masses)
        object.__setattr__(self, "dividing_surface", surface)
        object.__setattr__(self, "reactant_reference", reference)
        object.__setattr__(self, "provenance", dict(self.provenance))
        object.__setattr__(self, "_interpolant", None)
        object.__setattr__(self, "metric", metric)

    @property
    def dimension(self) -> int:
        return len(self.axes)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(len(a) for a in self.axes)

    @property
    def spacing(self) -> np.ndarray:
        return np.array([a[1] - a[0] for a in self.axes])

    def grid_points(self) -> np.ndarray:
        return np.stack(np.meshgrid(*self.axes, indexing="ij"), axis=-1)

    @property
    def interpolant(self) -> GridPotential:
        if self._interpolant is None:
            object.__setattr__(self, "_interpolant", GridPotential(self.axes, self.values))
        return self._interpolant

    def energy(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=float)
        if self.function is not None:
            return np.asarray(self.function(points), dtype=float)
        return self.interpolant.energy(points)

    def energy_and_gradient(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        points = np.asarray(points, dtype=float)
        if points.shape[-1] != self.dimension:
            raise ValueError("points must end with the subspace dimension")
        if self.function is None:
            return self.interpolant.energy_and_gradient(points)
        value = np.asarray(self.function(points), dtype=float)
        if self.gradient is not None:
            gradient = np.asarray(self.gradient(points), dtype=float)
        else:
            gradient = np.empty_like(points)
            for axis in range(self.dimension):
                step = 1e-4 * self.spacing[axis]
                shift = np.zeros(self.dimension)
                shift[axis] = step
                gradient[..., axis] = (self.function(points + shift) - self.function(points - shift)) / (2 * step)
        return value, gradient

    def inverse_metric(self, points: np.ndarray) -> np.ndarray:
        """Return an optional position-dependent inverse metric factor."""
        points = np.asarray(points, dtype=float)
        if self.metric is None:
            return np.ones(points.shape[:-1], dtype=float)
        if callable(self.metric):
            value = np.asarray(self.metric(points), dtype=float)
        else:
            from scipy.interpolate import RegularGridInterpolator
            interpolant = RegularGridInterpolator(self.axes, self.metric,
                                                   bounds_error=False, fill_value=None)
            value = interpolant(points.reshape(-1, self.dimension)).reshape(points.shape[:-1])
        if value.shape != points.shape[:-1] or not np.isfinite(value).all() or np.any(value <= 0):
            raise ValueError("inverse metric returned invalid values")
        return value

    def skeleton(self) -> "SubspaceModel":
        """Return the bare-potential skeleton ``S^0`` of this subspace model.

        The skeleton keeps the same subspace axes, coordinate masses, metric
        and dividing surface as ``self`` while replacing a dressed potential
        (``adiabatic`` zero-point energy or ``free_energy``) with the bare
        potential ``V(x(s))`` recorded in :attr:`bare_values`.  Models without
        transverse dressing (``bare_values is None``) are their own skeleton
        and return ``self``.
        """
        if self.bare_values is None:
            return self
        provenance = dict(self.provenance)
        provenance["skeleton_of"] = provenance.get("environment", "dressed")
        provenance["environment"] = "bare_skeleton"
        return SubspaceModel(
            self.axes,
            self.bare_values,
            self.masses,
            self.dividing_surface,
            self.reactant,
            self.reactant_reference,
            provenance,
            None,
            None,
            self.metric,
            None,
        )

    def describe(self) -> dict:
        """JSON-safe summary of the Hamiltonian, without the grid values."""
        return {
            "dimension": self.dimension,
            "shape": list(self.shape),
            "bounds": [[float(a[0]), float(a[-1])] for a in self.axes],
            "masses": self.masses.tolist(),
            "dividing_surface": self.dividing_surface,
            "reactant": self.reactant,
            "reactant_reference": self.reactant_reference,
            "potential_minimum": float(self.values.min()),
            "potential_source": "callable" if self.function is not None else "cubic spline of the grid",
            "position_dependent_metric": self.metric is not None,
            "has_bare_skeleton": self.bare_values is not None,
            "construction": dict(self.provenance),
        }


def model_from_function(
    potential: Callable[[np.ndarray], np.ndarray],
    axes: Sequence[Any],
    *,
    gradient: Callable[[np.ndarray], np.ndarray] | None = None,
    masses: Any = 1.0,
    dividing_surface: float = 0.0,
    reactant: str = "asymptotic",
    reactant_reference: float | None = None,
    provenance: Mapping[str, Any] | None = None,
    metric: Callable[[np.ndarray], np.ndarray] | np.ndarray | None = None,
) -> SubspaceModel:
    """Wrap a vectorized 1-3D potential ``V(points[..., d])`` as a model."""
    if not callable(potential):
        raise TypeError("potential must be callable")
    grids = tuple(_axis(a, f"axes[{i}]") for i, a in enumerate(axes))
    points = np.stack(np.meshgrid(*grids, indexing="ij"), axis=-1)
    values = np.asarray(potential(points), dtype=float)
    info = {"kind": "function"}
    info.update(dict(provenance or {}))
    return SubspaceModel(grids, values, masses, dividing_surface, reactant, reactant_reference,
                         info, potential, gradient, metric)


def _orthonormal_basis(basis: Any, size: int) -> np.ndarray:
    raw = np.asarray(basis, dtype=float)
    if raw.ndim == 1:
        raw = raw[:, None]
    if raw.ndim != 2 or raw.shape[0] != size or not 1 <= raw.shape[1] <= MAX_DIMENSION:
        raise ValueError("basis must have shape [coordinates, 1..3] in mass-weighted space")
    if not np.isfinite(raw).all():
        raise ValueError("basis must be finite")
    q, r = np.linalg.qr(raw)
    if np.min(np.abs(np.diag(r))) <= 1e-10 * max(1.0, np.max(np.abs(r))):
        raise ValueError("basis columns must be linearly independent")
    # Keep the user's orientation for each column.
    return q * np.sign(np.diag(r))[None, :]


def _complement_hessian(x, complement, sqrt_m, gradient, hessian, step):
    if hessian is not None:
        h = np.asarray(hessian(x), dtype=float)
        if h.shape != (len(x), len(x)) or not np.isfinite(h).all():
            raise ValueError("hessian must return a finite [n, n] matrix")
        mass_weighted = h / sqrt_m[:, None] / sqrt_m[None, :]
        k = complement.T @ mass_weighted @ complement
    else:
        k = np.empty((complement.shape[1], complement.shape[1]))
        for column in range(complement.shape[1]):
            dx = step * complement[:, column] / sqrt_m
            difference = (np.asarray(gradient(x + dx), float) - np.asarray(gradient(x - dx), float)) / (2 * step)
            k[:, column] = complement.T @ (difference / sqrt_m)
    return 0.5 * (k + k.T)


def _vibrational_complement(x, directions, sqrt_m, rigid_body):
    """Mass-weighted complement of ``directions``, optionally without rigid-body modes."""
    columns = [np.asarray(directions, dtype=float).reshape(len(sqrt_m), -1)]
    if rigid_body:
        from .centroid_path import rigid_body_modes

        columns.append(rigid_body_modes(np.asarray(x).reshape(-1, 3), (sqrt_m**2).reshape(-1, 3)[:, 0]))
    block = np.column_stack(columns)
    q, singular, _ = np.linalg.svd(block, full_matrices=False)
    span = q[:, singular > 1e-10 * singular.max()]
    return null_space(span.T) if span.shape[1] < len(sqrt_m) else np.zeros((len(sqrt_m), 0))


# Imaginary normal-plane frequencies below this magnitude (hartree; 50 cm^-1)
# are soft modes: free or weakly hindered relative rotations of separating
# fragments, whose curvature tends to zero and whose finite-difference sign is
# noise.  Larger ones mean the bath is not bound in the normal plane.
SOFT_MODE_FREQUENCY = 2.3e-4
_HARTREE_TO_WAVENUMBER = 219474.6313632


def _unstable_bath_character(x, tangent, complement, k, sqrt_m, gradient, hessian, step, threshold):
    """Diagnose an unstable normal-plane Hessian at one path point.

    The vibrational Hessian is assembled in the basis ``[tangent, complement]``
    (one extra gradient pair).  By eigenvalue interlacing an unstable normal
    plane needs at least one unstable vibrational mode:

    ``tangent_misaligned``
        exactly one, the reaction mode; the path tangent is tilted away from
        it, so part of the barrier curvature leaks into the bath.
    ``ridge``
        two or more; the path runs along a ridge (or near a higher-order
        saddle) and a transverse coordinate belongs in the subspace.
    """
    if hessian is not None:
        h = np.asarray(hessian(x), dtype=float) / sqrt_m[:, None] / sqrt_m[None, :]
        column = h @ tangent
    else:
        dx = step * tangent / sqrt_m
        column = (np.asarray(gradient(x + dx), float) - np.asarray(gradient(x - dx), float)) / (2 * step) / sqrt_m
    size = complement.shape[1] + 1
    full = np.empty((size, size))
    full[0, 0] = tangent @ column
    full[0, 1:] = full[1:, 0] = complement.T @ column
    full[1:, 1:] = k
    values, vectors = np.linalg.eigh(full)
    negative = int(np.count_nonzero(values < -threshold))
    overlap = float(min(abs(vectors[0, 0]), 1.0))
    return {
        "character": "ridge" if negative >= 2 else "tangent_misaligned",
        "unstable_vibrational_modes": negative,
        "lowest_vibrational_curvature": float(values[0]),
        "tangent_to_lowest_mode_degrees": float(np.degrees(np.arccos(overlap))),
    }


def _bath_zero_point(k: np.ndarray) -> tuple[float, float]:
    eigenvalues = np.linalg.eigvalsh(k) if k.size else np.zeros(0)
    return 0.5 * float(np.sum(np.sqrt(np.maximum(eigenvalues, 0.0)))), float(eigenvalues.min()) if eigenvalues.size else np.inf


def _bath_free_energy(k: np.ndarray, beta: float) -> tuple[float, float]:
    """Harmonic quantum free energy ``sum_k ln(2 sinh(beta w_k / 2)) / beta`` of the complement.

    It reduces to the zero-point energy when ``beta w_k >> 1``.  Its first-order
    response to a change of the complement Hessian is the thermal average of
    that change, which is what makes the projected ``C_S`` transfer to first
    order in the environment coupling (docs/subspace-transfer-theory.md).
    Non-positive curvatures are dropped, as for the zero-point energy.
    """
    eigenvalues = np.linalg.eigvalsh(k) if k.size else np.zeros(0)
    omega = np.sqrt(eigenvalues[eigenvalues > 0])
    x = beta * omega
    # ln(2 sinh(x/2)) = x/2 + ln(1 - exp(-x)), stable for large x.
    value = float(np.sum(0.5 * omega + np.log(-np.expm1(-x)) / beta))
    return value, float(eigenvalues.min()) if eigenvalues.size else np.inf


def _environment_term(k, environment, beta):
    if environment == "free_energy":
        return _bath_free_energy(k, beta)
    return _bath_zero_point(k)


def _check_environment(environment, beta, allowed):
    if environment not in allowed:
        raise ValueError(f"environment must be one of {allowed}")
    if environment == "free_energy":
        if beta is None or not np.isfinite(float(beta)) or float(beta) <= 0:
            raise ValueError("environment='free_energy' needs a positive beta")
        return float(beta)
    return None


_MAX_RECORDED_UNSTABLE_POINTS = 64


def _linear_bath_stability(
    grids: Sequence[np.ndarray],
    total_values: np.ndarray,
    lowest_grid: np.ndarray,
    unstable_modes_grid: np.ndarray,
    dropped_grid: np.ndarray,
    *,
    soft_mode_frequency: float = SOFT_MODE_FREQUENCY,
    active_mask: Any = None,
    active_energy_ceiling: float | None = None,
    unstable_bath: str = "record",
) -> dict:
    """Summarize complement-Hessian stability of a linear subspace over its active region."""
    soft_curvature = float(soft_mode_frequency) ** 2
    evaluated = np.isfinite(lowest_grid)
    shape = total_values.shape
    if active_mask is not None:
        if callable(active_mask):
            pts = np.stack(np.meshgrid(*grids, indexing="ij"), axis=-1).reshape(-1, len(grids))
            mask = np.asarray(active_mask(pts), dtype=bool).reshape(shape)
        else:
            mask = np.asarray(active_mask, dtype=bool).reshape(shape)
        evaluated = evaluated & mask
    if active_energy_ceiling is not None:
        evaluated = evaluated & (total_values <= float(active_energy_ceiling))
    nonpos = evaluated & (lowest_grid <= 0.0)
    sig_mask = evaluated & (lowest_grid < -soft_curvature)
    soft_mask = nonpos & ~sig_mask
    significant_count = int(np.count_nonzero(sig_mask))
    soft_count = int(np.count_nonzero(soft_mask))
    dropped_bound = float(dropped_grid[nonpos].max()) if np.any(nonpos) else 0.0
    active_min = float(lowest_grid[evaluated].min()) if np.any(evaluated) else None
    records = []
    characters: set[str] = set()
    if significant_count:
        flat_sig = np.flatnonzero(sig_mask.ravel())
        if np.any(unstable_modes_grid.ravel()[flat_sig] >= 2):
            characters.add("ridge")
        if np.any(unstable_modes_grid.ravel()[flat_sig] < 2):
            characters.add("complement_unstable")
        order = flat_sig[np.argsort(lowest_grid.ravel()[flat_sig])[:_MAX_RECORDED_UNSTABLE_POINTS]]
        for flat_idx in order:
            idx = np.unravel_index(int(flat_idx), shape)
            lowest = float(lowest_grid[idx])
            umodes = int(unstable_modes_grid[idx])
            records.append({
                "index": [int(i) for i in idx],
                "coordinates": [float(grids[a][idx[a]]) for a in range(len(grids))],
                "curvature": lowest,
                "imaginary_frequency_cm": float(np.sqrt(-lowest) * _HARTREE_TO_WAVENUMBER),
                "unstable_modes": umodes,
                "character": "ridge" if umodes >= 2 else "complement_unstable",
            })
        if unstable_bath == "error":
            worst = records[0]
            raise ValueError(
                f"unstable transverse Hessian at {significant_count} grid points "
                f"(worst {worst['imaginary_frequency_cm']:.0f}i cm^-1)"
            )
    return {
        "bath_stable": significant_count == 0,
        "soft_mode_frequency": float(soft_mode_frequency),
        "soft_complement_points": soft_count,
        "significant_unstable_points": significant_count,
        "significant_unstable": records,
        "unstable_characters": sorted(characters),
        "dropped_zero_point_bound": dropped_bound,
        "active_complement_points": int(np.count_nonzero(evaluated)),
        "active_minimum_complement_curvature": active_min,
    }


def project_linear_subspace(
    potential: Callable[[np.ndarray], float],
    gradient: Callable[[np.ndarray], np.ndarray],
    reference: Any,
    masses: Any,
    basis: Any,
    axes: Sequence[Any],
    *,
    environment: str = "adiabatic",
    hessian: Callable[[np.ndarray], np.ndarray] | None = None,
    dividing_surface: float = 0.0,
    reactant: str = "asymptotic",
    reactant_reference: float | None = None,
    relax_tolerance: float = 1e-7,
    max_iterations: int = 200,
    finite_difference_step: float = 1e-3,
    rigid_body: bool = False,
    skip_above: float | None = None,
    wall_energy: float | None = None,
    beta: float | None = None,
    soft_mode_frequency: float = SOFT_MODE_FREQUENCY,
    unstable_bath: str = "record",
    active_mask: Any = None,
    active_energy_ceiling: float | None = None,
    _return_bath_arrays: bool = False,
) -> SubspaceModel | tuple[SubspaceModel, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Project a full Cartesian Hamiltonian onto a 1-3D mass-weighted subspace.

    ``x(s, y) = reference + (U s + W y) / sqrt(m)`` with orthonormal
    mass-weighted ``U`` (``basis``) and its complement ``W``.  ``environment``:

    ``"frozen"``
        ``V_S(s) = V(x(s, 0))``.
    ``"relaxed"``
        ``V_S(s) = min_y V(x(s, y))``.
    ``"adiabatic"`` (default)
        relaxed energy plus ``sum_k omega_k(s) / 2`` from the complement
        Hessian at the relaxed point, i.e. a vibrationally adiabatic model.
    ``"free_energy"``
        relaxed energy plus the harmonic quantum free energy
        ``sum_k ln(2 sinh(beta omega_k(s) / 2)) / beta`` of the complement at
        inverse temperature ``beta`` (required).  It equals ``"adiabatic"``
        when every ``beta omega_k >> 1`` and, unlike it, gets the thermal
        average of the coupling right at first order, so ``C_S`` transfers to
        first order also when complement modes are thermally excited.  The
        model then belongs to that temperature only.

    ``potential(x)`` and ``gradient(x)`` act on one Cartesian vector.  The
    complement Hessian is taken from ``hessian(x)`` when supplied, otherwise
    by central differences of the gradient.  Negative complement curvature is
    recorded (its zero-point term is dropped), never hidden, and sets
    ``bath_stable = False`` when a complement mode in the active region falls
    below ``-soft_mode_frequency**2`` (``unstable_bath='error'`` raises).
    ``rigid_body`` (molecules in 3D Cartesian coordinates) removes the overall
    translations and rotations from the complement, as in a reaction-path
    Hamiltonian; without it, off-equilibrium rotations acquire spurious
    curvature.  ``skip_above`` keeps the frozen energy (no relaxation, no
    zero-point term) at points whose frozen energy exceeds it -- regions a
    grid needs only as walls.  ``wall_energy`` replaces failed or non-finite
    potential evaluations (e.g. overlapping atoms outside the PES domain); the
    count is recorded.
    """
    if unstable_bath not in ("record", "error"):
        raise ValueError("unstable_bath must be 'record' or 'error'")
    soft_mode_frequency = float(soft_mode_frequency)
    if not np.isfinite(soft_mode_frequency) or soft_mode_frequency < 0:
        raise ValueError("soft_mode_frequency must be finite and nonnegative")
    soft_curvature = soft_mode_frequency ** 2
    beta = _check_environment(environment, beta, ("frozen", "relaxed", "adiabatic", "free_energy"))
    if not callable(potential) or not callable(gradient):
        raise TypeError("potential and gradient must be callable")
    from scipy.optimize import minimize

    x0 = np.asarray(reference, dtype=float)
    if x0.ndim != 1 or x0.size < 1 or not np.isfinite(x0).all():
        raise ValueError("reference must be a finite Cartesian vector")
    n = x0.size
    mass = _positive_vector(masses, n, "masses")
    sqrt_m = np.sqrt(mass)
    u = _orthonormal_basis(basis, n)
    d = u.shape[1]
    grids = tuple(_axis(a, f"axes[{i}]") for i, a in enumerate(axes))
    if len(grids) != d:
        raise ValueError("one grid axis is required per basis column")
    if rigid_body and n % 3:
        raise ValueError("rigid_body requires Cartesian coordinates of atoms in 3D")
    w = (_vibrational_complement(x0, u, sqrt_m, rigid_body) if n > d else np.zeros((n, 0)))
    shape = tuple(len(a) for a in grids)
    values = np.empty(shape)
    zpe = np.zeros(shape)
    lowest_grid = np.full(shape, np.nan)
    unstable_modes_grid = np.zeros(shape, dtype=int)
    dropped_grid = np.zeros(shape, dtype=float)
    y = np.zeros(w.shape[1])
    unstable, failures, min_curvature, max_gradient = 0, 0, np.inf, 0.0

    def cartesian(s, yy):
        return x0 + (u @ s + w @ yy) / sqrt_m

    def objective(yy, s):
        x = cartesian(s, yy)
        return float(potential(x)), w.T @ (np.asarray(gradient(x), float) / sqrt_m)

    skipped, walls = 0, 0

    def safe_frozen(s):
        try:
            value = float(potential(cartesian(s, np.zeros(w.shape[1]))))
        except Exception:
            if wall_energy is None:
                raise
            return np.nan
        return value

    for index in _snake_indices(shape):
        s = np.array([grids[a][index[a]] for a in range(d)])
        if skip_above is not None or wall_energy is not None:
            frozen = safe_frozen(s)
            if not np.isfinite(frozen):
                if wall_energy is None:
                    raise FloatingPointError("potential is not finite on the subspace grid")
                values[index] = float(wall_energy)
                walls += 1
                y = np.zeros(w.shape[1])
                continue
            if skip_above is not None and frozen > skip_above:
                values[index] = frozen
                skipped += 1
                y = np.zeros(w.shape[1])
                continue
        if environment != "frozen" and w.shape[1]:
            result = minimize(objective, y, args=(s,), jac=True, method="BFGS",
                              options={"gtol": relax_tolerance, "maxiter": int(max_iterations)})
            failures += int(not result.success)
            y = result.x if result.success else np.zeros(w.shape[1])
            max_gradient = max(max_gradient, float(np.linalg.norm(result.jac)))
        x = cartesian(s, y if environment != "frozen" else np.zeros_like(y))
        values[index] = float(potential(x))
        if environment in ("adiabatic", "free_energy") and w.shape[1]:
            local = _vibrational_complement(x, u, sqrt_m, True) if rigid_body else w
            k = _complement_hessian(x, local, sqrt_m, gradient, hessian, finite_difference_step)
            zpe[index], lowest = _environment_term(k, environment, beta)
            lowest_grid[index] = lowest
            if lowest <= 0.0:
                eigs = np.linalg.eigvalsh(k)
                neg = eigs[eigs < 0.0]
                dropped_grid[index] = 0.5 * float(np.sum(np.sqrt(-neg)))
                unstable_modes_grid[index] = int(np.count_nonzero(neg < -soft_curvature))
            min_curvature = min(min_curvature, lowest)
            unstable += int(lowest < 0)
    if not np.isfinite(values).all():
        raise FloatingPointError("projected potential is not finite")
    total_values = values + zpe
    info = {
        "kind": "linear_projection",
        "environment": environment,
        "full_dimension": n,
        "complement_dimension": int(w.shape[1]),
        "rigid_body_removed": bool(rigid_body),
        "points_skipped_above": int(skipped),
        "wall_points": int(walls),
        "basis_mass_weighted": u.tolist(),
        "relaxation_failures": int(failures),
        "max_relaxed_gradient": max_gradient,
        "unstable_complement_points": int(unstable),
        "minimum_complement_curvature": None if not np.isfinite(min_curvature) else min_curvature,
        "zero_point_range": [float(zpe.min()), float(zpe.max())],
        "beta": beta,
    }
    if environment in ("adiabatic", "free_energy"):
        if w.shape[1]:
            info.update(_linear_bath_stability(
                grids, total_values, lowest_grid, unstable_modes_grid, dropped_grid,
                soft_mode_frequency=soft_mode_frequency, active_mask=active_mask,
                active_energy_ceiling=active_energy_ceiling, unstable_bath=unstable_bath,
            ))
        else:
            info.update({
                "bath_stable": True,
                "soft_mode_frequency": float(soft_mode_frequency),
                "soft_complement_points": 0,
                "significant_unstable_points": 0,
                "significant_unstable": [],
                "unstable_characters": [],
                "dropped_zero_point_bound": 0.0,
                "active_complement_points": int(total_values.size - skipped - walls),
                "active_minimum_complement_curvature": None,
            })
    bare = values if environment in ("adiabatic", "free_energy") else None
    model = SubspaceModel(grids, total_values, np.ones(d), dividing_surface, reactant,
                          reactant_reference, info, bare_values=bare)
    if _return_bath_arrays:
        return model, (lowest_grid, unstable_modes_grid, dropped_grid)
    return model


def _arc_length_spline(path_mass_weighted: np.ndarray, samples: int = 4001):
    from scipy.interpolate import make_interp_spline

    chord = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path_mass_weighted, axis=0), axis=1))]
    if np.any(np.diff(chord) <= 0):
        raise ValueError("path points must be distinct and ordered")
    k = 3 if len(chord) >= 4 else 1
    spline = make_interp_spline(chord, path_mass_weighted, k=k, axis=0)
    fine = np.linspace(0.0, chord[-1], samples)
    speed = np.linalg.norm(spline.derivative()(fine), axis=1)
    arc = np.r_[0.0, np.cumsum(0.5 * (speed[1:] + speed[:-1]) * np.diff(fine))]
    return spline, fine, arc


def path_curvature(path: Any, masses: Any = 1.0, *, samples: int = 401) -> tuple[np.ndarray, np.ndarray]:
    """Arc length and curvature of a path in mass-weighted coordinates."""
    points = np.asarray(path, dtype=float)
    if points.ndim != 2 or points.shape[0] < 4 or not np.isfinite(points).all():
        raise ValueError("path must be a finite [points, coordinates] array with at least four points")
    sqrt_m = np.sqrt(_positive_vector(masses, points.shape[1], "masses"))
    spline, fine, arc = _arc_length_spline(points * sqrt_m[None, :])
    lam = np.interp(np.linspace(0.0, arc[-1], samples), arc, fine)
    first = spline.derivative()(lam)
    second = spline.derivative(2)(lam)
    speed = np.linalg.norm(first, axis=1)
    cross = np.sum(second * second, axis=1) * speed**2 - np.sum(first * second, axis=1) ** 2
    curvature = np.sqrt(np.maximum(cross, 0.0)) / np.maximum(speed, 1e-300) ** 3
    return np.linspace(0.0, arc[-1], samples), curvature



def _sinc_dvr_kinetic_1d(axis: np.ndarray) -> np.ndarray:
    """Return the unit-mass Colbert--Miller sinc-DVR kinetic matrix.

    The path coordinate and all normal coordinates are mass weighted, hence
    every normal cut has unit mass.  Keeping this small helper here avoids an
    import cycle with :mod:`subspace_quantum`, which uses the same matrix for
    the full subspace Hamiltonian.
    """
    axis = np.asarray(axis, dtype=float)
    n = axis.size
    spacing = float(axis[1] - axis[0])
    difference = np.arange(n)[:, None] - np.arange(n)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        matrix = 2.0 * np.where(difference % 2 == 0, 1.0, -1.0) / difference.astype(float) ** 2
    matrix[np.diag_indices(n)] = np.pi**2 / 3.0
    return matrix / (2.0 * spacing * spacing)


_MAX_DVR_HALF_WIDTH = 3000.0
_MAX_DVR_CARTESIAN_DISPLACEMENT = 4.0


def _normal_dvr_term(
    potential: Callable[[np.ndarray], float],
    x: np.ndarray,
    direction: np.ndarray,
    sqrt_m: np.ndarray,
    base_energy: float,
    frequency: float,
    environment: str,
    beta: float | None,
    *,
    points: int,
    half_width: float | None,
    spacing: float | None,
    rigid_body: bool = False,
) -> tuple[float, float]:
    """Solve one mass-weighted normal cut with a finite sinc DVR.

    ``direction`` is a unit vector in mass-weighted Cartesian coordinates and
    ``q`` in the DVR is therefore converted back to Cartesian displacement as
    ``q * direction / sqrt(m)``.  The returned term is relative to the path
    energy, so adding all independent normal cuts to ``base_energy`` preserves
    the same energy origin as the harmonic normal-cut model.  For an
    adiabatic environment this is the lowest eigenvalue; for ``free_energy``
    it is ``-beta**-1 log Tr exp(-beta H_cut)`` relative to the path energy.
    """
    base_energy = float(base_energy)
    if not np.isfinite(base_energy):
        raise FloatingPointError("normal-cut DVR encountered a non-finite potential")
    frequency = float(frequency)
    if half_width is None:
        # Eight oscillator lengths place the hard walls far beyond the ground
        # state (the harmonic-limit error is below 1e-8 with the default grid),
        # capped so asymptotic soft/zero modes do not sweep into atomic overlap.
        freq_eff = max(frequency, 1.0e-8)
        half_width = min(8.0 / np.sqrt(freq_eff), _MAX_DVR_HALF_WIDTH)
        if rigid_body:
            max_disp = float(np.max(np.abs(np.asarray(direction, dtype=float) / np.asarray(sqrt_m, dtype=float))))
            if max_disp > 0.0:
                half_width = min(half_width, _MAX_DVR_CARTESIAN_DISPLACEMENT / max_disp)
    half_width = float(half_width)
    if not np.isfinite(half_width) or half_width <= 0:
        raise ValueError("dvr_half_width must be finite and positive")
    if spacing is not None:
        spacing = float(spacing)
        if not np.isfinite(spacing) or spacing <= 0:
            raise ValueError("dvr_spacing must be finite and positive")
        count = int(np.ceil(2.0 * half_width / spacing)) + 1
    else:
        count = int(points)
    if count < 8:
        raise ValueError("dvr_points must be at least eight")
    # An odd number keeps q=0 on the grid and gives a symmetric hard wall.
    if count % 2 == 0:
        count += 1
    axis = np.linspace(-half_width, half_width, count)
    cuts = x[None, :] + axis[:, None] * direction[None, :] / sqrt_m[None, :]
    energies = None
    owner = getattr(potential, "__self__", None)
    if owner is not None and getattr(owner, "energy", None) == potential:
        batch_fn = getattr(owner, "energies", None) or getattr(owner, "energy_batch", None)
        if callable(batch_fn):
            try:
                candidate = np.asarray(batch_fn(cuts), dtype=float)
                if candidate.shape == (count,):
                    energies = candidate
            except (ArithmeticError, ValueError, RuntimeError):
                energies = None
    if energies is None:
        energies = np.empty(count, dtype=float)
        for idx, point in enumerate(cuts):
            try:
                energies[idx] = float(potential(point))
            except (ArithmeticError, ValueError, RuntimeError):
                energies[idx] = np.nan
    center = count // 2
    if not np.isfinite(energies[center]):
        raise FloatingPointError("normal-cut DVR encountered a non-finite potential")
    if not np.isfinite(energies).all():
        # Seal both outer wings outward from the first invalid point so a linear
        # cut passing through two atoms cannot form an unphysical mirror well.
        valid_mask = np.ones(count, dtype=bool)
        for idx in range(center - 1, -1, -1):
            if not np.isfinite(energies[idx]):
                valid_mask[: idx + 1] = False
                break
        for idx in range(center + 1, count):
            if not np.isfinite(energies[idx]):
                valid_mask[idx:] = False
                break
        dx = float(axis[1] - axis[0])
        kinetic_scale = float(np.pi**2 / (6.0 * dx * dx))
        wall_cap = base_energy + max(100.0, 100.0 * max(frequency, 0.0), 20.0 * kinetic_scale)
        finite_max = float(np.max(np.minimum(energies[valid_mask], wall_cap)))
        wall_value = min(max(finite_max + 1.0, base_energy + max(2.0, 10.0 * kinetic_scale)), wall_cap)
        energies = np.where(valid_mask, np.minimum(energies, wall_cap), wall_value)
    else:
        max_cap = base_energy + 1.0e4
        if float(np.max(energies)) > max_cap:
            energies = np.minimum(energies, max_cap)
    hamiltonian = _sinc_dvr_kinetic_1d(axis) + np.diag(energies)
    spectrum = np.linalg.eigvalsh(hamiltonian)
    relative = spectrum - base_energy
    if environment == "free_energy":
        # All DVR states contribute to the one-dimensional quantum partition
        # function; logsumexp avoids overflow at the low temperatures used by
        # subspace-transfer calculations.
        value = -float(logsumexp(-float(beta) * relative)) / float(beta)
    else:
        value = float(relative[0])
    return value, float(spectrum[0])


def _path_dvr_environment(
    potential: Callable[[np.ndarray], float],
    x: np.ndarray,
    complement: np.ndarray,
    sqrt_m: np.ndarray,
    k: np.ndarray,
    base_energy: float,
    environment: str,
    beta: float | None,
    *,
    points: int,
    half_width: float | None,
    spacing: float | None,
    rigid_body: bool = False,
) -> tuple[float, float, int]:
    """Sum independent normal-mode DVR free energies at one path point."""
    if complement.shape[1] == 0:
        return 0.0, np.inf, 0
    eigenvalues, eigenvectors = np.linalg.eigh(k)
    # Use Hessian normal modes rather than arbitrary null-space directions.
    # Degenerate modes still need a coupled-mode convergence check when the
    # anharmonic potential is not separable.
    total = 0.0
    lowest = float(np.min(eigenvalues))
    unstable = int(np.count_nonzero(eigenvalues < 0.0))
    for value, vector in zip(eigenvalues, eigenvectors.T, strict=False):
        direction = complement @ vector
        term, _ = _normal_dvr_term(
            potential, x, direction, sqrt_m, base_energy,
            # Harmonic ZPE drops non-positive modes.  A DVR cut still needs a
            # finite box for such a mode; cap non-positive curvatures at 1e-4 Eh
            # while keeping continuous width scaling across zero.
            np.sqrt(float(value)) if value > 0.0 else np.sqrt(min(abs(float(value)), 1.0e-4)),
            environment, beta,
            points=points, half_width=half_width, spacing=spacing, rigid_body=rigid_body,
        )
        total += term
    return float(total), lowest, unstable


def _validate_path_projection_args(
    path, masses, axis, *, environment, beta, curvature, zero_point,
    dvr_points, dvr_half_width, dvr_spacing, soft_mode_frequency, unstable_bath,
    gradient, hessian,
):
    if unstable_bath not in ("record", "error"):
        raise ValueError("unstable_bath must be 'record' or 'error'")
    soft_mode_frequency = float(soft_mode_frequency)
    if not np.isfinite(soft_mode_frequency) or soft_mode_frequency < 0:
        raise ValueError("soft_mode_frequency must be finite and nonnegative")
    beta = _check_environment(environment, beta, ("frozen", "adiabatic", "free_energy"))
    if curvature not in ("none", "small"):
        raise ValueError("curvature must be one of ('none', 'small')")
    if zero_point not in ("harmonic", "rph", "dvr"):
        raise ValueError("zero_point must be one of ('harmonic', 'rph', 'dvr')")
    try:
        dvr_points_int = int(dvr_points)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("dvr_points must be an integer >= 8") from error
    if dvr_points_int != dvr_points or dvr_points_int < 8:
        raise ValueError("dvr_points must be an integer >= 8")
    if dvr_half_width is not None and (not np.isfinite(float(dvr_half_width)) or float(dvr_half_width) <= 0):
        raise ValueError("dvr_half_width must be finite and positive")
    if dvr_spacing is not None and (not np.isfinite(float(dvr_spacing)) or float(dvr_spacing) <= 0):
        raise ValueError("dvr_spacing must be finite and positive")
    points = np.asarray(path, dtype=float)
    if points.ndim != 2 or points.shape[0] < 4 or not np.isfinite(points).all():
        raise ValueError("path must be a finite [points, coordinates] array with at least four points")
    n = points.shape[1]
    mass = _positive_vector(masses, n, "masses")
    sqrt_m = np.sqrt(mass)
    spline, fine, arc = _arc_length_spline(points * sqrt_m[None, :])
    grid = _axis(axis, "axis")
    if grid[0] < -1e-9 * arc[-1] or grid[-1] > arc[-1] * (1 + 1e-9):
        raise ValueError(f"axis must lie within the path arc length [0, {arc[-1]:.6g}]")
    if environment != "frozen" and gradient is None and hessian is None:
        raise ValueError("an adiabatic path model needs a gradient or a Hessian")
    if curvature == "small" and n > 1 and gradient is None and hessian is None:
        raise ValueError("curvature='small' needs a gradient or a Hessian for omega_perp")
    return {
        "soft_mode_frequency": soft_mode_frequency, "soft_curvature": soft_mode_frequency**2,
        "beta": beta, "dvr_points": dvr_points_int, "points": points, "n": n,
        "mass": mass, "sqrt_m": sqrt_m, "spline": spline, "fine": fine, "arc": arc, "grid": grid,
    }


def _sample_normal_plane_along_path(
    v, potential, gradient, hessian, *,
    environment, finite_difference_step, rigid_body, curvature, zero_point,
    dvr_half_width, dvr_spacing,
):
    n, sqrt_m, spline, grid, fine, arc = (
        v["n"], v["sqrt_m"], v["spline"], v["grid"], v["fine"], v["arc"],
    )
    beta, soft_curvature, dvr_points = v["beta"], v["soft_curvature"], v["dvr_points"]
    lam = np.interp(grid, arc, fine)
    positions = spline(lam)
    tangents = spline.derivative()(lam)
    tangents /= np.linalg.norm(tangents, axis=1)[:, None]
    values = np.empty(len(grid))
    zpe = np.zeros(len(grid))
    unstable, min_curvature, unstable_indices = 0, np.inf, []
    significant, soft_points, dropped_bound = [], 0, 0.0
    curvature_values = np.zeros(len(grid))
    omega_perp = np.full(len(grid), np.nan)
    tbar = np.zeros(len(grid))
    for i, (u, tangent) in enumerate(zip(positions, tangents, strict=False)):
        x = u / sqrt_m
        values[i] = float(potential(x))
        complement = k = None
        if (environment != "frozen" or curvature == "small") and n > 1:
            complement = _vibrational_complement(x, tangent, sqrt_m, rigid_body)
            k = _complement_hessian(x, complement, sqrt_m, gradient, hessian, finite_difference_step)
        if environment != "frozen" and n > 1:
            if zero_point == "dvr":
                zpe[i], lowest, _ = _path_dvr_environment(
                    potential, x, complement, sqrt_m, k, values[i], environment, beta,
                    points=dvr_points, half_width=dvr_half_width, spacing=dvr_spacing,
                    rigid_body=rigid_body,
                )
            else:
                zpe[i], lowest = _environment_term(k, environment, beta)
            min_curvature = min(min_curvature, lowest)
            if lowest <= 0:
                unstable += 1
                unstable_indices.append(int(i))
                negative = np.linalg.eigvalsh(k)
                negative = negative[negative < 0.0]
                dropped_bound = max(dropped_bound, 0.5 * float(np.sum(np.sqrt(-negative))))
                if lowest < -soft_curvature:
                    record = {
                        "index": int(i), "arc_length": float(grid[i]), "curvature": float(lowest),
                        "imaginary_frequency_cm": float(np.sqrt(-lowest) * _HARTREE_TO_WAVENUMBER),
                        "unstable_modes": int(np.count_nonzero(negative < -soft_curvature)),
                    }
                    record.update(_unstable_bath_character(
                        x, tangent, complement, k, sqrt_m, gradient, hessian,
                        finite_difference_step, soft_curvature,
                    ))
                    significant.append(record)
                else:
                    soft_points += 1
        if curvature == "small" and n > 1:
            first = spline.derivative()(lam[i])
            second = spline.derivative(2)(lam[i])
            speed = max(float(np.linalg.norm(first)), 1e-300)
            dtdsigma = (second / speed - first * (first @ second) / speed**3) / speed
            dtdsigma -= tangent * (tangent @ dtdsigma)
            kappa_i = float(np.linalg.norm(dtdsigma))
            curvature_values[i] = kappa_i
            if kappa_i > 1e-14 and complement is not None and complement.shape[1]:
                normal = dtdsigma / kappa_i
                if rigid_body:
                    vib = _vibrational_complement(x, tangent, sqrt_m, True)
                    normal = vib @ (vib.T @ normal)
                normal /= max(float(np.linalg.norm(normal)), 1e-300)
                coeff = complement.T @ normal
                coeff_norm = float(np.linalg.norm(coeff))
                if coeff_norm > 1e-12:
                    coeff /= coeff_norm
                omega2 = float(coeff @ (k @ coeff)) if coeff_norm > 1e-12 else 0.0
                if omega2 > 0.0:
                    omega_perp[i] = np.sqrt(omega2)
                    tbar[i] = np.sqrt(1.0 / omega_perp[i])
            elif k is not None and complement is not None and complement.shape[1]:
                positive = np.linalg.eigvalsh(k)
                positive = positive[positive > 0.0]
                if len(positive):
                    omega_perp[i] = np.sqrt(float(np.min(positive)))
                    tbar[i] = np.sqrt(1.0 / omega_perp[i])
    return {
        "values": values, "zpe": zpe, "unstable": unstable, "min_curvature": min_curvature,
        "unstable_indices": unstable_indices, "significant": significant,
        "soft_points": soft_points, "dropped_bound": dropped_bound,
        "curvature_values": curvature_values, "omega_perp": omega_perp, "tbar": tbar,
    }


def _apply_sct_curvature_transform(
    grid, xi, path_kappa, values, zpe, environment, curvature, n,
    omega_perp, tbar, curvature_values, dividing_surface, reactant_reference,
):
    total_values = values + zpe
    if dividing_surface is None:
        prom = total_values - np.maximum(
            np.minimum.accumulate(total_values),
            np.minimum.accumulate(total_values[::-1])[::-1],
        )
        if len(grid) >= 5 and float(np.max(prom[2:-2])) > 0.0:
            dividing_surface = float(grid[2 + int(np.argmax(prom[2:-2]))])
        else:
            dividing_surface = float(grid[np.argmax(total_values)])
    bare_values = values.copy() if environment in ("adiabatic", "free_energy") else None
    transformed = False
    mass_ratio = np.ones(len(grid))
    tau_grid, tau_raw = grid.copy(), grid.copy()
    clipped_points, clipped_fraction, abar_max, exponent_capped = 0, 0.0, 0.0, 0
    abar = np.zeros_like(curvature_values)
    if curvature == "small" and n > 1:
        curvature_values = np.interp(grid, xi, path_kappa)
        valid_tbar = tbar > 0.0
        if np.count_nonzero(valid_tbar) >= 2:
            tbar_for_deriv = np.interp(grid, grid[valid_tbar], tbar[valid_tbar])
            deriv_tbar = np.gradient(tbar_for_deriv, grid, edge_order=2)
        else:
            deriv_tbar = np.zeros_like(tbar)
        deriv_tbar[curvature_values <= 1e-12] = 0.0
        abar = (
            curvature_values * tbar_for_deriv
            if np.count_nonzero(valid_tbar) >= 2
            else np.zeros_like(curvature_values)
        )
        abar_max = float(np.max(abar)) if len(abar) else 0.0
        clipped = abar > 1.0
        clipped_points = int(np.count_nonzero(clipped))
        clipped_fraction = float(np.mean(clipped)) if len(abar) else 0.0
        if clipped_points:
            warnings.warn(
                f"curvature='small' clipped abar > 1 at {clipped_fraction:.1%} of path points",
                RuntimeWarning, stacklevel=2,
            )
        abar_used = np.minimum(abar, 1.0)
        exponent = -2.0 * abar_used - abar_used**2 + deriv_tbar**2
        exponent_capped = int(np.count_nonzero(exponent > 0.0))
        mass_ratio = np.exp(np.minimum(np.clip(exponent, -700.0, 700.0), 0.0))
        bad_frequency = (curvature_values > 1e-12) & (~np.isfinite(omega_perp) | (omega_perp <= 0.0))
        mass_ratio[bad_frequency] = 1.0
        if np.max(np.abs(mass_ratio - 1.0), initial=0.0) < 1e-14:
            mass_ratio = np.ones_like(mass_ratio)
        if reactant_reference is None:
            reactant_reference = float(grid[0] + 0.25 * (grid[-1] - grid[0]))
        if not grid[0] <= reactant_reference < dividing_surface:
            raise ValueError("reactant_reference must lie on the reactant side of the dividing surface")
        if np.any(mass_ratio != 1.0):
            tau_raw = grid[0] + np.r_[0.0, np.cumsum(
                0.5 * (np.sqrt(mass_ratio[1:]) + np.sqrt(mass_ratio[:-1])) * np.diff(grid)
            )]
            tau_grid = np.linspace(tau_raw[0], tau_raw[-1], len(grid))
            total_values = np.interp(tau_grid, tau_raw, total_values)
            if bare_values is not None:
                bare_values = np.interp(tau_grid, tau_raw, bare_values)
            dividing_surface = float(np.interp(dividing_surface, grid, tau_raw))
            reactant_reference = float(np.interp(reactant_reference, grid, tau_raw))
        transformed = True
    return {
        "tau_grid": tau_grid, "tau_raw": tau_raw, "total_values": total_values,
        "bare_values": bare_values, "dividing_surface": dividing_surface,
        "reactant_reference": reactant_reference, "transformed": transformed,
        "mass_ratio": mass_ratio, "clipped_points": clipped_points,
        "clipped_fraction": clipped_fraction, "abar_max": abar_max, "abar": abar,
        "exponent_capped": exponent_capped, "curvature_values": curvature_values,
    }


def project_path_subspace(
    potential: Callable[[np.ndarray], float],
    gradient: Callable[[np.ndarray], np.ndarray] | None,
    path: Any,
    masses: Any,
    axis: Any,
    *,
    environment: str = "adiabatic",
    hessian: Callable[[np.ndarray], np.ndarray] | None = None,
    dividing_surface: float | None = None,
    reactant: str = "asymptotic",
    reactant_reference: float | None = None,
    finite_difference_step: float = 1e-3,
    rigid_body: bool = False,
    beta: float | None = None,
    provenance: Mapping[str, Any] | None = None,
    curvature: str = "none",
    zero_point: str = "harmonic",
    dvr_points: int = 81,
    dvr_half_width: float | None = None,
    dvr_spacing: float | None = None,
    soft_mode_frequency: float = SOFT_MODE_FREQUENCY,
    unstable_bath: str = "record",
) -> SubspaceModel:
    """One-dimensional vibrationally adiabatic model along a curved path."""
    v = _validate_path_projection_args(
        path, masses, axis, environment=environment, beta=beta, curvature=curvature,
        zero_point=zero_point, dvr_points=dvr_points, dvr_half_width=dvr_half_width,
        dvr_spacing=dvr_spacing, soft_mode_frequency=soft_mode_frequency,
        unstable_bath=unstable_bath, gradient=gradient, hessian=hessian,
    )
    sampled = _sample_normal_plane_along_path(
        v, potential, gradient, hessian,
        environment=environment, finite_difference_step=finite_difference_step,
        rigid_body=rigid_body, curvature=curvature, zero_point=zero_point,
        dvr_half_width=dvr_half_width, dvr_spacing=dvr_spacing,
    )
    xi, path_kappa = path_curvature(v["points"], v["mass"])
    sct = _apply_sct_curvature_transform(
        v["grid"], xi, path_kappa, sampled["values"], sampled["zpe"], environment,
        curvature, v["n"], sampled["omega_perp"], sampled["tbar"], sampled["curvature_values"],
        dividing_surface, reactant_reference,
    )
    omega_perp = sampled["omega_perp"]
    c_vals = sct["curvature_values"]
    unstable_frequency_points = (
        int(np.count_nonzero((c_vals > 1e-12) & (~np.isfinite(omega_perp) | (omega_perp <= 0.0))))
        if v["n"] > 1 else 0
    )
    significant = sampled["significant"]
    min_curv = sampled["min_curvature"]
    zpe = sampled["zpe"]
    info = {
        "kind": "path_projection", "environment": environment, "zero_point": zero_point,
        "zero_point_definition": "linear-normal-cuts-v2",
        "dvr_points": v["dvr_points"] if zero_point == "dvr" else None,
        "dvr_half_width": dvr_half_width if zero_point == "dvr" else None,
        "dvr_spacing": dvr_spacing if zero_point == "dvr" else None,
        "full_dimension": v["n"], "path_length": float(v["arc"][-1]),
        "max_path_curvature": float(np.max(path_kappa)),
        "unstable_complement_points": int(sampled["unstable"]),
        "unstable_complement_indices": sampled["unstable_indices"],
        "unstable_complement_arc_lengths": [float(v["grid"][i]) for i in sampled["unstable_indices"]],
        "normal_hessian_positive": not bool(sampled["unstable"]),
        "bath_stable": not significant, "soft_mode_frequency": v["soft_mode_frequency"],
        "soft_complement_points": int(sampled["soft_points"]),
        "significant_unstable_points": len(significant), "significant_unstable": significant,
        "unstable_characters": sorted({r["character"] for r in significant}),
        "dropped_zero_point_bound": float(sampled["dropped_bound"]),
        "finite_difference_step": float(finite_difference_step),
        "minimum_complement_curvature": None if not np.isfinite(min_curv) else min_curv,
        "zero_point_range": [float(zpe.min()), float(zpe.max())],
        "rph_max_correction": 0.0 if zero_point == "rph" else None,
        "cut": "normal plane in mass-weighted coordinates",
        "rigid_body_removed": bool(rigid_body), "beta": v["beta"], "curvature": curvature,
        "coordinate_transform": "dτ=sqrt(mu_eff/mu)dσ" if sct["transformed"] else "none",
    }
    if sct["transformed"]:
        finite_omega = omega_perp[np.isfinite(omega_perp)]
        info.update({
            "sigma_length": float(v["grid"][-1] - v["grid"][0]),
            "tau_length": float(sct["tau_grid"][-1] - sct["tau_grid"][0]),
            "effective_mass_ratio_min": float(np.min(sct["mass_ratio"])),
            "effective_mass_ratio_max": float(np.max(sct["mass_ratio"])),
            "effective_mass_ratio_mean": float(np.mean(sct["mass_ratio"])),
            "max_abar": sct["abar_max"],
            "curvature_truncated_points": sct["clipped_points"],
            "curvature_truncated_fraction": sct["clipped_fraction"],
            "effective_mass_capped_points": sct["exponent_capped"],
            "unstable_curvature_frequency_points": unstable_frequency_points,
            "curvature_normal_frequency_range": [
                float(np.min(finite_omega)) if len(finite_omega) else None,
                float(np.max(finite_omega)) if len(finite_omega) else None,
            ],
            "curvature_sigma": v["grid"].tolist(), "curvature_tau": sct["tau_raw"].tolist(),
            "curvature_mass_ratio": sct["mass_ratio"].tolist(),
            "curvature_tbar": sampled["tbar"].tolist(), "curvature_abar": sct["abar"].tolist(),
            "curvature_normal_frequency": omega_perp.tolist(),
            "arc_integral_preserved": float(sct["tau_raw"][-1] - sct["tau_raw"][0]),
        })
    if provenance:
        info.update(dict(provenance))
    if significant and unstable_bath == "error":
        worst = min(significant, key=lambda r: r["curvature"])
        raise ValueError(
            f"unstable transverse Hessian at {len(significant)} path points (worst "
            f"{worst['imaginary_frequency_cm']:.0f}i cm^-1 at arc length {worst['arc_length']:.6g}, "
            f"{worst['character']}); an adiabatic path model is not defined there"
        )
    return SubspaceModel(
        (sct["tau_grid"],), sct["total_values"], np.ones(1), sct["dividing_surface"],
        reactant, sct["reactant_reference"], info, bare_values=sct["bare_values"],
    )

PATH_CONVERGED = "asymptote_converged"


class _RelaxedPathFollower:
    """Internal stateful runner for steepest-descent / valley-following paths."""

    def __init__(
        self, potential, gradient, start, direction, masses, *,
        step, max_steps, max_angle_degrees, min_step, asymptote_tolerance,
        rigid_body, patience, exit_coordinate, exit_target,
    ):
        self.potential = potential
        self.gradient = gradient
        self.x = np.asarray(start, dtype=float).ravel().copy()
        self.n = self.x.size
        self.sqrt_m = np.sqrt(_positive_vector(masses, self.n, "masses"))
        t = np.asarray(direction, dtype=float).ravel()
        if t.shape != (self.n,) or not np.isfinite(t).all() or np.linalg.norm(t) == 0:
            raise ValueError("direction must be a finite nonzero mass-weighted vector")
        if rigid_body and self.n % 3:
            raise ValueError("rigid_body requires Cartesian coordinates of atoms in 3D")
        self.step = float(step)
        if not np.isfinite(self.step) or self.step <= 0:
            raise ValueError("step must be finite and positive")
        if max_steps is not None and (isinstance(max_steps, bool) or int(max_steps) != max_steps or max_steps < 1):
            raise ValueError("max_steps must be a positive integer or None (no step budget)")
        if isinstance(patience, bool) or int(patience) != patience or patience < 1:
            raise ValueError("patience must be a positive integer")
        self.asymptote_tolerance = float(asymptote_tolerance)
        if not np.isfinite(self.asymptote_tolerance) or self.asymptote_tolerance <= 0:
            raise ValueError("asymptote_tolerance must be finite and positive")
        if exit_coordinate is not None and not callable(exit_coordinate):
            raise TypeError("exit_coordinate must be callable: x -> (value, gradient)")
        self.exit_target = float(exit_target)
        if not np.isfinite(self.exit_target):
            raise ValueError("exit_target must be finite")

        self.max_steps = max_steps
        self.max_angle_degrees = max_angle_degrees
        self.rigid_body = rigid_body
        self.patience = patience
        self.exit_coordinate = exit_coordinate
        self.t = t / np.linalg.norm(t)
        self.smallest = self.step / 64.0 if min_step is None else float(min_step)
        self.energy = float(potential(self.x))
        self.points, self.energies, self.arcs = [self.x.copy()], [self.energy], [0.0]
        self.current = self.step
        self.max_step_used = self.step
        self.cos_limit = np.cos(np.radians(max_angle_degrees))
        self.cos_straight = float(np.cos(np.radians(min(2.0, 0.25 * max_angle_degrees))))
        self.window = 10.0 * self.step
        self.origin_arc, self.origin_index = 0.0, 0
        self.best_range, self.last_checked_range = np.inf, np.inf
        self.stale, self.next_check, self.tail_range = 0, self.window, np.inf
        self.forced = self.forced_total = 0
        self.straight_steps = self.rising_steps = 0
        self.prev_lg = self.prev_mid_arc = self.tail_exponent = None
        self.status = self.message = None
        self.max_energy, self.minima = self.energy, []
        self.g_here = np.asarray(gradient(self.x), float) / self.sqrt_m
        self.slope = float(self.g_here @ self.t)
        self.previous, self.last_length = None, 0.0
        self.climbing, self.heading, self.coordinate = False, self.t, None

    def vibrational_vector(self, point, vec):
        if not self.rigid_body:
            return vec
        from .centroid_path import rigid_body_modes

        modes = rigid_body_modes(point.reshape(-1, 3), (self.sqrt_m**2).reshape(-1, 3)[:, 0])
        return vec - modes @ (modes.T @ vec)

    def _sphere(self, y, w, h):
        v = self.t + w @ y
        norm = np.linalg.norm(v)
        d = v / norm
        trial = self.x + h * d / self.sqrt_m
        g = np.asarray(self.gradient(trial), float) / self.sqrt_m
        return float(self.potential(trial)), h * (w.T @ g - (d @ g) * (w.T @ d)) / norm

    def _plane(self, y, t_step, w, h):
        trial = self.x + (h * t_step + w @ y) / self.sqrt_m
        return float(self.potential(trial)), w.T @ (np.asarray(self.gradient(trial), float) / self.sqrt_m)

    def _bounded_plane(self, z, t_step, w, h, r_max, reg):
        scale2 = float(z @ z) / (r_max * r_max)
        denom = np.sqrt(1.0 + scale2)
        y = z / denom
        trial = self.x + (h * t_step + w @ y) / self.sqrt_m
        g_w = w.T @ (np.asarray(self.gradient(trial), float) / self.sqrt_m) + reg * y
        jac = (g_w - z * float(z @ g_w) / (r_max * r_max * (1.0 + scale2))) / denom
        return float(self.potential(trial)) + 0.5 * reg * float(y @ y), jac

    def _exit_direction(self, point):
        value, derivative = self.exit_coordinate(point)
        value = float(value)
        d = -np.asarray(derivative, dtype=float).ravel() / self.sqrt_m
        if d.shape != (self.n,) or not np.isfinite(value) or not np.isfinite(d).all():
            raise ValueError("exit_coordinate returned a non-finite value or a gradient of the wrong shape")
        d = self.vibrational_vector(point, d)
        norm = float(np.linalg.norm(d))
        if norm == 0.0:
            raise ValueError("exit_coordinate has no vibrational gradient here")
        return value, d / norm, norm

    def _aligned_rising_step(self, minimize, w, bfgs_gtol):
        if not w.shape[1]:
            trial = self.x + self.current * self.t / self.sqrt_m
            return trial, float(self.potential(trial))
        ref_dir = self.heading if self.heading is not None else self.t
        base_angle = float(np.arccos(np.clip(self.t @ ref_dir, -1.0, 1.0)))
        cone_angle = max(
            np.radians(min(2.0, 0.5 * self.max_angle_degrees)),
            0.9 * (np.radians(self.max_angle_degrees) - base_angle),
        )
        r_max = self.current * float(np.tan(min(cone_angle, np.radians(80.0))))
        reg = max(self.slope, 0.0) / min(self.current, self.step)
        x_fwd = self.x + self.current * self.t / self.sqrt_m
        e_fwd = float(self.potential(x_fwd))
        g_w0 = w.T @ (np.asarray(self.gradient(x_fwd), float) / self.sqrt_m)
        result = minimize(
            self._bounded_plane, np.zeros(w.shape[1]),
            args=(self.t, w, self.current, r_max, reg), jac=True,
            method="BFGS", options={"gtol": bfgs_gtol, "maxiter": 400},
        )
        z = result.x
        y = z / np.sqrt(1.0 + float(z @ z) / (r_max * r_max))
        trial = self.x + (self.current * self.t + w @ y) / self.sqrt_m
        if reg > 0.0 and float(y @ y) > 0.0:
            g_w_end = w.T @ (np.asarray(self.gradient(trial), float) / self.sqrt_m)
            norm_end = float(np.linalg.norm(g_w_end))
            if norm_end > 0.0:
                u_soft = g_w_end / norm_end
                denom_soft = max(norm_end, abs(float(g_w0 @ u_soft)))
                rho = norm_end / denom_soft if denom_soft > 0.0 else 0.0
                if rho > 0.10:
                    t_soft = min(1.0, (rho - 0.10) / 0.25)
                    alpha_soft = t_soft * t_soft * (3.0 - 2.0 * t_soft)
                    y_stiff = y - alpha_soft * float(y @ u_soft) * u_soft
                    if w.shape[1] > 1:
                        q_soft, _ = np.linalg.qr(np.column_stack([u_soft, np.eye(w.shape[1])]))
                        b_stiff = q_soft[:, 1 : w.shape[1]]
                        w_stiff = w @ b_stiff
                        t_locked = self.current * self.t + float((1.0 - alpha_soft) * (y @ u_soft)) * (w @ u_soft)

                        def _stiff_plane(ys):
                            pt = self.x + (t_locked + w_stiff @ ys) / self.sqrt_m
                            return (
                                float(self.potential(pt)),
                                w_stiff.T @ (np.asarray(self.gradient(pt), float) / self.sqrt_m),
                            )

                        res_stiff = minimize(
                            _stiff_plane, b_stiff.T @ y_stiff, jac=True, method="BFGS",
                            options={"gtol": bfgs_gtol, "maxiter": 200},
                        )
                        trial = self.x + (t_locked + w_stiff @ res_stiff.x) / self.sqrt_m
                    else:
                        trial = self.x + (self.current * self.t + w @ y_stiff) / self.sqrt_m
        trial_energy = float(self.potential(trial))
        return (x_fwd, e_fwd) if trial_energy > e_fwd else (trial, trial_energy)

    def _propose_step(self, minimize):
        bfgs_gtol = max(
            1e-12,
            min(1e-10, 1e-3 * max(abs(self.slope), self.asymptote_tolerance / max(self.window, 1.0))),
        )
        if self.climbing:
            value, self.t, exit_grad_norm = self._exit_direction(self.x)
            self.coordinate["end"] = value
            if self.coordinate["start"] is None:
                self.coordinate["start"] = value
            if value <= self.exit_target:
                self.status = "coordinate_target_reached"
                return "break", None, None, None, False, False
            s_to_target = (value - self.exit_target) / exit_grad_norm
            h_step = min(self.current, max(self.step, 0.5 * s_to_target)) if self.current > self.step else self.current
            w = _vibrational_complement(self.x, self.t, self.sqrt_m, self.rigid_body)
            result = minimize(
                self._plane, np.zeros(w.shape[1]), args=(self.t, w, h_step), jac=True,
                method="BFGS", options={"gtol": bfgs_gtol, "maxiter": 400},
            )
            trial = self.x + (h_step * self.t + w @ result.x) / self.sqrt_m
            return "ok", trial, float(result.fun), s_to_target, False, False

        w = _vibrational_complement(self.x, self.t, self.sqrt_m, self.rigid_body)
        g_vib = self.vibrational_vector(self.x, self.g_here)
        g_vib_norm = float(np.linalg.norm(g_vib))
        g_hat = g_vib / g_vib_norm if g_vib_norm > 0.0 else None
        aligned_rising = (
            self.previous is None
            and self.slope > 0.0
            and self.max_angle_degrees < 45.0
            and (
                self.rising_steps >= 5
                or (
                    g_hat is not None
                    and float(g_hat @ self.t) >= self.cos_limit
                    and (self.heading is None or float(g_hat @ self.heading) >= self.cos_limit)
                )
            )
        )
        if aligned_rising:
            uphill, trial, trial_energy = True, None, np.inf
        else:
            result = minimize(
                self._sphere, np.zeros(w.shape[1]), args=(w, self.current), jac=True,
                method="BFGS", options={"gtol": bfgs_gtol, "maxiter": 400},
            )
            v = self.t + w @ result.x
            trial = self.x + self.current * (v / np.linalg.norm(v)) / self.sqrt_m
            trial_energy = float(result.fun)
            uphill = trial_energy > self.energy

        if uphill and self.slope >= 0 and self.previous is not None and self.previous[2] @ self.t < 0:
            self.x, self.energy, self.g_here = self.previous
            self.slope, self.previous = float(self.g_here @ self.t), None
            self.points.pop()
            self.energies.pop()
            self.arcs.pop()
            self.current = 0.5 * self.last_length
            self.straight_steps, self.prev_lg, self.prev_mid_arc = 0, None, None
            if self.current >= self.smallest:
                return "continue", None, None, None, aligned_rising, uphill
            return "minimum", None, None, None, aligned_rising, uphill
        if uphill and self.slope < 0 and self.current > self.smallest:
            self.current *= 0.5
            self.straight_steps, self.prev_lg, self.prev_mid_arc = 0, None, None
            return "continue", None, None, None, aligned_rising, uphill
        if uphill and self.slope < 0 and trial_energy - self.energy > 1e-12 * max(1.0, abs(self.energy)):
            return "minimum", None, None, None, aligned_rising, uphill
        if uphill and not aligned_rising:
            result = minimize(
                self._plane, np.zeros(w.shape[1]), args=(self.t, w, self.current), jac=True,
                method="BFGS", options={"gtol": bfgs_gtol, "maxiter": 400},
            )
            trial = self.x + (self.current * self.t + w @ result.x) / self.sqrt_m
            trial_energy = float(result.fun)
        elif uphill:
            trial, trial_energy = self._aligned_rising_step(minimize, w, bfgs_gtol)
        return "ok", trial, trial_energy, None, aligned_rising, uphill

    def _update_tail_and_step(self, length, turn_cos, prev_slope, s_to_target):
        tail_arc = self.arcs[-1] - self.origin_arc
        mid_arc = self.arcs[-1] - 0.5 * length
        self.straight_steps = self.straight_steps + 1 if turn_cos >= self.cos_straight else 0
        in_convergent_tail = in_algebraic_tail = False
        lg = d2v = None
        if prev_slope * self.slope > 0.0 and 0.0 < abs(self.slope) < 0.995 * abs(prev_slope) and length > 0.0:
            d2v = (abs(prev_slope) - abs(self.slope)) / length
            lg = length / float(np.log(abs(prev_slope) / abs(self.slope)))
            if self.prev_lg is not None and self.prev_mid_arc is not None and mid_arc > self.prev_mid_arc:
                dlg_ds = (lg - self.prev_lg) / (mid_arc - self.prev_mid_arc)
                if -0.25 <= dlg_ds <= 0.70:
                    in_convergent_tail = True
                    if dlg_ds >= 0.08:
                        in_algebraic_tail = True
                        self.tail_exponent = 1.0 / dlg_ds - 1.0
        self.prev_lg, self.prev_mid_arc = lg, mid_arc
        if (
            in_algebraic_tail
            and self.straight_steps >= 3
            and tail_arc >= 2.0 * self.window * (1.0 - 1e-9)
            and lg is not None
            and d2v is not None
        ):
            kappa = float(np.arccos(turn_cos)) / length
            h_curv = 2.0e-3 / max(kappa, 1.0e-30)
            h_grad = 0.35 * lg
            h_interp = float(np.sqrt(4.0 * self.asymptote_tolerance / max(d2v, 1.0e-30)))
            max_tail_step = max(self.step, min(64.0 * self.step, 0.25 * tail_arc, h_grad, h_interp, h_curv))
            if self.climbing and s_to_target is not None:
                max_tail_step = min(max_tail_step, max(self.step, 0.5 * s_to_target))
            self.current = min(max_tail_step, 1.35 * self.current)
        elif self.current > self.step:
            if in_convergent_tail and turn_cos >= self.cos_straight and tail_arc >= 2.0 * self.window * (1.0 - 1e-9):
                self.current = max(self.step, self.current)
            else:
                self.current = max(self.step, 0.5 * self.current)
        else:
            self.current = min(self.step, 1.5 * self.current)
        if tail_arc < self.window * (1.0 - 1e-9):
            return
        s_start = max(self.origin_arc, self.arcs[-1] - self.window * (1.0 + 1e-9))
        e_start = float(np.interp(s_start, self.arcs[self.origin_index:], self.energies[self.origin_index:]))
        first = max(self.origin_index, int(np.searchsorted(self.arcs, s_start, side="right")))
        raw_range = float(np.ptp([e_start, *self.energies[first:]]))
        if length > self.step:
            g_end_vib = self.vibrational_vector(self.x, self.g_here)
            self.tail_range = max(raw_range, float(np.linalg.norm(g_end_vib)) * self.window)
        else:
            self.tail_range = raw_range
        if self.tail_range < self.asymptote_tolerance:
            self.status = PATH_CONVERGED
        elif self.arcs[-1] >= self.next_check:
            stride = max(self.window, 0.15 * tail_arc) if in_convergent_tail else self.window
            self.next_check = self.arcs[-1] + stride
            if self.tail_range < 0.9 * self.best_range:
                self.best_range, self.stale = self.tail_range, 0
            elif in_convergent_tail and self.tail_range < 0.9 * self.last_checked_range:
                self.stale = 0
            else:
                self.stale += 1
                if self.stale >= self.patience:
                    self.status = "asymptote_not_approached"
            self.last_checked_range = self.tail_range

    def run(self):
        from scipy.optimize import minimize

        while self.status is None:
            if self.max_steps is not None and len(self.points) > self.max_steps:
                self.status = "max_steps_exhausted"
                break
            try:
                action, trial, trial_energy, s_to_target, aligned_rising, uphill = self._propose_step(minimize)
            except (ArithmeticError, ValueError, RuntimeError) as error:
                self.status, self.message = "potential_failure", f"{type(error).__name__}: {error}"
                break
            if action == "break":
                break
            if action == "continue":
                continue
            if action == "minimum":
                w = _vibrational_complement(self.x, self.t, self.sqrt_m, self.rigid_body)
                self.minima.append({
                    "energy": float(self.energy),
                    "arc_length": float(self.arcs[-1]),
                    "point_index": len(self.points) - 1,
                    "gradient_norm": float(np.hypot(np.linalg.norm(w.T @ self.g_here), self.t @ self.g_here)),
                })
                if self.exit_coordinate is None:
                    self.status = "minimum_reached"
                    break
                self.climbing, self.heading, self.current = True, None, self.step
                self.coordinate = {"start": None, "end": None, "target": self.exit_target}
                self.origin_arc, self.origin_index = self.arcs[-1], len(self.points) - 1
                self.best_range, self.last_checked_range = np.inf, np.inf
                self.stale, self.next_check = 0, self.origin_arc + self.window
                self.straight_steps, self.prev_lg, self.prev_mid_arc = 0, None, None
                continue
            if not np.isfinite(trial_energy) or not np.isfinite(trial).all():
                self.status, self.message = "potential_failure", "non-finite energy or geometry on the path"
                break
            move = (trial - self.x) * self.sqrt_m
            length = float(np.linalg.norm(move))
            new_t = move / length
            turn_cos = 1.0 if self.heading is None else float(np.clip(new_t @ self.heading, -1.0, 1.0))
            if self.heading is not None and turn_cos < self.cos_limit:
                self.straight_steps, self.prev_lg, self.prev_mid_arc = 0, None, None
                if self.current > self.smallest:
                    self.current *= 0.5
                    continue
                self.forced += 1
                self.forced_total += 1
                if self.forced >= 10:
                    self.status = "step_collapsed"
                    break
            else:
                self.forced = 0
            try:
                g_trial = np.asarray(self.gradient(trial), float) / self.sqrt_m
            except (ArithmeticError, ValueError, RuntimeError) as error:
                self.status, self.message = "potential_failure", f"{type(error).__name__}: {error}"
                break
            if not np.isfinite(g_trial).all():
                self.status, self.message = "potential_failure", "non-finite gradient on the path"
                break
            if not self.climbing and self.slope < 0.0 and self.current > self.step and float(g_trial @ new_t) >= 0.0:
                self.current = max(self.smallest, 0.5 * self.current)
                self.straight_steps, self.prev_lg, self.prev_mid_arc = 0, None, None
                continue
            prev_slope = self.slope
            self.previous = (self.x, self.energy, self.g_here) if self.slope < 0 and not self.climbing else None
            self.g_here = g_trial
            self.x, self.energy, self.last_length, self.heading = trial, trial_energy, length, new_t
            self.rising_steps = self.rising_steps + 1 if (not self.climbing and uphill and prev_slope > 0.0) else 0
            if not self.climbing:
                if aligned_rising:
                    t_next = self.vibrational_vector(trial, 0.75 * self.t + 0.25 * new_t)
                    self.t = t_next / float(np.linalg.norm(t_next))
                else:
                    self.t = new_t
            self.slope = float(self.g_here @ self.t)
            self.max_energy = max(self.max_energy, self.energy)
            self.points.append(self.x.copy())
            self.energies.append(self.energy)
            self.arcs.append(self.arcs[-1] + length)
            self.max_step_used = max(self.max_step_used, length)
            self._update_tail_and_step(length, turn_cos, prev_slope, s_to_target)

        path = np.asarray(self.points)
        info = {
            "status": self.status, "converged": self.status == PATH_CONVERGED,
            "steps": int(len(self.points) - 1), "arc_length": float(self.arcs[-1]),
            "tail_energy_range": None if not np.isfinite(self.tail_range) else self.tail_range,
            "tail_window_arc_length": float(self.window),
            "asymptote_tolerance": self.asymptote_tolerance,
            "end_energy": float(self.energies[-1]),
            "energy_change": float(self.energies[-1] - self.energies[0]),
            "max_energy": float(self.max_energy), "minima": self.minima,
            "gradient_norm": self.minima[-1]["gradient_norm"] if self.status == "minimum_reached" else None,
            "exit_coordinate": self.coordinate, "final_step": float(self.current),
            "max_step_used": float(self.max_step_used),
            "tail_decay_exponent": None if self.tail_exponent is None else float(self.tail_exponent),
            "unresolved_turns": int(self.forced_total),
            "max_steps": None if self.max_steps is None else int(self.max_steps),
            "message": self.message,
        }
        return path, info


def relaxed_path(
    potential: Callable[[np.ndarray], float],
    gradient: Callable[[np.ndarray], np.ndarray],
    start: Any,
    direction: Any,
    masses: Any,
    *,
    step: float,
    max_steps: int | None = None,
    max_angle_degrees: float = 20.0,
    min_step: float | None = None,
    asymptote_tolerance: float = 1e-6,
    rigid_body: bool = True,
    patience: int = 50,
    exit_coordinate: Callable[[np.ndarray], tuple[float, np.ndarray]] | None = None,
    exit_target: float = 0.0,
    return_info: bool = False,
):
    """Follow a valley from ``start`` along ``direction`` (mass-weighted)."""
    runner = _RelaxedPathFollower(
        potential, gradient, start, direction, masses,
        step=step, max_steps=max_steps, max_angle_degrees=max_angle_degrees,
        min_step=min_step, asymptote_tolerance=asymptote_tolerance,
        rigid_body=rigid_body, patience=patience,
        exit_coordinate=exit_coordinate, exit_target=exit_target,
    )
    path, info = runner.run()
    return (path, info) if return_info else path

def assemble_reaction_path(
    core: Any,
    potential: Callable[[np.ndarray], float],
    gradient: Callable[[np.ndarray], np.ndarray],
    masses: Any,
    *,
    step: float,
    max_steps: int | None = None,
    rigid_body: bool = True,
    max_angle_degrees: float = 20.0,
    asymptote_tolerance: float = 1e-6,
    patience: int = 50,
    product_well_drop: float | None = None,
    product_asymptote_tolerance: float | None = None,
    reactant_coordinate: Callable[[np.ndarray], tuple[float, np.ndarray]] | None = None,
    reactant_target: float = 0.0,
    product_coordinate: Callable[[np.ndarray], tuple[float, np.ndarray]] | None = None,
    product_target: float = 0.0,
) -> tuple[np.ndarray, dict]:
    """Extend a sampled core path (e.g. the ring-polymer mean path) to both ends.

    ``core`` is ordered from reactants to products, ``[points, n]`` Cartesian.
    The ends are continued with :func:`relaxed_path` along the end tangents,
    without a step budget unless ``max_steps`` is given.  The returned
    ``info`` records which points are sampled and which are the relaxed
    (classical valley) continuation, and how each continuation terminated
    (``reactant_termination``/``product_termination``).

    Each termination record says whether that end is an accepted terminus
    (``converged``) and why (``accepted``/``reason``):

    * an ``asymptote_converged`` end is accepted on either side;
    * a product continuation that stops in a minimum (``minimum_reached``)
      is accepted as a product well when the minimum lies at least
      ``product_well_drop`` (energy) below the highest energy on the path, or
      as ``product_asymptote`` when ``product_asymptote_tolerance`` is given
      and the minimum is a shallow asymptotic van der Waals exit well whose
      approach has already settled within that tolerance.  With
      ``product_coordinate`` (``x -> (value, gradient)`` decreasing towards
      separated products), a product minimum is climbed out of along
      ``-grad(product_coordinate)`` and accepted once ``product_target`` is
      reached (``product_reference``) or the tail flattens;
    * a reactant continuation that stops in a minimum is never accepted.  It
      is a bound pre-reaction complex, and the rates are normalized per unit
      length on a slice of the *free* reactant channel, which lies beyond it.
      With ``reactant_coordinate`` (``x -> (value, gradient)``, e.g. the rate
      coordinate ``xi``) the reactant continuation does not stop there: it
      climbs out of the complex along decreasing ``reactant_coordinate`` (see
      :func:`relaxed_path`) and is accepted once the coordinate reaches
      ``reactant_target`` (``xi = 0``: the fragments are ``R_inf`` apart, the
      reactant reference of the rate itself) or the energy is flat.

    ``termini_accepted`` (and, for older readers, ``asymptotes_converged``)
    is true only when both ends are accepted.
    """
    points = np.asarray(core, dtype=float).reshape(len(core), -1)
    if len(points) < 2:
        raise ValueError("a core path needs at least two points")
    if product_well_drop is not None and not (np.isfinite(product_well_drop) and product_well_drop >= 0):
        raise ValueError("product_well_drop must be finite and nonnegative, or None")
    if product_asymptote_tolerance is not None and not (
        np.isfinite(product_asymptote_tolerance) and product_asymptote_tolerance >= 0
    ):
        raise ValueError("product_asymptote_tolerance must be finite and nonnegative, or None")
    sqrt_m = np.sqrt(_positive_vector(masses, points.shape[1], "masses"))
    mw = points * sqrt_m
    options = dict(step=step, max_steps=max_steps, rigid_body=rigid_body, patience=patience,
                   max_angle_degrees=max_angle_degrees, asymptote_tolerance=asymptote_tolerance,
                   return_info=True)
    back, reactant = relaxed_path(potential, gradient, points[0], mw[0] - mw[1], masses,
                                  exit_coordinate=reactant_coordinate, exit_target=reactant_target, **options)
    ahead, product = relaxed_path(potential, gradient, points[-1], mw[-1] - mw[-2], masses,
                                  exit_coordinate=product_coordinate, exit_target=product_target, **options)
    path = np.concatenate([back[:0:-1], points, ahead[1:]])
    top = max(max(float(potential(p)) for p in points), reactant["max_energy"], product["max_energy"])
    for side, end in (("reactant", reactant), ("product", product)):
        end["barrier_top_energy"] = top
        end["drop_below_top"] = top - end["end_energy"]
        end["accepted"] = "asymptote" if end["converged"] else None
        end["reason"] = None
        if side == "reactant" and end["status"] == "coordinate_target_reached":
            end["converged"], end["accepted"] = True, "reactant_reference"
            continue
        if side == "product" and end["status"] == "coordinate_target_reached":
            end["converged"], end["accepted"] = True, "product_reference"
            continue
        if end["status"] == "asymptote_not_approached":
            tr = end.get("tail_energy_range")
            end["reason"] = (
                f"tail energy range {tr:.3g} Eh did not approach tolerance {asymptote_tolerance:.3g} Eh"
                if tr is not None
                else f"tail did not approach tolerance {asymptote_tolerance:.3g} Eh"
            )
            continue
        if end["status"] != "minimum_reached":
            continue
        if side == "reactant":
            end["reason"] = ("bound pre-reaction complex: the reactant normalization needs the free "
                             "reactant channel beyond it")
        elif product_well_drop is None:
            end["reason"] = "product wells are not accepted without a required drop below the barrier top"
        elif end["drop_below_top"] >= product_well_drop:
            end["converged"], end["accepted"] = True, "product_well"
            end["required_drop"] = float(product_well_drop)
        else:
            end["required_drop"] = float(product_well_drop)
            settled_asymptote = False
            if product_asymptote_tolerance is not None:
                tol = float(product_asymptote_tolerance)
                path_energies = np.array([float(potential(p)) for p in path], dtype=float)
                path_mw = path * sqrt_m[None, :]
                path_arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path_mw, axis=0), axis=1))]
                k_top = int(np.argmax(path_energies))
                tail_span = max(2.0 * float(step), 1e-12)
                arc_past_top = float(path_arc[-1] - path_arc[k_top])
                if arc_past_top >= tail_span:
                    s_tail = path_arc[-1] - tail_span * (1.0 + 1e-9)
                    e_tail = float(np.interp(s_tail, path_arc[k_top:], path_energies[k_top:]))
                    k_tail = max(k_top, int(np.searchsorted(path_arc, s_tail, side="right")))
                    approach_range = float(np.ptp([e_tail, *path_energies[k_tail:]]))
                else:
                    approach_range = float("inf")
                end["asymptote_reference_tolerance"] = tol
                end["approach_energy_range"] = None if not np.isfinite(approach_range) else approach_range
                reactant_floor = float(reactant["end_energy"])
                committed_depth = (
                    end["end_energy"] <= reactant_floor + tol
                    or end["drop_below_top"] >= 0.5 * max(top - reactant_floor, 0.0)
                )
                settled_asymptote = bool(end["drop_below_top"] > tol and approach_range <= tol and committed_depth)
            if settled_asymptote:
                end["converged"], end["accepted"] = True, "product_asymptote"
            else:
                end["reason"] = (f"product well only {end['drop_below_top']:.3g} below the barrier top "
                                 f"(needs {product_well_drop:.3g}): not committed")
    accepted = bool(reactant["converged"] and product["converged"])
    continuation_desc = (
        "steepest-descent sphere (uphill: hyperplane) path following in mass-weighted coordinates"
        + ("; out of a reactant minimum: hyperplane steps along -grad(reactant coordinate)"
           if reactant_coordinate is not None else "")
        + ("; out of a product minimum: hyperplane steps along -grad(product coordinate)"
           if product_coordinate is not None else "")
    )
    info = {
        "core_points": int(len(points)),
        "reactant_continuation_points": int(len(back) - 1),
        "product_continuation_points": int(len(ahead) - 1),
        "core_slice": [int(len(back) - 1), int(len(back) - 1 + len(points))],
        "continuation": continuation_desc,
        "step": float(step),
        "reactant_termination": reactant,
        "product_termination": product,
        "termini_accepted": accepted,
        "asymptotes_converged": accepted,
        "product_well_drop": None if product_well_drop is None else float(product_well_drop),
        "product_asymptote_tolerance": (
            None if product_asymptote_tolerance is None else float(product_asymptote_tolerance)
        ),
        "reactant_target": float(reactant_target) if reactant_coordinate is not None else None,
        "product_target": float(product_target) if product_coordinate is not None else None,
    }
    return path, info


def ring_polymer_mean_path(reaction_values: Any, centroid_means: Any, *, bandwidth: float) -> tuple[np.ndarray, np.ndarray]:
    """Smooth constrained-centroid bath means ``xbar(q)`` into a path ``f(q)``.

    ``reaction_values`` are the constrained reaction-coordinate centroids and
    ``centroid_means`` the sampled bath-centroid means ``[points, bath]``.
    Local quadratic regression with a Gaussian kernel of width ``bandwidth``
    returns the smoothed path and its local slope ``f'(q)``; the slope enters
    the adiabatic zero-point energy, so it is taken from the local fit rather
    than by differencing noisy means.
    """
    q = np.asarray(reaction_values, dtype=float)
    means = np.asarray(centroid_means, dtype=float)
    if means.ndim == 1:
        means = means[:, None]
    if q.ndim != 1 or len(q) < 4 or means.shape[0] != len(q) or not np.isfinite(q).all() or not np.isfinite(means).all():
        raise ValueError("reaction_values [points] and centroid_means [points, bath] must be finite")
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("bandwidth must be positive")
    smooth = np.empty_like(means)
    slope = np.empty_like(means)
    for i, center in enumerate(q):
        delta = q - center
        weight = np.exp(-0.5 * (delta / bandwidth) ** 2)
        design = np.column_stack([np.ones_like(delta), delta, delta * delta]) * np.sqrt(weight)[:, None]
        coefficients = np.linalg.lstsq(design, means * np.sqrt(weight)[:, None], rcond=None)[0]
        smooth[i], slope[i] = coefficients[0], coefficients[1]
    return smooth, slope


def curvature_width_criterion(curvature: Any, width: Any, *, threshold: float = 0.5) -> dict:
    """Curvature times transverse quantum width, the one-dimensional-path test.

    ``curvature`` is the mass-weighted path curvature and ``width`` the
    transverse quantum width (for example ``sqrt(2)`` times the bead RMS
    spread) at the same points.  ``kappa*rho << 1`` lets a one-dimensional path
    carry the coupling; ``kappa*rho ~ 1`` means the vibration straddles the
    bend and the transverse coordinate belongs in ``S``.  The default 0.5 was
    fixed from two benchmark systems and is provisional.
    """
    kappa = np.asarray(curvature, dtype=float)
    rho = np.asarray(width, dtype=float)
    if kappa.shape != rho.shape or not np.isfinite(kappa).all() or not np.isfinite(rho).all() or np.any(rho < 0):
        raise ValueError("curvature and width must be finite arrays of the same shape")
    product_value = np.abs(kappa) * rho
    peak = float(np.max(product_value)) if product_value.size else 0.0
    return {
        "curvature_width": product_value.tolist(),
        "maximum": peak,
        "threshold": float(threshold),
        "include_transverse_mode": bool(peak > threshold),
        "provisional_threshold": True,
    }


__all__ = [
    "MAX_DIMENSION", "PATH_CONVERGED", "SOFT_MODE_FREQUENCY", "GridPotential", "SubspaceModel", "model_from_function",
    "project_linear_subspace", "project_path_subspace", "path_curvature", "relaxed_path",
    "assemble_reaction_path",
    "ring_polymer_mean_path", "curvature_width_criterion",
]

linear_bath_stability = _linear_bath_stability
vibrational_complement = _vibrational_complement
