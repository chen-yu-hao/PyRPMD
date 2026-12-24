"""Dividing-surface coordinates and definition validation for fixed-cell surface rates."""
from __future__ import annotations

import numpy as np

from ..cv.cv import Cartesian, CollectiveVariable, Distance, PeriodicDistance, SurfaceHeight, SurfaceLateral
from ..core.units import parse_quantity
from ._umbrella_core import resolve_umbrellas


class _AffineSurface(CollectiveVariable):
    units = ("bohr",)

    def __init__(self, gradient, offset):
        super().__init__(estimator="centroid", name="surface_dividing_surface")
        self.gradient = np.array(gradient, dtype=float, copy=True)
        self.offset = float(offset)

    def value(self, q):
        q = np.asarray(q, dtype=float)
        centroid = q.mean(axis=0) if q.ndim == 3 else q
        if centroid.shape != self.gradient.shape:
            raise ValueError("surface coordinate atom count mismatch")
        return np.array([float(np.sum(self.gradient * centroid) + self.offset)], dtype=float)

    def centroid_value_gradient(self, q):
        if np.shape(q) != self.gradient.shape:
            raise ValueError("surface coordinate atom count mismatch")
        return float(np.sum(self.gradient * q) + self.offset), self.gradient.copy()

    def centroid_value_gradient_hessian(self, q):
        value, gradient = self.centroid_value_gradient(q)
        return value, gradient, np.zeros(q.shape + q.shape)

    def semantic_signature(self) -> tuple:
        return self._semantic_common() + (
            (self.gradient.shape, tuple(self.gradient.ravel()), self.offset),
        )

    def native_descriptor(self, natoms: int) -> dict:
        from ..cv.lowering import NotNative, check_unmodified_native

        if type(self) not in (_AffineSurface, SurfaceCoordinate):
            raise NotNative(f"CV {type(self).__name__} requires the Python path")
        check_unmodified_native(
            self,
            type(self),
            _ORIG_AFFINE_SURFACE_METHODS,
            "surface",
        )
        gradient = np.asarray(self.gradient, float)
        if gradient.shape != (natoms, 3):
            raise ValueError("surface coordinate atom count mismatch")
        return {
            "estimator": self.estimator,
            "kind": "linear",
            "weights": gradient.ravel().tolist(),
            "constant": float(self.offset),
        }

    def as_torch_cv(self):
        from ..engine.torch_rate import TorchAffineCV

        return TorchAffineCV(self.gradient, -self.offset)


_ORIG_AFFINE_SURFACE_METHODS = {
    "value": _AffineSurface.value,
    "value_and_jacobian": CollectiveVariable.value_and_jacobian,
    "centroid_value_gradient": _AffineSurface.centroid_value_gradient,
    "centroid_value_gradient_hessian": _AffineSurface.centroid_value_gradient_hessian,
}


class SurfaceCoordinate(_AffineSurface):
    """Affine coordinate with immobile atom components removed from its metric."""

    def __init__(self, cv, system, product_side):
        value, gradient = cv.centroid_value_gradient(system.geometry)
        gradient = np.array(gradient, dtype=float, copy=True)
        gradient[list(system.fixed_atoms)] = 0.0
        super().__init__(gradient, value - np.sum(gradient * system.geometry))
        self.product_sign = 1.0 if product_side == "higher" else -1.0
        self.mass_metric = float(np.sum(gradient**2 / system.masses[:, None]))
        if not np.isfinite(self.mass_metric) or self.mass_metric <= 0:
            raise ValueError("surface rate coordinate has no mobile degree of freedom")

    def dividing_surface(self, value):
        return _AffineSurface(
            self.product_sign * self.gradient,
            self.product_sign * (self.offset - float(value)),
        )


class DistanceSurface(CollectiveVariable):
    """Exact curved distance surface, with frozen coordinates excluded.

    This is not a tangent-plane approximation. Values are evaluated at the
    actual centroid and both derivatives follow that same distance function
    on the mobile subspace. With at least one mobile endpoint, the metric is
    the sum of inverse mobile endpoint masses, independent of orientation.
    """
    units = ("bohr",)

    def __init__(self, cv, system, *, sign=1.0, dividing=0.0):
        super().__init__(estimator="centroid", name="distance_dividing_surface")
        self.cv, self.system = cv, system
        self.sign, self.dividing = float(sign), float(dividing)

    def _positions(self, q):
        q = np.array(q, dtype=float, copy=True)
        if q.shape != self.system.geometry.shape:
            raise ValueError("surface coordinate atom count mismatch")
        q[list(self.system.fixed_atoms)] = self.system.geometry[list(self.system.fixed_atoms)]
        return q

    def value(self, q):
        q = np.asarray(q, dtype=float)
        centroid = q.mean(axis=0) if q.ndim == 3 else q
        pos = self._positions(centroid)
        val = float(self.cv.value(pos[None])[0])
        return np.array([self.sign * (val - self.dividing)], dtype=float)

    def centroid_value_gradient(self, q):
        value, gradient = self.cv.centroid_value_gradient(self._positions(q))
        gradient[list(self.system.fixed_atoms)] = 0.0
        return self.sign * (value - self.dividing), self.sign * gradient

    def centroid_value_gradient_hessian(self, q):
        value, gradient, hessian = self.cv.centroid_value_gradient_hessian(self._positions(q))
        fixed = list(self.system.fixed_atoms)
        gradient[fixed] = 0.0
        hessian[fixed, :, :, :] = 0.0
        hessian[:, :, fixed, :] = 0.0
        return self.sign * (value - self.dividing), self.sign * gradient, self.sign * hessian

    def semantic_signature(self) -> tuple:
        inner_sig = (
            self.cv.semantic_signature()
            if callable(getattr(self.cv, "semantic_signature", None))
            else (type(self.cv).__module__, type(self.cv).__qualname__)
        )
        return self._semantic_common() + ((inner_sig, self.sign, self.dividing),)

    def native_descriptor(self, natoms: int) -> dict:
        from ..cv.lowering import NotNative, check_unmodified_native, cv_descriptor

        if type(self) not in (DistanceSurface, DistanceSurfaceCoordinate):
            raise NotNative(f"CV {type(self).__name__} requires the Python path")
        check_unmodified_native(
            self,
            type(self),
            _ORIG_DISTANCE_SURFACE_METHODS,
            "distance surface",
        )
        if type(self.cv) not in (Distance, PeriodicDistance):
            raise NotNative("custom distance surface CV requires the Python path")
        if len(self.system.geometry) != natoms:
            raise ValueError("surface coordinate atom count mismatch")
        inner = dict(cv_descriptor(self.cv, natoms))
        inner["estimator"] = "centroid"
        inner["scale"] = float(self.sign)
        inner["constant"] = float(-self.sign * self.dividing)
        if self.system.fixed_atoms:
            inner["zero_atoms"] = [int(a) for a in self.system.fixed_atoms]
            inner["fixed_positions"] = np.asarray(self.system.geometry, float).ravel().tolist()
        return inner


_ORIG_DISTANCE_SURFACE_METHODS = {
    "value": DistanceSurface.value,
    "_positions": DistanceSurface._positions,
    "value_and_jacobian": CollectiveVariable.value_and_jacobian,
    "centroid_value_gradient": DistanceSurface.centroid_value_gradient,
    "centroid_value_gradient_hessian": DistanceSurface.centroid_value_gradient_hessian,
}


class DistanceSurfaceCoordinate(DistanceSurface):
    def __init__(self, cv, system, product_side):
        super().__init__(cv, system)
        self.product_sign = 1.0 if product_side == "higher" else -1.0
        self.mass_metric = float(sum(1.0 / system.masses[i] for i in cv.atoms if i not in system.fixed_atoms))
        if self.mass_metric <= 0:
            raise ValueError("surface rate coordinate has no mobile degree of freedom")
        self.periodic_safe_radius_bohr = None
        if type(cv) is PeriodicDistance:
            basis = cv.cell[np.asarray(cv.pbc, bool)]
            if not len(basis):
                raise ValueError("periodic_distance surface requires a periodic lattice direction")
            # |n B| >= sigma_min(B) for every nonzero lattice integer n.
            # Half this lower bound is a conservative seam-free ball even
            # for skew, unreduced cells; no shortest-vector guess is used.
            self.periodic_safe_radius_bohr = .5 * float(np.linalg.svd(basis, compute_uv=False)[-1])

    def dividing_surface(self, value):
        value = float(value)
        if not np.isfinite(value) or value <= 0:
            raise ValueError("distance dividing surface must be positive and finite")
        if self.periodic_safe_radius_bohr is not None and value >= self.periodic_safe_radius_bohr * (1.0 - 1e-12):
            raise ValueError("periodic_distance dividing surface must be below half the smallest singular value of the periodic lattice basis, away from image-switch seams")
        return DistanceSurface(self.cv, self.system, sign=self.product_sign, dividing=value)


def surface_definition(config, system):
    """Validate a basin and a centroid CV with constant mobile mass metric.

    All bare numbers in [surface] are canonical bohr, independently of the
    optional display/input unit for umbrella centers. Unit-bearing strings are
    recommended. The finite basin defines the population being normalized.
    """
    raw = config.get("surface", {})
    unknown = set(raw) - {"reactant_basin", "dividing_surface", "product_side", "max_relative_standard_error", "normalization", "free_energy"}
    if unknown:
        raise ValueError("unknown surface options: " + ", ".join(sorted(unknown)))
    if "reactant_basin" not in raw or "dividing_surface" not in raw:
        raise ValueError("surface_rate requires surface.reactant_basin and surface.dividing_surface")
    from ..analysis.surface import surface_rate_error_target
    error_target = surface_rate_error_target(raw.get("max_relative_standard_error", .2))
    if config.get("analysis", {}).get("measure", "cv_density") != "cv_density":
        raise ValueError("surface_rate requires the cv_density sampling measure")
    from_source = bool(raw.get("free_energy"))
    method = "source" if from_source else "mbar"
    if config.get("analysis", {}).get("method", method) != method:
        raise ValueError(f"surface_rate analysis.method must be {method}")
    # A cluster is permitted as well as a fixed-cell slab. Boundary handling
    # belongs to the PES; there is no implicit area or volume conversion here.
    if from_source:
        from ._surface_context import source_context
        context = source_context(config, system)
        cv = context["coordinate"]
        analysis = config.get("analysis", {})
        if set(analysis) - {"method", "measure", "bootstrap"} or analysis.get("bootstrap", 0) != 0:
            raise ValueError("source PMF uses its saved grid; analysis accepts method, measure and bootstrap=0 only")
    else:
        cv, specs, centers, _ = resolve_umbrellas(config, system)
    if len(cv.cvs) != 1 or type(cv.cvs[0]) not in (Cartesian, SurfaceHeight, SurfaceLateral, Distance, PeriodicDistance):
        raise ValueError("surface_rate needs one cartesian/surface_height/surface_lateral/distance/periodic_distance CV with constant mass metric")
    component = cv.cvs[0]
    if any(name in component.__dict__ for name in (
        "value", "value_and_jacobian", "centroid_value_gradient", "centroid_value_gradient_hessian",
        "_affine_gradient",
    )):
        raise ValueError("surface_rate does not accept overridden CV methods; the mass metric must be constant")
    if component.estimator != "centroid" or component.periods != (None,):
        raise ValueError("surface_rate requires a centroid CV with no circular period")
    values = raw["reactant_basin"]
    if not isinstance(values, (list, tuple, np.ndarray)) or len(values) != 2:
        raise ValueError("surface.reactant_basin must contain two ordered finite endpoints")
    basin = [parse_quantity(v, "length") for v in values]
    dividing = parse_quantity(raw["dividing_surface"], "length")
    if not np.isfinite(basin + [dividing]).all() or not basin[0] < basin[1]:
        raise ValueError("surface basin must have positive finite width")
    side = raw.get("product_side", "higher")
    if side not in ("higher", "lower"):
        raise ValueError("surface.product_side must be higher or lower")
    if (side == "higher" and basin[1] > dividing) or (side == "lower" and basin[0] < dividing):
        raise ValueError("surface reactant basin must lie entirely on the reactant side of the dividing surface")
    domain = [min(basin[0], dividing), max(basin[1], dividing)]
    if not from_source and (centers[:, 0].min() > domain[0] or centers[:, 0].max() < domain[1]):
        raise ValueError("surface umbrella centers must cover the complete reactant basin through the dividing surface")
    recrossing_surface = config.get("recrossing", {}).get("dividing_surface")
    if recrossing_surface is not None:
        raise ValueError("set the single dividing surface in [surface], not [recrossing]")
    is_distance = type(component) in (Distance, PeriodicDistance)
    if is_distance and min(*basin, dividing) <= 0:
        raise ValueError("distance basin and dividing surface must be positive, away from coincident atoms")
    coordinate = (DistanceSurfaceCoordinate if is_distance else SurfaceCoordinate)(component, system, side)
    if is_distance:
        coordinate.dividing_surface(dividing)  # Validate the actual curved surface.
    safe_radius = getattr(coordinate, "periodic_safe_radius_bohr", None)
    from ..analysis.surface import surface_normalization
    normalization = surface_normalization(raw.get("normalization", {}), system)
    return {
        "coordinate": coordinate,
        "cv_name": component.name,
        "reactant_basin_bohr": basin,
        "dividing_surface_bohr": float(dividing),
        "product_side": side,
        "mass_metric_au": coordinate.mass_metric,
        "max_relative_standard_error": error_target,
        "periodic_safe_radius_bohr": safe_radius,
        "rate_unit": "s^-1",
        "observable": "selected_surface_flux_side",
        "rate_scope": "single_local_exit",
        "product_indicator": "s > dividing_surface" if side == "higher" else "s < dividing_surface",
        "normalization": "per reactant in the specified basin, through the selected dividing surface",
        "concentration_normalization": normalization,
        "boundary": {"cell_bohr": system.cell, "pbc": system.pbc, "fixed_atoms": system.fixed_atoms},
    }


