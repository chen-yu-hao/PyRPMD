"""Differentiable collective variables with an explicit ring estimator.

The RPMDrate coordinate and its flux metric follow the MIT-licensed
RPMDrate _surface.f90/_main.f90 (Allen, Green, Suleimanov, 2012) and Caracal
umbrella.f90 (Steffen, 2023). See THIRD_PARTY_NOTICES.md for attribution.
Every low-level length and derivative is in atomic units.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
import numpy as np

from ..core.provenance import geometry_convention_identity  # noqa: F401


@dataclass(frozen=True)
class CVResult:
    value: np.ndarray
    jacobian: np.ndarray


def _coordinates(q):
    q = np.asarray(getattr(q, "q", q), dtype=np.float64)
    if q.ndim != 3 or q.shape[-1] != 3 or not np.isfinite(q).all():
        raise ValueError("CV coordinates must be finite [P,N,3] arrays")
    return q


def _indices(atoms):
    if any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) for i in atoms):
        raise ValueError("atom indices must be integers")
    return tuple(int(i) for i in atoms)


def _distance_vector(q, a, b, *, geometry=None):
    """Validate the distance even when only its scalar value is requested."""
    if a == b or min(a, b) < 0 or max(a, b) >= len(q):
        raise ValueError("distance requires two distinct in-range atom indices")
    v = q[a] - q[b]
    if geometry is not None:
        v = geometry.minimum_image(v)
    r = float(np.linalg.norm(v))
    if r < 1e-12:
        if geometry is not None:
            raise ValueError("periodic distance derivative is undefined for coincident images")
        raise ValueError("CV derivative is undefined for coincident atoms")
    return r, v


def _distance(q, a, b, hessian=False, *, geometry=None):
    r, v = _distance_vector(q, a, b, geometry=geometry)
    u = v / r
    g = np.zeros_like(q)
    g[a], g[b] = u, -u
    if not hessian:
        return r, g
    h = np.zeros((len(q), 3, len(q), 3))
    block = (np.eye(3) - np.outer(u, u)) / r
    for i, si in ((a, 1), (b, -1)):
        for j, sj in ((a, 1), (b, -1)):
            h[i, :, j, :] = si * sj * block
    return r, g, h


def _hvp_centroid(q):
    q = np.asarray(q)
    if (q.dtype.kind not in "iuf" or q.ndim != 2 or q.shape[-1] != 3
            or not np.isfinite(q).all()):
        raise ValueError("CV HVP coordinates must be finite real [N,3] arrays")
    return np.asarray(q, dtype=np.float64)


def _hvp_arguments(q, v):
    """Validate a centroid and a Cartesian direction without bead scaling."""
    q, v = _hvp_centroid(q), np.asarray(v)
    if (v.dtype.kind not in "iuf" or v.shape != q.shape
            or not np.isfinite(v).all()):
        raise ValueError("CV HVP direction must be a finite real [N,3] array matching coordinates")
    return np.asarray(q, dtype=np.float64), np.asarray(v, dtype=np.float64)


def _hessian_hvp(cv, q, v):
    """Explicit compatibility path for a user-supplied dense Hessian."""
    value, gradient, hessian = cv.centroid_value_gradient_hessian(q)
    return value, gradient, np.einsum("acbd,bd->ac", hessian, v)


def _hessian_overridden(cv, cls):
    name = "centroid_value_gradient_hessian"
    return (name in cv.__dict__
            or getattr(type(cv), name, None) is not _BUILTIN_CV_METHODS[cls][name])


def _check_hvp_gradient_override(cv, gradient_method, hvp_method):
    """New derivative support must not silently replace custom mathematics."""
    gradient_overridden = (
        "centroid_value_gradient" in cv.__dict__
        or getattr(type(cv), "centroid_value_gradient", None) is not gradient_method
    )
    hvp_overridden = (
        "centroid_value_gradient_hvp" in cv.__dict__
        or getattr(type(cv), "centroid_value_gradient_hvp", None) is not hvp_method
    )
    if gradient_overridden and not hvp_overridden:
        raise ValueError(
            "an overridden CV centroid gradient requires an explicit "
            "Hessian-vector product or Hessian"
        )


def _norm_hvp(unit, radius, direction):
    return (direction - unit * np.dot(unit, direction)) / radius


def _prepare_distance_hvp(q, a, b, *, geometry=None):
    """Prepare one norm once; the returned operator owns no persistent state."""
    r, delta = _distance_vector(q, a, b, geometry=geometry)
    u = delta / r
    gradient = np.zeros_like(q)
    gradient[a], gradient[b] = u, -u

    def apply(v):
        product = _norm_hvp(u, r, v[a] - v[b])
        hvp = np.zeros_like(v)
        hvp[a], hvp[b] = product, -product
        return hvp

    return r, gradient, apply


def _distance_hvp(q, v, a, b, *, geometry=None):
    r, gradient, apply = _prepare_distance_hvp(q, a, b, geometry=geometry)
    return r, gradient, apply(v)


def _com_distance_vector(q, weights):
    v = np.einsum("a,ac->c", weights, q)
    r = float(np.linalg.norm(v))
    if r < 1e-12:
        raise ValueError("COM distance derivative undefined at zero separation")
    return r, v


def _com_distance(q, weights, derivatives):
    r, v = _com_distance_vector(q, weights)
    if derivatives == 0:
        return (r,)
    u = v / r
    g = weights[:, None] * u
    if derivatives == 1:
        return r, g
    h = np.einsum(
        "a,b,cd->acbd", weights, weights, (np.eye(3) - np.outer(u, u)) / r
    )
    return r, g, h


def _prepare_com_distance_hvp(q, weights):
    r, delta = _com_distance_vector(q, weights)
    u = delta / r
    gradient = weights[:, None] * u

    def apply(v):
        direction = np.einsum("a,ac->c", weights, v)
        return weights[:, None] * _norm_hvp(u, r, direction)

    return r, gradient, apply


def _com_distance_hvp(q, v, weights):
    r, gradient, apply = _prepare_com_distance_hvp(q, weights)
    return r, gradient, apply(v)


def _quotient_hvp(a, ga, ha, b, gb, hb, v):
    da, db = np.sum(ga * v), np.sum(gb * v)
    hvp = ha / b - (ga * db + gb * da + a * hb) / b**2
    hvp += 2 * a * gb * db / b**3
    return hvp


def _angle_hvp(q, v, atoms):
    a, b, c = atoms
    if min(a, b, c) < 0 or max(a, b, c) >= len(q):
        raise ValueError("angle atom index out of range")
    x, y = q[a] - q[b], q[c] - q[b]
    rx, ry = np.linalg.norm(x), np.linalg.norm(y)
    if min(rx, ry) < 1e-12:
        raise ValueError("angle derivative is undefined for coincident atoms")
    u, w = x / rx, y / ry
    cosine = np.clip(np.dot(u, w), -1.0, 1.0)
    sine = np.sqrt(max(0.0, 1 - cosine * cosine))
    if sine < 1e-10:
        raise ValueError("angle derivative is undefined at a linear geometry")
    gradient = np.zeros_like(q)
    gradient[a] = (cosine * u - w) / (rx * sine)
    gradient[c] = (cosine * w - u) / (ry * sine)
    gradient[b] = -gradient[a] - gradient[c]
    dx, dy = v[a] - v[b], v[c] - v[b]
    drx, dry = np.dot(u, dx), np.dot(w, dy)
    du, dw = (dx - u * drx) / rx, (dy - w * dry) / ry
    dcosine = np.dot(du, w) + np.dot(u, dw)
    dsine = -cosine * dcosine / sine
    hvp = np.zeros_like(q)
    hvp[a] = ((dcosine * u + cosine * du - dw) / (rx * sine)
              - gradient[a] * (drx / rx + dsine / sine))
    hvp[c] = ((dcosine * w + cosine * dw - du) / (ry * sine)
              - gradient[c] * (dry / ry + dsine / sine))
    hvp[b] = -hvp[a] - hvp[c]
    return float(np.arccos(cosine)), gradient, hvp


class CollectiveVariable:
    dimension = 1
    units = ("dimensionless",)
    periods = (None,)

    def __init__(self, estimator="centroid", name=None):
        if estimator not in ("centroid", "bead_average"):
            raise ValueError("geometric CV estimator must be centroid or bead_average")
        self.estimator = estimator
        self.name = name or type(self).__name__

    def value_and_jacobian(self, q):
        q = _coordinates(q)
        p = len(q)
        if self.estimator == "centroid":
            value, grad = self.centroid_value_gradient(q.mean(axis=0))
            jac = np.broadcast_to(grad[None, None] / p, (1,) + q.shape).copy()
        else:
            values, grads = zip(*(self.centroid_value_gradient(x) for x in q), strict=False)
            value, jac = float(np.mean(values)), np.asarray(grads)[None] / p
        return CVResult(np.atleast_1d(value), jac)

    def value(self, q):
        return _value_without_jacobian(self, q)

    def _semantic_common(self):
        cls = type(self)
        return (
            cls.__module__,
            cls.__qualname__,
            getattr(self, "estimator", None),
            tuple(self.units),
            tuple(self.periods),
        )

    def semantic_signature(self) -> tuple:
        """Return a canonical structural identity tuple for analysis/validation."""
        return self._semantic_common() + ((),)

    def native_descriptor(self, natoms: int) -> dict:
        """Lower this CV to a ``Coordinate<false>`` descriptor dict or raise ``NotNative``."""
        from .lowering import NotNative

        raise NotNative(f"CV {type(self).__name__} requires the Python path")


class _AffineCoordinate(CollectiveVariable):
    """Shared evaluation of a constant Cartesian coefficient matrix.

    Implementations return their own gradient array so callers can modify the
    result without changing the CV. Public classes keep their exact types and
    their existing coefficient construction and override semantics.
    """

    constant_gradient = True
    linear = True
    _shape_error = "Projection coordinate shape does not match System"

    def centroid_value_gradient(self, q):
        gradient = self._affine_gradient()
        if np.shape(q) != gradient.shape:
            raise ValueError(self._shape_error)
        return float(np.sum(gradient * q) - self.origin), gradient

    def centroid_value_gradient_hessian(self, q):
        value, gradient = self.centroid_value_gradient(q)
        return value, gradient, np.zeros((len(q), 3, len(q), 3))

    def centroid_value_gradient_hvp(self, q, v):
        """Return value, centroid gradient and Hessian times ``v[N,3]``."""
        q, v = _hvp_arguments(q, v)
        if _hessian_overridden(self, _AffineCoordinate):
            return _hessian_hvp(self, q, v)
        value, gradient = self.centroid_value_gradient(q)
        return value, gradient, np.zeros_like(q)


class _PeriodicCellCV:
    """Share immutable fixed-cell data without silently caching stale arrays."""

    _pbc_as_tuple = False

    def _bind_geometry(self, cell, pbc):
        from ..core.geometry import FixedCellGeometry

        self._geometry = FixedCellGeometry(cell, pbc)

    @property
    def cell(self):
        return self._geometry.cell

    @cell.setter
    def cell(self, value):
        self._bind_geometry(value, self.pbc)

    @property
    def pbc(self):
        flags = self._geometry.pbc
        return tuple(bool(flag) for flag in flags) if self._pbc_as_tuple else flags

    @pbc.setter
    def pbc(self, value):
        self._bind_geometry(self.cell, value)


class Distance(CollectiveVariable):
    units = ("bohr",)

    def __init__(self, atoms, **kwargs):
        super().__init__(**kwargs)
        if len(atoms) != 2:
            raise ValueError("distance atoms must have length 2")
        self.atoms = _indices(atoms)

    def centroid_value_gradient(self, q):
        return _distance(q, *self.atoms)

    def centroid_value_gradient_hessian(self, q):
        return _distance(q, *self.atoms, hessian=True)

    def centroid_value_gradient_hvp(self, q, v):
        """Return value, centroid gradient and H@v in O(N) storage/work.

        ``q`` and ``v`` have shape ``[N,3]``; no ring-bead factor is applied.
        A custom Hessian override keeps its explicit dense compatibility path.
        """
        q, v = _hvp_arguments(q, v)
        if _hessian_overridden(self, Distance):
            return _hessian_hvp(self, q, v)
        return _distance_hvp(q, v, *self.atoms)

    def semantic_signature(self) -> tuple:
        if type(self) is not Distance:
            return self._semantic_common() + ((),)
        return self._semantic_common() + (self.atoms,)

    def native_descriptor(self, natoms: int) -> dict:
        from .lowering import check_unmodified_native, pair_weights

        check_unmodified_native(self, Distance, _BUILTIN_CV_METHODS[Distance], "Distance CV")
        return {"estimator": self.estimator, "kind": "norm", "weights": pair_weights(self.atoms, natoms)}


class PeriodicDistance(_PeriodicCellCV, Distance):
    """Minimum-image distance in a fixed cell, away from image-switch seams.

    The ring centroid is computed from continuous, unwrapped bead positions.
    Atom-wise wrapped input must first be unwrapped by the caller.
    """

    _pbc_as_tuple = True

    def __init__(self, atoms, cell, pbc=(True, True, True), **kwargs):
        super().__init__(atoms, **kwargs)
        self._bind_geometry(cell, pbc)

    def centroid_value_gradient_hessian(self, q):
        return _distance(q, *self.atoms, hessian=True, geometry=self._geometry)

    def centroid_value_gradient_hvp(self, q, v):
        """Analytic H@v on the selected, fixed minimum-image branch."""
        q, v = _hvp_arguments(q, v)
        if _hessian_overridden(self, PeriodicDistance):
            return _hessian_hvp(self, q, v)
        return _distance_hvp(q, v, *self.atoms, geometry=self._geometry)

    def centroid_value_gradient(self, q):
        # Preserve the historical extension point for subclasses/instances
        # overriding the Hessian method, but avoid O(N^2) work for built-ins.
        if ("centroid_value_gradient_hessian" in self.__dict__
                or getattr(type(self), "centroid_value_gradient_hessian", None)
                is not _BUILTIN_CV_METHODS[PeriodicDistance]["centroid_value_gradient_hessian"]):
            value, gradient, _ = self.centroid_value_gradient_hessian(q)
            return value, gradient
        return _distance(q, *self.atoms, geometry=self._geometry)

    def semantic_signature(self) -> tuple:
        if type(self) is not PeriodicDistance:
            return self._semantic_common() + ((),)
        cell = None if self.cell is None else tuple(self.cell.ravel())
        return self._semantic_common() + ((self.atoms, cell, tuple(self.pbc)),)

    def native_descriptor(self, natoms: int) -> dict:
        from .lowering import cell_descriptor, check_unmodified_native, validate_atoms

        check_unmodified_native(
            self, PeriodicDistance, _BUILTIN_CV_METHODS[PeriodicDistance], "PeriodicDistance CV"
        )
        ids = validate_atoms(self.atoms, natoms, 2, "periodic distance")
        if ids[0] == ids[1]:
            raise ValueError("periodic distance atoms must be distinct")
        return {
            "estimator": self.estimator,
            "kind": "periodic_norm",
            "atoms": ids,
            "cell": cell_descriptor(self._geometry),
        }


class _SurfaceProjection(_AffineCoordinate):
    """Linear COM projection in an unwrapped, fixed Cartesian frame."""

    units = ("bohr",)
    _shape_error = "surface CV coordinates do not match its System"

    def __init__(self, atoms, masses, direction, origin=0.0, reference_atoms=None, **kwargs):
        super().__init__(**kwargs)
        self.atoms = _indices(atoms)
        self.reference_atoms = () if reference_atoms is None else _indices(reference_atoms)
        raw_masses = np.asarray(masses)
        if raw_masses.dtype.kind not in "iuf":
            raise ValueError("surface CV masses must be real numerical values")
        self.masses = np.asarray(raw_masses, dtype=float)
        if self.masses.ndim != 1 or not np.isfinite(self.masses).all() or np.any(self.masses <= 0):
            raise ValueError("surface CV masses must be finite and positive")
        for indices in (self.atoms, self.reference_atoms):
            if len(set(indices)) != len(indices) or any(i < 0 or i >= len(self.masses) for i in indices):
                raise ValueError("surface CV atom groups need distinct in-range indices")
        if not self.atoms or (reference_atoms is not None and not self.reference_atoms):
            raise ValueError("surface CV atom groups must be nonempty")
        if set(self.atoms).intersection(self.reference_atoms):
            raise ValueError("surface CV adsorbate and reference groups must be disjoint")
        raw_direction = np.asarray(direction)
        if raw_direction.shape != (3,) or raw_direction.dtype.kind not in "iuf":
            raise ValueError("surface CV direction must be a real three-vector")
        direction = np.asarray(raw_direction, dtype=float)
        norm = float(np.linalg.norm(direction))
        if not np.isfinite(direction).all() or not np.isfinite(norm) or norm < 1e-12:
            raise ValueError("surface CV direction must be finite and nonzero")
        self.direction = direction / norm
        if isinstance(origin, (bool, np.bool_)) or not np.isscalar(origin) or np.iscomplexobj(origin):
            raise ValueError("surface CV origin must be a finite plane offset in bohr")
        self.origin = float(origin)
        if not np.isfinite(self.origin):
            raise ValueError("surface CV origin must be finite")
        self.weights = np.zeros(len(self.masses))
        for sign, indices in ((1, self.atoms), (-1, self.reference_atoms)):
            if indices:
                ids = list(indices)
                self.weights[ids] = sign * self.masses[ids] / self.masses[ids].sum()
        self.gradient = self.weights[:, None] * self.direction[None]

    def _affine_gradient(self):
        return self.gradient.copy()

    def semantic_signature(self) -> tuple:
        if type(self) not in (SurfaceHeight, SurfaceLateral):
            return self._semantic_common() + ((),)
        gradient = self._affine_gradient()
        return self._semantic_common() + ((gradient.shape, tuple(gradient.ravel()), self.origin),)

    def native_descriptor(self, natoms: int) -> dict:
        from .lowering import NotNative, check_unmodified_native

        if type(self) not in (SurfaceHeight, SurfaceLateral):
            raise NotNative(f"CV {type(self).__name__} requires the Python path")
        check_unmodified_native(
            self,
            type(self),
            {
                **_BUILTIN_CV_METHODS[_AffineCoordinate],
                "_affine_gradient": _BUILTIN_CV_METHODS[_SurfaceProjection]["_affine_gradient"],
            },
            "surface projection",
        )
        gradient = np.asarray(self._affine_gradient(), float)
        if gradient.shape != (natoms, 3):
            raise ValueError("surface CV coordinates do not match its System")
        return {
            "estimator": self.estimator,
            "kind": "linear",
            "weights": gradient.ravel().tolist(),
            "constant": -float(self.origin),
        }


class SurfaceHeight(_SurfaceProjection):
    """Signed adsorbate COM height above a fixed-normal surface plane.

    With ``reference_atoms``, subtract their mass-weighted COM projection;
    otherwise the plane is ``normal . r = origin``. The normal is normalized
    once and does not rotate with surface motion. Group and ring coordinates
    must be unwrapped before averaging; no minimum image is applied.
    """

    def __init__(self, atoms, masses, normal=(0, 0, 1), origin=0.0, reference_atoms=None, **kwargs):
        super().__init__(atoms, masses, normal, origin, reference_atoms, **kwargs)
        self.normal = self.direction


class SurfaceLateral(_SurfaceProjection):
    """Continuous COM displacement along a chosen surface migration direction.

    The coordinate is deliberately not reduced modulo the cell. It describes
    a local migration path, including one crossing a cell boundary; users
    must provide a connected unwrapped geometry and specify the basin limits.
    """

    def __init__(self, atoms, masses, direction=(1, 0, 0), origin=0.0, reference_atoms=None, **kwargs):
        super().__init__(atoms, masses, direction, origin, reference_atoms, **kwargs)


class BondDifference(CollectiveVariable):
    units = ("bohr",)

    def __init__(self, atoms=None, bonds=None, **kwargs):
        super().__init__(**kwargs)
        if bonds is None:
            if atoms is None or len(atoms) != 3:
                raise ValueError("bond_difference needs three atoms or two bonds")
            bonds = [atoms[:2], atoms[1:]]
        if len(bonds) != 2 or any(len(b) != 2 for b in bonds):
            raise ValueError("bond_difference bonds must be [[i,j],[k,l]]")
        self.bonds = tuple(_indices(b) for b in bonds)

    def centroid_value_gradient(self, q):
        a, ga = _distance(q, *self.bonds[0])
        b, gb = _distance(q, *self.bonds[1])
        return a - b, ga - gb

    def centroid_value_gradient_hessian(self, q):
        a, ga, ha = _distance(q, *self.bonds[0], hessian=True)
        b, gb, hb = _distance(q, *self.bonds[1], hessian=True)
        return a - b, ga - gb, ha - hb

    def centroid_value_gradient_hvp(self, q, v):
        """Contract the two distance Hessians without allocating either."""
        q, v = _hvp_arguments(q, v)
        if _hessian_overridden(self, BondDifference):
            return _hessian_hvp(self, q, v)
        _check_hvp_gradient_override(
            self, _BUILTIN_CV_METHODS[BondDifference]["centroid_value_gradient"],
            _BUILTIN_CV_METHODS[BondDifference]["centroid_value_gradient_hvp"],
        )
        a, ga, ha = _distance_hvp(q, v, *self.bonds[0])
        b, gb, hb = _distance_hvp(q, v, *self.bonds[1])
        return a - b, ga - gb, ha - hb

    def semantic_signature(self) -> tuple:
        if type(self) is not BondDifference:
            return self._semantic_common() + ((),)
        return self._semantic_common() + (self.bonds,)

    def native_descriptor(self, natoms: int) -> dict:
        from .lowering import check_unmodified_native, pair_weights

        check_unmodified_native(
            self, BondDifference, _BUILTIN_CV_METHODS[BondDifference], "BondDifference CV"
        )
        return {
            "estimator": self.estimator,
            "kind": "difference",
            "weights": pair_weights(self.bonds[0], natoms),
            "other": pair_weights(self.bonds[1], natoms),
        }


class Cartesian(CollectiveVariable):
    """A Cartesian component, useful for model systems and restrained sampling."""

    units = ("bohr",)
    constant_gradient = True

    def __init__(self, atom, axis=0, **kwargs):
        super().__init__(**kwargs)
        self.atom = _indices([atom])[0]
        self.axis = {"x": 0, "y": 1, "z": 2}.get(axis, axis)
        if (
            isinstance(self.axis, bool)
            or not isinstance(self.axis, (int, np.integer))
            or self.axis not in (0, 1, 2)
        ):
            raise ValueError("Cartesian axis must be x, y, z, 0, 1 or 2")

    def centroid_value_gradient(self, q):
        if self.atom < 0 or self.atom >= len(q):
            raise ValueError("Cartesian atom index out of range")
        g = np.zeros_like(q)
        g[self.atom, self.axis] = 1.0
        return float(q[self.atom, self.axis]), g

    def centroid_value_gradient_hessian(self, q):
        value, gradient = self.centroid_value_gradient(q)
        return value, gradient, np.zeros((len(q), 3, len(q), 3))

    def centroid_value_gradient_hvp(self, q, v):
        """The Cartesian coordinate has an identically zero Hessian."""
        q, v = _hvp_arguments(q, v)
        if _hessian_overridden(self, Cartesian):
            return _hessian_hvp(self, q, v)
        value, gradient = self.centroid_value_gradient(q)
        return value, gradient, np.zeros_like(q)

    def semantic_signature(self) -> tuple:
        if type(self) is not Cartesian:
            return self._semantic_common() + ((),)
        return self._semantic_common() + ((self.atom, self.axis),)

    def native_descriptor(self, natoms: int) -> dict:
        from .lowering import check_unmodified_native

        check_unmodified_native(self, Cartesian, _BUILTIN_CV_METHODS[Cartesian], "Cartesian CV")
        if self.atom < 0 or self.atom >= natoms:
            raise ValueError("Cartesian CV atom out of range")
        weights = np.zeros((natoms, 3))
        weights[self.atom, self.axis] = 1.0
        return {"estimator": self.estimator, "kind": "linear", "weights": weights.ravel().tolist()}


class Angle(CollectiveVariable):
    units = ("radian",)

    def __init__(self, atoms, **kwargs):
        super().__init__(**kwargs)
        if len(atoms) != 3 or len(set(atoms)) != 3:
            raise ValueError("angle needs three distinct atoms")
        self.atoms = _indices(atoms)

    def centroid_value_gradient(self, q):
        a, b, c = self.atoms
        if min(a, b, c) < 0 or max(a, b, c) >= len(q):
            raise ValueError("angle atom index out of range")
        x, y = q[a] - q[b], q[c] - q[b]
        rx, ry = np.linalg.norm(x), np.linalg.norm(y)
        if min(rx, ry) < 1e-12:
            raise ValueError("angle derivative is undefined for coincident atoms")
        u, v = x / rx, y / ry
        cosine = np.clip(np.dot(u, v), -1.0, 1.0)
        sine = np.sqrt(max(0.0, 1 - cosine * cosine))
        if sine < 1e-10:
            raise ValueError("angle derivative is undefined at a linear geometry")
        g = np.zeros_like(q)
        g[a] = (cosine * u - v) / (rx * sine)
        g[c] = (cosine * v - u) / (ry * sine)
        g[b] = -g[a] - g[c]
        return float(np.arccos(cosine)), g

    def centroid_value_gradient_hvp(self, q, v):
        """Differentiate the analytic angle gradient along ``v[N,3]``."""
        q, v = _hvp_arguments(q, v)
        if hasattr(self, "centroid_value_gradient_hessian"):
            return _hessian_hvp(self, q, v)
        _check_hvp_gradient_override(
            self, _BUILTIN_CV_METHODS[Angle]["centroid_value_gradient"],
            _BUILTIN_CV_METHODS[Angle]["centroid_value_gradient_hvp"],
        )
        return _angle_hvp(q, v, self.atoms)

    def semantic_signature(self) -> tuple:
        if type(self) is not Angle:
            return self._semantic_common() + ((),)
        return self._semantic_common() + (self.atoms,)

    def native_descriptor(self, natoms: int) -> dict:
        from .lowering import NotNative, check_unmodified_native, validate_atoms

        check_unmodified_native(self, Angle, _BUILTIN_CV_METHODS[Angle], "Angle CV")
        if hasattr(self, "centroid_value_gradient_hessian"):
            raise NotNative("custom angle Hessian requires the Python path")
        ids = validate_atoms(self.atoms, natoms, 3, "angle")
        if len(set(ids)) != 3:
            raise ValueError("angle needs three distinct atoms")
        return {"estimator": self.estimator, "kind": "angle", "atoms": ids, "cell": None}


class COMDistance(CollectiveVariable):
    units = ("bohr",)

    def __init__(self, fragments, masses, **kwargs):
        super().__init__(**kwargs)
        if len(fragments) != 2 or any(not len(f) for f in fragments):
            raise ValueError("COM distance requires two nonempty fragments")
        self.fragments = tuple(_indices(f) for f in fragments)
        flat = [a for f in self.fragments for a in f]
        if len(set(flat)) != len(flat) or min(flat) < 0 or max(flat) >= len(masses):
            raise ValueError("COM fragments must contain distinct in-range atoms")
        self.masses = np.asarray(masses, dtype=float)
        if (
            self.masses.ndim != 1
            or not np.isfinite(self.masses).all()
            or np.any(self.masses <= 0)
        ):
            raise ValueError("COM masses must be finite and positive")
        self.weights = np.zeros(len(masses))
        for sign, f in zip((1, -1), self.fragments, strict=False):
            f = np.asarray(f)
            self.weights[f] = sign * self.masses[f] / self.masses[f].sum()

    def centroid_value_gradient_hessian(self, q):
        return _com_distance(q, self.weights, 2)

    def centroid_value_gradient_hvp(self, q, v):
        """Apply the COM norm Hessian using one weighted direction sum."""
        q, v = _hvp_arguments(q, v)
        if _hessian_overridden(self, COMDistance):
            return _hessian_hvp(self, q, v)
        return _com_distance_hvp(q, v, self.weights)

    def centroid_value_gradient(self, q):
        if (not _builtin_methods(self, COMDistance, "centroid_value_gradient_hessian")
                or np.shape(q) != (len(self.weights), 3)):
            # Preserve the existing extension point and malformed-input errors.
            r, g, _ = self.centroid_value_gradient_hessian(q)
            return r, g
        return _com_distance(q, self.weights, 1)

    def semantic_signature(self) -> tuple:
        if type(self) is not COMDistance:
            return self._semantic_common() + ((),)
        return self._semantic_common() + ((self.fragments, tuple(self.weights)),)

    def native_descriptor(self, natoms: int) -> dict:
        from .lowering import check_unmodified_native

        check_unmodified_native(self, COMDistance, _BUILTIN_CV_METHODS[COMDistance], "COMDistance CV")
        if len(self.weights) != natoms:
            raise ValueError("COM distance weights do not match System")
        return {"estimator": self.estimator, "kind": "norm", "weights": self.weights.tolist()}


from ..core.errors import PyRPMDError


class RPMDrateBranchError(PyRPMDError, ValueError):
    """A rate umbrella attempted to leave the regular reaction-coordinate branch."""

    def __init__(self, s0, s1):
        denominator = float(s0 - s1)
        self.branch = {"s0": float(s0), "s1": float(s1),
                       "denominator": denominator,
                       "branch": "beyond_singular_surface", "regular": False}
        super().__init__(f"RPMDrate umbrella left the regular branch: s0-s1={denominator:g}")

    def __reduce__(self):
        return (type(self), (self.branch["s0"], self.branch["s1"]))


def _check_rate_branch(coordinate, s0, s1):
    denominator = s0 - s1
    if coordinate.regular_branch_only and denominator <= 1e-10:
        raise RPMDrateBranchError(s0, s1)
    if abs(denominator) < 1e-10:
        raise ValueError("RPMDrate xi is singular where s0=s1")


class RPMDrateCoordinate(CollectiveVariable):
    """xi=s0/(s0-s1), including atom-permuted equivalent transition states.

    Match RPMDrate _surface.f90 exactly: s1=min_m max_n values[n,m], where n
    labels equivalent TSs and m labels paired bond changes. Gradient/Hessian
    use the selected branch. Branch ties are piecewise nondifferentiable;
    finite-difference derivative tests must avoid these seams.
    """

    units = ("dimensionless",)

    def __init__(
        self,
        fragments,
        masses,
        reference,
        forming_bonds,
        breaking_bonds,
        rinf,
        equivalent_paths=None,
        regular_branch_only=False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if self.estimator != "centroid":
            raise ValueError("RPMDrate rate coordinate requires centroid estimator")
        self.regular_branch_only = bool(regular_branch_only)
        self.com = COMDistance(fragments, masses)
        self.masses = np.asarray(masses, float)
        self.reference = np.asarray(reference, float)
        self.forming = tuple(_indices(b) for b in forming_bonds)
        self.breaking = tuple(_indices(b) for b in breaking_bonds)
        if not self.forming or len(self.forming) != len(self.breaking):
            raise ValueError(
                "RPMDrate coordinate needs equally many nonempty forming/breaking bonds"
            )
        self.rinf = float(rinf)
        if not np.isfinite(self.rinf) or self.rinf <= 0:
            raise ValueError("rinf must be positive")
        self.reference_difference = [
            _distance(self.reference, *f)[0] - _distance(self.reference, *b)[0]
            for f, b in zip(self.forming, self.breaking, strict=False)
        ]
        identity = tuple(range(len(self.masses)))
        self.permutations = [identity]
        partition = {frozenset(f) for f in self.com.fragments}
        for entry in equivalent_paths or ():
            if isinstance(entry, dict):
                if set(entry) != {"permutation"}:
                    raise ValueError(
                        "equivalent path tables accept only an atom permutation"
                    )
                entry = entry["permutation"]
            permutation = _indices(entry)
            if sorted(permutation) != list(identity):
                raise ValueError(
                    "equivalent path must be a complete 0-based atom permutation"
                )
            if permutation in self.permutations:
                raise ValueError(
                    "duplicate equivalent atom permutation (identity is already included)"
                )
            if not np.allclose(
                self.masses, self.masses[list(permutation)], rtol=1e-10, atol=1e-8
            ):
                raise ValueError(
                    "equivalent atom permutation must preserve isotope masses"
                )
            moved = {frozenset(permutation[i] for i in f) for f in self.com.fragments}
            if moved != partition:
                raise ValueError(
                    "equivalent atom permutation must preserve the reactant partition"
                )
            self.permutations.append(permutation)
        self.paths = [
            (
                tuple(tuple(p[i] for i in b) for b in self.forming),
                tuple(tuple(p[i] for i in b) for b in self.breaking),
            )
            for p in self.permutations
        ]
        # The entire reference geometry is permuted together with its bond
        # labels; every mapped reference bond length therefore stays the same.
        # Evaluating mapped bonds at the unpermuted TS would be incorrect.

    def surfaces(self, q):
        return _rate_surfaces(self, q, 2)

    def centroid_value_gradient_hessian(self, q):
        a, ga, ha, s1, g1, h1 = self.surfaces(q)
        b, gb, hb = a - s1, ga - g1, ha - h1
        _check_rate_branch(self, a, s1)
        h = (
            ha / b
            - (
                np.einsum("ac,bd->acbd", ga, gb)
                + np.einsum("ac,bd->acbd", gb, ga)
                + a * hb
            )
            / b**2
        )
        h += 2 * a * np.einsum("ac,bd->acbd", gb, gb) / b**3
        return a / b, ga / b - a * gb / b**2, h

    def centroid_value_gradient_hvp(self, q, v):
        """Apply the selected rate-branch Hessian without a dense matrix.

        The min/max tie rule and singularity checks match ``surfaces`` and
        the diagnostic Hessian. Derivatives are one-sided branch derivatives
        at a branch tie, exactly as for the retained Hessian interface.
        """
        q, v = _hvp_arguments(q, v)
        if _hessian_overridden(self, RPMDrateCoordinate):
            return _hessian_hvp(self, q, v)
        a, ga, ha, s1, g1, h1 = _rate_surfaces_hvp(self, q, v)
        b, gb, hb = a - s1, ga - g1, ha - h1
        _check_rate_branch(self, a, s1)
        hvp = _quotient_hvp(a, ga, ha, b, gb, hb, v)
        return a / b, ga / b - a * gb / b**2, hvp

    def centroid_value_gradient(self, q):
        if (not _builtin_methods(self, RPMDrateCoordinate, "centroid_value_gradient_hessian")
                or not _builtin_rate_surfaces(self)
                or np.shape(q) != (len(self.com.weights), 3)):
            s, g, _ = self.centroid_value_gradient_hessian(q)
            return s, g
        a, ga, s1, g1 = _rate_surfaces(self, q, 1)
        b, gb = a - s1, ga - g1
        _check_rate_branch(self, a, s1)
        return a / b, ga / b - a * gb / b**2

    def dividing_surface(self, xi):
        return RateSurface(self, float(xi))

    def branch(self, q):
        """Report the centroid's branch of xi=s0/(s0-s1).

        Umbrella sampling assumes the regular branch s0-s1>0, where xi grows
        monotonically from reactants through the TS. Beyond the singular
        surface s0=s1 (far along the product channel) xi jumps to -inf and
        then returns toward ~1/3; an umbrella centered past the TS then no
        longer restrains the geometry. Values there are not on the same
        reaction coordinate and must not enter a rate PMF.
        """
        ring = np.asarray(q, float)
        centroid = ring.mean(axis=0) if ring.ndim == 3 else ring
        s0, s1 = _rate_surfaces(self, centroid, 0)
        denominator = s0 - s1
        regular = bool(denominator > 1e-10)
        return {
            "s0": float(s0), "s1": float(s1), "denominator": float(denominator),
            "xi": float(s0 / denominator) if abs(denominator) > 1e-10 else None,
            "branch": "regular" if regular else "beyond_singular_surface",
            "regular": regular,
        }

    def semantic_signature(self) -> tuple:
        if type(self) is not RPMDrateCoordinate:
            return self._semantic_common() + ((),)
        return self._semantic_common() + (
            (self.com.semantic_signature(), self.rinf, tuple(self.reference_difference), tuple(self.paths)),
        )

    def native_descriptor(self, natoms: int) -> dict:
        from .lowering import NotNative, check_unmodified_native, pair_weights

        check_unmodified_native(
            self,
            RPMDrateCoordinate,
            _BUILTIN_CV_METHODS[RPMDrateCoordinate],
            "rate coordinate",
        )
        if type(self.com) is not COMDistance:
            raise NotNative("custom rate-coordinate COM requires the Python path")
        check_unmodified_native(
            self.com, COMDistance, _BUILTIN_CV_METHODS[COMDistance], "rate-coordinate COM"
        )
        if len(self.com.weights) != natoms:
            raise ValueError("rate-coordinate COM size mismatch")
        if self.estimator != "centroid":
            raise NotNative("rate CV must use centroid")
        return {
            "estimator": self.estimator,
            "kind": "rate",
            "weights": self.com.weights.tolist(),
            "rinf": self.rinf,
            "regular_branch_only": self.regular_branch_only,
            "paths": [
                [
                    {
                        "forming": pair_weights(f, natoms),
                        "breaking": pair_weights(b, natoms),
                        "reference": r,
                    }
                    for f, b, r in zip(forming, breaking, self.reference_difference, strict=False)
                ]
                for forming, breaking in self.paths
            ],
        }


class RateSurface(CollectiveVariable):
    units = ("bohr",)

    def __init__(self, coordinate, xi):
        super().__init__(estimator="centroid", name="rate_dividing_surface")
        self.coordinate = coordinate
        self.xi = float(xi)

    def centroid_value_gradient_hessian(self, q):
        s0, g0, h0, s1, g1, h1 = self.coordinate.surfaces(q)
        a = self.xi
        return (1 - a) * s0 + a * s1, (1 - a) * g0 + a * g1, (1 - a) * h0 + a * h1

    def centroid_value_gradient_hvp(self, q, v):
        """Apply the linear combination of the two rate-surface Hessians."""
        q, v = _hvp_arguments(q, v)
        if _hessian_overridden(self, RateSurface):
            return _hessian_hvp(self, q, v)
        s0, g0, h0, s1, g1, h1 = _rate_surfaces_hvp(self.coordinate, q, v)
        a = self.xi
        return (1 - a) * s0 + a * s1, (1 - a) * g0 + a * g1, (1 - a) * h0 + a * h1

    def centroid_value_gradient(self, q):
        if (not _builtin_methods(self, RateSurface, "centroid_value_gradient_hessian")
                or not _builtin_rate_surfaces(self.coordinate)
                or np.shape(q) != (len(self.coordinate.com.weights), 3)):
            s, g, _ = self.centroid_value_gradient_hessian(q)
            return s, g
        s0, g0, s1, g1 = _rate_surfaces(self.coordinate, q, 1)
        a = self.xi
        return (1 - a) * s0 + a * s1, (1 - a) * g0 + a * g1

    def semantic_signature(self) -> tuple:
        if type(self) is not RateSurface:
            return self._semantic_common() + ((),)
        return self._semantic_common() + ((self.coordinate.semantic_signature(), self.xi),)

    def native_descriptor(self, natoms: int) -> dict:
        from .lowering import NotNative, check_unmodified_native

        check_unmodified_native(self, RateSurface, _BUILTIN_CV_METHODS[RateSurface], "rate surface")
        if type(self.coordinate) is not RPMDrateCoordinate:
            raise NotNative("custom rate coordinate requires the Python path")
        return {
            "estimator": self.estimator,
            "kind": "surface",
            "coordinate": self.coordinate.native_descriptor(natoms),
            "xi": self.xi,
        }


class CVStack:
    def __init__(self, cvs):
        if not cvs:
            raise ValueError("at least one CV is required")
        self.cvs = tuple(cvs)
        self.dimension = sum(c.dimension for c in cvs)
        self.units = tuple(u for c in cvs for u in c.units)
        self.periods = tuple(p for c in cvs for p in c.periods)

    def value_and_jacobian(self, q):
        rs = [c.value_and_jacobian(q) for c in self.cvs]
        return CVResult(
            np.concatenate([r.value for r in rs]),
            np.concatenate([r.jacobian for r in rs], axis=0),
        )

    def value(self, q):
        if (not _builtin_methods(self, CVStack, "value_and_jacobian")
                or not all(_can_skip_jacobian(cv) for cv in self.cvs)):
            return self.value_and_jacobian(q).value
        # Historically this calls each child's value_and_jacobian, not its
        # possibly independent value override. Keep the complete stack path
        # for plugins, including its derivative-shape errors.
        return np.concatenate([_value_without_jacobian(cv, q) for cv in self.cvs])

    def semantic_signature(self) -> tuple:
        return ("stack", tuple(cv_semantic_signature(c) for c in self.cvs))

    def native_descriptor(self, natoms: int) -> dict:
        from .lowering import NotNative

        raise NotNative("CVStack lowers per-component via cv_descriptors")


def cv_semantic_signature(cv) -> tuple:
    """Return a CV's semantic signature, falling back safely for custom plugin CVs."""
    fn = getattr(cv, "semantic_signature", None)
    if callable(fn):
        return fn()
    cls = type(cv)
    return (
        cls.__module__,
        cls.__qualname__,
        getattr(cv, "estimator", None),
        tuple(getattr(cv, "units", ())),
        tuple(getattr(cv, "periods", ())),
    )


# Retain the original method identities so a class-level monkeypatch also
# disables a shortcut. No mutable CV data or coordinate results are cached.
_VALUE_ONLY_TYPES = (
    Distance, PeriodicDistance, BondDifference, Cartesian,
    COMDistance, RPMDrateCoordinate, RateSurface,
)
_BUILTIN_CV_METHODS = {
    cls: {
        name: getattr(cls, name)
        for name in (
            "value", "value_and_jacobian", "centroid_value_gradient",
            "centroid_value_gradient_hessian", "centroid_value_gradient_hvp",
            "surfaces", "_affine_gradient",
        )
        if hasattr(cls, name)
    }
    for cls in (*_VALUE_ONLY_TYPES, Angle, CVStack, _AffineCoordinate, _SurfaceProjection)
}
CVStack._NATIVE_METHODS = _BUILTIN_CV_METHODS[CVStack]


def _builtin_methods(cv, cls, *names):
    return type(cv) is cls and all(
        name not in cv.__dict__
        and getattr(cls, name, None) is _BUILTIN_CV_METHODS[cls][name]
        for name in names
    )


def _builtin_rate_surfaces(coordinate):
    return (
        _builtin_methods(coordinate, RPMDrateCoordinate, "surfaces")
        and _builtin_methods(coordinate.com, COMDistance, "centroid_value_gradient_hessian")
    )


def _can_skip_jacobian(cv):
    cls = type(cv)
    if (cls not in _VALUE_ONLY_TYPES
            or not _builtin_methods(cv, cls, *_BUILTIN_CV_METHODS[cls])):
        return False
    if cls in (RPMDrateCoordinate, RateSurface):
        coordinate = cv.coordinate if cls is RateSurface else cv
        return _builtin_rate_surfaces(coordinate)
    return True


def _rate_transition(coordinate, q):
    """Select the historical min(max(path)) branch, validating every bond."""
    values = []
    for forming, breaking in coordinate.paths:
        row = []
        for ref, f, b in zip(coordinate.reference_difference, forming, breaking, strict=False):
            # Validate every branch in the same order, including unselected
            # coincident bonds. np.argmin/argmax retain the original tie rule.
            rf, _ = _distance_vector(q, *f)
            rb, _ = _distance_vector(q, *b)
            row.append(ref - rf + rb)
        values.append(row)
    values = np.asarray(values)
    bond = int(np.argmin(np.max(values, axis=0)))
    transition_state = int(np.argmax(values[:, bond]))
    s1 = float(values[transition_state, bond])
    forming, breaking = coordinate.paths[transition_state]
    return s1, forming[bond], breaking[bond]


def _rate_surfaces(coordinate, q, derivatives):
    if derivatives == 2:
        # surfaces() has always called this nested extension point.
        com = coordinate.com.centroid_value_gradient_hessian(q)
    else:
        com = _com_distance(q, coordinate.com.weights, derivatives)
    entry = (coordinate.rinf - com[0],) + tuple(-x for x in com[1:])
    s1, forming, breaking = _rate_transition(coordinate, q)
    if derivatives == 0:
        return entry + (s1,)
    f = _distance(q, *forming, hessian=derivatives == 2)
    b = _distance(q, *breaking, hessian=derivatives == 2)
    return entry + (s1,) + tuple(-gf + gb for gf, gb in zip(f[1:], b[1:], strict=False))


def _rate_surfaces_hvp(coordinate, q, v):
    if not _builtin_methods(coordinate, RPMDrateCoordinate, "surfaces"):
        s0, g0, h0, s1, g1, h1 = coordinate.surfaces(q)
        return (s0, g0, np.einsum("acbd,bd->ac", h0, v),
                s1, g1, np.einsum("acbd,bd->ac", h1, v))
    evaluate = getattr(coordinate.com, "centroid_value_gradient_hvp", None)
    com = (evaluate(q, v) if callable(evaluate)
           else _hessian_hvp(coordinate.com, q, v))
    entry = (coordinate.rinf - com[0],) + tuple(-x for x in com[1:])
    s1, forming, breaking = _rate_transition(coordinate, q)
    f = _distance_hvp(q, v, *forming)
    b = _distance_hvp(q, v, *breaking)
    return entry + (s1,) + tuple(-gf + gb for gf, gb in zip(f[1:], b[1:], strict=False))


def _prepare_builtin_rate_hvp(cv, q):
    """Prepare a builtin rate metric before its gradient-dependent direction.

    Capture only this call's three norm geometries and selected rate branch.
    Nothing is stored on a CV or reused at another centroid. Exact types and
    original method identities are required at every nested extension point;
    custom CVs continue through the public HVP/Hessian compatibility protocol.
    """
    cls = type(cv)
    if cls not in (RPMDrateCoordinate, RateSurface):
        return None
    if not _builtin_methods(cv, cls, *_BUILTIN_CV_METHODS[cls]):
        return None
    coordinate = cv.coordinate if cls is RateSurface else cv
    if (not _builtin_methods(coordinate, RPMDrateCoordinate,
                             *_BUILTIN_CV_METHODS[RPMDrateCoordinate])
            or not _builtin_methods(coordinate.com, COMDistance,
                                    *_BUILTIN_CV_METHODS[COMDistance])):
        return None
    q = _hvp_centroid(q)
    radius, com_gradient, com_hvp = _prepare_com_distance_hvp(q, coordinate.com.weights)
    a, ga = coordinate.rinf - radius, -com_gradient
    s1, forming, breaking = _rate_transition(coordinate, q)
    _, gf, forming_hvp = _prepare_distance_hvp(q, *forming)
    _, gbr, breaking_hvp = _prepare_distance_hvp(q, *breaking)
    g1 = -gf + gbr
    if cls is RateSurface:
        xi = cv.xi
        gradient = (1 - xi) * ga + xi * g1

        def apply(v):
            h0 = -com_hvp(v)
            h1 = -forming_hvp(v) + breaking_hvp(v)
            return (1 - xi) * h0 + xi * h1
    else:
        b, gb = a - s1, ga - g1
        _check_rate_branch(coordinate, a, s1)
        gradient = ga / b - a * gb / b**2

        def apply(v):
            ha = -com_hvp(v)
            h1 = -forming_hvp(v) + breaking_hvp(v)
            return _quotient_hvp(a, ga, ha, b, gb, ha - h1, v)

    return gradient, apply


def _centroid_builtin_value(cv, q):
    cls = type(cv)
    if cls in (Distance, PeriodicDistance):
        geometry = cv._geometry if cls is PeriodicDistance else None
        return _distance_vector(q, *cv.atoms, geometry=geometry)[0]
    if cls is BondDifference:
        a = _distance_vector(q, *cv.bonds[0])[0]
        b = _distance_vector(q, *cv.bonds[1])[0]
        return a - b
    if cls is Cartesian:
        if cv.atom < 0 or cv.atom >= len(q):
            raise ValueError("Cartesian atom index out of range")
        return float(q[cv.atom, cv.axis])
    if cls is COMDistance:
        return _com_distance(q, cv.weights, 0)[0]
    if cls is RPMDrateCoordinate:
        a, s1 = _rate_surfaces(cv, q, 0)
        b = a - s1
        _check_rate_branch(cv, a, s1)
        return a / b
    s0, s1 = _rate_surfaces(cv.coordinate, q, 0)
    return (1 - cv.xi) * s0 + cv.xi * s1


def _value_without_jacobian(cv, q):
    cls = type(cv)
    if not _can_skip_jacobian(cv):
        return cv.value_and_jacobian(q).value
    coordinate = cv.coordinate if cls is RateSurface else cv
    ring = _coordinates(q)
    # Preserve historical errors for empty rings or a mismatched COM system.
    if (not len(ring)
            or cls is COMDistance and ring.shape[1] != len(cv.weights)
            or cls in (RPMDrateCoordinate, RateSurface)
            and ring.shape[1] != len(coordinate.com.weights)):
        return cv.value_and_jacobian(q).value
    if cv.estimator == "centroid":
        value = _centroid_builtin_value(cv, ring.mean(axis=0))
    else:
        value = float(np.mean([_centroid_builtin_value(cv, bead) for bead in ring]))
    return np.atleast_1d(value)


class PythonCV:
    """Full-ring plugin protocol; factory returns a CV with explicit metadata.

    The plugin receives a read-only StateView-like object and returns a CVResult
    or (value,jacobian). Its metadata units must be canonical atomic units.
    """

    def __init__(self, factory, params, system, estimator="full_ring", name=None):
        from ..potentials.python import import_object

        self.plugin = import_object(factory)(**params)
        attr = factory.rsplit(":", 1)[-1]
        self.system = system
        self.name = name or attr
        self.estimator = estimator
        meta = getattr(self.plugin, "metadata", None)

        def field(n, default):
            if meta is None:
                return getattr(self.plugin, n, default)
            return (
                meta.get(n, default)
                if isinstance(meta, dict)
                else getattr(meta, n, default)
            )

        dimension = field("dimension", 1)
        if (
            isinstance(dimension, bool)
            or not isinstance(dimension, (int, np.integer))
            or dimension < 1
        ):
            raise ValueError("Python CV dimension must be a positive integer")
        self.dimension = int(dimension)
        self.units = tuple(field("units", ("dimensionless",) * self.dimension))
        self.periods = tuple(field("periods", (None,) * self.dimension))
        if len(self.units) != self.dimension or len(self.periods) != self.dimension:
            raise ValueError("Python CV metadata dimensions disagree")
        if not all(
            u in ("bohr", "hartree", "radian", "dimensionless") for u in self.units
        ):
            raise ValueError(
                "Python CV must declare canonical AU/radian/dimensionless output units"
            )
        if any(p is not None and (not np.isfinite(p) or p <= 0) for p in self.periods):
            raise ValueError("CV periods must be positive finite numbers or None")
        if estimator not in ("centroid", "bead_average", "full_ring"):
            raise ValueError("unknown Python CV estimator")

    def value_and_jacobian(self, q):
        q = _coordinates(q)
        view = q.view()
        view.flags.writeable = False
        masses = self.system.masses.view()
        masses.flags.writeable = False
        cell = None if self.system.cell is None else self.system.cell.view()
        if cell is not None:
            cell.flags.writeable = False
        state = SimpleNamespace(
            q=view,
            masses=masses,
            cell=cell,
            pbc=self.system.pbc,
            fixed_atoms=self.system.fixed_atoms,
            atom_ids=self.system.atom_ids,
            step_index=0,
            time_au=0.0,
        )
        result = self.plugin.value_and_jacobian(state)
        if hasattr(result, "value"):
            value, jac = result.value, result.jacobian
        else:
            value, jac = result
        value, jac = np.asarray(value, float), np.asarray(jac, float)
        if value.shape != (self.dimension,) or jac.shape != (self.dimension,) + q.shape:
            raise ValueError("custom CV must return [D] and [D,P,N,3]")
        if not np.isfinite(value).all() or not np.isfinite(jac).all():
            raise ValueError("custom CV returned non-finite values or derivatives")
        return CVResult(value, jac)

    def value(self, q):
        return self.value_and_jacobian(q).value

    def semantic_signature(self) -> tuple:
        cls = type(self)
        return (
            cls.__module__,
            cls.__qualname__,
            getattr(self, "estimator", None),
            tuple(self.units),
            tuple(self.periods),
            (),
        )

    def native_descriptor(self, natoms: int) -> dict:
        from .lowering import NotNative

        raise NotNative(f"CV {type(self).__name__} requires the Python path")




def make_cv(spec, system):
    if hasattr(spec, "value_and_jacobian"):
        return spec
    from ..core.units import parse_quantity

    kind = spec.get("kind", "distance")
    kwargs = {"estimator": spec.get("estimator", "centroid"), "name": spec.get("name")}
    periodic = bool(np.any(getattr(system, "pbc", False)))
    if periodic and kind in ("com_distance", "rpmdrate", "rpmdrate_xi"):
        raise ValueError("Periodic COM/reaction CV needs an explicit molecular image convention; use a periodic distance or continuous projection")
    if kind in ("dihedral", "periodic_dihedral", "coordination", "periodic_coordination", "rmsd", "path", "torchscript"):
        import importlib
        adv = importlib.import_module(".advanced_cv", __package__)
        CoordinationNumber, Dihedral, PathCV, RMSD, TorchScriptCV = (
            adv.CoordinationNumber, adv.Dihedral, adv.PathCV, adv.RMSD, adv.TorchScriptCV,
        )

        geometry = {}
        if kind.startswith("periodic_"):
            if not periodic:
                raise ValueError(f"{kind} requires periodic System boundaries")
            geometry = {"cell": system.cell, "pbc": system.pbc}
        if kind.endswith("dihedral"):
            return Dihedral(spec["atoms"], **geometry, **kwargs)
        if kind.endswith("coordination"):
            return CoordinationNumber(spec["group_a"], spec.get("group_b"),
                                      r0=parse_quantity(spec["r0"], "length"),
                                      exponent=spec.get("exponent", 6), **geometry, **kwargs)
        if kind in ("rmsd", "path"):
            options = {"atoms": spec.get("atoms"), "weights": spec.get("weights"),
                       "align": spec.get("align", "optimal"), **kwargs}
            if kind == "rmsd":
                return RMSD(spec["reference"], **options)
            return PathCV(spec["references"], path_lambda=spec["path_lambda"],
                          scale=parse_quantity(spec.get("scale", 1.0), "length"),
                          component=spec.get("component", "both"), **options)
        return TorchScriptCV(spec["model"], dimension=spec.get("dimension", 1),
                             units=spec.get("units"), periods=spec.get("periods"),
                             device=spec.get("device", "cpu"), **kwargs)
    if kind in ("periodic_angle", "periodic_bond_difference", "periodic_difference"):
        if not periodic:
            raise ValueError(f"{kind} requires periodic System boundaries")
        import importlib
        per = importlib.import_module(".cv_periodic", __package__)
        PeriodicBondDifference, PeriodicAngle = per.PeriodicBondDifference, per.PeriodicAngle

        if kind == "periodic_angle":
            return PeriodicAngle(spec["atoms"], system.cell, system.pbc, **kwargs)
        return PeriodicBondDifference(cell=system.cell, pbc=system.pbc,
            atoms=spec.get("atoms"), bonds=spec.get("bonds"), **kwargs)
    if kind in ("projection", "fractional"):
        import importlib
        per = importlib.import_module(".cv_periodic", __package__)
        LinearProjection, FractionalCoordinate = per.LinearProjection, per.FractionalCoordinate

        options = dict(atom=spec["atom"], masses=system.masses,
                       reference_atoms=spec.get("reference_atoms"), **kwargs)
        options["origin"] = parse_quantity(spec.get("origin", 0.0),
                                           "dimensionless" if kind == "fractional" else "length")
        if kind == "fractional":
            return FractionalCoordinate(axis=spec.get("axis", 0), cell=system.cell,
                                        pbc=system.pbc, **options)
        return LinearProjection(direction=spec["direction"], **options)
    if kind == "distance":
        return Distance(spec["atoms"], **kwargs)
    if kind == "periodic_distance":
        if not any(system.pbc):
            raise ValueError("periodic_distance requires periodic System boundaries")
        return PeriodicDistance(spec["atoms"], system.cell, system.pbc, **kwargs)
    if kind in ("surface_height", "surface_lateral"):
        periodic_axes = np.flatnonzero(system.pbc)
        normal = (0, 0, 1)
        direction = (1, 0, 0)
        if len(periodic_axes) == 2:
            a, b = system.cell[periodic_axes]
            normal = np.cross(a, b)
            direction = a
        common = {
            "origin": parse_quantity(spec.get("origin", 0.0), "length"),
            "reference_atoms": spec.get("reference_atoms"),
            **kwargs,
        }
        if kind == "surface_height":
            return SurfaceHeight(spec["atoms"], system.masses, normal=spec.get("normal", normal), **common)
        return SurfaceLateral(spec["atoms"], system.masses, direction=spec.get("direction", direction), **common)
    if kind in ("difference", "bond_difference"):
        return BondDifference(
            atoms=spec.get("atoms"), bonds=spec.get("bonds"), **kwargs
        )
    if kind == "angle":
        return Angle(spec["atoms"], **kwargs)
    if kind == "cartesian":
        return Cartesian(spec["atom"], spec.get("axis", 0), **kwargs)
    if kind == "com_distance":
        return COMDistance(
            spec.get("fragments", system.fragments), system.masses, **kwargs
        )
    if kind in ("rpmdrate", "rpmdrate_xi"):
        return RPMDrateCoordinate(
            spec.get("fragments", system.fragments),
            system.masses,
            spec.get("reference", system.geometry),
            spec["forming_bonds"],
            spec["breaking_bonds"],
            parse_quantity(spec["rinf"], "length"),
            equivalent_paths=spec.get("equivalent_paths"),
            **kwargs,
        )
    if kind == "python":
        return PythonCV(spec["factory"], spec.get("params", {}), system, **kwargs)
    raise ValueError(f"unknown CV kind: {kind}")


def make_cvs(specs, system, names=None):
    if names is not None:
        by_name = {s["name"]: s for s in specs}
        if len(by_name) != len(specs):
            raise ValueError("CV names must be unique")
        specs = [by_name[n] for n in names]
    return CVStack([make_cv(s, system) for s in specs])

CVStack._NATIVE_STACK_CLS = CVStack

BUILTIN_CV_METHODS = _BUILTIN_CV_METHODS
