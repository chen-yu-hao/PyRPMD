"""Fixed-cell geometric CVs and continuous linear migration coordinates.

Distances/angles use shortest lattice images. Projections remain unwrapped:
one local migration barrier must not jump to a different surface when a bead
or an entire centroid crosses the simulation-cell boundary.
"""

from __future__ import annotations

import numpy as np

from .cv import (
    PeriodicDistance,  # noqa: F401
    BondDifference, Angle, _indices, _distance,
    _AffineCoordinate, _PeriodicCellCV, _hvp_arguments, _distance_hvp,
    _hessian_hvp, _angle_hvp, _check_hvp_gradient_override,
)
from ..core.geometry import validate_cell_pbc


# Keep the historical import path as an alias to the public factory's class.
# Value, gradient and optional Hessian evaluation now have one implementation.


class PeriodicBondDifference(_PeriodicCellCV, BondDifference):
    def __init__(self, cell, pbc, **kwargs):
        super().__init__(**kwargs)
        self._bind_geometry(cell, pbc)

    def centroid_value_gradient(self, q):
        a, ga = _distance(q, *self.bonds[0], geometry=self._geometry)
        b, gb = _distance(q, *self.bonds[1], geometry=self._geometry)
        return a - b, ga - gb

    def centroid_value_gradient_hessian(self, q):
        a, ga, ha = _distance(q, *self.bonds[0], hessian=True, geometry=self._geometry)
        b, gb, hb = _distance(q, *self.bonds[1], hessian=True, geometry=self._geometry)
        return a - b, ga - gb, ha - hb

    def centroid_value_gradient_hvp(self, q, v):
        """Apply each bond's minimum-image Hessian on its selected branch."""
        q, v = _hvp_arguments(q, v)
        if ("centroid_value_gradient_hessian" in self.__dict__
                or type(self).centroid_value_gradient_hessian is not _PERIODIC_DIFFERENCE_HESSIAN):
            return _hessian_hvp(self, q, v)
        _check_hvp_gradient_override(
            self, _PERIODIC_DIFFERENCE_GRADIENT, _PERIODIC_DIFFERENCE_HVP,
        )
        a, ga, ha = _distance_hvp(q, v, *self.bonds[0], geometry=self._geometry)
        b, gb, hb = _distance_hvp(q, v, *self.bonds[1], geometry=self._geometry)
        return a - b, ga - gb, ha - hb

    def semantic_signature(self) -> tuple:
        if type(self) is not PeriodicBondDifference:
            return self._semantic_common() + ((),)
        cell = None if self.cell is None else tuple(self.cell.ravel())
        return self._semantic_common() + ((self.bonds, cell, tuple(self.pbc)),)

    def native_descriptor(self, natoms: int) -> dict:
        from .lowering import cell_descriptor, check_unmodified_native, validate_atoms

        check_unmodified_native(
            self,
            PeriodicBondDifference,
            _PERIODIC_DIFFERENCE_NATIVE,
            "periodic bond difference",
        )
        b0 = validate_atoms(self.bonds[0], natoms, 2, "periodic bond difference")
        b1 = validate_atoms(self.bonds[1], natoms, 2, "periodic bond difference")
        if b0[0] == b0[1] or b1[0] == b1[1]:
            raise ValueError("periodic bond difference atoms must be distinct")
        return {
            "estimator": self.estimator,
            "kind": "periodic_difference",
            "bonds": b0 + b1,
            "cell": cell_descriptor(self._geometry),
        }


_PERIODIC_DIFFERENCE_HESSIAN = PeriodicBondDifference.centroid_value_gradient_hessian
_PERIODIC_DIFFERENCE_GRADIENT = PeriodicBondDifference.centroid_value_gradient
_PERIODIC_DIFFERENCE_HVP = PeriodicBondDifference.centroid_value_gradient_hvp
_PERIODIC_DIFFERENCE_NATIVE = {
    "value": PeriodicBondDifference.value,
    "value_and_jacobian": PeriodicBondDifference.value_and_jacobian,
    "centroid_value_gradient": _PERIODIC_DIFFERENCE_GRADIENT,
    "centroid_value_gradient_hessian": _PERIODIC_DIFFERENCE_HESSIAN,
    "centroid_value_gradient_hvp": _PERIODIC_DIFFERENCE_HVP,
}


class PeriodicAngle(_PeriodicCellCV, Angle):
    def __init__(self, atoms, cell, pbc, **kwargs):
        super().__init__(atoms, **kwargs)
        self._bind_geometry(cell, pbc)

    def centroid_value_gradient(self, q):
        a, b, c = self.atoms
        if min(a, b, c) < 0 or max(a, b, c) >= len(q):
            raise ValueError("angle atom index out of range")
        # Within one image branch this is a constant translation, so the
        # ordinary analytic angle gradient is exactly the desired derivative.
        image = np.array(q, dtype=float, copy=True)
        image[a] = q[b] + self._geometry.minimum_image(q[a] - q[b])
        image[c] = q[b] + self._geometry.minimum_image(q[c] - q[b])
        return super().centroid_value_gradient(image)

    def centroid_value_gradient_hvp(self, q, v):
        """Differentiate the angle within the same two image branches."""
        q, v = _hvp_arguments(q, v)
        if hasattr(self, "centroid_value_gradient_hessian"):
            return _hessian_hvp(self, q, v)
        _check_hvp_gradient_override(self, _PERIODIC_ANGLE_GRADIENT, _PERIODIC_ANGLE_HVP)
        a, b, c = self.atoms
        if min(a, b, c) < 0 or max(a, b, c) >= len(q):
            raise ValueError("angle atom index out of range")
        image = q.copy()
        image[a] = q[b] + self._geometry.minimum_image(q[a] - q[b])
        image[c] = q[b] + self._geometry.minimum_image(q[c] - q[b])
        return _angle_hvp(image, v, self.atoms)

    def semantic_signature(self) -> tuple:
        if type(self) is not PeriodicAngle:
            return self._semantic_common() + ((),)
        cell = None if self.cell is None else tuple(self.cell.ravel())
        return self._semantic_common() + ((self.atoms, cell, tuple(self.pbc)),)

    def native_descriptor(self, natoms: int) -> dict:
        from .lowering import NotNative, cell_descriptor, check_unmodified_native, validate_atoms

        check_unmodified_native(self, PeriodicAngle, _PERIODIC_ANGLE_NATIVE, "periodic angle")
        if hasattr(self, "centroid_value_gradient_hessian"):
            raise NotNative("custom periodic angle Hessian requires the Python path")
        ids = validate_atoms(self.atoms, natoms, 3, "periodic angle")
        if len(set(ids)) != 3:
            raise ValueError("angle needs three distinct atoms")
        return {
            "estimator": self.estimator,
            "kind": "angle",
            "atoms": ids,
            "cell": cell_descriptor(self._geometry),
        }


_PERIODIC_ANGLE_GRADIENT = PeriodicAngle.centroid_value_gradient
_PERIODIC_ANGLE_HVP = PeriodicAngle.centroid_value_gradient_hvp
_PERIODIC_ANGLE_NATIVE = {
    "value": PeriodicAngle.value,
    "value_and_jacobian": PeriodicAngle.value_and_jacobian,
    "centroid_value_gradient": _PERIODIC_ANGLE_GRADIENT,
    "centroid_value_gradient_hvp": _PERIODIC_ANGLE_HVP,
}


class LinearProjection(_AffineCoordinate):
    """Unwrapped atom displacement along a unit direction, optionally relative
    to a mass-weighted reference group. Its mass metric is constant.
    """

    units = ("bohr",)

    def __init__(self, atom, direction, masses, reference_atoms=None, origin=0.0, **kwargs):
        super().__init__(**kwargs)
        self.atom = _indices([atom])[0]
        m = np.asarray(masses, dtype=float)
        if m.ndim != 1 or not np.isfinite(m).all() or np.any(m <= 0):
            raise ValueError("Projection requires positive finite atomic masses")
        if self.atom < 0 or self.atom >= len(m):
            raise ValueError("Projection atom index out of range")
        vector = np.asarray(direction)
        if vector.shape != (3,) or vector.dtype.kind not in "iuf":
            raise ValueError("Projection direction must be a real 3-vector")
        vector = vector.astype(float)
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm <= 1e-15:
            raise ValueError("Projection direction must be finite and nonzero")
        self.direction = vector / norm
        self.weights = np.zeros(len(m))
        self.weights[self.atom] = 1.0
        if reference_atoms is not None:
            refs = _indices(reference_atoms)
            if not refs or len(set(refs)) != len(refs) or min(refs) < 0 or max(refs) >= len(m) or self.atom in refs:
                raise ValueError("Projection reference atoms must be distinct, in range and exclude the migrating atom")
            self.weights[list(refs)] = -m[list(refs)] / np.sum(m[list(refs)])
        self.origin = float(origin)
        if not np.isfinite(self.origin):
            raise ValueError("Projection origin must be finite")

    def _affine_gradient(self):
        # Retain the public direction/weight semantics, including the
        # unnormalized reciprocal vector installed by FractionalCoordinate.
        return self.weights[:, None] * self.direction[None]

    def semantic_signature(self) -> tuple:
        if type(self) not in (LinearProjection, FractionalCoordinate):
            return self._semantic_common() + ((),)
        gradient = self._affine_gradient()
        params = (gradient.shape, tuple(gradient.ravel()), self.origin)
        if type(self) is FractionalCoordinate:
            params += (tuple(self.cell.ravel()), tuple(self.pbc))
        return self._semantic_common() + (params,)

    def native_descriptor(self, natoms: int) -> dict:
        from .lowering import NotNative, check_unmodified_native

        if type(self) not in (LinearProjection, FractionalCoordinate):
            raise NotNative(f"CV {type(self).__name__} requires the Python path")
        check_unmodified_native(
            self,
            type(self),
            {
                "value": LinearProjection.value,
                "value_and_jacobian": LinearProjection.value_and_jacobian,
                "centroid_value_gradient": _AffineCoordinate.centroid_value_gradient,
                "centroid_value_gradient_hessian": _AffineCoordinate.centroid_value_gradient_hessian,
                "centroid_value_gradient_hvp": _AffineCoordinate.centroid_value_gradient_hvp,
                "_affine_gradient": LinearProjection._affine_gradient,
            },
            "projection",
        )
        gradient = np.asarray(self._affine_gradient(), float)
        if gradient.shape != (natoms, 3):
            raise ValueError("Projection coordinate shape does not match System")
        return {
            "estimator": self.estimator,
            "kind": "linear",
            "weights": gradient.ravel().tolist(),
            "constant": -float(self.origin),
        }


class FractionalCoordinate(LinearProjection):
    """Continuous fractional coordinate along one reciprocal cell vector.

No modulo operation is applied. Umbrella windows and local rate surfaces
therefore refer to explicit periodic images. Units are dimensionless.
    """

    units = ("dimensionless",)

    def __init__(self, atom, axis, cell, pbc, masses, **kwargs):
        self.cell, self.pbc = validate_cell_pbc(cell, pbc)
        if self.cell is None:
            raise ValueError("Fractional coordinates require a cell")
        axis = {"x": 0, "y": 1, "z": 2}.get(axis, axis)
        if isinstance(axis, (bool, np.bool_)) or not isinstance(axis, (int, np.integer)) or axis not in (0, 1, 2):
            raise ValueError("Fractional coordinate axis must be 0, 1 or 2")
        self.axis = int(axis)
        vector = np.linalg.inv(self.cell)[:, self.axis]
        super().__init__(atom, vector, masses, **kwargs)
        self.direction = vector
