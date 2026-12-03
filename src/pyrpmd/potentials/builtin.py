"""Analytic reference models. These are tests/examples, not fitted reaction PESs."""

import math
import numpy as np
from .base import Potential, PESResult, PotentialError, _fast_pes_result, coordinates
from ..geometry import validate_cell_pbc


def _parse_builtin_quantity(value, dimension, *, allow_array=False):
    from ..units import parse_quantity

    if isinstance(value, str):
        return parse_quantity(value, dimension)
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("Boolean is not a physical quantity")
    if isinstance(value, (int, float, np.integer, np.floating)):
        result = float(value)
        if not np.isfinite(result):
            raise ValueError("Physical quantities must be finite")
        return result
    if isinstance(value, (tuple, list)):
        if (
            len(value) == 2
            and isinstance(value[1], str)
            and not isinstance(value[0], (str, tuple, list, np.ndarray))
        ):
            try:
                return parse_quantity(value, dimension)
            except ValueError:
                if not allow_array:
                    raise
        if allow_array:
            return [
                _parse_builtin_quantity(item, dimension, allow_array=True)
                for item in value
            ]
    if allow_array and isinstance(value, np.ndarray):
        if value.dtype.kind in "iuf":
            if not np.isfinite(value).all():
                raise ValueError("Physical quantities must be finite")
            return value
        if value.dtype.kind in "SUO":
            return np.asarray(
                [
                    _parse_builtin_quantity(item, dimension, allow_array=True)
                    for item in value.tolist()
                ],
                dtype=float,
            )
    if not allow_array:
        return parse_quantity(value, dimension)
    return value


def _needs_quantity_parse(value):
    if isinstance(value, str):
        return True
    if isinstance(value, (tuple, list)):
        return any(_needs_quantity_parse(item) for item in value)
    if isinstance(value, np.ndarray):
        return value.dtype.kind in "SUO"
    return False


def _ensure_builtin_finite(energy, forces):
    # IEEE-754 sum of finite values is finite (unless sum overflows float64,
    # in which case we fall back to exact elementwise checks); any NaN or
    # +/-inf element yields a nonfinite sum (inf + (-inf) == NaN).
    if not (math.isfinite(float(energy.sum())) and math.isfinite(float(forces.sum()))):
        if not (np.isfinite(energy).all() and np.isfinite(forces).all()):
            raise PotentialError("PES reported success with nonfinite energy/forces")


class _BuiltinMetadataDescriptor:
    """Expose trajectory_batch_safe=True only on exact, unmodified builtins.

    Non-data descriptor: assigning ``instance.metadata = {...}`` still shadows
    it cleanly on the instance dict, while subclasses, monkeypatched ``evaluate``
    methods, and frame-dependent HarmonicPotential instances retain ``_base_metadata``
    (preserving both safety checks and ``is`` identity for cached wrappers).
    """

    def __get__(self, instance, owner=None):
        cls = owner if instance is None else type(instance)
        original = _BUILTIN_EVALUATE.get(cls)
        if original is None or cls.evaluate is not original:
            return cls._base_metadata
        if instance is not None:
            if "evaluate" in instance.__dict__:
                return cls._base_metadata
            if cls is HarmonicPotential and (
                instance.k.ndim > 2 or instance.center.ndim > 2
            ):
                return cls._base_metadata
        return cls._safe_metadata


class _BuiltinPotential(Potential):
    metadata = _BuiltinMetadataDescriptor()

    def native_binding(self, natoms=None):
        """Lease a compiled, immutable parameter snapshot for ``natoms``.

        Dynamics supplies its atom count before the first force evaluation.
        Direct callers can provide it explicitly, or omit it after evaluate().
        Only the exact, unmodified built-in evaluator is eligible.
        """
        from ._builtin_native import builtin_binding
        return builtin_binding(self, natoms)


_BUILTIN_NATIVE_BINDING = _BuiltinPotential.native_binding


class FreePotential(_BuiltinPotential):
    _base_metadata = {
        "provider": "free",
        "thread_safety": "reentrant",
        "execution_device": "cpu",
        "periodic": True,
    }
    _safe_metadata = {**_base_metadata, "trajectory_batch_safe": True}

    def evaluate(self, x, *, cell=None, pbc=None):
        x = coordinates(x)
        self._native_natoms = x.shape[1]
        return _fast_pes_result(
            np.zeros(x.shape[0], dtype=np.float64),
            np.zeros_like(x),
            np.zeros((x.shape[0], 3, 3), dtype=np.float64),
        )

    def set_cell(self, cell):
        """The free-particle energy is cell independent; retain a validated cell."""
        self.cell, self.pbc = validate_cell_pbc(cell, [True, True, True])


class PeriodicCosinePotential(_BuiltinPotential):
    """Analytic fixed-lattice reference; not a fitted metal/hydrogen potential.

    Each active atom feels height[a]/2*(1-cos(2*pi*repeats[a]*s[a]))
    along periodic fractional coordinates. The optional confinement is a
    Cartesian harmonic potential in the subspace perpendicular to all periodic
    lattice vectors. A separable cosine model alone does not imply diffusion.
    Parameters use bohr/hartree, including the supplied fixed cell.
    """

    _base_metadata = {
        "provider": "periodic_cosine", "thread_safety": "reentrant",
        "execution_device": "cpu", "periodic": True,
        "model_scope": "analytic_validation_only",
    }
    _safe_metadata = {**_base_metadata, "trajectory_batch_safe": True}

    def __init__(self, cell, pbc=None, height=0.01, repeats=(1, 1, 1), atoms=None, confinement=0.0):
        self.cell, self.pbc = validate_cell_pbc(cell, pbc)
        if self.cell is None or not self.pbc.any():
            raise ValueError("periodic_cosine requires a periodic cell")
        if _needs_quantity_parse(height):
            height = _parse_builtin_quantity(height, "energy", allow_array=True)
        if _needs_quantity_parse(confinement):
            confinement = _parse_builtin_quantity(confinement, "spring", allow_array=False)
        height_value = np.asarray(height)
        if height_value.dtype.kind not in "iuf" or height_value.shape not in ((), (3,)):
            raise ValueError("periodic_cosine height must be a scalar or three energies")
        self.height = np.broadcast_to(height_value.astype(float), (3,)).copy()
        r = np.asarray(repeats)
        if r.shape != (3,) or r.dtype.kind not in "iu" or np.any(r < 1):
            raise ValueError("periodic_cosine repeats must be three positive integers")
        self.repeats = r.copy()
        self.confinement = float(confinement)
        if not np.isfinite(self.height).all() or np.any(self.height < 0) or not np.isfinite(self.confinement) or self.confinement < 0:
            raise ValueError("periodic_cosine energies and confinement must be finite and nonnegative")
        if atoms is None:
            self.atoms = None
        else:
            ids = np.asarray(atoms)
            if ids.ndim != 1 or ids.size == 0 or ids.dtype.kind not in "iu" or np.any(ids < 0) or len(np.unique(ids)) != len(ids):
                raise ValueError("periodic_cosine atoms must be distinct nonnegative integers")
            self.atoms = ids.copy()
        self.inverse = np.linalg.inv(self.cell)
        basis = self.cell[self.pbc]
        self.perpendicular = np.eye(3) - np.linalg.pinv(basis) @ basis
        self.height[~self.pbc] = 0.0

    def evaluate(self, x):
        x = coordinates(x)
        self._native_natoms = x.shape[1]
        if self.atoms is not None and np.max(self.atoms) >= x.shape[1]:
            raise ValueError("periodic_cosine atom index out of range")
        selected = x if self.atoms is None else x[:, self.atoms]
        phase = 2 * np.pi * (selected @ self.inverse) * self.repeats
        e = 0.5 * np.sum(self.height * (1 - np.cos(phase)), axis=(1, 2))
        gradient_fractional = np.pi * self.height * self.repeats * np.sin(phase)
        force = -gradient_fractional @ self.inverse.T
        if self.confinement:
            perpendicular = selected @ self.perpendicular
            e += 0.5 * self.confinement * np.sum(perpendicular * perpendicular, axis=(1, 2))
            force -= self.confinement * perpendicular
        if self.atoms is None:
            forces = np.ascontiguousarray(force, dtype=np.float64)
        else:
            forces = np.zeros_like(x)
            forces[:, self.atoms] = force
        e = np.ascontiguousarray(e, dtype=np.float64)
        _ensure_builtin_finite(e, forces)
        return _fast_pes_result(e, forces)


class HarmonicPotential(_BuiltinPotential):
    _base_metadata = {
        "provider": "harmonic",
        "thread_safety": "reentrant",
        "execution_device": "cpu",
    }
    _safe_metadata = {**_base_metadata, "trajectory_batch_safe": True}

    def __init__(self, k=1.0, center=None):
        if _needs_quantity_parse(k):
            k = _parse_builtin_quantity(k, "spring", allow_array=True)
        if center is not None and _needs_quantity_parse(center):
            center = _parse_builtin_quantity(center, "length", allow_array=True)
        self.k = np.asarray(k, dtype=float)
        self.center = np.asarray(0.0 if center is None else center, dtype=float)
        if (
            not np.isfinite(self.k).all()
            or np.any(self.k < 0)
            or not np.isfinite(self.center).all()
        ):
            raise ValueError("invalid harmonic parameters")

    def evaluate(self, x):
        x = coordinates(x)
        self._native_natoms = x.shape[1]
        d = x if (self.center.ndim == 0 and self.center == 0.0) else (x - self.center)
        kd = self.k * d
        e = 0.5 * np.sum(kd * d, axis=(1, 2))
        f = -kd
        if f.shape != x.shape:
            f = np.broadcast_to(f, x.shape).copy()
        elif not f.flags.c_contiguous:
            f = np.ascontiguousarray(f)
        if not e.flags.c_contiguous:
            e = np.ascontiguousarray(e)
        _ensure_builtin_finite(e, f)
        return _fast_pes_result(e, f)


class MorsePairPotential(_BuiltinPotential):
    _base_metadata = {
        "provider": "morse_pair",
        "thread_safety": "reentrant",
        "execution_device": "cpu",
    }
    _safe_metadata = {**_base_metadata, "trajectory_batch_safe": True}

    def __init__(self, atoms=(0, 1), depth=0.1, alpha=1.0, equilibrium=1.4):
        if _needs_quantity_parse(depth):
            depth = _parse_builtin_quantity(depth, "energy", allow_array=False)
        if _needs_quantity_parse(alpha):
            alpha = _parse_builtin_quantity(alpha, (-1, 0, 0, 0, 0, 0), allow_array=False)
        if _needs_quantity_parse(equilibrium):
            equilibrium = _parse_builtin_quantity(equilibrium, "length", allow_array=False)
        self.atoms = tuple(atoms)
        self.depth = float(depth)
        self.alpha = float(alpha)
        self.equilibrium = float(equilibrium)
        if (
            len(self.atoms) != 2
            or len(set(self.atoms)) != 2
            or min(self.atoms) < 0
            or min(self.depth, self.alpha, self.equilibrium) <= 0
        ):
            raise ValueError("invalid Morse parameters")

    def evaluate(self, x):
        x = coordinates(x)
        self._native_natoms = x.shape[1]
        a, b = self.atoms
        d = x[:, a] - x[:, b]
        r = np.linalg.norm(d, axis=1)
        if np.any(r <= 1e-14):
            raise ValueError("coincident Morse-pair atoms")
        e = np.exp(-self.alpha * (r - self.equilibrium))
        one_minus_e = 1.0 - e
        v = self.depth * (one_minus_e * one_minus_e)
        dv = 2.0 * self.depth * self.alpha * e * one_minus_e
        f = np.zeros_like(x)
        fa = -dv[:, None] * d / r[:, None]
        f[:, a] = fa
        f[:, b] = -fa
        _ensure_builtin_finite(v, f)
        return _fast_pes_result(np.ascontiguousarray(v, dtype=np.float64), f)


class DoubleWellPotential(_BuiltinPotential):
    """Separable Cartesian quartic model for validating barriers and FES only."""

    _base_metadata = {
        "provider": "double_well",
        "thread_safety": "reentrant",
        "execution_device": "cpu",
    }
    _safe_metadata = {**_base_metadata, "trajectory_batch_safe": True}

    def __init__(self, height=0.01, width=1.0, atom=0, axis=0, confinement=0.01):
        if _needs_quantity_parse(height):
            height = _parse_builtin_quantity(height, "energy", allow_array=False)
        if _needs_quantity_parse(width):
            width = _parse_builtin_quantity(width, "length", allow_array=False)
        if _needs_quantity_parse(confinement):
            confinement = _parse_builtin_quantity(confinement, "spring", allow_array=False)
        self.height = float(height)
        self.width = float(width)
        self.atom = int(atom)
        self.axis = int(axis)
        self.confinement = float(confinement)
        if (
            self.height <= 0
            or self.width <= 0
            or self.atom < 0
            or self.axis not in (0, 1, 2)
            or self.confinement < 0
        ):
            raise ValueError("invalid double-well parameters")

    def evaluate(self, x):
        x = coordinates(x)
        self._native_natoms = x.shape[1]
        qa = x[:, self.atom, self.axis]
        y = qa / self.width
        y2m1 = y * y - 1.0
        v = self.height * (y2m1 * y2m1)
        f = -self.confinement * x
        vv = (
            0.5 * self.confinement * np.sum(x * x, axis=(1, 2))
            - 0.5 * self.confinement * (qa * qa)
        )
        f[:, self.atom, self.axis] = -4.0 * self.height * y * y2m1 / self.width
        e = np.ascontiguousarray(v + vv, dtype=np.float64)
        _ensure_builtin_finite(e, f)
        return _fast_pes_result(e, f)


# Capture at provider-module import, before any optional batch dispatcher is
# loaded. Class-level scientific overrides must not acquire an implicit promise
# that frames are independent merely because the class has a built-in name.
_BUILTIN_EVALUATE = {kind: kind.evaluate for kind in (
    FreePotential, HarmonicPotential, MorsePairPotential,
    DoubleWellPotential, PeriodicCosinePotential,
)}
