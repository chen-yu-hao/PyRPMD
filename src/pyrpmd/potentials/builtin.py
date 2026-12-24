"""Analytic reference models. These are tests/examples, not fitted reaction PESs."""

import math
import numpy as np
from .base import Potential, PotentialError, _fast_pes_result, coordinates, normalize_torch_dtype, register_self_validating_potential
from ..core.geometry import validate_cell_pbc


def _parse_builtin_quantity(value, dimension, *, allow_array=False):
    from ..core.units import parse_quantity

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


def _snapshot_builtin_array(value, name, *, shape=None, nonnegative=False):
    raw = np.asarray(value)
    if (
        raw.dtype.kind not in "fiu"
        or np.iscomplexobj(raw)
        or not np.isfinite(raw).all()
        or (shape is not None and raw.shape != shape)
        or (nonnegative and np.any(raw < 0))
    ):
        raise ValueError(f"invalid tensor workflow {name} parameters")
    return np.array(raw, dtype=np.float64, copy=True)


def _builtin_torch_target(torch, dtype, device):
    target_dtype = normalize_torch_dtype(dtype)
    target_device = torch.device("cpu" if device is None else device)
    return target_dtype, target_device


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
        from .native import builtin_binding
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

    def as_torch_module(self, dtype=None, device="cpu"):
        import torch

        target_dtype, target_device = _builtin_torch_target(torch, dtype, device)

        class _FreeTorchModule(torch.nn.Module):
            metadata = {"batch_independent": True, "analytic_forces": True, "analytic_virial": True}

            def forward(self, q, cell=None, pbc=None):
                return {
                    "energy": q.new_zeros(len(q)),
                    "forces": torch.zeros_like(q),
                    "virial": q.new_zeros((len(q), 3, 3)),
                }

        return _FreeTorchModule().to(device=target_device, dtype=target_dtype).eval()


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

    def as_torch_module(self, dtype=None, device="cpu"):
        import torch

        target_dtype, target_device = _builtin_torch_target(torch, dtype, device)
        provider = self

        class _PeriodicCosineTorchModule(torch.nn.Module):
            metadata = {"batch_independent": True, "analytic_forces": True}

            def __init__(self):
                super().__init__()
                for name, shape in (("height", (3,)), ("inverse", (3, 3)), ("perpendicular", (3, 3))):
                    value = _snapshot_builtin_array(
                        getattr(provider, name),
                        "periodic cosine " + name,
                        shape=shape,
                        nonnegative=name == "height",
                    )
                    self.register_buffer(name, torch.from_numpy(value))
                repeats = np.asarray(provider.repeats)
                if repeats.shape != (3,) or repeats.dtype.kind not in "iu" or np.any(repeats < 1):
                    raise ValueError("periodic cosine repeats must be three positive integers")
                self.register_buffer("repeats", torch.from_numpy(repeats.astype(np.float64)))
                confinement = _snapshot_builtin_array(
                    provider.confinement,
                    "periodic cosine confinement",
                    shape=(),
                    nonnegative=True,
                )
                self.confinement = float(confinement)
                self.maximum_atom = None
                atoms = None
                if provider.atoms is not None:
                    raw_atoms = np.asarray(provider.atoms)
                    if (
                        raw_atoms.ndim != 1
                        or raw_atoms.dtype.kind not in "iu"
                        or not len(raw_atoms)
                        or np.any(raw_atoms < 0)
                        or len(np.unique(raw_atoms)) != len(raw_atoms)
                        or np.any(raw_atoms > np.iinfo(np.int64).max)
                    ):
                        raise ValueError("periodic cosine atoms must be distinct nonnegative indices")
                    self.maximum_atom = int(raw_atoms.max())
                    atoms = torch.from_numpy(raw_atoms.astype(np.int64, copy=True))
                self.register_buffer("atoms", atoms)

            def forward(self, q, cell=None, pbc=None):
                if self.maximum_atom is not None and self.maximum_atom >= q.shape[1]:
                    raise ValueError("periodic_cosine atom index out of range")
                selected = q if self.atoms is None else q[:, self.atoms]
                phase = 2 * torch.pi * (selected @ self.inverse) * self.repeats
                energy = 0.5 * (self.height * (1 - torch.cos(phase))).sum((1, 2))
                gradient = torch.pi * self.height * self.repeats * torch.sin(phase)
                force = -gradient @ self.inverse.T
                if self.confinement:
                    perpendicular = selected @ self.perpendicular
                    energy = energy + 0.5 * self.confinement * perpendicular.square().sum((1, 2))
                    force = force - self.confinement * perpendicular
                if self.atoms is not None:
                    full = torch.zeros_like(q)
                    full[:, self.atoms] = force
                    force = full
                return energy, force

        mod = _PeriodicCosineTorchModule()
        for name in ("height", "inverse", "perpendicular", "repeats"):
            buf = getattr(mod, name)
            setattr(mod, name, buf.to(device=target_device, dtype=target_dtype))
        if mod.atoms is not None:
            mod.atoms = mod.atoms.to(device=target_device)
        return mod.eval()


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

    def as_torch_module(self, dtype=None, device="cpu"):
        import torch

        target_dtype, target_device = _builtin_torch_target(torch, dtype, device)
        provider = self

        class _HarmonicTorchModule(torch.nn.Module):
            metadata = {"batch_independent": True, "analytic_forces": True}

            def __init__(self):
                super().__init__()
                for name in ("k", "center"):
                    value = _snapshot_builtin_array(
                        getattr(provider, name),
                        "harmonic " + name,
                        nonnegative=name == "k",
                    )
                    if value.ndim > 2:
                        raise ValueError("tensor harmonic parameters cannot depend on the frame axis")
                    self.register_buffer(name, torch.from_numpy(value))

            def forward(self, q):
                try:
                    k = torch.broadcast_to(self.k, q.shape[1:])
                    center = torch.broadcast_to(self.center, q.shape[1:])
                except RuntimeError as error:
                    raise ValueError("harmonic k and center must broadcast to [atoms,3]") from error
                difference = q - center
                return 0.5 * (k * difference.square()).sum((1, 2)), -k * difference

        return _HarmonicTorchModule().to(device=target_device, dtype=target_dtype).eval()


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

    def as_torch_module(self, dtype=None, device="cpu"):
        import torch

        target_dtype, target_device = _builtin_torch_target(torch, dtype, device)
        provider = self

        class _MorsePairTorchModule(torch.nn.Module):
            metadata = {"batch_independent": True, "analytic_forces": True}

            def __init__(self):
                super().__init__()
                atoms = tuple(provider.atoms)
                if (
                    len(atoms) != 2
                    or len(set(atoms)) != 2
                    or any(
                        isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) or int(i) < 0
                        for i in atoms
                    )
                ):
                    raise ValueError("invalid tensor workflow morse_pair atoms")
                self.atom_a, self.atom_b = int(atoms[0]), int(atoms[1])
                self.depth = float(_snapshot_builtin_array(provider.depth, "morse_pair depth", shape=()))
                self.alpha = float(_snapshot_builtin_array(provider.alpha, "morse_pair alpha", shape=()))
                self.equilibrium = float(
                    _snapshot_builtin_array(provider.equilibrium, "morse_pair equilibrium", shape=())
                )
                if min(self.depth, self.alpha, self.equilibrium) <= 0.0:
                    raise ValueError("invalid tensor workflow morse_pair parameters")

            def forward(self, q):
                if max(self.atom_a, self.atom_b) >= q.shape[1]:
                    raise ValueError("morse_pair atom index out of range")
                d = q[:, self.atom_a] - q[:, self.atom_b]
                r = torch.linalg.norm(d, dim=1)
                valid = r > 1e-14
                safe_r = torch.where(valid, r, torch.ones_like(r))
                exp_term = torch.exp(-self.alpha * (safe_r - self.equilibrium))
                one_minus_e = 1.0 - exp_term
                v = self.depth * (one_minus_e * one_minus_e)
                dv = 2.0 * self.depth * self.alpha * exp_term * one_minus_e
                fa = -dv[:, None] * d / safe_r[:, None]
                nan_v = torch.full_like(v, float("nan"))
                v = torch.where(valid, v, nan_v)
                fa = torch.where(valid[:, None], fa, torch.full_like(fa, float("nan")))
                f = torch.zeros_like(q)
                f[:, self.atom_a] = fa
                f[:, self.atom_b] = -fa
                return v, f

        return _MorsePairTorchModule().to(device=target_device, dtype=target_dtype).eval()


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

    def as_torch_module(self, dtype=None, device="cpu"):
        import torch

        target_dtype, target_device = _builtin_torch_target(torch, dtype, device)
        provider = self

        class _DoubleWellTorchModule(torch.nn.Module):
            metadata = {"batch_independent": True, "analytic_forces": True}

            def __init__(self):
                super().__init__()
                self.height = float(_snapshot_builtin_array(provider.height, "double_well height", shape=()))
                self.width = float(_snapshot_builtin_array(provider.width, "double_well width", shape=()))
                self.confinement = float(
                    _snapshot_builtin_array(provider.confinement, "double_well confinement", shape=(), nonnegative=True)
                )
                atom, axis = provider.atom, provider.axis
                if (
                    isinstance(atom, (bool, np.bool_))
                    or not isinstance(atom, (int, np.integer))
                    or int(atom) < 0
                    or isinstance(axis, (bool, np.bool_))
                    or not isinstance(axis, (int, np.integer))
                    or int(axis) not in (0, 1, 2)
                    or self.height <= 0.0
                    or self.width <= 0.0
                ):
                    raise ValueError("invalid tensor workflow double_well parameters")
                self.atom = int(atom)
                self.axis = int(axis)

            def forward(self, q):
                if self.atom >= q.shape[1]:
                    raise ValueError("double_well atom index out of range")
                qa = q[:, self.atom, self.axis]
                y = qa / self.width
                y2m1 = y * y - 1.0
                v = self.height * (y2m1 * y2m1)
                f = -self.confinement * q
                vv = 0.5 * self.confinement * (q.square().sum(dim=(1, 2)) - qa * qa)
                f[:, self.atom, self.axis] = -4.0 * self.height * y * y2m1 / self.width
                return v + vv, f

        return _DoubleWellTorchModule().to(device=target_device, dtype=target_dtype).eval()


# Capture at provider-module import, before any optional batch dispatcher is
# loaded. Class-level scientific overrides must not acquire an implicit promise
# that frames are independent merely because the class has a built-in name.
_BUILTIN_EVALUATE = {kind: kind.evaluate for kind in (
    FreePotential, HarmonicPotential, MorsePairPotential,
    DoubleWellPotential, PeriodicCosinePotential,
)}

BUILTIN_EVALUATE = _BUILTIN_EVALUATE
for _cls, _eval_fn in _BUILTIN_EVALUATE.items():
    register_self_validating_potential(_cls, _eval_fn)


def _builtin_params_free(potential, natoms):
    return "free", {}


def _builtin_params_harmonic(potential, natoms):
    parameters = {}
    for name in ("k", "center"):
        value = np.asarray(getattr(potential, name))
        if value.ndim > 2:
            from .native import native_unavailable_error
            raise native_unavailable_error("native harmonic parameters cannot depend on the frame axis")
        parameters[name] = np.broadcast_to(value, (natoms, 3)).ravel().tolist()
    return "harmonic", parameters


def _builtin_params_morse(potential, natoms):
    return "morse_pair", {
        "atoms": np.asarray(potential.atoms).tolist(), "depth": potential.depth,
        "alpha": potential.alpha, "equilibrium": potential.equilibrium,
    }


def _builtin_params_double_well(potential, natoms):
    return "double_well", {
        name: getattr(potential, name)
        for name in ("height", "width", "atom", "axis", "confinement")
    }


def _builtin_params_periodic_cosine(potential, natoms):
    return "periodic_cosine", {
        "inverse": np.asarray(potential.inverse).ravel().tolist(),
        "height": np.asarray(potential.height).tolist(),
        "repeats": np.asarray(potential.repeats).tolist(),
        "perpendicular": np.asarray(potential.perpendicular).ravel().tolist(),
        "atoms": None if potential.atoms is None else np.asarray(potential.atoms).tolist(),
        "confinement": potential.confinement,
    }


from .native import register_builtin_adapter as _register_builtin_adapter
for _cls, _pfn, _is_harm in (
    (FreePotential, _builtin_params_free, False),
    (HarmonicPotential, _builtin_params_harmonic, True),
    (MorsePairPotential, _builtin_params_morse, False),
    (DoubleWellPotential, _builtin_params_double_well, False),
    (PeriodicCosinePotential, _builtin_params_periodic_cosine, False),
):
    _register_builtin_adapter(
        _cls,
        evaluate_fn=_BUILTIN_EVALUATE[_cls],
        native_binding_fn=_BUILTIN_NATIVE_BINDING,
        parameters_fn=_pfn,
        is_harmonic=_is_harm,
    )
