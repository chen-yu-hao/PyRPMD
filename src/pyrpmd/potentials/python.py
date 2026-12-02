"""Importable Python and RPMDrate/f2py potential adapters."""

from collections.abc import Mapping
import importlib
import importlib.util
import hashlib
from pathlib import Path
import sys
import numpy as np
from .base import Potential, PESResult, PotentialError, coordinates, validate_result
from ..geometry import validate_cell_pbc
from ..constants import BOHR_ANGSTROM, EV_TO_AU as EV_HARTREE, KB_AU


def import_object(name):
    if not isinstance(name, str) or ":" not in name:
        raise ValueError("factory must be module:object")
    module, obj = name.rsplit(":", 1)
    if module.endswith(".py") or module.endswith(".so"):
        path = Path(module).resolve()
        if not path.is_file():
            raise ValueError(f"plugin file does not exist: {path}")
        module_name = (
            path.name.split(".")[0]
            if path.suffix == ".so"
            else "_pyrpmd_user_" + hashlib.sha256(str(path).encode()).hexdigest()[:20]
        )
        mod = sys.modules.get(module_name)
        if mod is not None and Path(getattr(mod, "__file__", "")).resolve() != path:
            raise ValueError(
                f"plugin module name collision for {module_name}; use distinct extension module names"
            )
        if mod is None:
            spec = importlib.util.spec_from_file_location(module_name, path)
            if spec is None or spec.loader is None:
                raise ValueError(f"cannot load plugin {path}")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = mod
            try:
                spec.loader.exec_module(mod)
            except BaseException:
                sys.modules.pop(module_name, None)
                raise
    else:
        mod = importlib.import_module(module)
    value = mod
    for part in obj.split("."):
        value = getattr(value, part)
    return value


def _resolve_length_unit(unit):
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError(
            f"unsupported provider units (length={unit!r}); "
            "use bohr, angstrom, nm, pm, or another pyrpmd.units length unit"
        )
    token = unit.strip().lower()
    if token in ("pm", "picometer", "picometre"):
        return 0.01 / BOHR_ANGSTROM
    from ..units import unit_factor

    try:
        return unit_factor(unit, "length")
    except ValueError as error:
        raise ValueError(
            f"unsupported provider units (length={unit!r}); "
            "use bohr, angstrom, nm, pm, or another pyrpmd.units length unit"
        ) from error


def _resolve_energy_unit(unit):
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError(
            f"unsupported provider units (energy={unit!r}); "
            "use hartree, eV, kcal/mol, kJ/mol, cm^-1, K, or another pyrpmd.units energy unit"
        )
    token = unit.strip().lower()
    if token in ("k", "kelvin"):
        return KB_AU
    from ..units import unit_factor

    try:
        return unit_factor(unit, "energy")
    except ValueError as error:
        raise ValueError(
            f"unsupported provider units (energy={unit!r}); "
            "use hartree, eV, kcal/mol, kJ/mol, cm^-1, K, or another pyrpmd.units energy unit"
        ) from error


def unit_factors(units):
    units = units or {}
    if not isinstance(units, Mapping):
        raise ValueError("unsupported provider units; expected a mapping")
    length = units.get("positions", units.get("length", "bohr"))
    energy = units.get("energy", "hartree")
    return _resolve_length_unit(length), _resolve_energy_unit(energy)


def _normalize_single_frame_result(result, atom_shape):
    """Validate and unpack one single-frame [N,3] callback result."""
    if isinstance(result, (tuple, list)):
        if len(result) not in (2, 3, 4, 5):
            raise PotentialError(
                "single-frame PES must return (energy, forces[, status[, message[, virial]]])"
            )
        energy = result[0]
        forces = result[1]
        status = result[2] if len(result) >= 3 else None
        message = result[3] if len(result) >= 4 else None
        virial = result[4] if len(result) >= 5 else None
    elif isinstance(result, PESResult) or all(hasattr(result, k) for k in ("energy", "forces")):
        energy = result.energy
        forces = result.forces
        status = getattr(result, "status", None)
        message = getattr(result, "messages", getattr(result, "message", None))
        virial = getattr(result, "virial", None)
    else:
        raise PotentialError("PES result does not implement the energy/forces contract")

    e_arr = np.asarray(energy)
    f_arr = np.asarray(forces)
    if e_arr.dtype.kind not in "fiu" or f_arr.dtype.kind not in "fiu":
        raise PotentialError("PES energy/forces must be real numerical arrays")
    if e_arr.shape not in ((), (1,)):
        raise PotentialError(
            f"single-frame PES energy must be a scalar or shape (1,), got {e_arr.shape}"
        )
    if f_arr.shape != tuple(atom_shape):
        raise PotentialError(
            f"single-frame PES forces shape mismatch: expected {tuple(atom_shape)}, got {f_arr.shape}"
        )
    e_val = float(e_arr.reshape(()))
    f_val = np.array(f_arr, dtype=np.float64, copy=True)

    if status is None:
        st_val = 0
    else:
        st_arr = np.asarray(status)
        if (
            st_arr.dtype.kind not in "iu"
            or st_arr.shape not in ((), (1,))
            or int(st_arr.reshape(())) < 0
            or int(st_arr.reshape(())) > np.iinfo(np.int32).max
        ):
            raise PotentialError("PES status must be a nonnegative int32 scalar")
        st_val = int(st_arr.reshape(()))

    if message is None:
        msg_val = ""
    elif isinstance(message, (tuple, list)):
        if len(message) != 1:
            raise PotentialError("single-frame PES messages must have length 1")
        msg_val = str(message[0])
    else:
        msg_val = str(message)

    if virial is None:
        v_val = None
    else:
        v_arr = np.asarray(virial)
        if v_arr.dtype.kind not in "fiu" or v_arr.shape != (3, 3):
            raise PotentialError("single-frame PES virial must be a real [3,3] array")
        v_val = np.array(v_arr, dtype=np.float64, copy=True)

    return e_val, f_val, st_val, msg_val, v_val


class PythonPotential(Potential):
    def __init__(self, obj, *, units=None, derivative="force", cell=None, pbc=None, batched=True):
        if not (callable(obj) or callable(getattr(obj, "evaluate", None))):
            raise TypeError("Python factory must return callable or PES provider")
        if derivative not in ("force", "gradient"):
            raise ValueError("derivative must be force or gradient")
        if not (isinstance(batched, (bool, np.bool_)) or batched == "auto"):
            raise ValueError("batched must be True, False, or 'auto'")
        self.obj = obj
        self.fn = obj.evaluate if hasattr(obj, "evaluate") else obj
        self.length_factor, self.energy_factor = unit_factors(units)
        self.sign = -1 if derivative == "gradient" else 1
        self.batched = "auto" if batched == "auto" else bool(batched)
        self._resolved_batched = None if self.batched == "auto" else self.batched
        self.metadata = dict(getattr(obj, "metadata", {}) or {})
        if self.metadata.get("requires_atomic_units") is True and (
            self.length_factor != 1 or self.energy_factor != 1 or self.sign != 1
        ):
            raise PotentialError("This Python provider requires atomic units and derivative='force'")
        self.metadata.setdefault("thread_safety", "context_serial")
        self.metadata.setdefault("execution_device", "cpu")
        self.cell, self.pbc = validate_cell_pbc(cell, pbc)
        self._periodic_kwargs = self._check_periodic_contract(self.pbc)

    def _check_periodic_contract(self, pbc):
        """Accept either explicit periodic contract, never infer one from a cell."""
        if not pbc.any():
            return False
        if self.metadata.get("supports_pbc") is True:
            if not callable(getattr(self.obj, "bind_system", None)):
                raise PotentialError("Periodic Python PES must implement bind_system(system)")
            return False
        elif (self.metadata.get("periodic") is True
              or self.metadata.get("boundary_conditions") == "periodic"):
            return True
        else:
            raise PotentialError(
                "Periodic Python PES must declare metadata['periodic']=True with "
                "evaluate(q, *, cell, pbc), or metadata['supports_pbc']=True with bind_system(system)"
            )

    def bind_system(self, system):
        """Bind either provider-unit evaluation or a canonical-AU callback."""
        get = system.get if isinstance(system, dict) else lambda key, default=None: getattr(system, key, default)
        cell, pbc = validate_cell_pbc(get("cell"), get("pbc"))
        periodic_kwargs = self._check_periodic_contract(pbc)
        bind = getattr(self.obj, "bind_system", None)
        if callable(bind):
            bind(system)
        # Commit adapter state only after validation and the callback succeed.
        # User callbacks remain responsible for their own failure side effects.
        self.cell, self.pbc = cell, pbc
        self._periodic_kwargs = periodic_kwargs

    def set_cell(self, cell):
        """Update a fully periodic cell without reinitializing the provider.

        The keyword evaluation contract receives the new provider-unit cell
        on its next call. An object bound through ``supports_pbc`` must also
        implement an explicit canonical-AU ``set_cell(cell_bohr)`` callback;
        rebinding the full System each step could reset stateful models.
        """
        new_cell, _ = validate_cell_pbc(cell, self.pbc)
        if new_cell is None or not self.pbc.all():
            raise PotentialError("variable-cell Python PES requires full periodicity")
        if not self._periodic_kwargs:
            setter = getattr(self.obj, "set_cell", None)
            if not callable(setter):
                raise PotentialError("bound Python PES must implement set_cell(cell_bohr) for NPT")
            setter(new_cell.copy())
        self.cell = new_cell

    def native_binding(self):
        from ..propagation import NativeUnavailableError
        if self.pbc.any():
            raise NativeUnavailableError("periodic Python PES requires the cell-aware Python route")
        if (type(self) is not PythonPotential or self.sign != 1
                or self.length_factor != 1 or self.energy_factor != 1
                or self.batched is not True):
            raise NativeUnavailableError("custom or unit-converting Python PES requires Python")
        if ("evaluate" in self.__dict__ or PythonPotential.evaluate is not _PYTHON_EVALUATE
                or self.fn != (self.obj.evaluate if hasattr(self.obj, "evaluate") else self.obj)):
            raise NativeUnavailableError("overridden Python PES function requires Python")
        factory = getattr(self.obj, "native_binding", None)
        if factory is None:
            raise NativeUnavailableError("Python PES has no explicit native binding")
        return factory()

    def _call_fn(self, q):
        if self.pbc.any() and self._periodic_kwargs:
            return self.fn(
                q,
                cell=self.cell.copy() / self.length_factor,
                pbc=self.pbc.copy(),
            )
        return self.fn(q)

    def _scale_result(self, result, shape):
        result = PESResult(
            result.energy * self.energy_factor,
            result.forces * (self.sign * self.energy_factor / self.length_factor),
            result.status,
            result.messages,
            None if result.virial is None else result.virial * self.energy_factor,
        )
        if self.length_factor == self.energy_factor == self.sign == 1:
            # Multiplication only copied the validated arrays. Keep those
            # independent output buffers without scanning their values again.
            return result
        return validate_result(result, shape, require_success=False)

    def _evaluate_single_frames(self, x_units, shape, *, first_frame=None):
        energies, forces, statuses, messages, virials = [], [], [], [], []
        start = 0
        if first_frame is not None:
            e0, f0, s0, m0, v0 = first_frame
            energies.append(e0)
            forces.append(f0)
            statuses.append(s0)
            messages.append(m0)
            virials.append(v0)
            start = 1
        for frame in x_units[start:]:
            e_i, f_i, s_i, m_i, v_i = _normalize_single_frame_result(
                self._call_fn(frame), shape[1:]
            )
            energies.append(e_i)
            forces.append(f_i)
            statuses.append(s_i)
            messages.append(m_i)
            virials.append(v_i)
        if all(v is None for v in virials):
            virial_arr = None
        elif any(v is None for v in virials):
            raise PotentialError("single-frame PES must return virial consistently across frames")
        else:
            virial_arr = np.stack(virials, axis=0)
        stacked = PESResult(
            np.asarray(energies, dtype=np.float64),
            np.stack(forces, axis=0),
            np.asarray(statuses, dtype=np.int32),
            tuple(messages),
            virial_arr,
        )
        validated = validate_result(stacked, shape, require_success=False)
        return self._scale_result(validated, shape)

    def evaluate(self, x):
        x = coordinates(x)
        x_units = x / self.length_factor
        if self._resolved_batched is True:
            result = validate_result(self._call_fn(x_units), x.shape, require_success=False)
            return self._scale_result(result, x.shape)
        if self._resolved_batched is False:
            return self._evaluate_single_frames(x_units, x.shape)
        # batched == "auto": try batched [B,N,3] first; only fall back to
        # single-frame [N,3] on structural/shape mismatch, never on NaN/Inf.
        batched_error = None
        try:
            raw = self._call_fn(x_units)
        except (ValueError, IndexError, TypeError, AssertionError) as error:
            batched_error = error
        else:
            try:
                validated = validate_result(raw, x.shape, require_success=False)
            except PotentialError as error:
                message = str(error)
                if (
                    "shape mismatch" not in message
                    and "energy/forces contract" not in message
                    and "must return energy" not in message
                ):
                    raise
                batched_error = error
            else:
                self._resolved_batched = True
                return self._scale_result(validated, x.shape)
        try:
            first_frame = _normalize_single_frame_result(
                self._call_fn(x_units[0]), x.shape[1:]
            )
        except Exception as probe_error:
            if isinstance(batched_error, PotentialError):
                raise batched_error from probe_error
            raise PotentialError(
                f"Python PES failed both batched [B,N,3] and single-frame [N,3] contracts: {probe_error}"
            ) from probe_error
        self._resolved_batched = False
        return self._evaluate_single_frames(x_units, x.shape, first_frame=first_frame)

    def close(self):
        close = getattr(self.obj, "close", None)
        if close:
            close()


# Capture before any later lazy import of the native propagation dispatcher.
_PYTHON_EVALUATE = PythonPotential.evaluate


class RPMDratePotential(Potential):
    """Legacy f2py: q(3,N,P), energy(P), positive gradient(3,N,P), info.

    The adapter is process_serial: Fortran COMMON/module state is not made
    reentrant by instantiating multiple Python wrappers.
    """

    metadata = {
        "provider": "rpmdrate",
        "thread_safety": "process_serial",
        "execution_device": "cpu",
    }

    def __init__(
        self,
        module,
        function="get_potential",
        initializer="initialize_potential",
        with_dimensions=False,
        kwargs=None,
        initializer_kwargs=None,
        units=None,
    ):
        self.fn = import_object(module + ":" + function)
        if initializer:
            init = import_object(module + ":" + initializer)
            status = init(**(initializer_kwargs or {}))
            if status is not None and (
                np.ndim(status) != 0 or not np.isfinite(status) or status != 0
            ):
                raise PotentialError(f"PES initialization failed: {status}")
        self.kwargs = kwargs or {}
        self.with_dimensions = bool(with_dimensions)
        self.length_factor, self.energy_factor = unit_factors(units)

    def evaluate(self, x):
        x = coordinates(x)
        q = np.asfortranarray((x / self.length_factor).transpose(2, 1, 0))
        result = (
            self.fn(q, q.shape[1], q.shape[2], **self.kwargs)
            if self.with_dimensions
            else self.fn(q, **self.kwargs)
        )
        if not isinstance(result, (tuple, list)) or len(result) not in (2, 3):
            raise PotentialError("legacy PES must return (V,dVdq[,info])")
        e, g = result[:2]
        status = 0 if len(result) == 2 else result[2]
        if np.ndim(status) != 0 or not np.isfinite(status) or status != 0:
            raise PotentialError(f"legacy PES failed with info={status}")
        if np.shape(g) != q.shape:
            raise PotentialError("legacy gradient shape mismatch")
        gradient = np.asarray(g).transpose(2, 1, 0)
        if self.energy_factor == self.length_factor == 1:
            # Atomic units: x*1.0/1.0 is exact, so skip the two temporaries.
            energy, forces = np.asarray(e), -gradient
        else:
            energy = np.asarray(e) * self.energy_factor
            forces = -gradient * self.energy_factor / self.length_factor
        return validate_result(PESResult(energy, forces), x.shape)


_RPMDRATE_EVALUATE = RPMDratePotential.evaluate
