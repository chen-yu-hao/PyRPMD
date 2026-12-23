"""Importable Python and RPMDrate/f2py potential adapters."""

from collections.abc import Mapping
import importlib
import importlib.util
import hashlib
from pathlib import Path
import sys
import numpy as np
from .base import (
    Potential,
    PESResult,
    PotentialError,
    _ENERGY_ONLY_HINT,
    _fast_pes_result,
    _is_energy_only_output,
    coordinates,
    register_self_validating_potential,
    validate_result,
)
from ..core.geometry import validate_cell_pbc
from ..core.constants import BOHR_ANGSTROM, KB_AU
from ..core.constants import EV_TO_AU as EV_HARTREE  # noqa: F401


def import_object(name):
    from ..core.io import PLUGIN_FILE_SUFFIXES as _PLUGIN_FILE_SUFFIXES, split_plugin_reference

    if not isinstance(name, str):
        raise ValueError("factory must be module:object")
    module, sep, obj = split_plugin_reference(name)
    if not sep or not module or not obj:
        raise ValueError("factory must be module:object")
    if module.lower().endswith(_PLUGIN_FILE_SUFFIXES):
        path = Path(module).resolve()
        if not path.is_file():
            raise ValueError(f"plugin file does not exist: {path}")
        module_name = (
            path.name.split(".")[0]
            if path.suffix.lower() in (".so", ".pyd")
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
    from ..core.units import unit_factor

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
    from ..core.units import unit_factor

    try:
        return unit_factor(unit, "energy")
    except ValueError as error:
        raise ValueError(
            f"unsupported provider units (energy={unit!r}); "
            "use hartree, eV, kcal/mol, kJ/mol, cm^-1, K, or another pyrpmd.units energy unit"
        ) from error


def _resolve_units_kwargs(
    units=None,
    position_unit=None,
    energy_unit=None,
    *,
    default_positions="bohr",
    default_energy="hartree",
):
    if units is not None and (position_unit is not None or energy_unit is not None):
        raise ValueError("specify either units or position_unit/energy_unit, not both")
    if units is None and (position_unit is not None or energy_unit is not None):
        return {
            "positions": default_positions if position_unit is None else position_unit,
            "energy": default_energy if energy_unit is None else energy_unit,
        }
    return units


def unit_factors(units):
    units = units or {}
    if not isinstance(units, Mapping):
        raise ValueError("unsupported provider units; expected a mapping")
    length = units.get("positions", units.get("length", "bohr"))
    energy = units.get("energy", "hartree")
    return _resolve_length_unit(length), _resolve_energy_unit(energy)


def _normalize_single_frame_result(result, atom_shape, *, cell_volume=None):
    """Validate and unpack one single-frame [N,3] callback result."""
    stress = None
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
    elif isinstance(result, Mapping):
        energy = result.get("energy", result.get("energies"))
        forces = result.get("forces")
        if energy is not None and forces is None:
            raise PotentialError(_ENERGY_ONLY_HINT)
        if energy is None or forces is None:
            raise PotentialError("PES result does not implement the energy/forces contract")
        status = result.get("status")
        message = result.get("messages", result.get("message"))
        virial = result.get("virial")
        stress = result.get("stress")
        if virial is not None and stress is not None:
            raise PotentialError("Python PES must return either virial or stress, not both")
    elif isinstance(result, PESResult) or all(hasattr(result, k) for k in ("energy", "forces")):
        energy = result.energy
        forces = result.forces
        status = getattr(result, "status", None)
        message = getattr(result, "messages", getattr(result, "message", None))
        virial = getattr(result, "virial", None)
    elif _is_energy_only_output(result):
        raise PotentialError(_ENERGY_ONLY_HINT)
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

    if stress is not None:
        if cell_volume is None:
            raise PotentialError("PES stress requires a cell")
        s_arr = np.asarray(stress)
        if s_arr.dtype.kind not in "fiu" or s_arr.shape != (3, 3):
            raise PotentialError("single-frame PES stress must be a real [3,3] array")
        v_val = -np.array(s_arr, dtype=np.float64, copy=True) * cell_volume
    elif virial is None:
        v_val = None
    else:
        v_arr = np.asarray(virial)
        if v_arr.dtype.kind not in "fiu" or v_arr.shape != (3, 3):
            raise PotentialError("single-frame PES virial must be a real [3,3] array")
        v_val = np.array(v_arr, dtype=np.float64, copy=True)

    return e_val, f_val, st_val, msg_val, v_val


def _parse_finite_diff_step(step):
    if step is None:
        return None
    if isinstance(step, str):
        from ..core.units import parse_quantity
        value = float(parse_quantity(step, "length"))
    elif isinstance(step, (bool, np.bool_)) or not isinstance(step, (int, float, np.integer, np.floating)):
        raise ValueError("finite_diff_step must be a positive finite length (in bohr or Quantity string)")
    else:
        value = float(step)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("finite_diff_step must be positive and finite")
    return value


def _extract_energy_only(raw, *, expected_batch=None):
    if isinstance(raw, Mapping):
        if "forces" in raw and raw["forces"] is not None:
            raise PotentialError(
                "finite_diff_step is for energy-only potentials; this callable already returns forces"
            )
        raw = raw.get("energy", raw.get("energies"))
        if raw is None:
            raise PotentialError("energy-only PES mapping must contain 'energy' or 'energies'")
    elif isinstance(raw, (tuple, list)):
        raise PotentialError(
            "energy-only PES with finite_diff_step must return energy array/scalar or {'energy': ...}"
        )
    arr = np.asarray(raw)
    if arr.dtype.kind not in "fiu":
        raise PotentialError("PES energy must be a real numerical value")
    arr = np.asarray(arr, dtype=np.float64)
    if expected_batch is None:
        if arr.shape not in ((), (1,)):
            raise PotentialError(
                f"single-frame energy-only PES must return a scalar or shape (1,), got {arr.shape}"
            )
        return float(arr.reshape(()))
    if arr.shape == (expected_batch,):
        return arr
    if arr.shape == (expected_batch, 1):
        return arr.reshape(expected_batch)
    raise PotentialError(
        f"PES result shape mismatch: expected energy[{expected_batch}], got {arr.shape}"
    )


class PythonPotential(Potential):
    def __init__(
        self,
        obj,
        *,
        units=None,
        position_unit=None,
        energy_unit=None,
        derivative="force",
        cell=None,
        pbc=None,
        batched="auto",
        finite_diff_step=None,
    ):
        if not (callable(obj) or callable(getattr(obj, "evaluate", None))):
            raise TypeError("Python factory must return callable or PES provider")
        if derivative not in ("force", "gradient"):
            raise ValueError("derivative must be force or gradient")
        if not (isinstance(batched, (bool, np.bool_)) or batched == "auto"):
            raise ValueError("batched must be True, False, or 'auto'")
        self.finite_diff_step = _parse_finite_diff_step(finite_diff_step)
        if self.finite_diff_step is not None and derivative != "force":
            raise ValueError(
                "finite_diff_step computes forces directly from an energy-only potential; use derivative='force'"
            )
        self.obj = obj
        self.fn = obj.evaluate if hasattr(obj, "evaluate") else obj
        resolved_units = _resolve_units_kwargs(
            units=units, position_unit=position_unit, energy_unit=energy_unit
        )
        self.length_factor, self.energy_factor = unit_factors(resolved_units)
        self.sign = -1 if derivative == "gradient" else 1
        self._force_scale = self.sign * self.energy_factor / self.length_factor
        self._is_au_force = (
            self.length_factor == 1.0 and self.energy_factor == 1.0 and self.sign == 1
        )
        self._can_overflow_scale = (
            self.energy_factor > 1.0 or abs(self._force_scale) > 1.0
        )
        self.batched = "auto" if batched == "auto" else bool(batched)
        self._resolved_batched = None if self.batched == "auto" else self.batched
        self.metadata = dict(getattr(obj, "metadata", {}) or {})
        if self.metadata.get("requires_atomic_units") is True and (
            self.length_factor != 1 or self.energy_factor != 1 or self.sign != 1
        ):
            raise PotentialError("This Python provider requires atomic units and derivative='force'")
        self.metadata.setdefault("thread_safety", "context_serial")
        self.metadata.setdefault("execution_device", "cpu")
        if self.finite_diff_step is not None:
            self.metadata.setdefault("force_kind", "finite_difference")
        self.cell, self.pbc = validate_cell_pbc(cell, pbc)
        self._periodic_kwargs = self._check_periodic_contract(self.pbc)

    def _cell_volume_units(self):
        if self.cell is None:
            return None
        return float(abs(np.linalg.det(self.cell / self.length_factor)))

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
        from .native import native_unavailable_error
        if self.pbc.any():
            raise native_unavailable_error("periodic Python PES requires the cell-aware Python route")
        if (type(self) is not PythonPotential or self.sign != 1
                or self.length_factor != 1 or self.energy_factor != 1
                or self.batched is False or self._resolved_batched is False
                or self.finite_diff_step is not None):
            raise native_unavailable_error("custom or unit-converting Python PES requires Python")
        if ("evaluate" in self.__dict__ or PythonPotential.evaluate is not _PYTHON_EVALUATE
                or self.fn != (self.obj.evaluate if hasattr(self.obj, "evaluate") else self.obj)):
            raise native_unavailable_error("overridden Python PES function requires Python")
        factory = getattr(self.obj, "native_binding", None)
        if factory is None:
            raise native_unavailable_error("Python PES has no explicit native binding")
        return factory()

    def _call_fn(self, q):
        if self.pbc.any() and self._periodic_kwargs:
            return self.fn(
                q,
                cell=self.cell.copy() if self.length_factor == 1.0 else (self.cell / self.length_factor),
                pbc=self.pbc.copy(),
            )
        return self.fn(q)

    def _prepare_batched_raw(self, raw, shape):
        if isinstance(raw, Mapping):
            energy = raw.get("energy", raw.get("energies"))
            forces = raw.get("forces")
            if energy is not None and forces is None:
                raise PotentialError(_ENERGY_ONLY_HINT)
            if energy is None or forces is None:
                raise PotentialError("PES result does not implement the energy/forces contract")
            virial = raw.get("virial")
            stress = raw.get("stress")
            if virial is not None and stress is not None:
                raise PotentialError("Python PES must return either virial or stress, not both")
            if stress is not None:
                volume = self._cell_volume_units()
                if volume is None:
                    raise PotentialError("PES stress requires a cell")
                s_arr = np.asarray(stress)
                if s_arr.dtype.kind not in "fiu" or s_arr.shape != (shape[0], 3, 3):
                    raise PotentialError("PES stress shape must be [B,3,3]")
                virial = -np.asarray(s_arr, dtype=np.float64) * volume
            return PESResult(
                energy,
                forces,
                raw.get("status"),
                raw.get("messages", raw.get("message")),
                virial,
            ), True
        return raw, not isinstance(raw, PESResult)

    def _scale_result(self, result, shape, *, fresh_container=False):
        if self._is_au_force:
            # Preserve owned, contiguous, writeable output buffers without
            # allocating a redundant PESResult or re-scanning values.
            energy = result.energy.copy()
            forces = result.forces.copy()
            virial = None if result.virial is None else result.virial.copy()
            if fresh_container:
                result.energy = energy
                result.forces = forces
                result.virial = virial
                result.status = result.status.copy()
                return result
            return _fast_pes_result(
                energy,
                forces,
                virial,
                status=result.status.copy(),
                messages=result.messages,
            )
        energy = (
            result.energy.copy()
            if self.energy_factor == 1.0
            else result.energy * self.energy_factor
        )
        forces = result.forces * self._force_scale
        virial = (
            None
            if result.virial is None
            else (
                result.virial.copy()
                if self.energy_factor == 1.0
                else result.virial * self.energy_factor
            )
        )
        if fresh_container:
            result.energy = energy
            result.forces = forces
            result.virial = virial
            result.status = result.status.copy()
            scaled = result
        else:
            scaled = _fast_pes_result(
                energy,
                forces,
                virial,
                status=result.status.copy(),
                messages=result.messages,
            )
        if self._can_overflow_scale:
            return validate_result(scaled, shape, require_success=False)
        return scaled

    def _evaluate_finite_diff_batched(self, x_units, shape, *, base_energy=None):
        b_sz, n_atoms, _ = shape
        h_units = self.finite_diff_step / self.length_factor
        n_dof = n_atoms * 3
        total_frames = b_sz * (1 + 2 * n_dof)
        if total_frames <= 4096:
            if base_energy is None:
                # Stack base + plus + minus perturbations into one batched evaluation.
                stacked = np.broadcast_to(x_units[None], (1 + 2 * n_dof, b_sz, n_atoms, 3)).copy()
                idx = 0
                for a in range(n_atoms):
                    for c in range(3):
                        stacked[1 + idx, :, a, c] += h_units
                        stacked[1 + n_dof + idx, :, a, c] -= h_units
                        idx += 1
                all_e = _extract_energy_only(
                    self._call_fn(stacked.reshape(total_frames, n_atoms, 3)),
                    expected_batch=total_frames,
                ).reshape(1 + 2 * n_dof, b_sz)
                e0 = all_e[0]
                e_plus = all_e[1 : 1 + n_dof]
                e_minus = all_e[1 + n_dof :]
            else:
                e0 = base_energy
                disp_frames = b_sz * (2 * n_dof)
                stacked = np.broadcast_to(x_units[None], (2 * n_dof, b_sz, n_atoms, 3)).copy()
                idx = 0
                for a in range(n_atoms):
                    for c in range(3):
                        stacked[idx, :, a, c] += h_units
                        stacked[n_dof + idx, :, a, c] -= h_units
                        idx += 1
                disp_e = _extract_energy_only(
                    self._call_fn(stacked.reshape(disp_frames, n_atoms, 3)),
                    expected_batch=disp_frames,
                ).reshape(2 * n_dof, b_sz)
                e_plus = disp_e[:n_dof]
                e_minus = disp_e[n_dof:]
            forces_u = -((e_plus - e_minus) / (2.0 * h_units)).T.reshape(b_sz, n_atoms, 3)
        else:
            e0 = (
                _extract_energy_only(self._call_fn(x_units), expected_batch=b_sz)
                if base_energy is None
                else base_energy
            )
            forces_u = np.empty(shape, dtype=np.float64)
            work = x_units.copy()
            for a in range(n_atoms):
                for c in range(3):
                    orig = x_units[:, a, c]
                    work[:, a, c] = orig + h_units
                    ep = _extract_energy_only(self._call_fn(work), expected_batch=b_sz)
                    work[:, a, c] = orig - h_units
                    em = _extract_energy_only(self._call_fn(work), expected_batch=b_sz)
                    work[:, a, c] = orig
                    forces_u[:, a, c] = -(ep - em) / (2.0 * h_units)
        energy = e0 if self.energy_factor == 1.0 else (e0 * self.energy_factor)
        forces = forces_u if self._is_au_force else (forces_u * self._force_scale)
        return validate_result(
            _fast_pes_result(
                np.ascontiguousarray(energy, dtype=np.float64),
                np.ascontiguousarray(forces, dtype=np.float64),
            ),
            shape,
            require_success=False,
        )

    def _evaluate_finite_diff_single_frames(self, x_units, shape, *, first_energy=None):
        b_sz, n_atoms, _ = shape
        h_units = self.finite_diff_step / self.length_factor
        energies = np.empty(b_sz, dtype=np.float64)
        forces_u = np.empty(shape, dtype=np.float64)
        for i in range(b_sz):
            frame = x_units[i]
            energies[i] = (
                first_energy
                if (i == 0 and first_energy is not None)
                else _extract_energy_only(self._call_fn(frame), expected_batch=None)
            )
            work = frame.copy()
            for a in range(n_atoms):
                for c in range(3):
                    orig = frame[a, c]
                    work[a, c] = orig + h_units
                    ep = _extract_energy_only(self._call_fn(work), expected_batch=None)
                    work[a, c] = orig - h_units
                    em = _extract_energy_only(self._call_fn(work), expected_batch=None)
                    work[a, c] = orig
                    forces_u[i, a, c] = -(ep - em) / (2.0 * h_units)
        energy = energies if self.energy_factor == 1.0 else (energies * self.energy_factor)
        forces = forces_u if self._is_au_force else (forces_u * self._force_scale)
        return validate_result(
            _fast_pes_result(
                np.ascontiguousarray(energy, dtype=np.float64),
                np.ascontiguousarray(forces, dtype=np.float64),
            ),
            shape,
            require_success=False,
        )

    def _evaluate_finite_diff(self, x_units, shape):
        if self._resolved_batched is True:
            return self._evaluate_finite_diff_batched(x_units, shape)
        if self._resolved_batched is False:
            return self._evaluate_finite_diff_single_frames(x_units, shape)
        batched_error = None
        try:
            raw = self._call_fn(x_units)
            e0 = _extract_energy_only(raw, expected_batch=shape[0])
        except (ValueError, IndexError, TypeError, AssertionError, PotentialError) as error:
            batched_error = error
        else:
            if not np.isfinite(e0).all():
                raise PotentialError("PES reported success with nonfinite energy/forces")
            try:
                out = self._evaluate_finite_diff_batched(x_units, shape, base_energy=e0)
            except (ValueError, IndexError, TypeError, AssertionError, PotentialError) as error:
                batched_error = error
            else:
                if shape[0] > 1:
                    self._resolved_batched = True
                return out
        try:
            e_first = _extract_energy_only(self._call_fn(x_units[0]), expected_batch=None)
        except Exception as probe_error:
            if isinstance(batched_error, PotentialError):
                raise batched_error from probe_error
            raise PotentialError(
                f"Energy-only Python PES failed both batched [B,N,3] and single-frame [N,3] contracts: {probe_error}"
            ) from probe_error
        self._resolved_batched = False
        return self._evaluate_finite_diff_single_frames(x_units, shape, first_energy=e_first)

    def _evaluate_single_frames(self, x_units, shape, *, first_frame=None):
        energies, forces, statuses, messages, virials = [], [], [], [], []
        volume = self._cell_volume_units()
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
                self._call_fn(frame), shape[1:], cell_volume=volume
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
        return self._scale_result(validated, shape, fresh_container=True)

    def evaluate(self, x):
        x = coordinates(x)
        x_units = x.copy() if self.length_factor == 1.0 else (x / self.length_factor)
        if self.finite_diff_step is not None:
            return self._evaluate_finite_diff(x_units, x.shape)
        if self._resolved_batched is True:
            prepared, fresh = self._prepare_batched_raw(self._call_fn(x_units), x.shape)
            result = validate_result(prepared, x.shape, require_success=False)
            return self._scale_result(result, x.shape, fresh_container=fresh)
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
                prepared, fresh = self._prepare_batched_raw(raw, x.shape)
                validated = validate_result(prepared, x.shape, require_success=False)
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
                if x.shape[0] > 1:
                    self._resolved_batched = True
                return self._scale_result(validated, x.shape, fresh_container=fresh)
        try:
            first_frame = _normalize_single_frame_result(
                self._call_fn(x_units[0]), x.shape[1:], cell_volume=self._cell_volume_units()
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

PYTHON_EVALUATE = _PYTHON_EVALUATE
RPMDRATE_EVALUATE = _RPMDRATE_EVALUATE
register_self_validating_potential(PythonPotential, _PYTHON_EVALUATE)
register_self_validating_potential(RPMDratePotential, _RPMDRATE_EVALUATE)
