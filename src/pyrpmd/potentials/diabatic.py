"""CPU Python PES adapter for Hermitian diabatic matrices and positive gradients."""
from __future__ import annotations

import numpy as np

from .base import Potential, PotentialError, coordinates
from .python import unit_factors


def _extract_diabatic_pair(raw):
    from .nonadiabatic_types import DiabaticResult

    if isinstance(raw, DiabaticResult):
        return raw.matrix, raw.gradients, raw.status, raw.messages
    if isinstance(raw, (tuple, list)) and 2 <= len(raw) <= 4:
        status = raw[2] if len(raw) >= 3 else None
        messages = raw[3] if len(raw) == 4 else None
        return raw[0], raw[1], status, messages
    if hasattr(raw, "matrix") and hasattr(raw, "gradients"):
        return raw.matrix, raw.gradients, getattr(raw, "status", None), getattr(raw, "messages", None)
    raise PotentialError("diabatic PES must return matrix and gradients")


def _as_single_frame(raw, natoms):
    from .nonadiabatic_types import DiabaticResult

    matrix, gradients, status, messages = _extract_diabatic_pair(raw)
    m = np.asarray(matrix)
    g = np.asarray(gradients)
    if m.ndim == 2 and g.ndim == 4 and g.shape[-2:] == (natoms, 3):
        m = m[None, ...]
        g = g[None, ...]
    elif m.ndim == 3 and m.shape[0] == 1 and g.ndim == 5 and g.shape[0] == 1:
        pass
    else:
        raise PotentialError("single-frame diabatic PES must return [S,S] matrix and [S,S,N,3] gradients")
    return DiabaticResult(m, g, status, messages)


class DiabaticPythonPotential(Potential):
    """Wrap a Python callable or object into a validated diabatic potential.

    Parameters
    ----------
    obj : callable or object with ``evaluate(q)``
        Returns ``(matrix, gradients)`` or :class:`DiabaticResult`.
    units : mapping or None, optional
        Length and energy input units (converted to bohr and hartree).
    derivative : {"gradient", "force"}, default "gradient"
        Sign convention of the wrapped callable's spatial derivatives.
        ``"force"`` negates the returned derivatives to positive gradients.
    batched : {"auto", True, False}, default "auto"
        Whether ``obj`` accepts batched ``[B, N, 3]`` coordinates or single
        ``[N, 3]`` frames. ``"auto"`` probes once and caches the calling mode.
    trajectory_batch_safe : bool or None, optional
        Explicitly declare whether frames from distinct trajectories may be
        evaluated in a single cross-trajectory batch.
    """

    def __init__(self, obj, *, units=None, derivative="gradient", batched="auto",
                 trajectory_batch_safe=None):
        if derivative not in ("gradient", "force"):
            raise ValueError("derivative must be 'gradient' or 'force'")
        if batched not in ("auto", True, False):
            raise ValueError("batched must be 'auto', True, or False")
        if trajectory_batch_safe is not None and not isinstance(trajectory_batch_safe, bool):
            raise ValueError("trajectory_batch_safe must be a bool or None")
        self.obj = obj
        self.fn = obj.evaluate if hasattr(obj, "evaluate") else obj
        if not callable(self.fn):
            raise TypeError("Matrix PES must be callable or have evaluate(q)")
        self.length_factor, self.energy_factor = unit_factors(units)
        self.derivative = derivative
        self._derivative_sign = -1.0 if derivative == "force" else 1.0
        self._batched_mode = batched
        self._batched = None if batched == "auto" else bool(batched)
        from collections.abc import Mapping

        obj_meta = getattr(obj, "metadata", None)
        if not isinstance(obj_meta, Mapping):
            obj_meta = {}
        inherited_safe = obj_meta.get("trajectory_batch_safe")
        batch_safe = (trajectory_batch_safe if trajectory_batch_safe is not None
                      else (inherited_safe if isinstance(inherited_safe, bool) else None))
        self.metadata = {"provider": "diabatic_python", "execution_device": "cpu",
                         "thread_safety": "context_serial", "derivative": "gradient"}
        for key in ("stateful", "time_dependent", "history_dependent", "batch_independent"):
            if key in obj_meta:
                self.metadata[key] = obj_meta[key]
        if isinstance(obj_meta.get("capabilities"), Mapping):
            self.metadata["capabilities"] = dict(obj_meta["capabilities"])
        if batch_safe is not None:
            self.metadata["trajectory_batch_safe"] = batch_safe

    def _eval_unbatched(self, q_scaled, shape):
        from .nonadiabatic_types import DiabaticResult, validate_diabatic_result

        b, natoms, _ = shape
        matrices = []
        gradients = []
        statuses = []
        messages = []
        for frame in q_scaled:
            single = _as_single_frame(self.fn(frame), natoms)
            validated = validate_diabatic_result(single, (1, natoms, 3))
            matrices.append(validated.matrix[0])
            gradients.append(validated.gradients[0])
            statuses.append(int(validated.status[0]))
            messages.append(validated.messages[0])
        return DiabaticResult(
            np.stack(matrices, axis=0),
            np.stack(gradients, axis=0),
            np.asarray(statuses, dtype=int),
            tuple(messages),
        )

    def _raw_evaluate(self, q_scaled, shape):
        from .nonadiabatic_types import DiabaticResult, validate_diabatic_result

        if self._batched is True:
            return validate_diabatic_result(self.fn(q_scaled), shape)
        if self._batched is False:
            return self._eval_unbatched(q_scaled, shape)
        # Auto-detect calling convention without swallowing PotentialError on 3D outputs.
        try:
            raw = self.fn(q_scaled)
            m, _, _, _ = _extract_diabatic_pair(raw)
            m_arr = np.asarray(m)
        except Exception as batched_err:
            try:
                result = self._eval_unbatched(q_scaled, shape)
            except Exception:
                raise batched_err from None
            self._batched = False
            return result
        if m_arr.ndim == 2 and shape[0] == 1:
            natoms = shape[1]
            single = _as_single_frame(raw, natoms)
            validated = validate_diabatic_result(single, (1, natoms, 3))
            self._batched = False
            return DiabaticResult(
                validated.matrix.copy(),
                validated.gradients.copy(),
                validated.status.copy(),
                validated.messages,
            )
        if m_arr.ndim != 3:
            try:
                result = self._eval_unbatched(q_scaled, shape)
            except Exception:
                return validate_diabatic_result(raw, shape)
            self._batched = False
            return result
        result = validate_diabatic_result(raw, shape)
        if shape[0] > 1:
            self._batched = True
        return result

    def evaluate(self, q):
        from .nonadiabatic_types import DiabaticResult

        q = coordinates(q)
        with np.errstate(over="ignore", invalid="ignore"):
            q_scaled = q / self.length_factor
        if not np.isfinite(q_scaled).all():
            raise PotentialError("diabatic PES coordinates overflowed during unit scaling")
        result = self._raw_evaluate(q_scaled, q.shape)
        grad_scale = self._derivative_sign * (self.energy_factor / self.length_factor)
        with np.errstate(over="ignore", invalid="ignore"):
            matrix = np.ascontiguousarray(result.matrix * self.energy_factor)
            gradients = np.ascontiguousarray(result.gradients * grad_scale)
        if not np.isfinite(matrix).all() or not np.isfinite(gradients).all():
            raise PotentialError("diabatic PES returned nonfinite values")
        return DiabaticResult(matrix, gradients, result.status, result.messages)

    def close(self):
        close = getattr(self.obj, "close", None)
        if close is not None:
            close()


def as_diabatic_potential(potential, *, units=None, derivative="gradient",
                          batched="auto", trajectory_batch_safe=None):
    """Return a diabatic Potential object, wrapping bare callables automatically."""
    has_eval = hasattr(potential, "evaluate") and callable(potential.evaluate)
    if (has_eval and units is None and derivative == "gradient"
            and batched == "auto" and trajectory_batch_safe is None):
        return potential
    if has_eval or callable(potential):
        return DiabaticPythonPotential(
            potential, units=units, derivative=derivative, batched=batched,
            trajectory_batch_safe=trajectory_batch_safe,
        )
    raise TypeError("Diabatic PES must be a callable or provide evaluate(q)")


def check_diabatic_potential(potential, q, nstates, epsilon=1e-5):
    """Compare every matrix-element gradient against central finite differences."""
    from .nonadiabatic_types import validate_diabatic_result

    potential = as_diabatic_potential(potential)
    q = coordinates(q)
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive and finite")
    result = validate_diabatic_result(potential.evaluate(q), q.shape, nstates)
    gradients = np.array(result.gradients, copy=True)
    numerical = np.empty_like(gradients)
    for a in range(q.shape[1]):
        for c in range(3):
            plus, minus = q.copy(), q.copy()
            plus[:, a, c] += epsilon
            minus[:, a, c] -= epsilon
            vp = np.array(validate_diabatic_result(potential.evaluate(plus), q.shape, nstates).matrix, copy=True)
            vm = validate_diabatic_result(potential.evaluate(minus), q.shape, nstates).matrix
            numerical[..., a, c] = (vp - vm) / (2 * epsilon)
    delta = gradients - numerical
    return {"max_absolute_gradient_error": float(np.max(np.abs(delta))),
            "rms_gradient_error": float(np.sqrt(np.mean(np.abs(delta) ** 2))),
            "gradient_unit": "hartree/bohr", "finite_difference_step_bohr": epsilon}
