"""Physical PES contract: bohr, hartree and forces=-dV/dq; no bead scaling."""

from collections.abc import Mapping
from dataclasses import dataclass
import numpy as np


class PotentialError(RuntimeError):
    pass


class BackendUnavailableError(PotentialError):
    pass


_ENERGY_ONLY_HINT = (
    "PES result does not implement the energy/forces contract: got energy-only output "
    "without forces. Return (energy, forces) or {'energy': ..., 'forces': ...}, or pass "
    "finite_diff_step=1e-5 to PythonPotential/as_potential for central finite-difference forces."
)


@dataclass
class PESResult:
    energy: np.ndarray
    forces: np.ndarray
    status: np.ndarray | None = None
    messages: tuple[str, ...] | None = None
    # Optional physical configurational virial, [B,3,3], in hartree. No
    # kinetic/ring-spring terms; not by itself a quantum pressure estimator.
    # Coupled SC/RPC wrappers document their effective-Hamiltonian convention;
    # their row sum is the affine derivative of the returned total energy.
    virial: np.ndarray | None = None

    def __post_init__(self):
        e = self.energy
        if type(e) is np.ndarray and e.dtype == np.float64:
            pass
        else:
            e = np.asarray(e)
            if e.dtype.kind not in "fiu":
                raise PotentialError("PES energy/forces must be real numerical arrays")
            e = np.asarray(e, dtype=np.float64)
        self.energy = e

        f = self.forces
        if type(f) is np.ndarray and f.dtype == np.float64:
            pass
        else:
            f = np.asarray(f)
            if f.dtype.kind not in "fiu":
                raise PotentialError("PES energy/forces must be real numerical arrays")
            f = np.asarray(f, dtype=np.float64)
        self.forces = f

        v = self.virial
        if v is not None:
            if type(v) is np.ndarray and v.dtype == np.float64:
                pass
            else:
                v = np.asarray(v)
                if v.dtype.kind not in "fiu":
                    raise PotentialError("PES virial must be a real numerical array")
                v = np.asarray(v, dtype=np.float64)
            self.virial = v

        n = len(e) if e.ndim else 0
        st = self.status
        if st is None:
            self.status = np.zeros(n, dtype=np.int32)
        else:
            status = st if type(st) is np.ndarray else np.asarray(st)
            if (
                status.dtype.kind not in "iu"
                or np.any(status < 0)
                or np.any(status > np.iinfo(np.int32).max)
            ):
                raise PotentialError("PES status must be nonnegative int32 values")
            self.status = status if status.dtype == np.int32 else np.asarray(status, dtype=np.int32)

        msgs = self.messages
        if msgs is None:
            self.messages = ("",) * n
        elif type(msgs) is not tuple:
            self.messages = tuple(msgs)


def _fast_pes_result(energy, forces, virial=None, *, status=None, messages=None):
    """Allocate a PESResult for already-validated contiguous float64 arrays."""
    n = energy.shape[0]
    res = object.__new__(PESResult)
    res.energy = energy
    res.forces = forces
    res.virial = virial
    res.status = np.zeros(n, dtype=np.int32) if status is None else status
    res.messages = ("",) * n if messages is None else messages
    return res


def coordinates(value):
    if (
        type(value) is np.ndarray
        and value.dtype == np.float64
        and value.ndim == 3
        and value.shape[2] == 3
        and value.shape[0] > 0
        and value.shape[1] > 0
        and value.flags.c_contiguous
    ):
        if not np.isfinite(value).all():
            raise PotentialError("PES coordinates contain NaN/Inf")
        return value
    a = np.asarray(value)
    if a.dtype.kind not in "fiu" or a.ndim != 3 or a.shape[-1] != 3 or min(a.shape) < 1:
        raise PotentialError(
            "PES coordinates must be a nonempty real [batch,atom,3] array"
        )
    a = np.ascontiguousarray(a, dtype=np.float64)
    if not np.isfinite(a).all():
        raise PotentialError("PES coordinates contain NaN/Inf")
    return a


def _is_energy_only_output(result):
    if isinstance(result, Mapping):
        return ("energy" in result or "energies" in result) and "forces" not in result
    if isinstance(result, (bool, np.bool_)):
        return False
    if isinstance(result, (int, float, np.integer, np.floating)):
        return True
    if isinstance(result, np.ndarray):
        return result.dtype.kind in "fiu" and result.ndim <= 2
    return False


def validate_result(result, shape, *, require_success=True):
    if isinstance(result, (tuple, list)):
        if len(result) not in (2, 3, 4, 5):
            raise PotentialError(
                "PES must return energy, forces, optional status/messages/virial"
            )
        result = PESResult(*result)
    elif isinstance(result, Mapping):
        if "virial" in result and "stress" in result and result["virial"] is not None and result["stress"] is not None:
            raise PotentialError("PES mapping must return either virial or stress, not both")
        if "stress" in result and result["stress"] is not None:
            raise PotentialError(
                "PES stress requires a cell-aware adapter (such as PythonPotential or TorchPotential) to convert to virial"
            )
        energy = result.get("energy", result.get("energies"))
        forces = result.get("forces")
        if energy is not None and forces is None:
            raise PotentialError(_ENERGY_ONLY_HINT)
        if energy is None or forces is None:
            raise PotentialError(
                "PES result does not implement the energy/forces contract"
            )
        result = PESResult(
            energy,
            forces,
            result.get("status"),
            result.get("messages", result.get("message")),
            result.get("virial"),
        )
    if not isinstance(result, PESResult):
        if all(hasattr(result, k) for k in ("energy", "forces")):
            result = PESResult(
                result.energy,
                result.forces,
                getattr(result, "status", None),
                getattr(result, "messages", None),
                getattr(result, "virial", None),
            )
        elif _is_energy_only_output(result):
            raise PotentialError(_ENERGY_ONLY_HINT)
        else:
            raise PotentialError(
                "PES result does not implement the energy/forces contract"
            )
    n = shape[0]
    if (
        result.energy.shape != (n,)
        or result.forces.shape != tuple(shape)
        or result.status.shape != (n,)
        or len(result.messages) != n
    ):
        raise PotentialError(
            "PES result shape mismatch: expected energy[B], forces[B,N,3], status[B], messages[B]"
        )
    virial = result.virial
    if virial is not None and virial.shape != (n, 3, 3):
        raise PotentialError("PES virial shape must be [B,3,3]")

    has_failures = bool(result.status.any())
    if not has_failures:
        if not (
            np.isfinite(result.energy).all()
            and np.isfinite(result.forces).all()
            and (virial is None or np.isfinite(virial).all())
        ):
            raise PotentialError("PES reported success with nonfinite energy/forces")
    else:
        good = result.status == 0
        finite = np.isfinite(result.energy) & np.isfinite(result.forces).all(axis=(1, 2))
        if virial is not None:
            finite &= np.isfinite(virial).all(axis=(1, 2))
        if np.any(good & ~finite):
            raise PotentialError("PES reported success with nonfinite energy/forces")
        if require_success:
            bad = np.flatnonzero(~good)
            raise PotentialError(
                "PES frames failed: "
                + ", ".join(
                    f"{i} (status={result.status[i]}: {result.messages[i]})"
                    for i in bad[:8]
                )
            )
    if not result.energy.flags.c_contiguous:
        result.energy = np.ascontiguousarray(result.energy)
    if not result.forces.flags.c_contiguous:
        result.forces = np.ascontiguousarray(result.forces)
    if virial is not None and not virial.flags.c_contiguous:
        result.virial = np.ascontiguousarray(virial)
    return result


_SELF_VALIDATING = None


def _self_validating_evaluate(potential):
    """Whether evaluate() is a built-in adapter that ends with validate_result.

    The 5 analytic built-in potentials, CABIPotential, PythonPotential and
    RPMDratePotential validate shapes, statuses and finiteness of every frame
    before returning a fresh PESResult. Only their exact, unpatched classes
    qualify; subclasses, instance overrides and every other provider keep the
    full consumer validation.
    """
    global _SELF_VALIDATING
    if _SELF_VALIDATING is None:
        from .builtin import _BUILTIN_EVALUATE
        from .cabi import CABIPotential, _CABI_EVALUATE
        from .python import (
            PythonPotential, RPMDratePotential, _PYTHON_EVALUATE, _RPMDRATE_EVALUATE,
        )
        _SELF_VALIDATING = {
            **_BUILTIN_EVALUATE,
            CABIPotential: _CABI_EVALUATE,
            PythonPotential: _PYTHON_EVALUATE,
            RPMDratePotential: _RPMDRATE_EVALUATE,
        }
    kind = type(potential)
    original = _SELF_VALIDATING.get(kind)
    return (original is not None and kind.evaluate is original
            and "evaluate" not in getattr(potential, "__dict__", {}))


def evaluate_checked(potential, q, *, require_success=True):
    """``validate_result(potential.evaluate(q), q.shape)`` without repetition.

    A trusted built-in adapter has already checked shape and finiteness of
    the PESResult it just created, so only its success statuses remain to be
    checked. Any failed frame (when success is required), and any other
    provider, takes the complete validate_result path, which also produces
    the detailed error message.
    """
    shape = q.shape if type(q) is np.ndarray else tuple(np.shape(q))
    result = potential.evaluate(q)
    if (type(result) is PESResult and _self_validating_evaluate(potential)
            and result.forces.shape == shape
            and result.energy.shape == (shape[0],)
            and (not require_success or not result.status.any())):
        return result
    return validate_result(result, shape, require_success=require_success)


class Potential:
    metadata = {"thread_safety": "context_serial", "execution_device": "cpu"}

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def check_potential(potential, q, epsilon=1e-5):
    """Finite difference check in atomic units; small geometry diagnostic only."""
    q = coordinates(q)
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive")
    # Providers may reuse their result buffers at the next evaluation. Retain
    # the unperturbed force and E(q+epsilon) before another PES call.
    forces = validate_result(potential.evaluate(q), q.shape).forces.copy()
    numerical = np.empty_like(q)
    for a in range(q.shape[1]):
        for c in range(3):
            plus = q.copy()
            minus = q.copy()
            plus[:, a, c] += epsilon
            minus[:, a, c] -= epsilon
            ep = validate_result(potential.evaluate(plus), q.shape).energy.copy()
            em = validate_result(potential.evaluate(minus), q.shape).energy
            numerical[:, a, c] = -(ep - em) / (2 * epsilon)
    delta = forces - numerical
    return {
        "max_absolute_force_error": float(np.max(np.abs(delta))),
        "rms_force_error": float(np.sqrt(np.mean(delta * delta))),
        "force_unit": "hartree/bohr",
        "finite_difference_step_bohr": float(epsilon),
    }
