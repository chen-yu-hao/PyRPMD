"""Number-dependent PESs and a per-configuration adiabatic electrode surface.

The batch axis always denotes independent nuclear configurations. A shared
electronic number across an entire ring belongs to ``GrandCanonicalSampler``;
minimizing that shared number would couple beads and violate this PES contract.
"""

from dataclasses import dataclass
import threading
import numpy as np

from ..core.geometry import validate_cell_pbc
from ..potentials.base import Potential, PESResult, PotentialError, coordinates, validate_result
from ..potentials.python import import_object
from .reservoir import ElectronReservoir, _finite_real, _electron_bounds


@dataclass
class ElectronicPESResult:
    """E, forces and partial dE/dN at fixed geometry, all in atomic units.

    ``energy`` and ``denergy_dnumber`` have shape [B]; ``forces`` is [B,A,3].
    The electronic derivative is positive dE/dN, while nuclear forces are
    negative dE/dq. N is a continuous model coordinate, not an electron count
    rounded to integers. Provider status/messages/virial reuse the PES contract.
    """

    energy: np.ndarray
    forces: np.ndarray
    denergy_dnumber: np.ndarray
    status: np.ndarray | None = None
    messages: tuple[str, ...] | None = None
    virial: np.ndarray | None = None

    def as_pes_result(self):
        return PESResult(self.energy, self.forces, self.status, self.messages, self.virial)


def evaluate_electronic(model, q, electron_numbers):
    """Evaluate an AU provider with ``evaluate(q, electron_numbers[B])``.

    Scalar numbers are broadcast explicitly, which is useful for shared-N MC.
    Arrays are copied before passing them to providers, so iteration bounds and
    scalar-number state are never exposed as writable provider work buffers.
    """
    q = coordinates(q)
    number = np.asarray(electron_numbers)
    if number.dtype.kind not in "fiu" or number.ndim > 1:
        raise PotentialError("electron numbers must be a real scalar or [batch] array")
    if number.ndim == 0:
        number = np.full(len(q), float(number))
    elif number.shape != (len(q),):
        raise PotentialError("electron number shape must be [batch]")
    if not np.isfinite(number).all():
        raise PotentialError("electron numbers contain NaN/Inf")
    result = model.evaluate(q, np.array(number, dtype=float, copy=True))
    if not isinstance(result, ElectronicPESResult):
        raise PotentialError("number-dependent PES must return ElectronicPESResult")
    pes = validate_result(result.as_pes_result(), q.shape)
    derivative = np.asarray(result.denergy_dnumber)
    if (derivative.dtype.kind not in "fiu" or derivative.shape != (len(q),)
            or not np.isfinite(derivative).all()):
        raise PotentialError("denergy_dnumber must be a finite real [batch] array")
    return ElectronicPESResult(
        pes.energy, pes.forces, np.ascontiguousarray(derivative, dtype=float),
        pes.status, pes.messages, pes.virial,
    )


class _ElectrodeWrapper(Potential):
    def __init__(self, model, *, owns_model: bool = False):
        if not callable(getattr(model, "evaluate", None)):
            raise TypeError("electrode model must implement evaluate(q, electron_numbers)")
        self.model = model
        self.owns_model = bool(owns_model)
        # Do not advertise an upstream native binding for a different Hamiltonian.
        source = dict(getattr(model, "metadata", {}) or {})
        self.metadata = {
            "thread_safety": source.get("thread_safety", "context_serial"),
            "execution_device": source.get("execution_device", "cpu"),
            "requires_atomic_units": True,
        }
        if source.get("supports_pbc") is True and callable(getattr(model, "bind_system", None)):
            self.metadata["supports_pbc"] = True

    def bind_system(self, system):
        get = system.get if isinstance(system, dict) else lambda key, default=None: getattr(system, key, default)
        _, pbc = validate_cell_pbc(get("cell"), get("pbc"))
        if pbc.any() and self.metadata.get("supports_pbc") is not True:
            raise PotentialError("periodic electronic model requires supports_pbc=True and bind_system")
        bind = getattr(self.model, "bind_system", None)
        if callable(bind):
            bind(system)

    def close(self):
        if not self.owns_model:
            return
        self.owns_model = False
        close = getattr(self.model, "close", None)
        if callable(close):
            close()


class FixedElectronNumberPotential(_ElectrodeWrapper):
    """Physical E(q,N) at a fixed scalar N; primarily for fixed-N HMC proposals.

    The returned energy does not include the reservoir term. Do not change N
    inside an active PES evaluation cache or a deterministic propagation block.
    """

    def __init__(self, model, electron_number, *, owns_model: bool = False):
        super().__init__(model, owns_model=owns_model)
        self.electron_number = electron_number
        self.metadata["electrode_approximation"] = "fixed_electron_number"

    @property
    def electron_number(self):
        return self._electron_number

    @electron_number.setter
    def electron_number(self, value):
        self._electron_number = _finite_real(value, "electron_number")

    def evaluate(self, q):
        return evaluate_electronic(self.model, q, self.electron_number).as_pes_result()


@dataclass(frozen=True)
class AdiabaticElectrodeResult:
    pes: PESResult
    electron_numbers: np.ndarray
    chemical_potentials_au: np.ndarray
    iterations: int


class AdiabaticElectrodePotential(_ElectrodeWrapper):
    """Independent-frame BO surface Omega(q)=min_N[E(q,N)-mu*N].

    E(q,N) must be smooth and strictly convex in N throughout electron_bounds.
    An interior stationary point is required for every configuration. Endpoint
    and root checks detect common failures, but cannot prove global convexity of
    an arbitrary external model. The energy and force belong to the minimized
    grand potential; envelope-theorem forces are the fixed-N nuclear forces at
    the optimum. This model omits finite-temperature electronic-number entropy.

    A ring uses one optimum per bead. It is intentionally distinct from the
    shared-N grand canonical ensemble and from extended-system TP-RPMD.
    """

    def __init__(
        self, model, reservoir, *, electron_bounds, number_tolerance=1e-10,
        chemical_potential_tolerance_au=1e-9, max_iterations=100, owns_model: bool = False,
    ):
        super().__init__(model, owns_model=owns_model)
        if not isinstance(reservoir, ElectronReservoir):
            raise TypeError("reservoir must be an ElectronReservoir")
        self.reservoir = reservoir
        self.electron_bounds = _electron_bounds(electron_bounds)
        self.number_tolerance = _finite_real(number_tolerance, "number_tolerance", positive=True)
        self.chemical_potential_tolerance_au = _finite_real(
            chemical_potential_tolerance_au, "chemical_potential_tolerance_au", positive=True,
        )
        if isinstance(max_iterations, (bool, np.bool_)) or not isinstance(max_iterations, (int, np.integer)) or max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer")
        self.max_iterations = int(max_iterations)
        self.metadata["electrode_approximation"] = "independent_frame_adiabatic_minimum"
        self._tls = threading.local()

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_tls", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._tls = threading.local()

    def _warm_cache(self):
        tls = getattr(self, "_tls", None)
        if tls is None:
            tls = threading.local()
            self._tls = tls
        return tls

    def solve(self, q):
        q = coordinates(q)
        nframes = len(q)
        lower, upper = self.electron_bounds
        width = upper - lower
        mu = self.reservoir.chemical_potential_au

        def residual_of(result):
            with np.errstate(over="ignore", invalid="ignore"):
                residual = result.denergy_dnumber - mu
            if not np.isfinite(residual).all():
                raise PotentialError("electronic chemical-potential residual overflow")
            return residual

        def _finalize(result, number, residual, iteration, lo, rlo, hi, rhi):
            energy = result.energy - mu * number
            chemical_potentials = result.denergy_dnumber.copy()
            pes = validate_result(
                PESResult(
                    energy, result.forces.copy(), result.status.copy(), result.messages,
                    None if result.virial is None else result.virial.copy(),
                ), q.shape,
            )
            # Certify strict local increase around the root so stationary local
            # maxima (such as (N**2 - r**2)**2 at N=0) are always rejected.
            # Only skip the O(cbrt(eps)) finite-difference probe when the
            # converging bracket itself already tightly straddles the root on
            # that same O(cbrt(eps)) local scale.
            local_rad = 16.0 * np.cbrt(np.finfo(float).eps) * np.maximum(1.0, np.abs(number))
            tight_certified = (
                np.all(lo > lower)
                and np.all(hi < upper)
                and np.all(lo < number)
                and np.all(number < hi)
                and np.all((number - lo) <= local_rad)
                and np.all((hi - number) <= local_rad)
                and np.all(rlo < residual)
                and np.all(residual < rhi)
            )
            if not tight_certified:
                delta = np.cbrt(np.finfo(float).eps) * np.maximum(1.0, np.abs(number))
                minus = number - np.minimum(delta, 0.25 * (number - lower))
                plus = number + np.minimum(delta, 0.25 * (upper - number))
                minus = np.where(minus < number, minus, np.nextafter(number, lower))
                plus = np.where(plus > number, plus, np.nextafter(number, upper))
                if np.any((minus >= number) | (plus <= number)):
                    raise PotentialError("electronic minimum has no resolvable interior neighborhood")
                left = residual_of(evaluate_electronic(self.model, q, minus))
                right = residual_of(evaluate_electronic(self.model, q, plus))
                if np.any((left >= residual) | (right <= residual)):
                    raise PotentialError(
                        "local dE/dN is not strictly increasing or is numerically unresolved; "
                        "a convex electronic model is required"
                    )
                slope = (right - left) / np.maximum(plus - minus, np.finfo(float).tiny)
            else:
                slope = (rhi - rlo) / np.maximum(hi - lo, np.finfo(float).tiny)
            if np.all(np.isfinite(slope)) and np.all(slope > 0.0):
                cache = self._warm_cache()
                cache.root = number.copy()
                cache.slope = slope.copy()
            return AdiabaticElectrodeResult(
                pes, number.copy(), chemical_potentials, iteration,
            )

        # Try warm-started local quasi-Newton bracket when a previous solve
        # succeeded with the same batch size. Failures clear the warm-start
        # cache so no stale solution is ever reused across errors.
        cache = self._warm_cache()
        warm_root = getattr(cache, "root", None)
        warm_slope = getattr(cache, "slope", None)
        try:
            lo = hi = rlo = rhi = None
            if (warm_root is not None and warm_slope is not None
                    and len(warm_root) == nframes):
                eps_margin = 1e-12 * width
                n0 = np.clip(warm_root, lower + eps_margin, upper - eps_margin)
                res0 = evaluate_electronic(self.model, q, n0)
                r0 = residual_of(res0)
                tol = self.chemical_potential_tolerance_au
                if np.all(np.abs(r0) <= tol):
                    if np.all(np.abs(r0) <= min(tol, 1e-14)):
                        return _finalize(res0, n0, r0, 1,
                                         np.full(nframes, lower), np.full(nframes, -1.0),
                                         np.full(nframes, upper), np.full(nframes, 1.0))
                    # Already within tolerance; take one Newton polish step so
                    # residual reaches machine precision without extra iterations.
                    n_pol = n0 - r0 / warm_slope
                    if np.all(np.isfinite(n_pol)) and np.all((n_pol > lower + eps_margin) & (n_pol < upper - eps_margin)):
                        res_p = evaluate_electronic(self.model, q, n_pol)
                        r_p = residual_of(res_p)
                        if np.all(np.abs(r_p) <= tol):
                            return _finalize(res_p, n_pol, r_p, 1,
                                             np.full(nframes, lower), np.full(nframes, -1.0),
                                             np.full(nframes, upper), np.full(nframes, 1.0))
                # Step 2x the linear Newton displacement so the root sits near
                # the midpoint (fraction ~0.5) of the safeguarded secant bracket,
                # hitting machine precision in 1 secant update on linear models
                # and avoiding clipping or number_tolerance collapse.
                raw_step = -2.0 * (r0 / warm_slope)
                min_span = np.maximum(100.0 * self.number_tolerance,
                                      1e-6 * np.maximum(1.0, np.abs(n0)))
                max_step = 0.25 * width
                if (np.all(np.isfinite(raw_step))
                        and np.all(np.abs(raw_step) >= min_span)
                        and np.all(np.abs(raw_step) <= max_step)):
                    n1 = n0 + raw_step
                    if np.all((n1 > lower + eps_margin) & (n1 < upper - eps_margin) & (n1 != n0)):
                        res1 = evaluate_electronic(self.model, q, n1)
                        r1 = residual_of(res1)
                        dn = n1 - n0
                        dr = r1 - r0
                        monotone_pair = np.all(((dn > 0) & (dr > 0)) | ((dn < 0) & (dr < 0)))
                        if monotone_pair:
                            n_lo = np.minimum(n0, n1)
                            n_hi = np.maximum(n0, n1)
                            r_lo = np.where(n0 < n1, r0, r1)
                            r_hi = np.where(n0 < n1, r1, r0)
                            if (np.all(r_lo < 0.0) and np.all(r_hi > 0.0)
                                    and np.all((n_hi - n_lo) > 10.0 * self.number_tolerance)):
                                lo, hi, rlo, rhi = n_lo, n_hi, r_lo, r_hi

            if lo is None:
                lo = np.full(nframes, lower)
                hi = np.full(nframes, upper)
                rlo = residual_of(evaluate_electronic(self.model, q, lo))
                rhi = residual_of(evaluate_electronic(self.model, q, hi))
                if np.any(rlo >= 0) or np.any(rhi <= 0):
                    raise PotentialError(
                        "electronic minimum is not bracketed strictly inside electron_bounds; "
                        "check the model/calibration/domain (no boundary clamping is applied)"
                    )

            number = lo + (hi - lo) * 0.5
            done = np.zeros(nframes, dtype=bool)
            w_lo = np.ones(nframes, dtype=float)
            w_hi = np.ones(nframes, dtype=float)
            last_side = np.zeros(nframes, dtype=np.int8)
            stagnant = np.zeros(nframes, dtype=np.int32)
            for iteration in range(1, self.max_iterations + 1):
                # Illinois-modified safeguarded secant retains batching, hits
                # the exact root in 1 update on quadratic charging models, and
                # converges superlinearly on nonlinear convex models without
                # stalling at either bracket endpoint.
                eff_rlo = w_lo * rlo
                eff_rhi = w_hi * rhi
                scale = np.maximum(np.abs(eff_rlo), np.abs(eff_rhi))
                with np.errstate(divide="ignore", invalid="ignore"):
                    raw_frac = -(eff_rlo / scale) / (eff_rhi / scale - eff_rlo / scale)
                use_bisect = (~np.isfinite(raw_frac)) | (stagnant >= 3)
                fraction = np.where(use_bisect, 0.5, np.clip(raw_frac, 1e-7, 1.0 - 1e-7))
                number = np.where(done, number, lo + (hi - lo) * fraction)
                result = evaluate_electronic(self.model, q, number)
                residual = residual_of(result)
                if np.any((~done) & ((residual < rlo) | (residual > rhi))):
                    raise PotentialError("dE/dN is not monotone in electron_bounds; a convex electronic model is required")
                done |= np.abs(residual) <= self.chemical_potential_tolerance_au
                if np.all(done):
                    return _finalize(result, number, residual, iteration, lo, rlo, hi, rhi)
                below = (~done) & (residual < 0)
                above = (~done) & ~below
                same_lo = below & (last_side == -1)
                same_hi = above & (last_side == 1)
                lo = np.where(below, number, lo)
                rlo = np.where(below, residual, rlo)
                hi = np.where(above, number, hi)
                rhi = np.where(above, residual, rhi)
                w_lo = np.where(below, 1.0, np.where(same_hi, 0.5 * w_lo, np.where(above, 1.0, w_lo)))
                w_hi = np.where(above, 1.0, np.where(same_lo, 0.5 * w_hi, np.where(below, 1.0, w_hi)))
                stagnant = np.where(use_bisect, 0, np.where(same_lo | same_hi, stagnant + 1, 0))
                last_side = np.where(below, -1, np.where(above, 1, last_side))
                if np.any((~done) & ((hi - lo) <= self.number_tolerance)):
                    raise PotentialError("electronic bracket reached number_tolerance before chemical-potential convergence")
            raise PotentialError("electronic minimization exceeded max_iterations")
        except BaseException:
            cache.root = None
            cache.slope = None
            raise

    def evaluate(self, q):
        return self.solve(q).pes


def build_adiabatic_electrode(*, model, reservoir, electron_bounds, **solver_options):
    """Importable factory for the existing ``potential.provider='python'`` route.

    ``model={factory: 'module:builder', params: {...}}`` constructs an atomic-unit
    number-dependent provider. ``reservoir`` contains ElectronReservoir fields.
    The *outer* Python potential must also use atomic units and physical forces.
    Existing input-path resolution handles nested file-based factory strings.
    """
    if not isinstance(model, dict) or set(model) - {"factory", "params"} or "factory" not in model:
        raise ValueError("model requires factory and optional params")
    if not isinstance(model.get("params", {}), dict):
        raise ValueError("model.params must be a mapping")
    if not isinstance(reservoir, dict):
        raise ValueError("reservoir must be a mapping of ElectronReservoir fields")
    bath = ElectronReservoir(**reservoir)
    provider = import_object(model["factory"])(**model.get("params", {}))
    try:
        return AdiabaticElectrodePotential(provider, bath, electron_bounds=electron_bounds, owns_model=True, **solver_options)
    except BaseException:
        close = getattr(provider, "close", None)
        if callable(close):
            close()
        raise
