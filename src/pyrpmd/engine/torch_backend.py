"""Opt-in, device-resident real-mass ring-polymer dynamics (atomic units).

This Python API is deliberately separate from the NumPy workflow/checkpoint
contract. State has shape [trajectories, beads, atoms, 3]. Every physical PES
component receives all its independent configurations in one tensor call.

No ASE calculator is silently treated as a batched model. Regional contraction
requires an explicit additive energy decomposition; it is not force masking.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import numbers
from typing import Sequence
import weakref

import torch
from torch import Tensor

from ..potentials.base import (
    PotentialError,
    TensorPESResult,
    TensorPotential,
    normalize_torch_dtype as _normalize_dtype,
    validate_torch_tensor as _tensor,
)


def _integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _positive(value, name, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite real number")
    value = float(value)
    if not math.isfinite(value) or (value < 0 if allow_zero else value <= 0):
        raise ValueError(f"{name} must be finite and {'nonnegative' if allow_zero else 'positive'}")
    return value


def _independent(metadata, declared=None):
    if not isinstance(metadata, dict):
        raise ValueError("model metadata must be a mapping")
    capabilities = metadata.get("capabilities", {}) or {}
    if not isinstance(capabilities, dict):
        raise ValueError("model capabilities must be a mapping")
    promise = metadata.get("batch_independent") if declared is None else declared
    if (promise is not True or metadata.get("batch_independent") is False
            or metadata.get("stateful") or metadata.get("coupled_frames")
            or metadata.get("ring_polymer_coupled") or capabilities.get("stateful")):
        raise ValueError("a deterministic, batch-independent model must be explicitly declared")


class _CallableTorchModule(torch.nn.Module):
    """Thin torch.nn.Module wrapper for plain Python callables/lambdas."""

    def __init__(self, fn):
        super().__init__()
        self._fn = fn
        md = getattr(fn, "metadata", None)
        if isinstance(md, dict):
            self.metadata = dict(md)

    def forward(self, *args):
        return self._fn(*args)


class TorchPES:
    """Batched torch.nn.Module or callable adapter with no implicit host transfer.

    ``forward(q)`` (or ``forward(q, cell, pbc)`` for a periodic model) must
    return independent-frame energies [F] / [F,1], (energies, forces), or a
    mapping with energy/energies and optional forces, virial, or stress.
    Forces are negative derivatives in the MODEL's units. ``length_factor``
    is bohr per model length unit and ``energy_factor`` hartree per model
    energy unit. A model must explicitly promise batch independence, either
    here or through metadata['batch_independent'] = True.

    Construction moves the module and sets eval mode. Do not share it with
    a concurrently training model. Parameters' requires_grad flags are not
    changed; autograd.grad does not populate their .grad fields.
    """
    def __init__(self, model, *, device="cpu", dtype=None,
                 batch_independent=None, length_factor=1.0, energy_factor=1.0,
                 cell=None, pbc=None, periodic=False, virial="none"):
        if not isinstance(model, torch.nn.Module):
            if callable(model) and not isinstance(model, type) and not hasattr(model, "calculate"):
                model = _CallableTorchModule(model)
            else:
                raise TypeError("model must be a torch.nn.Module or callable; ASE calculators need an explicit model adapter")
        metadata = getattr(model, "metadata", {}) or {}
        _independent(metadata, batch_independent)
        if not isinstance(periodic, bool):
            raise ValueError("periodic must be a boolean")
        if virial not in ("none", "provided", "autograd", "auto"):
            raise ValueError("virial must be none, provided, autograd, or auto")
        self.dtype = _normalize_dtype(dtype)
        requested = torch.device(device)
        if requested.type not in ("cpu", "cuda"):
            raise ValueError("this backend supports CPU and CUDA devices")
        # Resolve cuda -> cuda:N once, before entering the hot loop.
        self.device = torch.empty(0, device=requested).device
        self.length_factor = _positive(length_factor, "length_factor")
        self.energy_factor = _positive(energy_factor, "energy_factor")
        self._is_unit_length = self.length_factor == 1.0
        self._is_unit_energy = self.energy_factor == 1.0
        self._force_scale = self.energy_factor / self.length_factor
        self._is_unit_force = self._force_scale == 1.0
        self.periodic, self.virial_mode = periodic, virial
        flags = torch.as_tensor([False] * 3 if pbc is None else pbc, device=self.device)
        if flags.dtype != torch.bool or flags.shape != (3,):
            raise ValueError("pbc must contain three booleans")
        self.pbc = flags.detach().clone()
        self.cell = None
        if cell is not None:
            cell64 = torch.as_tensor(cell, dtype=torch.float64, device=self.device).detach().clone()
            if (cell64.shape != (3, 3) or not torch.isfinite(cell64).all().item()
                    or torch.linalg.det(cell64).abs().item() == 0):
                raise ValueError("cell must be a finite nonsingular [3,3] matrix in bohr")
            cell64 /= self.length_factor
            self.cell = cell64.to(dtype=self.dtype)
        if periodic and self.cell is None:
            raise ValueError("periodic=True requires a cell")
        if self.pbc.any().item() and not periodic:
            raise ValueError("periodic boundary flags require periodic=True")
        self._volume = None if self.cell is None else torch.linalg.det(self.cell).abs()
        self._eye3 = torch.eye(3, dtype=self.dtype, device=self.device)
        try:
            self.model = model.to(device=self.device, dtype=self.dtype).eval()
        except Exception as exc:
            raise PotentialError(f"failed to convert model to {self.dtype} on {self.device}: {exc}") from exc
        for kind, items in (("parameter", self.model.parameters()), ("buffer", self.model.buffers())):
            for tensor in items:
                if tensor.is_floating_point() and tensor.dtype != self.dtype:
                    raise PotentialError(
                        f"model {kind} remained {tensor.dtype}; expected {self.dtype} without fallback"
                    )
        # Capability cache: analytic models skip enable_grad()/requires_grad_/strain.
        self._analytic_fast_path = None
        self._detached_no_virial = False
        if (metadata.get("analytic_forces") is True
                and self.virial_mode != "autograd"
                and not (self.virial_mode == "auto" and self.periodic
                         and not metadata.get("analytic_virial"))):
            self._analytic_fast_path = True
        self.metadata = {"provider": "torch-tensor", "batch_independent": True,
                         "trajectory_batch_safe": True, "execution_device": str(self.device)}
        if self.dtype != torch.float64:
            self.metadata["dtype"] = "float32"

    @classmethod
    def from_provider(cls, provider, *, batch_independent=None, dtype=None, device="cpu"):
        """Adapt an open TorchPotential, builtin `.as_torch_module`, or TensorPotential.

        Never silently falls back to float64 when float32 conversion fails.
        """
        metadata = getattr(provider, "metadata", {}) or {}
        if isinstance(metadata, dict) and metadata.get("provider") == "torch":
            if (getattr(provider, "closed", False)
                    or getattr(provider, "delegate", None) is not None):
                raise ValueError("requires an open, module-backed TorchPotential, not a NumPy delegate")
            _independent(metadata, batch_independent)
            if batch_independent is None:
                batch_independent = metadata.get("batch_independent")
            resolved_dtype = _normalize_dtype(metadata.get("dtype", torch.float64) if dtype is None else dtype)
            if metadata.get("dtype") == "float64" and resolved_dtype == torch.float32:
                # Honor explicit float32 conversion via module.to(float32); TorchPES.__init__ enforces strictness.
                pass
            return cls(provider.model, device=provider.device,
                       dtype=resolved_dtype,
                       batch_independent=batch_independent,
                       length_factor=provider.length_factor, energy_factor=provider.energy_factor,
                       cell=provider.cell, pbc=provider.pbc, periodic=provider.periodic,
                       virial=provider.virial_mode)
        if callable(getattr(provider, "as_torch_module", None)):
            if getattr(provider, "closed", False):
                raise ValueError("cannot adapt closed potential")
            target_dtype = _normalize_dtype(dtype)
            try:
                module = provider.as_torch_module(dtype=target_dtype, device=device)
            except (PotentialError, ValueError):
                raise
            except Exception as exc:
                raise PotentialError(
                    f"failed to convert {type(provider).__name__} to {target_dtype}: {exc}"
                ) from exc
            return cls(module, device=device, dtype=target_dtype,
                       batch_independent=True if batch_independent is None else batch_independent)
        if isinstance(provider, TensorPotential):
            if getattr(provider, "closed", False):
                raise ValueError("cannot adapt closed potential")
            pot_dtype = _normalize_dtype(getattr(provider, "dtype", None))
            if dtype is not None and _normalize_dtype(dtype) != pot_dtype:
                raise PotentialError(
                    f"TensorPotential dtype {pot_dtype} does not match requested {dtype}; refusing implicit cast"
                )
            if isinstance(provider, cls):
                return provider
            return cls(provider.evaluate_tensor, device=provider.device, dtype=pot_dtype,
                       batch_independent=True if batch_independent is None else batch_independent)
        raise ValueError("requires an open TorchPotential, TensorPotential, or as_torch_module()-capable provider")

    def _unpack_output(self, out, frames):
        force = virial = stress = None
        if isinstance(out, TensorPESResult):
            energy, force, virial = out.energy, out.forces, out.virial
        elif isinstance(out, dict):
            energy = out.get("energy", out.get("energies"))
            force, virial, stress = out.get("forces"), out.get("virial"), out.get("stress")
            if virial is not None and stress is not None:
                raise ValueError("return either virial or stress, not both")
        elif isinstance(out, (tuple, list)):
            if len(out) != 2:
                raise ValueError("model tuple must contain (energy, forces)")
            energy, force = out
        else:
            energy = out
        if not isinstance(energy, Tensor) or energy.shape not in ((frames,), (frames, 1)):
            raise ValueError("energy must be a tensor [frames] or [frames,1]")
        energy = energy.reshape(frames)
        _tensor(energy, "energy", (frames,), self.device, self.dtype)
        if stress is not None:
            _tensor(stress, "stress", (frames, 3, 3), self.device, self.dtype)
            if self._volume is None:
                raise ValueError("stress requires a cell")
            virial = -stress * self._volume
        return energy, force, virial

    def _finalize_result(self, energy, force, virial, positions_shape, frames):
        _tensor(force, "forces", positions_shape, self.device, self.dtype)
        if self.virial_mode == "provided" and virial is None:
            raise ValueError("virial='provided' requires virial or stress")
        if self.virial_mode == "none":
            virial = None
        if virial is not None:
            _tensor(virial, "virial", (frames, 3, 3), self.device, self.dtype)
            virial = virial.detach() if self._is_unit_energy else (virial.detach() * self.energy_factor)
        out_energy = energy.detach() if self._is_unit_energy else (energy.detach() * self.energy_factor)
        out_force = force.detach() if self._is_unit_force else (force.detach() * self._force_scale)
        return TensorPESResult(out_energy, out_force, virial)

    def evaluate_tensor(self, positions):
        if not isinstance(positions, Tensor) or positions.ndim != 3 or min(positions.shape) < 1:
            raise ValueError("positions must be a nonempty tensor [frames,atoms,3]")
        frames, atoms, _ = positions.shape
        _tensor(positions, "positions", (frames, atoms, 3), self.device, self.dtype)
        if torch.is_inference_mode_enabled():
            raise ValueError("use no_grad, not inference_mode: energy-only models need coordinate gradients")

        # Fast path for models known to return analytic forces (and virials when needed):
        # skips enable_grad(), requires_grad_(True), q/1.0, and unconditional strain matmuls.
        if self._analytic_fast_path is True:
            with torch.no_grad():
                qe = positions.detach() if self._is_unit_length else (positions.detach() / self.length_factor)
                if self.periodic:
                    cell = None if self.cell is None else self.cell.expand(frames, 3, 3)
                    out = self.model(qe, cell, self.pbc.expand(frames, 3))
                else:
                    out = self.model(qe)
            energy, force, virial = self._unpack_output(out, frames)
            needs_strain_fallback = (
                self.virial_mode == "auto"
                and self.periodic
                and virial is None
                and not self._detached_no_virial
            )
            if force is not None and not needs_strain_fallback:
                return self._finalize_result(energy, force, virial, positions.shape, frames)
            # Model dynamically omitted analytic forces or virial; fall back safely.
            self._analytic_fast_path = False

        with torch.enable_grad():
            q_base = positions.detach() if self._is_unit_length else (positions.detach() / self.length_factor)
            q = q_base.requires_grad_(True)
            cell = None if self.cell is None else self.cell.expand(frames, 3, 3)
            strain = None
            qe = q
            if self.virial_mode == "autograd" or (self.virial_mode == "auto" and self.periodic):
                strain = torch.zeros((frames, 3, 3), dtype=self.dtype, device=self.device, requires_grad=True)
                transform = self._eye3 + strain
                qe = q @ transform.transpose(-1, -2)
                if cell is not None:
                    cell = cell @ transform.transpose(-1, -2)
            out = self.model(qe, cell, self.pbc.expand(frames, 3)) if self.periodic else self.model(qe)
            energy, force, virial = self._unpack_output(out, frames)
            had_direct_force = force is not None
            derive_strain = strain is not None and (self.virial_mode == "autograd" or virial is None)
            targets = ([q] if force is None else []) + ([strain] if derive_strain else [])
            used_autograd = False
            if targets:
                if not energy.requires_grad:
                    if force is None or self.virial_mode == "autograd":
                        raise ValueError("detached model energy cannot supply forces/virial")
                else:
                    used_autograd = True
                    gradients = torch.autograd.grad(energy.sum(), targets, allow_unused=True)
                    if all(g is None for g in gradients):
                        raise ValueError("model energy is disconnected from coordinates/strain")
                    gradients = iter(gradients)
                    if force is None:
                        gradient = next(gradients)
                        force = torch.zeros_like(q) if gradient is None else -gradient
                    if derive_strain:
                        gradient = next(gradients)
                        virial = torch.zeros_like(strain) if gradient is None else -gradient
            result = self._finalize_result(energy, force, virial, positions.shape, frames)
            if self._analytic_fast_path is None:
                if had_direct_force and not used_autograd and self.virial_mode != "autograd":
                    self._analytic_fast_path = True
                    if self.virial_mode == "auto" and self.periodic and virial is None:
                        self._detached_no_virial = True
                else:
                    self._analytic_fast_path = False
            return result


class TorchRPCTerm:
    """One additive energy component on Pc contracted beads, across all rings.

    Optional ``atoms`` select the coordinates on which THIS energy component
    depends. Interactions with atoms outside that set must be separate energy
    components; masking forces of an undecomposed model would be incorrect.
    Energy is distributed uniformly over P beads when Pc<P; only its sum is
    defined. Force lifting is the exact derivative (P/Pc) T.T F.
    """
    def __init__(self, potential: TorchPES | TensorPotential, nbeads, contracted_beads=None, *, atoms=None):
        if not isinstance(potential, (TorchPES, TensorPotential)):
            raise TypeError("potential must be a TorchPES or TensorPotential")
        self.potential, self.device = potential, potential.device
        self.dtype = _normalize_dtype(getattr(potential, "dtype", torch.float64))
        self.nbeads = _integer(nbeads, "nbeads")
        self.contracted_beads = self.nbeads if contracted_beads is None else _integer(contracted_beads, "contracted_beads")
        if self.contracted_beads > self.nbeads:
            raise ValueError("contracted_beads cannot exceed nbeads")
        self.atoms = None
        self._indices = None
        if atoms is not None:
            self.atoms = tuple(_integer(i, "atom index", 0) for i in atoms)
            if not self.atoms or len(set(self.atoms)) != len(self.atoms):
                raise ValueError("atoms must be nonempty and distinct")
            self._indices = torch.tensor(self.atoms, dtype=torch.long, device=self.device)
        p, c = self.nbeads, self.contracted_beads
        if c == p:
            matrix = torch.eye(p, dtype=torch.float64, device=self.device)
        else:
            source = torch.arange(p, dtype=torch.float64, device=self.device)[None, :] / p
            target = torch.arange(c, dtype=torch.float64, device=self.device)[:, None] / c
            matrix = torch.ones((c, p), dtype=torch.float64, device=self.device)
            for k in range(1, (c + 1) // 2):
                matrix += 2 * torch.cos(2 * math.pi * k * (target - source))
            if c % 2 == 0:
                matrix += math.sqrt(2) * torch.cos(math.pi * torch.arange(c, dtype=torch.float64, device=self.device))[:, None] * torch.cos(math.pi * c * source)
            matrix /= p
        self._matrix = matrix.to(dtype=self.dtype)

    @property
    def matrix(self):
        """A copy of the coordinate projection, for inspection."""
        return self._matrix.clone()

    def evaluate_tensor(self, q):
        if not isinstance(q, Tensor) or q.ndim != 4 or min(q.shape) < 1:
            raise ValueError("q must be nonempty [trajectories,beads,atoms,3]")
        b, _, n, _ = q.shape
        p, c = self.nbeads, self.contracted_beads
        _tensor(q, "q", (b, p, n, 3), self.device, self.dtype)
        if self.atoms is not None and max(self.atoms) >= n:
            raise ValueError("regional atom index out of range")
        selected = q if self._indices is None else q.index_select(2, self._indices)
        contracted = selected if c == p else torch.einsum("cj,bjna->bcna", self._matrix, selected)
        result = self.potential.evaluate_tensor(contracted.reshape(b * c, selected.shape[2], 3))
        energy = result.energy.reshape(b, c)
        forces = result.forces.reshape(b, c, selected.shape[2], 3)
        virial = None
        if c != p:
            energy = energy.mean(dim=1, keepdim=True).expand(b, p)
            forces = (p / c) * torch.einsum("cj,bcna->bjna", self._matrix, forces)
        elif self._indices is None and result.virial is not None:
            virial = result.virial.reshape(b, p, 3, 3)
        if self._indices is not None:
            full = torch.zeros_like(q)
            full.index_copy_(2, self._indices, forces)
            forces = full
        return TensorPESResult(energy, forces, virial)


class TorchSplitPotential:
    """Explicit fast and slow additive terms; no implicit full-minus-reference.

    Supply correction models for slow terms when fast is a reference model.
    Each term's model is called once for all trajectories and contracted beads.
    Components remain caller-owned; this object does not close them.
    """
    def __init__(self, fast: Sequence[TorchRPCTerm], slow: Sequence[TorchRPCTerm] = ()):
        self.fast, self.slow = tuple(fast), tuple(slow)
        terms = self.fast + self.slow
        if not self.fast or not all(isinstance(t, TorchRPCTerm) for t in terms):
            raise ValueError("fast must contain at least one TorchRPCTerm; slow must contain terms")
        self.device, self.nbeads = terms[0].device, terms[0].nbeads
        self.dtype = terms[0].dtype
        if any(t.device != self.device or t.nbeads != self.nbeads or t.dtype != self.dtype for t in terms):
            raise ValueError("all terms must have the same device, dtype and full bead count")

    @staticmethod
    def _evaluate(terms, q):
        # Own the accumulators: components may share/reuse model output storage.
        energy = torch.zeros(q.shape[:2], dtype=q.dtype, device=q.device)
        force = torch.zeros_like(q)
        virial = None
        all_virial = True
        for term in terms:
            result = term.evaluate_tensor(q)
            energy.add_(result.energy)
            force.add_(result.forces)
            if result.virial is None:
                all_virial = False
                virial = None
            elif all_virial:
                if virial is None:
                    virial = result.virial.clone()
                else:
                    virial.add_(result.virial)
        return TensorPESResult(energy, force, virial)

    def evaluate_fast(self, q):
        return self._evaluate(self.fast, q)

    def evaluate_slow(self, q):
        return self._evaluate(self.slow, q)

    def evaluate_tensor(self, q):
        return self._evaluate(self.fast + self.slow, q)


def _weak_or_strong(obj):
    try:
        return (True, weakref.ref(obj))
    except TypeError:
        return (False, obj)


def _deref(ref):
    is_weak, target = ref
    return target() if is_weak else target


def _array_token(value):
    if value is None:
        return None
    if isinstance(value, Tensor):
        return ("tensor", id(value), value._version, tuple(value.shape), value.device)
    if hasattr(value, "tobytes"):
        return ("bytes", value.tobytes(), getattr(value, "shape", None))
    if isinstance(value, (list, tuple)):
        return tuple(value)
    return value


def _single_pes_token(pot):
    chain = []
    seen = set()
    queue = [pot]
    while queue:
        obj = queue.pop()
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        if getattr(obj, "closed", False):
            return None
        chain.append((
            id(obj),
            str(getattr(obj, "device", "")),
            _array_token(getattr(obj, "cell", None)),
            _array_token(getattr(obj, "pbc", None)),
            id(getattr(obj, "_cached_cell", None)),
            id(getattr(obj, "_cached_pbc", None)),
        ))
        for attr in ("provider", "adapter"):
            child = getattr(obj, attr, None)
            if child is not None:
                queue.append(child)
    return tuple(chain)


def _potential_identity_key(potential):
    if isinstance(potential, TorchSplitPotential):
        if (len(potential.fast) == 1 and not potential.slow
                and potential.fast[0].contracted_beads == potential.fast[0].nbeads
                and potential.fast[0].atoms is None):
            return ("single", id(potential.fast[0].potential))
        return (
            "split",
            tuple((id(t.potential), t.nbeads, t.contracted_beads, t.atoms) for t in potential.fast),
            tuple((id(t.potential), t.nbeads, t.contracted_beads, t.atoms) for t in potential.slow),
        )
    return ("single", id(potential))


def _potential_state_token(potential):
    if isinstance(potential, TorchSplitPotential):
        tokens = []
        for term in (*potential.fast, *potential.slow):
            tok = _single_pes_token(term.potential)
            if tok is None:
                return None
            tokens.append(tok)
        return tuple(tokens)
    return _single_pes_token(potential)


def _potential_refs(potential):
    if isinstance(potential, TorchSplitPotential):
        if (len(potential.fast) == 1 and not potential.slow
                and potential.fast[0].contracted_beads == potential.fast[0].nbeads
                and potential.fast[0].atoms is None):
            return (_weak_or_strong(potential.fast[0].potential),)
        return tuple(_weak_or_strong(t.potential) for t in (*potential.fast, *potential.slow))
    return (_weak_or_strong(potential),)


@dataclass
class TorchState:
    """Owned detached q,p tensors [trajectories,beads,atoms,3]."""
    q: Tensor
    p: Tensor
    step: int = 0
    time: float = 0.0
    _pes_cache: dict | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self):
        if not isinstance(self.q, Tensor) or self.q.ndim != 4 or min(self.q.shape) < 1:
            raise ValueError("q,p must be nonempty tensors [trajectories,beads,atoms,3]")
        b, p, n, _ = self.q.shape
        dtype = self.q.dtype if self.q.dtype in (torch.float64, torch.float32) else torch.float64
        _tensor(self.q, "q", (b, p, n, 3), self.q.device, dtype)
        _tensor(self.p, "p", self.q.shape, self.q.device, dtype)
        if not (torch.isfinite(self.q).all() & torch.isfinite(self.p).all()).item():
            raise ValueError("q,p must be finite")
        self.step = _integer(self.step, "step", 0)
        self.time = _positive(self.time, "time", allow_zero=True)
        self.q = self.q.detach().clone(memory_format=torch.contiguous_format)
        self.p = self.p.detach().clone(memory_format=torch.contiguous_format)
        self._pes_cache = None

    def invalidate_cache(self):
        """Drop any cached endpoint PES evaluation stored on this state."""
        self._pes_cache = None

    def _set_pes_cache(self, *, potential, bias, physical, fast_total, slow=None, fast_physical=None):
        token = _potential_state_token(potential)
        if token is None:
            self._pes_cache = None
            return
        self._pes_cache = {
            "q": self.q,
            "q_ptr": self.q.untyped_storage().data_ptr(),
            "q_version": self.q._version,
            "q_shape": tuple(self.q.shape),
            "q_device": self.q.device,
            "pot_key": _potential_identity_key(potential),
            "pot_refs": _potential_refs(potential),
            "pot_token": token,
            "bias_ref": None if bias is None else _weak_or_strong(bias),
            "physical": physical,
            "fast_physical": physical if fast_physical is None else fast_physical,
            "fast_total": fast_total,
            "slow": slow,
        }

    def _get_pes_cache(self, *, potential, bias=None, require_bias_match=True):
        cache = self._pes_cache
        if cache is None:
            return None
        if (cache["q"] is not self.q
                or cache["q_ptr"] != self.q.untyped_storage().data_ptr()
                or cache["q_version"] != self.q._version
                or cache["q_shape"] != tuple(self.q.shape)
                or cache["q_device"] != self.q.device):
            self._pes_cache = None
            return None
        if cache["pot_key"] != _potential_identity_key(potential):
            return None
        # Confirm every referenced potential object is still alive (guards against id() reuse).
        cur_refs = _potential_refs(potential)
        if len(cur_refs) != len(cache["pot_refs"]) or any(
            _deref(saved) is not _deref(cur)
            for saved, cur in zip(cache["pot_refs"], cur_refs)
        ):
            self._pes_cache = None
            return None
        token = _potential_state_token(potential)
        if token is None or token != cache["pot_token"]:
            self._pes_cache = None
            return None
        if require_bias_match:
            if bias is None:
                if cache["bias_ref"] is not None:
                    return None
            else:
                if cache["bias_ref"] is None or _deref(cache["bias_ref"]) is not bias:
                    return None
        return cache

    @classmethod
    def from_arrays(cls, q, p, *, device="cpu", dtype=torch.float64, step=0, time=0.0):
        """Explicit upload boundary; accepts [B,P,N,3] or one [P,N,3] ring."""
        target_dtype = _normalize_dtype(dtype)
        raw_q = torch.as_tensor(q, device=device)
        raw_p = torch.as_tensor(p, device=device)
        if any(value.is_complex() or value.dtype == torch.bool for value in (raw_q, raw_p)):
            raise ValueError("q,p must contain real numerical values, not complex or boolean data")
        # Convert from the original objects: converting Python floats through
        # a default-float32 temporary would irreversibly lose precision when float64 is requested.
        q = torch.as_tensor(q, dtype=target_dtype, device=device)
        p = torch.as_tensor(p, dtype=target_dtype, device=device)
        if q.ndim == 3 and p.ndim == 3:
            q, p = q.unsqueeze(0), p.unsqueeze(0)
        return cls(q, p, step, time)

    def snapshot(self):
        """Explicit host-copy boundary, not a legacy workflow checkpoint."""
        return {"q": self.q.detach().cpu().numpy().copy(),
                "p": self.p.detach().cpu().numpy().copy(),
                "step": self.step, "time": self.time}


class TorchDynamics:
    """Batched exact-normal-mode/Cayley propagation, PILE-L/TRPMD, and MTS.

    dt and State.step count OUTER steps. The deterministic map is
    Bslow(dt/2) [Bfast(h/2) A(h) Bfast(h/2)]**M Bslow(dt/2), h=dt/M.
    Optional OU thermostat half-steps bracket that map (OBABO/OBCBO).
    ``integrator="cayley-bcocb"`` instead applies B(dt/2) C(dt)**(1/2)
    O(dt) C(dt)**(1/2) B(dt/2), with a principal square-root Cayley map,
    NOT a Cayley map at half dt (Korol et al., JCP 152, 104102, Eq. 17).
    With MTS the palindrome is Bs(dt/2) [Bf(h/2) C(h)**(1/2)
    O(h) C(h)**(1/2) Bf(h/2)]**M Bs(dt/2). Slow/RPC forces are evaluated
    only at outer endpoints. This extension has timestep and contraction bias;
    the single-step harmonic exactness is NOT claimed for the composed MTS map.
    Its harmonic configurational marginal is exact within the physical-force
    stability limit, but stored momenta have finite-step bias. Use position-
    based quantum estimators; energy() remains the mechanical Hamiltonian.
    Production
    dynamics is unthermostatted unless explicitly requested. PILE-L thermalizes
    the centroid; TRPMD leaves it untouched. Real-mass variance is m*P/beta.

    ``normal_mode_layout="rpmdrate"`` uses RPMDrate's FFTW halfcomplex
    packing and 1/sqrt(P) normalization, independently of the integrator.
    The BCOCB C/O/C sequence then stays in normal modes between half maps.
    The default ``"rfft"`` preserves the original complex-rFFT arithmetic.
    Neither layout changes real masses, Hamiltonian units or PES batching.

    A propagate block is atomic, including RNG rollback on failure. Finite
    status is accumulated on device and read once at the block boundary.
    When ``reuse_endpoint_forces=True``, validated end-of-block PES evaluations
    carried on :class:`TorchState` are reused across blocks and observers with
    automatic invalidation on coordinate, potential, bias, or cell mutation.
    """
    def __init__(self, potential, masses, beta, nbeads, dt, *, inner_steps=1,
                 integrator="normal-mode-bab", thermostat=None, gamma_centroid=1.0,
                 seed=0, normal_mode_layout="rfft", bias=None,
                 reuse_endpoint_forces=False, dtype=None):
        if normal_mode_layout not in ("rfft", "rpmdrate"):
            raise ValueError("normal_mode_layout must be rfft or rpmdrate")
        if not isinstance(reuse_endpoint_forces, bool):
            raise ValueError("reuse_endpoint_forces must be a boolean")
        self.normal_mode_layout = normal_mode_layout
        self.reuse_endpoint_forces = reuse_endpoint_forces
        self.nbeads = _integer(nbeads, "nbeads")
        self.inner_steps = _integer(inner_steps, "inner_steps")
        self.beta, self.dt = _positive(beta, "beta"), _positive(dt, "dt")
        if (not isinstance(potential, (TorchPES, TorchSplitPotential, TensorPotential))
                and callable(getattr(potential, "as_torch_module", None))):
            potential = TorchPES.from_provider(potential, dtype=dtype)
        if isinstance(potential, (TorchPES, TensorPotential)) and not isinstance(potential, TorchSplitPotential):
            pot_dtype = _normalize_dtype(getattr(potential, "dtype", torch.float64))
            if dtype is not None and _normalize_dtype(dtype) != pot_dtype:
                raise ValueError(f"dynamics dtype {_normalize_dtype(dtype)} does not match potential dtype {pot_dtype}")
            potential = TorchSplitPotential([TorchRPCTerm(potential, self.nbeads)])
        if not isinstance(potential, TorchSplitPotential) or potential.nbeads != self.nbeads:
            raise ValueError("potential must be a TorchPES, TensorPotential, or matching TorchSplitPotential")
        if self.inner_steps > 1 and not potential.slow:
            raise ValueError("inner_steps>1 requires an explicit slow potential component")
        if integrator not in ("normal-mode-bab", "cayley-bcb", "cayley-bcocb"):
            raise ValueError("integrator must be normal-mode-bab, cayley-bcb, or cayley-bcocb")
        if thermostat not in (None, "pile-l", "trpmd"):
            raise ValueError("thermostat must be None, pile-l, or trpmd")
        self.potential, self.device = potential, potential.device
        pot_dtype = _normalize_dtype(getattr(potential, "dtype", torch.float64))
        self.dtype = pot_dtype if dtype is None else _normalize_dtype(dtype)
        if self.dtype != pot_dtype:
            raise ValueError(f"dynamics dtype {self.dtype} does not match potential dtype {pot_dtype}")
        if bias is not None and not callable(getattr(bias, "evaluate_tensor", None)):
            raise TypeError("bias must implement evaluate_tensor(q)")
        self.bias = bias
        self.integrator, self.thermostat = integrator, thermostat
        self.gamma_centroid = _positive(gamma_centroid, "gamma_centroid", allow_zero=True)
        raw_masses = torch.as_tensor(masses, device=self.device)
        if raw_masses.is_complex() or raw_masses.dtype == torch.bool:
            raise ValueError("masses must be real numerical values")
        masses64 = torch.as_tensor(masses, dtype=torch.float64, device=self.device).detach().clone()
        if (masses64.ndim != 1 or not masses64.numel()
                or not (torch.isfinite(masses64).all() & (masses64 > 0).all()).item()):
            raise ValueError("masses must be a nonempty, finite, positive vector")
        mass64 = masses64.reshape(1, 1, -1, 1)
        sigma64 = torch.sqrt(mass64 * (self.nbeads / self.beta))
        k = torch.arange(self.nbeads // 2 + 1, dtype=torch.float64, device=self.device)
        omega = 2 * self.nbeads / self.beta * torch.sin(math.pi * k / self.nbeads)
        self._normal_modes = None
        if normal_mode_layout == "rpmdrate":
            from .torch_normal_modes import RPMDrateNormalModes
            self._normal_modes = RPMDrateNormalModes(self.nbeads, device=self.device)
            omega = omega[self._normal_modes.frequency_indices]
        h = self.dt / self.inner_steps
        if integrator == "normal-mode-bab":
            theta = h * omega
            a, b, c = torch.cos(theta), h * torch.sinc(theta / math.pi), omega * torch.sin(theta)
        else:
            z = h * omega / 2
            den = 1 + z.square()
            a, b, c = (1 - z.square()) / den, h / den, h * omega.square() / den
        abc64 = tuple(v.reshape(1, -1, 1, 1) for v in (a, b, c))
        half_abc64 = None
        if integrator == "cayley-bcocb":
            # Principal square root of cay(dt*A). Squaring gives _abc, including
            # the exact centroid drift. cay(dt*A/2) would be a DIFFERENT method.
            root_den = torch.sqrt(1 + (h * omega / 2).square())
            half_abc64 = tuple(v.reshape(1, -1, 1, 1) for v in
                               (1 / root_den, (h / 2) / root_den,
                                (h / 2) * omega.square() / root_den))
        gamma = 2 * omega
        gamma[0] = self.gamma_centroid if thermostat == "pile-l" else 0
        ou_dt = h if integrator == "cayley-bcocb" else self.dt / 2
        decay64 = torch.exp(-gamma * ou_dt).reshape(1, -1, 1, 1)
        noise64 = torch.sqrt(-torch.expm1(-gamma * (2 * ou_dt))).reshape(1, -1, 1, 1)
        self._masses = masses64.to(dtype=self.dtype)
        self._mass = mass64.to(dtype=self.dtype)
        self._sigma = sigma64.to(dtype=self.dtype)
        self._abc = tuple(v.to(dtype=self.dtype) for v in abc64)
        self._half_abc = None if half_abc64 is None else tuple(v.to(dtype=self.dtype) for v in half_abc64)
        self._decay = decay64.to(dtype=self.dtype)
        self._noise = noise64.to(dtype=self.dtype)
        if not all(torch.isfinite(v).all().item() for v in
                   (*self._abc, *(self._half_abc or ()), self._sigma, self._decay, self._noise)):
            raise ValueError("free-ring or thermostat coefficients overflow")
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(_integer(seed, "seed", 0))
        self.force_evaluations = {"fast": 0, "slow": 0}
        self._step_observer = None
        self._parameters = self._signature()

    def _signature(self):
        return (self.nbeads, self.inner_steps, self.beta, self.dt, self.integrator,
                self.thermostat, self.gamma_centroid, id(self.potential), self.normal_mode_layout,
                id(self.bias), self.reuse_endpoint_forces, self.dtype)

    def _check(self, state):
        if not isinstance(state, TorchState):
            raise TypeError("state must be a TorchState")
        if self._signature() != self._parameters:
            raise ValueError("dynamics parameters are immutable; construct a new engine")
        if not isinstance(state.q, Tensor) or state.q.ndim != 4 or state.q.shape[0] < 1:
            raise ValueError("state must contain a nonempty trajectory batch")
        shape = (state.q.shape[0], self.nbeads, self._masses.numel(), 3)
        _tensor(state.q, "q", shape, self.device, self.dtype)
        _tensor(state.p, "p", shape, self.device, self.dtype)
        if not state.q.is_contiguous() or not state.p.is_contiguous():
            raise ValueError("state tensors must be contiguous and nonoverlapping")
        if state.q.requires_grad or state.p.requires_grad:
            raise ValueError("state tensors must be detached")
        if state.q.untyped_storage().data_ptr() == state.p.untyped_storage().data_ptr():
            raise ValueError("q,p must not share storage")
        _integer(state.step, "step", 0)
        _positive(state.time, "time", allow_zero=True)

    def sample_momenta(self, trajectories=1):
        shape = (_integer(trajectories, "trajectories"), self.nbeads, self._masses.numel(), 3)
        return torch.randn(shape, dtype=self.dtype, device=self.device, generator=self.generator) * self._sigma

    def _nm_forward(self, x):
        if self.dtype == torch.float64:
            return self._normal_modes.forward(x, bead_axis=1)
        z = torch.fft.rfft(x, dim=1, norm="ortho")
        tail = z.imag.narrow(1, 1, (self.nbeads - 1) // 2).flip((1,))
        return torch.cat((z.real, tail), dim=1)

    def _nm_inverse(self, modes):
        if self.dtype == torch.float64:
            return self._normal_modes.inverse(modes, bead_axis=1)
        half = self.nbeads // 2 + 1
        real = modes.narrow(1, 0, half)
        zero = torch.zeros_like(real.narrow(1, 0, 1))
        tail = modes.narrow(1, half, (self.nbeads - 1) // 2).flip((1,))
        imaginary = torch.cat((zero, tail, zero) if self.nbeads % 2 == 0 else (zero, tail), dim=1)
        return torch.fft.irfft(torch.complex(real, imaginary), n=self.nbeads, dim=1, norm="ortho")

    def _free(self, q, p, *, half=False):
        if self._normal_modes is not None:
            qk, pk = self._nm_forward(q), self._nm_forward(p)
            a, b, c = self._half_abc if half else self._abc
            return (self._nm_inverse(a * qk + b * pk / self._mass),
                    self._nm_inverse(a * pk - c * self._mass * qk))
        qk = torch.fft.rfft(q, dim=1, norm="ortho")
        pk = torch.fft.rfft(p, dim=1, norm="ortho")
        a, b, c = self._half_abc if half else self._abc
        return (torch.fft.irfft(a * qk + b * pk / self._mass, n=self.nbeads, dim=1, norm="ortho"),
                torch.fft.irfft(a * pk - c * self._mass * qk, n=self.nbeads, dim=1, norm="ortho"))

    def _thermostat(self, p):
        if self.thermostat is None:
            return p
        # Transform REAL bead noise. Independently sampling complex Fourier
        # noise gives incorrect centroid/Nyquist variances and correlations.
        noise = torch.randn(p.shape, dtype=p.dtype, device=p.device, generator=self.generator)
        if self._normal_modes is not None:
            pk, nk = self._nm_forward(p), self._nm_forward(noise)
            return self._nm_inverse(self._decay * pk + self._noise * self._sigma * nk)
        pk = torch.fft.rfft(p, dim=1, norm="ortho")
        nk = torch.fft.rfft(noise, dim=1, norm="ortho")
        return torch.fft.irfft(self._decay * pk + self._noise * self._sigma * nk,
                               n=self.nbeads, dim=1, norm="ortho")

    def _middle(self, q, p):
        """C^(1/2) O C^(1/2); packed path stays in normal modes throughout."""
        if self._normal_modes is None:
            q, p = self._free(q, p, half=True)
            p = self._thermostat(p)
            return self._free(q, p, half=True)
        qk, pk = self._nm_forward(q), self._nm_forward(p)
        a, b, c = self._half_abc
        qk, pk = a * qk + b * pk / self._mass, a * pk - c * self._mass * qk
        # Same real bead noise and RNG sequence as the default layout. Its
        # transform has variance 1 at zero/Nyquist and 1/2 in each paired slot.
        noise = torch.randn(p.shape, dtype=p.dtype, device=p.device, generator=self.generator)
        nk = self._nm_forward(noise)
        pk = self._decay * pk + self._noise * self._sigma * nk
        qk, pk = a * qk + b * pk / self._mass, a * pk - c * self._mass * qk
        return self._nm_inverse(qk), self._nm_inverse(pk)

    @staticmethod
    def _clone_result(result: TensorPESResult | None) -> TensorPESResult | None:
        if result is None:
            return None
        return TensorPESResult(
            result.energy.detach().clone(),
            result.forces.detach().clone(),
            None if result.virial is None else result.virial.detach().clone(),
        )

    @staticmethod
    def _combine_results(fast_res: TensorPESResult, slow_res: TensorPESResult | None) -> TensorPESResult:
        if slow_res is None:
            return fast_res
        virial = (None if fast_res.virial is None or slow_res.virial is None
                  else fast_res.virial + slow_res.virial)
        return TensorPESResult(
            fast_res.energy + slow_res.energy,
            fast_res.forces + slow_res.forces,
            virial,
        )

    def step(self, state):
        return self.propagate(state, 1)

    @torch.no_grad()
    def _run_steps(self, state, steps, *, collision_offsets=None,
                   sample_momenta_fn=None, observer=None):
        steps = _integer(steps, "steps", 0)
        self._check(state)
        if steps == 0:
            return state
        final_time = state.time + steps * self.dt
        if not math.isfinite(final_time):
            raise ValueError("state clock overflow")
        q, p = state.q.clone(), state.p.clone()
        rng_state = self.generator.get_state()
        valid = torch.isfinite(q).all() & torch.isfinite(p).all()

        def evaluate(kind):
            nonlocal valid
            self.force_evaluations[kind] += 1
            evaluator = self.potential.evaluate_fast if kind == "fast" else self.potential.evaluate_slow
            physical = evaluator(q)
            if kind == "fast" and self.bias is not None:
                biased = self.bias.evaluate_tensor(q)
                total = TensorPESResult(physical.energy + biased.energy,
                                        physical.forces + biased.forces,
                                        physical.virial)
            else:
                total = physical
            valid = valid & torch.isfinite(total.energy).all() & torch.isfinite(total.forces).all()
            if total.virial is not None:
                valid = valid & torch.isfinite(total.virial).all()
            return physical, total

        cached = (
            state._get_pes_cache(potential=self.potential, bias=self.bias, require_bias_match=True)
            if self.reuse_endpoint_forces else None
        )
        try:
            if cached is not None and cached["fast_total"] is not None:
                last_fast_tot = cached["fast_total"]
                last_fast_phys = cached["fast_physical"]
                fast = last_fast_tot.forces.clone()
                valid = valid & torch.isfinite(last_fast_tot.energy).all() & torch.isfinite(last_fast_tot.forces).all()
            else:
                last_fast_phys, last_fast_tot = evaluate("fast")
                fast = last_fast_tot.forces.clone()
            if self.potential.slow:
                if cached is not None and cached["slow"] is not None:
                    last_slow = cached["slow"]
                    slow = last_slow.forces.clone()
                    valid = valid & torch.isfinite(last_slow.energy).all() & torch.isfinite(last_slow.forces).all()
                else:
                    last_slow, _ = evaluate("slow")
                    slow = last_slow.forces.clone()
            else:
                last_slow = slow = None

            h = self.dt / self.inner_steps
            middle_ou = self.integrator == "cayley-bcocb"
            for step_idx in range(steps):
                if collision_offsets and step_idx in collision_offsets:
                    p = (self.sample_momenta(q.shape[0])
                         if sample_momenta_fn is None else sample_momenta_fn(step_idx, p))
                if not middle_ou:
                    p = self._thermostat(p)
                if slow is not None:
                    p.add_(slow, alpha=self.dt / 2)
                for _ in range(self.inner_steps):
                    p.add_(fast, alpha=h / 2)
                    if middle_ou and self.thermostat is not None:
                        q, p = self._middle(q, p)
                    else:
                        # With no thermostat the two square roots collapse
                        # to the existing full C map, without extra FFTs.
                        q, p = self._free(q, p)
                    last_fast_phys, last_fast_tot = evaluate("fast")
                    fast = last_fast_tot.forces.clone()
                    p.add_(fast, alpha=h / 2)
                if slow is not None:
                    last_slow, _ = evaluate("slow")
                    slow = last_slow.forces.clone()
                    p.add_(slow, alpha=self.dt / 2)
                if not middle_ou:
                    p = self._thermostat(p)
                valid = valid & torch.isfinite(q).all() & torch.isfinite(p).all()
                if observer is not None:
                    phys_now = self._combine_results(last_fast_phys, last_slow)
                    tot_now = self._combine_results(last_fast_tot, last_slow)
                    obs_ok = observer(step_idx + 1, q, p, phys_now, tot_now)
                    if obs_ok is not None:
                        valid = valid & obs_ok
            if not valid.item():
                raise FloatingPointError("nonfinite model result or integration state; block rolled back")
        except BaseException:
            self.generator.set_state(rng_state)
            raise
        state.q.copy_(q)
        state.p.copy_(p)
        state.step += steps
        state.time = final_time
        cached_fast_tot = self._clone_result(last_fast_tot)
        cached_fast_phys = (cached_fast_tot if self.bias is None
                            else self._clone_result(last_fast_phys))
        cached_slow = self._clone_result(last_slow)
        cached_phys = self._combine_results(cached_fast_phys, cached_slow)
        state._set_pes_cache(
            potential=self.potential,
            bias=self.bias,
            physical=cached_phys,
            fast_physical=cached_fast_phys,
            fast_total=cached_fast_tot,
            slow=cached_slow,
        )
        return state

    @torch.no_grad()
    def propagate(self, state, steps):
        return self._run_steps(state, steps, observer=self._step_observer)

    @torch.no_grad()
    def propagate_andersen(self, state, steps, *, collision_offsets=(),
                           sample_momenta_fn=None, observer=None):
        """Propagate ``steps`` with scheduled momentum refreshes in one device block.

        Momenta are refreshed before each 0-based step offset in
        ``collision_offsets`` without re-evaluating position-only PES forces or
        synchronizing between collisions.
        """
        return self._run_steps(
            state,
            steps,
            collision_offsets=collision_offsets,
            sample_momenta_fn=sample_momenta_fn,
            observer=observer,
        )

    @torch.no_grad()
    def energy(self, state):
        """Return one sum-beads Hamiltonian per trajectory, still on device."""
        self._check(state)
        cached = (
            state._get_pes_cache(potential=self.potential, bias=self.bias, require_bias_match=True)
            if self.reuse_endpoint_forces else None
        )
        if (cached is not None and cached["fast_total"] is not None
                and (not self.potential.slow or cached["slow"] is not None)):
            result = self._combine_results(cached["fast_total"], cached["slow"])
        else:
            physical = self.potential.evaluate_tensor(state.q)
            if self.bias is not None:
                biased = self.bias.evaluate_tensor(state.q)
                result = TensorPESResult(physical.energy + biased.energy,
                                         physical.forces + biased.forces,
                                         physical.virial)
            else:
                result = physical
            if self.reuse_endpoint_forces and not self.potential.slow:
                finite_check = [result.energy, result.forces]
                if result.virial is not None:
                    finite_check.append(result.virial)
                if torch.stack([torch.isfinite(v).all() for v in finite_check]).all().item():
                    cloned_tot = self._clone_result(result)
                    cloned_phys = cloned_tot if self.bias is None else self._clone_result(physical)
                    state._set_pes_cache(
                        potential=self.potential,
                        bias=self.bias,
                        physical=cloned_phys,
                        fast_physical=cloned_phys,
                        fast_total=cloned_tot,
                        slow=None,
                    )
        kinetic = (state.p.square() / (2 * self._mass)).sum(dim=(1, 2, 3))
        dq = state.q - torch.roll(state.q, -1, dims=1)
        spring = 0.5 * (self.nbeads / self.beta) ** 2 * (self._mass * dq.square()).sum(dim=(1, 2, 3))
        return result.energy.sum(dim=1) + kinetic + spring


__all__ = ["TensorPESResult", "TorchPES", "TorchRPCTerm", "TorchSplitPotential", "TorchState", "TorchDynamics"]
