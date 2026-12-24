"""Explicit, float64/float32 tensor bindings for the materials Torch workflow.

The bindings never call a NumPy evaluator. Analytic bindings own a snapshot of
their parameters; module/ML bindings borrow an already configured provider.
The caller owns that provider and must keep it open until propagation ends.
Constructing this module does not import Torch or initialize an accelerator.
"""
from __future__ import annotations

from collections.abc import Mapping
import re
import sys

from .base import (
    BackendUnavailableError,
    TensorPotential,
    is_tensor_pes_result,
    make_tensor_pes_result,
    normalize_torch_dtype,
    validate_torch_tensor,
    wrap_legacy_torch_pes,
)
from .builtin import (
    DoubleWellPotential,
    FreePotential,
    HarmonicPotential,
    MorsePairPotential,
    PeriodicCosinePotential,
    _BUILTIN_EVALUATE,
)
from .optional import TorchPotential
from .registry import tensor_workflow_providers


_TORCH_EVALUATE = TorchPotential.evaluate
_BUILTINS = (
    FreePotential,
    HarmonicPotential,
    MorsePairPotential,
    DoubleWellPotential,
    PeriodicCosinePotential,
)
TENSOR_WORKFLOW_ANALYTIC_MODELS = (
    "free",
    "harmonic",
    "morse_pair",
    "double_well",
    "periodic_cosine",
)
TENSOR_WORKFLOW_BRIDGE_PROVIDERS = tensor_workflow_providers()


def validate_workflow_torch_provider_spec(
    potential, *, context="sampling.engine='torch'", device=None, dtype="float64"
):
    """Validate statically that a potential spec can bind to ``make_workflow_torch_pes``.

    Runs at input preflight without importing Torch/JAX or opening model files.
    """
    from .base import LivePotentialSpec

    expected_dtype = "float64" if dtype is None else str(dtype).removeprefix("torch.")
    if expected_dtype not in ("float64", "float32"):
        raise ValueError(f"{context} dtype must be float64 or float32")
    if isinstance(potential, LivePotentialSpec):
        potential = potential.potential
    if isinstance(potential, Mapping):
        if not potential:
            raise ValueError(f"{context} requires an explicit [potential] specification")
        provider = potential.get("provider", potential.get("type", "builtin"))
        if provider == "builtin" or provider in TENSOR_WORKFLOW_ANALYTIC_MODELS:
            model = potential.get(
                "name",
                potential.get("model", "harmonic" if provider == "builtin" else provider),
            )
            if model not in TENSOR_WORKFLOW_ANALYTIC_MODELS:
                raise ValueError(
                    f"{context} builtin potential must be free, harmonic, morse_pair, double_well or periodic_cosine"
                )
            return
        if provider in TENSOR_WORKFLOW_BRIDGE_PROVIDERS:
            params = potential.get("params")
            pot_dtype = potential.get(
                "dtype", params.get("dtype") if isinstance(params, Mapping) else None
            )
            if pot_dtype is not None and pot_dtype != expected_dtype:
                raise ValueError(f"{context} requires {expected_dtype} potential precision")
            if provider in ("cabi", "native"):
                spec_device = potential.get(
                    "device", params.get("device") if isinstance(params, Mapping) else None
                )
                for candidate in (spec_device, device):
                    if candidate is not None and (
                        not isinstance(candidate, str)
                        or re.fullmatch(r"cuda(?::[0-9]+)?", candidate) is None
                    ):
                        raise ValueError(
                            f"{context} with C ABI / native potentials requires a CUDA device "
                            "('cuda' or 'cuda:<index>'); CPU C ABI uses sampling.engine='native'"
                        )
            return
        raise ValueError(
            f"{context} requires a supported tensor workflow potential provider "
            "(free, harmonic, morse_pair, double_well, periodic_cosine, jax-dlpack, jaxpip, "
            "torch, batched ML, or CUDA cabi/native), "
            f"got {provider!r}"
        )
    if potential is not None and (
        type(potential) in _BUILTINS
        or type(potential) is TorchPotential
        or callable(getattr(potential, "as_torch_pes", None))
    ):
        return
    raise ValueError(
        f"{context} requires a supported analytic, Torch, JAX DLPack, batched ML, "
        "or CUDA C ABI potential"
    )


def _independent(metadata, *, explicit, expected_dtype="float64"):
    if not isinstance(metadata, dict):
        raise ValueError("tensor workflow provider metadata must be a mapping")
    capabilities = metadata.get("capabilities", {})
    if not isinstance(capabilities, dict):
        raise ValueError("tensor workflow provider capabilities must be a mapping")
    if (
        (explicit and metadata.get("batch_independent") is not True)
        or metadata.get("batch_independent") is False
        or metadata.get("trajectory_batch_safe") is False
        or any(metadata.get(key) for key in ("stateful", "coupled_frames", "ring_polymer_coupled"))
        or capabilities.get("stateful")
    ):
        raise ValueError("tensor workflow requires an explicitly batch-independent, stateless provider")
    for name in ("dtype", "energy_dtype"):
        if name in metadata and metadata[name] != expected_dtype:
            raise ValueError(f"tensor workflow requires {expected_dtype}; no precision conversion")


def _device(torch, value):
    try:
        requested = torch.device(value)
    except (TypeError, RuntimeError) as error:
        raise ValueError("tensor workflow device must be cpu or cuda[:index]") from error
    if requested.type not in ("cpu", "cuda") or (
        requested.type == "cpu" and requested.index not in (None, 0)
    ):
        raise ValueError("tensor workflow device must be cpu or cuda[:index]")
    try:
        return torch.empty(0, device=requested).device
    except (RuntimeError, AssertionError) as error:
        raise BackendUnavailableError(
            f"requested tensor workflow device {value!r} is unavailable; no device fallback"
        ) from error


class ModuleTensorPotential:
    """Standalone TensorPotential adapter for a torch.nn.Module (no engine dependency)."""

    def __init__(
        self,
        model,
        *,
        device="cpu",
        dtype=None,
        length_factor=1.0,
        energy_factor=1.0,
        cell=None,
        pbc=None,
        periodic=False,
        virial="none",
    ):
        import torch

        self.dtype = normalize_torch_dtype(dtype)
        self.device = _device(torch, device)
        self.length_factor = float(length_factor)
        self.energy_factor = float(energy_factor)
        self._is_unit_length = self.length_factor == 1.0
        self._is_unit_energy = self.energy_factor == 1.0
        self._force_scale = self.energy_factor / self.length_factor
        self._is_unit_force = self._force_scale == 1.0
        self.periodic = bool(periodic)
        self.virial_mode = virial
        flags = torch.as_tensor([False] * 3 if pbc is None else pbc, device=self.device)
        self.pbc = flags.detach().clone()
        self.cell = None
        if cell is not None:
            cell64 = torch.as_tensor(cell, dtype=torch.float64, device=self.device).detach().clone()
            cell64 /= self.length_factor
            self.cell = cell64.to(dtype=self.dtype)
        self._volume = None if self.cell is None else torch.linalg.det(self.cell).abs()
        self._eye3 = torch.eye(3, dtype=self.dtype, device=self.device)
        self.model = model.to(device=self.device, dtype=self.dtype).eval()
        meta = getattr(model, "metadata", {}) or {}
        self._analytic_fast_path = bool(
            meta.get("analytic_forces") is True
            and self.virial_mode != "autograd"
            and not (self.virial_mode == "auto" and self.periodic and not meta.get("analytic_virial"))
        )
        self.metadata = {
            "provider": "torch-tensor",
            "batch_independent": True,
            "trajectory_batch_safe": True,
            "execution_device": str(self.device),
        }
        if self.dtype != torch.float64:
            self.metadata["dtype"] = "float32"

    @classmethod
    def from_provider(cls, provider, *, dtype=None):
        resolved_dtype = provider.metadata.get("dtype", "float64") if dtype is None else dtype
        return cls(
            provider.model,
            device=provider.device,
            dtype=resolved_dtype,
            length_factor=provider.length_factor,
            energy_factor=provider.energy_factor,
            cell=provider.cell,
            pbc=provider.pbc,
            periodic=provider.periodic,
            virial=provider.virial_mode,
        )

    def _unpack_output(self, out, frames, torch):
        force = virial = stress = None
        if isinstance(out, dict):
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
        if not isinstance(energy, torch.Tensor) or energy.shape not in ((frames,), (frames, 1)):
            raise ValueError("energy must be a tensor [frames] or [frames,1]")
        energy = energy.reshape(frames)
        validate_torch_tensor(energy, "energy", (frames,), self.device, self.dtype)
        if stress is not None:
            validate_torch_tensor(stress, "stress", (frames, 3, 3), self.device, self.dtype)
            if self._volume is None:
                raise ValueError("stress requires a cell")
            virial = -stress * self._volume
        return energy, force, virial

    def _finalize_result(self, energy, force, virial, positions_shape, frames):
        validate_torch_tensor(force, "forces", positions_shape, self.device, self.dtype)
        if self.virial_mode == "provided" and virial is None:
            raise ValueError("virial='provided' requires virial or stress")
        if self.virial_mode == "none":
            virial = None
        if virial is not None:
            validate_torch_tensor(virial, "virial", (frames, 3, 3), self.device, self.dtype)
            virial = virial.detach() if self._is_unit_energy else (virial.detach() * self.energy_factor)
        out_energy = energy.detach() if self._is_unit_energy else (energy.detach() * self.energy_factor)
        out_force = force.detach() if self._is_unit_force else (force.detach() * self._force_scale)
        return make_tensor_pes_result(out_energy, out_force, virial)

    def evaluate_tensor(self, positions):
        import torch

        if not isinstance(positions, torch.Tensor) or positions.ndim != 3 or min(positions.shape) < 1:
            raise ValueError("positions must be a nonempty tensor [frames,atoms,3]")
        frames = positions.shape[0]
        validate_torch_tensor(positions, "positions", (frames, positions.shape[1], 3), self.device, self.dtype)
        if torch.is_inference_mode_enabled():
            raise ValueError("use no_grad, not inference_mode: energy-only models need coordinate gradients")
        if self._analytic_fast_path:
            with torch.no_grad():
                qe = positions.detach() if self._is_unit_length else (positions.detach() / self.length_factor)
                if self.periodic:
                    cell = None if self.cell is None else self.cell.expand(frames, 3, 3)
                    out = self.model(qe, cell, self.pbc.expand(frames, 3))
                else:
                    out = self.model(qe)
            energy, force, virial = self._unpack_output(out, frames, torch)
            if force is not None and not (self.virial_mode == "auto" and self.periodic and virial is None):
                return self._finalize_result(energy, force, virial, positions.shape, frames)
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
            energy, force, virial = self._unpack_output(out, frames, torch)
            derive_strain = strain is not None and (self.virial_mode == "autograd" or virial is None)
            targets = ([q] if force is None else []) + ([strain] if derive_strain else [])
            if targets:
                if not energy.requires_grad:
                    if force is None or self.virial_mode == "autograd":
                        raise ValueError("detached model energy cannot supply forces/virial")
                else:
                    gradients = torch.autograd.grad(energy.sum(), targets, allow_unused=True)
                    if all(g is None for g in gradients):
                        raise ValueError("model energy is disconnected from coordinates/strain")
                    it = iter(gradients)
                    if force is None:
                        g = next(it)
                        force = torch.zeros_like(q) if g is None else -g
                    if derive_strain:
                        g = next(it)
                        virial = torch.zeros_like(strain) if g is None else -g
            return self._finalize_result(energy, force, virial, positions.shape, frames)


def make_module_torch_pes(model, *, device="cpu", dtype=None, length_factor=1.0, energy_factor=1.0,
                          cell=None, pbc=None, periodic=False, virial="none"):
    """Construct a TorchPES if torch_backend is loaded, else ModuleTensorPotential."""
    mod = sys.modules.get("pyrpmd.engine.torch_backend")
    torch_pes_cls = getattr(mod, "TorchPES", None) if mod is not None else None
    cls = torch_pes_cls if isinstance(torch_pes_cls, type) else ModuleTensorPotential
    return cls(
        model,
        device=device,
        dtype=dtype,
        length_factor=length_factor,
        energy_factor=energy_factor,
        cell=cell,
        pbc=pbc,
        periodic=periodic,
        virial=virial,
    )


def _builtin(provider, torch, device, *, torch_dtype=None):
    kind = type(provider)
    if "evaluate" in provider.__dict__ or kind.evaluate is not _BUILTIN_EVALUATE[kind]:
        raise ValueError("overridden built-in evaluator requires an explicit tensor binding")
    dtype = torch.float64 if torch_dtype is None else torch_dtype
    dtype_label = "float32" if dtype == torch.float32 else "float64"
    _independent(provider.metadata, explicit=False, expected_dtype=dtype_label)

    module = provider.as_torch_module(dtype=dtype, device=device)
    if kind is FreePotential:
        result = make_module_torch_pes(module, device=device, dtype=dtype, virial="provided")
    elif kind is PeriodicCosinePotential:
        result = make_module_torch_pes(
            module,
            device=device,
            dtype=dtype,
            cell=provider.cell,
            pbc=provider.pbc,
            periodic=True,
            virial="none",
        )
    else:
        result = make_module_torch_pes(module, device=device, dtype=dtype, virial="none")

    source_name = {
        FreePotential: "free",
        HarmonicPotential: "harmonic",
        MorsePairPotential: "morse_pair",
        DoubleWellPotential: "double_well",
        PeriodicCosinePotential: "periodic_cosine",
    }[kind]
    is_periodic = kind in (FreePotential, PeriodicCosinePotential)
    result.metadata.update(
        source_provider=source_name,
        dtype=dtype_label,
        energy_dtype=dtype_label,
        periodic=is_periodic,
        supports_pbc=is_periodic,
    )
    return result


def make_workflow_torch_pes(provider, *, device=None, dtype=None):
    """Bind one provider to float64 (or explicit float32) tensor propagation without a host fallback."""
    try:
        import torch
    except ImportError as error:
        raise BackendUnavailableError("tensor workflow requires PyTorch; install pyrpmd[gpu]") from error
    from .base import LivePotentialSpec

    target_dtype = normalize_torch_dtype(dtype)
    expected_label = "float32" if target_dtype == torch.float32 else "float64"

    if isinstance(provider, LivePotentialSpec):
        provider = provider.potential
    if getattr(provider, "closed", False):
        raise ValueError("tensor workflow cannot bind a closed provider")
    if type(provider) in _BUILTINS:
        return _builtin(
            provider,
            torch,
            _device(torch, "cpu" if device is None else device),
            torch_dtype=target_dtype,
        )
    bridge = getattr(provider, "as_torch_pes", None)
    if type(provider) is not TorchPotential and not callable(bridge):
        raise ValueError("provider has no supported tensor workflow binding; no NumPy fallback")
    _independent(getattr(provider, "metadata", None), explicit=True, expected_dtype=expected_label)
    if not hasattr(provider, "device"):
        raise ValueError("a tensor workflow provider must declare its device")
    actual = _device(torch, provider.device)
    requested = actual if device is None else _device(torch, device)
    if requested != actual:
        raise ValueError("tensor workflow device differs from the configured provider; no device conversion")
    declaration = provider.metadata.get("execution_device")
    if declaration is not None and _device(torch, declaration) != actual:
        raise ValueError("tensor workflow provider device declaration is inconsistent")
    if callable(bridge):
        if target_dtype == torch.float32:
            try:
                adapter = bridge(allow_float32=True)
            except TypeError:
                adapter = bridge()
        else:
            adapter = bridge()
    else:
        if "evaluate" in provider.__dict__ or type(provider).evaluate is not _TORCH_EVALUATE:
            raise ValueError("overridden Torch evaluator requires an explicit tensor binding")
        if provider.delegate is not None or not isinstance(provider.model, torch.nn.Module):
            raise ValueError("tensor workflow requires a module-backed TorchPotential, not a NumPy delegate")
        for tensor in (*provider.model.parameters(), *provider.model.buffers()):
            if tensor.is_complex() or (tensor.is_floating_point() and tensor.dtype != target_dtype):
                raise ValueError(f"tensor workflow model must retain {expected_label}; no precision conversion")
            if tensor.device != actual:
                raise ValueError("tensor workflow model and provider device differ; no device conversion")
        mod = sys.modules.get("pyrpmd.engine.torch_backend")
        torch_pes_cls = getattr(mod, "TorchPES", None) if mod is not None else None
        if isinstance(torch_pes_cls, type):
            adapter = torch_pes_cls.from_provider(provider, dtype=target_dtype)
        else:
            adapter = ModuleTensorPotential.from_provider(provider, dtype=target_dtype)
    if not isinstance(adapter, TensorPotential):
        raise ValueError("as_torch_pes must return a TensorPotential")
    _independent(getattr(adapter, "metadata", None), explicit=True, expected_dtype=expected_label)
    if _device(torch, adapter.device) != actual:
        raise ValueError("tensor bridge changed the provider device")
    declaration = adapter.metadata.get("execution_device")
    if declaration is not None and _device(torch, declaration) != actual:
        raise ValueError("tensor bridge device declaration is inconsistent")

    source_device = str(provider.device)

    def _evaluate_borrowed(positions):
        if getattr(provider, "closed", False):
            raise ValueError("borrowed tensor workflow provider is closed")
        if str(provider.device) != source_device:
            raise ValueError("borrowed tensor workflow provider device changed")
        if not isinstance(positions, torch.Tensor) or positions.ndim != 3 or min(positions.shape) < 1:
            raise ValueError("positions must be a nonempty tensor [frames,atoms,3]")
        frames, atoms, _ = positions.shape
        validate_torch_tensor(positions, "positions", (frames, atoms, 3), actual, target_dtype)
        result = adapter.evaluate_tensor(positions)
        if not is_tensor_pes_result(result):
            raise ValueError("tensor bridge must return TensorPESResult")
        validate_torch_tensor(result.energy, "energy", (frames,), actual, target_dtype)
        validate_torch_tensor(result.forces, "forces", positions.shape, actual, target_dtype)
        if result.virial is not None:
            validate_torch_tensor(result.virial, "virial", (frames, 3, 3), actual, target_dtype)
        return make_tensor_pes_result(
            result.energy.detach(),
            result.forces.detach(),
            None if result.virial is None else result.virial.detach(),
        )

    return wrap_legacy_torch_pes(
        provider,
        actual,
        target_dtype,
        lambda: {**provider.metadata, **adapter.metadata},
        _evaluate_borrowed,
    )
