"""Explicit, float64 tensor bindings for the materials Torch workflow.

The bindings never call a NumPy evaluator. Analytic bindings own a snapshot of
their parameters; module/ML bindings borrow an already configured provider.
The caller owns that provider and must keep it open until propagation ends.
Constructing this module does not import Torch or initialize an accelerator.
"""
from __future__ import annotations

from collections.abc import Mapping
import re
import numpy as np

from .base import BackendUnavailableError
from .builtin import (
    DoubleWellPotential, FreePotential, HarmonicPotential,
    MorsePairPotential, PeriodicCosinePotential, _BUILTIN_EVALUATE,
)
from .optional import TorchPotential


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
TENSOR_WORKFLOW_BRIDGE_PROVIDERS = (
    "jaxpip",
    "jax-dlpack",
    "torch",
    "mace-batched",
    "nequip-batched",
    "fairchem-batched",
    "deepmd-batched",
    "metatomic",
    "cabi",
    "native",
)


def validate_workflow_torch_provider_spec(
    potential, *, context="sampling.engine='torch'", device=None, dtype="float64"
):
    """Validate statically that a potential spec can bind to ``make_workflow_torch_pes``.

    Runs at input preflight without importing Torch/JAX or opening model files.
    """
    from . import _LivePotentialSpec

    expected_dtype = "float64" if dtype is None else str(dtype).removeprefix("torch.")
    if expected_dtype not in ("float64", "float32"):
        raise ValueError(f"{context} dtype must be float64 or float32")
    if isinstance(potential, _LivePotentialSpec):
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
    if ((explicit and metadata.get("batch_independent") is not True)
            or metadata.get("batch_independent") is False
            or metadata.get("trajectory_batch_safe") is False
            or any(metadata.get(key) for key in ("stateful", "coupled_frames", "ring_polymer_coupled"))
            or capabilities.get("stateful")):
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
            requested.type == "cpu" and requested.index not in (None, 0)):
        raise ValueError("tensor workflow device must be cpu or cuda[:index]")
    try:
        # Resolve cuda to its current index and cpu:0 to cpu once at binding.
        return torch.empty(0, device=requested).device
    except (RuntimeError, AssertionError) as error:
        raise BackendUnavailableError(
            f"requested tensor workflow device {value!r} is unavailable; no device fallback"
        ) from error


def _snapshot(value, name, *, shape=None, nonnegative=False):
    raw = np.asarray(value)
    if (raw.dtype.kind not in "iuf" or not np.isfinite(raw).all()
            or (shape is not None and raw.shape != shape)
            or (nonnegative and np.any(raw < 0))):
        raise ValueError(f"invalid tensor workflow {name} parameters")
    return np.array(raw, dtype=np.float64, copy=True)


def _builtin(provider, torch, TorchPES, device, *, torch_dtype=None):
    kind = type(provider)
    if ("evaluate" in provider.__dict__ or kind.evaluate is not _BUILTIN_EVALUATE[kind]):
        raise ValueError("overridden built-in evaluator requires an explicit tensor binding")
    dtype = torch.float64 if torch_dtype is None else torch_dtype
    dtype_label = "float32" if dtype == torch.float32 else "float64"
    _independent(provider.metadata, explicit=False, expected_dtype=dtype_label)

    class Free(torch.nn.Module):
        metadata = {"batch_independent": True, "analytic_forces": True, "analytic_virial": True}

        def forward(self, q):
            return {"energy": q.new_zeros(len(q)), "forces": torch.zeros_like(q),
                    "virial": q.new_zeros((len(q), 3, 3))}

    class Harmonic(torch.nn.Module):
        metadata = {"batch_independent": True, "analytic_forces": True}

        def __init__(self):
            super().__init__()
            for name in ("k", "center"):
                value = _snapshot(getattr(provider, name), "harmonic " + name,
                                  nonnegative=name == "k")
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

    class MorsePair(torch.nn.Module):
        metadata = {"batch_independent": True, "analytic_forces": True}

        def __init__(self):
            super().__init__()
            atoms = tuple(provider.atoms)
            if (len(atoms) != 2 or len(set(atoms)) != 2
                    or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) or int(i) < 0 for i in atoms)):
                raise ValueError("invalid tensor workflow morse_pair atoms")
            self.atom_a, self.atom_b = int(atoms[0]), int(atoms[1])
            self.depth = float(_snapshot(provider.depth, "morse_pair depth", shape=()))
            self.alpha = float(_snapshot(provider.alpha, "morse_pair alpha", shape=()))
            self.equilibrium = float(_snapshot(provider.equilibrium, "morse_pair equilibrium", shape=()))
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

    class DoubleWell(torch.nn.Module):
        metadata = {"batch_independent": True, "analytic_forces": True}

        def __init__(self):
            super().__init__()
            self.height = float(_snapshot(provider.height, "double_well height", shape=()))
            self.width = float(_snapshot(provider.width, "double_well width", shape=()))
            self.confinement = float(_snapshot(provider.confinement, "double_well confinement",
                                               shape=(), nonnegative=True))
            atom, axis = provider.atom, provider.axis
            if (isinstance(atom, (bool, np.bool_)) or not isinstance(atom, (int, np.integer)) or int(atom) < 0
                    or isinstance(axis, (bool, np.bool_)) or not isinstance(axis, (int, np.integer))
                    or int(axis) not in (0, 1, 2)
                    or self.height <= 0.0 or self.width <= 0.0):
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

    class PeriodicCosine(torch.nn.Module):
        metadata = {"batch_independent": True, "analytic_forces": True}

        def __init__(self):
            super().__init__()
            for name, shape in (("height", (3,)), ("inverse", (3, 3)),
                                ("perpendicular", (3, 3))):
                value = _snapshot(getattr(provider, name), "periodic cosine " + name,
                                  shape=shape, nonnegative=name == "height")
                self.register_buffer(name, torch.from_numpy(value))
            repeats = np.asarray(provider.repeats)
            if repeats.shape != (3,) or repeats.dtype.kind not in "iu" or np.any(repeats < 1):
                raise ValueError("periodic cosine repeats must be three positive integers")
            self.register_buffer("repeats", torch.from_numpy(repeats.astype(np.float64)))
            confinement = _snapshot(provider.confinement, "periodic cosine confinement",
                                    shape=(), nonnegative=True)
            self.confinement = float(confinement)
            self.maximum_atom = None
            atoms = None
            if provider.atoms is not None:
                atoms = np.asarray(provider.atoms)
                if (atoms.ndim != 1 or atoms.dtype.kind not in "iu" or not len(atoms)
                        or np.any(atoms < 0) or len(np.unique(atoms)) != len(atoms)
                        or np.any(atoms > np.iinfo(np.int64).max)):
                    raise ValueError("periodic cosine atoms must be distinct nonnegative indices")
                self.maximum_atom = int(atoms.max())
                atoms = torch.from_numpy(atoms.astype(np.int64, copy=True))
            self.register_buffer("atoms", atoms)

        def forward(self, q, cell, pbc):
            # This is the original fixed-lattice model. Its NumPy provider has
            # no variable-cell derivative or virial; neither is invented here.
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

    if kind is FreePotential:
        result = TorchPES(Free(), device=device, dtype=dtype, virial="provided")
    elif kind is HarmonicPotential:
        result = TorchPES(Harmonic(), device=device, dtype=dtype, virial="none")
    elif kind is MorsePairPotential:
        result = TorchPES(MorsePair(), device=device, dtype=dtype, virial="none")
    elif kind is DoubleWellPotential:
        result = TorchPES(DoubleWell(), device=device, dtype=dtype, virial="none")
    else:
        result = TorchPES(PeriodicCosine(), device=device, dtype=dtype, cell=provider.cell,
                          pbc=provider.pbc, periodic=True, virial="none")
    source_name = {
        FreePotential: "free",
        HarmonicPotential: "harmonic",
        MorsePairPotential: "morse_pair",
        DoubleWellPotential: "double_well",
        PeriodicCosinePotential: "periodic_cosine",
    }[kind]
    is_periodic = kind in (FreePotential, PeriodicCosinePotential)
    result.metadata.update(source_provider=source_name, dtype=dtype_label,
                           energy_dtype=dtype_label, periodic=is_periodic,
                           supports_pbc=is_periodic)
    return result


def make_workflow_torch_pes(provider, *, device=None, dtype=None):
    """Bind one provider to float64 (or explicit float32) tensor propagation without a host fallback.

    Free, harmonic, morse_pair, double_well, and fixed-lattice periodic-cosine
    bindings require the exact built-in class and its original evaluator.
    Harmonic parameters may broadcast over atoms/Cartesian axes but cannot
    select individual frames. Other models need an open module-backed
    :class:`TorchPotential`, or an explicit ``as_torch_pes()`` bridge such as
    the T04 batched ML providers or CUDA device-pointer :class:`CABIPotential`
    plugins. Both source and returned adapter must declare independent,
    stateless frames.

    ``device`` selects the device for analytic snapshots. For borrowed providers
    it must agree with their existing device: binding never moves a provider or
    changes its precision. No binding closes the source provider. This binding
    leaves finite-value checks to TorchDynamics's block boundary; its own
    shape/device/dtype checks introduce no per-evaluation host synchronization.
    Borrowed providers can still perform their existing validation/synchronization.
    """
    try:
        import torch
    except ImportError as error:
        raise BackendUnavailableError("tensor workflow requires PyTorch; install pyrpmd[gpu]") from error
    from ..torch_backend import TorchPES, TensorPESResult, _normalize_dtype, _tensor
    from . import _LivePotentialSpec

    target_dtype = _normalize_dtype(dtype)
    expected_label = "float32" if target_dtype == torch.float32 else "float64"

    if isinstance(provider, _LivePotentialSpec):
        provider = provider.potential
    if getattr(provider, "closed", False):
        raise ValueError("tensor workflow cannot bind a closed provider")
    if type(provider) in _BUILTINS:
        return _builtin(provider, torch, TorchPES, _device(torch, "cpu" if device is None else device),
                        torch_dtype=target_dtype)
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
        if ("evaluate" in provider.__dict__ or type(provider).evaluate is not _TORCH_EVALUATE):
            raise ValueError("overridden Torch evaluator requires an explicit tensor binding")
        if provider.delegate is not None or not isinstance(provider.model, torch.nn.Module):
            raise ValueError("tensor workflow requires a module-backed TorchPotential, not a NumPy delegate")
        for tensor in (*provider.model.parameters(), *provider.model.buffers()):
            if tensor.is_complex() or (tensor.is_floating_point() and tensor.dtype != target_dtype):
                raise ValueError(f"tensor workflow model must retain {expected_label}; no precision conversion")
            if tensor.device != actual:
                raise ValueError("tensor workflow model and provider device differ; no device conversion")
        adapter = TorchPES.from_provider(provider, dtype=target_dtype)
    if not isinstance(adapter, TorchPES):
        raise ValueError("as_torch_pes must return a TorchPES")
    _independent(getattr(adapter, "metadata", None), explicit=True, expected_dtype=expected_label)
    if _device(torch, adapter.device) != actual:
        raise ValueError("tensor bridge changed the provider device")
    declaration = adapter.metadata.get("execution_device")
    if declaration is not None and _device(torch, declaration) != actual:
        raise ValueError("tensor bridge device declaration is inconsistent")

    class Borrowed(TorchPES):
        def __init__(self):
            self.provider, self.adapter = provider, adapter
            self.device = actual
            self.dtype = target_dtype
            self.metadata = {**provider.metadata, **adapter.metadata}
            self._source_device = str(provider.device)

        def evaluate_tensor(self, positions):
            if getattr(self.provider, "closed", False):
                raise ValueError("borrowed tensor workflow provider is closed")
            if str(self.provider.device) != self._source_device:
                raise ValueError("borrowed tensor workflow provider device changed")
            if not isinstance(positions, torch.Tensor) or positions.ndim != 3 or min(positions.shape) < 1:
                raise ValueError("positions must be a nonempty tensor [frames,atoms,3]")
            frames, atoms, _ = positions.shape
            _tensor(positions, "positions", (frames, atoms, 3), self.device, self.dtype)
            result = self.adapter.evaluate_tensor(positions)
            if not isinstance(result, TensorPESResult):
                raise ValueError("tensor bridge must return TensorPESResult")
            _tensor(result.energy, "energy", (frames,), self.device, self.dtype)
            _tensor(result.forces, "forces", positions.shape, self.device, self.dtype)
            if result.virial is not None:
                _tensor(result.virial, "virial", (frames, 3, 3), self.device, self.dtype)
            return TensorPESResult(result.energy.detach(), result.forces.detach(),
                                   None if result.virial is None else result.virial.detach())

    return Borrowed()
