"""Explicit tensor PIMD and fixed-cell RPMD transport with atomic batch restart.

All replicas share one device-resident [B,P,N,3] state and one pair of owned
generators. The batch size is scientific input, never a scheduler decision.
A single checkpoint commits state, both RNGs, the launch phase and every
replica's immutable trajectory prefix together. Observations transfer reduced
records; coordinates and momenta leave the device only at checkpoints.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
import copy
import json
import math
import platform
from pathlib import Path
import re

import numpy as np

from ..checkpoint import CheckpointError, atomic_savez, load_checkpoint
from ..io import referenced_files
from ..parallel import root_call
from ..propagation import loop_options
from ..trajectory import TrajectoryStream, _descriptor, _walk_reverse
from .common import _fingerprint, checked_integer, write_json


KIND = "PyRPMD.materials-torch.v1"
_DEVICE = re.compile(r"(?:cpu|cuda(?::[0-9]+)?)\Z")
_DTYPES = ("float32", "float64")
_FIELDS = {"fingerprint", "sources", "runtime", "q", "p", "step", "time",
           "production_started", "rng_sampling", "rng_production", "trajectories"}


def _inferred_potential_device(potential):
    """Inspect a potential spec or live provider (including _LivePotentialSpec) for its device."""
    if isinstance(potential, Mapping):
        dev = potential.get("device")
        if dev is not None:
            return str(dev)
        params = potential.get("params")
        if isinstance(params, Mapping) and params.get("device") is not None:
            return str(params["device"])
        return None
    inner = getattr(potential, "potential", potential)
    for obj in (potential, inner):
        dev = getattr(obj, "device", None)
        if dev is not None:
            return str(dev)
    return None


def resolve_torch_materials(config, system):
    """Validate structural choices without importing Torch or loading a model."""
    if config.get("task") not in ("pimd", "diffusion"):
        raise ValueError("sampling.engine='torch' requires pimd or diffusion")
    if system.fixed_atoms or system.bond_constraints:
        raise ValueError("Torch materials currently require all atoms mobile and no bond constraints")
    for name in ("barostat", "path_integral", "active_learning", "electronic_friction"):
        if name in config:
            raise ValueError(f"Torch materials do not support {name}; select a compatible engine explicitly")
    sampling = config.get("sampling", {})
    if sampling.get("thermostat", "pile-l") != "pile-l":
        raise ValueError("Torch materials sampling requires thermostat='pile-l'")
    if sampling.get("integrator", "bcocb") != "bcocb":
        raise ValueError("Torch materials sampling.integrator must be 'bcocb'")
    if sampling.get("thermostat_params") or "andersen_schedule" in sampling:
        raise ValueError("Torch materials PILE-L uses gamma_centroid, not thermostat_params/andersen_schedule")
    dtype = sampling.get("dtype", "float64")
    if not isinstance(dtype, str) or dtype not in _DTYPES:
        raise ValueError("sampling.dtype must be 'float32' or 'float64'")
    loop = loop_options(config)
    if loop["integrator"] not in ("cayley-bcb", "normal-mode-bab"):
        raise ValueError("Torch materials production requires cayley-bcb or normal-mode-bab")
    if loop["loop_backend"] != "auto":
        raise ValueError("Torch materials require dynamics.loop_backend='auto'; sampling.engine selects Torch")
    if config.get("native") == "required" or config.get("dynamics", {}).get("native") == "required":
        raise ValueError("Torch materials cannot satisfy native='required'")
    block = checked_integer(loop["block_steps"], "dynamics.block_steps")
    if block > 65536:
        raise ValueError("dynamics.block_steps must be <= 65536")
    potential = config.get("potential", {})
    if hasattr(potential, "get"):
        provider = potential.get("provider", potential.get("type", "builtin"))
    else:
        meta = getattr(potential, "metadata", {}) or {}
        provider = meta.get("provider", "live_python") if isinstance(meta, Mapping) else "live_python"
    from ..potentials.torch_workflow import TENSOR_WORKFLOW_BRIDGE_PROVIDERS

    analytic = ("free", "harmonic", "periodic_cosine")
    bridges = TENSOR_WORKFLOW_BRIDGE_PROVIDERS
    if provider == "builtin" or provider in analytic:
        model = (potential.get("name", potential.get("model", "harmonic" if provider == "builtin" else provider))
                 if hasattr(potential, "get") else provider)
        if model not in analytic:
            raise ValueError("Torch materials builtin potential must be free, harmonic or periodic_cosine")
    elif provider not in (*analytic, *bridges):
        raise ValueError("Torch materials require a supported analytic, Torch or explicit batched tensor potential")
    inferred_device = _inferred_potential_device(potential)
    if isinstance(inferred_device, str) and inferred_device.strip().lower() == "auto":
        try:
            import torch as _torch

            inferred_device = "cuda" if _torch.cuda.is_available() else "cpu"
        except ImportError:
            inferred_device = "cpu"
    device = sampling.get("device", inferred_device if inferred_device is not None else "cpu")
    if isinstance(device, str) and device.strip().lower() == "auto":
        try:
            import torch as _torch

            device = "cuda" if _torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    if not isinstance(device, str) or not _DEVICE.fullmatch(device):
        raise ValueError("sampling.device must be cpu, cuda or cuda:<index>")
    if provider in ("cabi", "native") and device == "cpu":
        raise ValueError(
            "Torch materials with C ABI / native potentials require a CUDA device "
            "('cuda' or 'cuda:<index>'); CPU C ABI uses sampling.engine='native'"
        )
    layout = sampling.get("normal_mode_layout", "rfft")
    if layout not in ("rfft", "rpmdrate"):
        raise ValueError("sampling.normal_mode_layout must be rfft or rpmdrate")
    parallel = config.get("parallel", {})
    from ..parallel import execution_plan
    plan = execution_plan(parallel)
    if (plan.backend != "serial" or plan.mode != "serial" or plan.trajectory_workers != 1
            or plan.trajectory_groups != 1 or plan.bead_workers != 1 or plan.devices
            or plan.trajectories_per_gpu != 1 or plan.coordinator_ranks != 0
            or plan.scheduling != "static" or parallel.get("trajectory_batch_size", 1) != 1
            or parallel.get("pes_ranks", 1) != 1):
        raise ValueError("Torch materials use one serial device batch; set sampling.replicas/device, not parallel batching, MPI or workers")
    if config.get("output", {}).get("trajectory_storage", "stream") != "stream":
        raise ValueError("Torch materials require output.trajectory_storage='stream'")
    # Reuse the mature schedule, transport-selection and analysis validation.
    # This local copy only selects compatible validation controls; it never
    # changes the engine or re-enters dispatch. Scientific identity is untouched.
    from ..input import _copy_job_data

    legacy = _copy_job_data(config)
    legacy.setdefault("dynamics", {})["integrator"] = "cayley-bcb"
    from .materials import _resolve_legacy_materials
    options = _resolve_legacy_materials(legacy, system)
    if not np.isclose(options["sample_dt"], float(config["dt_au"]), rtol=1e-14, atol=0):
        raise ValueError("Torch materials sampling and production timesteps must match")
    options.update(device=device, dtype=dtype, normal_mode_layout=layout, block_steps=block,
                   threads=plan.threads, production_integrator=loop["integrator"])
    return options


def _path(output):
    return Path(output) / "checkpoints" / "materials_torch.npz"


def _identity(config, system):
    from ..input import _copy_job_data

    physics = _copy_job_data(config)
    physics.pop("diffusion", None)  # All atom centroids are already recorded.
    return _fingerprint(physics, system, {
        "materials_torch": 1, "rng_policy": "seedsequence-1306-two-owned-generators",
        "diffusion_launch": "independent_real_mass_maxwell",
    })


def _time(step, options):
    return (min(step, options["neq"]) * options["sample_dt"]
            + max(0, step - options["neq"]) * options["production_dt"])


def _scalar(saved, name, kind):
    value = np.asarray(saved[name])
    if value.shape != () or value.dtype.kind not in kind:
        raise CheckpointError(f"invalid Torch materials {name}")
    return value.item()


def _validate_runtime(runtime, options):
    required = {"torch", "device", "dtype", "platform", "machine", "threads", "interop_threads",
                "normal_mode_layout", "deterministic_algorithms", "cuda"}
    if not isinstance(runtime, dict):
        raise CheckpointError("invalid Torch materials runtime identity")
    device = runtime.get("device")
    cuda = isinstance(device, str) and re.fullmatch(r"cuda:[0-9]+", device) is not None
    if (set(runtime) != required | ({"cuda_device"} if cuda else set())
            or runtime.get("dtype") not in _DTYPES
            or ("dtype" in options and runtime.get("dtype") != options["dtype"])
            or (device != "cpu" and not cuda)
            or runtime.get("normal_mode_layout") != options["normal_mode_layout"]
            or runtime.get("deterministic_algorithms") is not True
            or any(not isinstance(runtime.get(key), str) or not runtime[key]
                   for key in ("torch", "platform", "machine"))
            or any(type(runtime.get(key)) is not int or runtime[key] < 1
                   for key in ("threads", "interop_threads"))
            or (runtime.get("cuda") is not None and not isinstance(runtime["cuda"], str))):
        raise CheckpointError("invalid Torch materials runtime identity")
    requested = options["device"]
    if (requested == "cpu" and device != "cpu") or (requested != "cpu" and not cuda) or (
            requested.startswith("cuda:") and requested != device):
        raise CheckpointError("Torch materials saved device differs from the requested device")
    if cuda:
        props = runtime["cuda_device"]
        if (not isinstance(props, dict) or set(props) != {"name", "major", "minor"}
                or not isinstance(props["name"], str) or not props["name"]
                or type(props["major"]) is not int or props["major"] < 1
                or type(props["minor"]) is not int or props["minor"] < 0):
            raise CheckpointError("invalid Torch materials CUDA runtime identity")
    return runtime


def _read_batch(config, system, output, options=None, *, analysis=False,
                materialize=False, only_complete=False):
    """Authenticate the batch, optionally collecting analysis in the same pass.

    ``materialize=True`` retains every recorded field. Otherwise ``analysis``
    retains scalar histories, mean radii and only transport-selected atoms.
    ``only_complete`` limits collection to finished runs, so the run entrypoint
    can replay a completed result in one pass without retaining histories when
    it must instead continue propagation. Every mode validates every field of
    every committed chunk, including fields not retained for analysis. Reading
    a checkpoint or preparing its analysis never imports Torch or opens a PES.
    """
    from .materials import _collect_frames, _trajectory_schema, _stream_directory
    options = resolve_torch_materials(config, system) if options is None else options
    with load_checkpoint(_path(output), expected_kind=KIND, require_integrity=True) as saved:
        if set(saved.files) - {"_pyrpmd_checkpoint"} != _FIELDS:
            raise CheckpointError("Torch materials checkpoint fields differ from its schema")
        if _scalar(saved, "fingerprint", "US") != _identity(config, system):
            raise CheckpointError("Torch materials checkpoint scientific settings differ")
        sources = json.loads(_scalar(saved, "sources", "US"))
        if sources != referenced_files(config):
            raise CheckpointError("Torch materials model/input source changed or is missing")
        step = _scalar(saved, "step", "iu")
        time = _scalar(saved, "time", "f")
        started = _scalar(saved, "production_started", "b")
        total = options["neq"] + options["nprod"]
        if (not 0 <= step <= total or not np.isfinite(time)
                or time != _time(step, options)
                or (started and step < options["neq"])
                or (not started and step > options["neq"])):
            raise CheckpointError("invalid Torch materials phase clock")
        shape = (options["replicas"], config["beads"], system.natoms, 3)
        expected_dtype = np.float32 if options["dtype"] == "float32" else np.float64
        arrays = {}
        for name in ("q", "p"):
            value = saved[name]
            if value.dtype != expected_dtype or value.shape != shape or not np.isfinite(value).all():
                raise CheckpointError(f"invalid Torch materials {name} state")
            arrays[name] = value.copy()
        for name in ("rng_sampling", "rng_production"):
            value = saved[name]
            if value.dtype != np.uint8 or value.ndim != 1 or not value.size:
                raise CheckpointError(f"invalid Torch materials {name}")
            arrays[name] = value.copy()
        runtime = _validate_runtime(json.loads(_scalar(saved, "runtime", "US")), options)
        trajectories = json.loads(_scalar(saved, "trajectories", "US"))
        if not isinstance(trajectories, list) or len(trajectories) != options["replicas"]:
            raise CheckpointError("Torch materials trajectory count differs from the batch")
        schema = _trajectory_schema(system, options)
        count = (step - options["neq"]) // options["interval"] + 1 if started else 0
        collect = (analysis or materialize) and (not only_complete or step == total)
        prepared = []

        def checked_chunks(replica, descriptor):
            seen = 0
            for _, metadata, chunk in _walk_reverse(_stream_directory(output, replica), descriptor):
                expected = (options["neq"] + np.arange(metadata["start"], metadata["stop"],
                                                     dtype=np.int64) * options["interval"])
                if not np.array_equal(chunk["sample_steps"], expected):
                    raise CheckpointError("Torch materials trajectory clock differs from the checkpoint")
                seen += len(expected)
                yield metadata["start"], metadata["stop"], chunk
            if seen != count:
                raise CheckpointError("Torch materials trajectory prefix is incomplete")

        for replica, descriptor in enumerate(trajectories):
            descriptor = _descriptor(descriptor)
            if descriptor["schema"] != schema or descriptor["frames"] != count:
                raise CheckpointError("Torch materials trajectory schema/phase count mismatch")
            chunks = checked_chunks(replica, descriptor)
            if collect:
                prepared.append(_collect_frames(chunks, schema, count, config, system, options,
                                                full=materialize))
            else:
                for _ in chunks:
                    pass
        result = dict(**arrays, step=step, time=time, production_started=started,
                      runtime=runtime, sources=sources, trajectories=trajectories,
                      complete=step == total, frames=count)
        if collect:
            # These histories are derived in memory, never checkpoint fields.
            result.update(analysis_data=prepared, analysis_materialized=materialize)
        return result


@contextmanager
def _execution_context(threads):
    import torch
    old_threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.set_num_threads(threads)
        # Unsupported deterministic model operations fail explicitly. No
        # reduction of precision or change of device is an error recovery path.
        torch.use_deterministic_algorithms(True)
        yield
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        torch.set_num_threads(old_threads)


def _runtime(device, options):
    import torch
    result = {"torch": str(torch.__version__), "device": str(device), "dtype": options["dtype"],
              "platform": platform.system(), "machine": platform.machine(),
              "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
              "normal_mode_layout": options["normal_mode_layout"], "deterministic_algorithms": True,
              "cuda": torch.version.cuda}
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        result["cuda_device"] = {"name": props.name, "major": props.major, "minor": props.minor}
    return result


class _FP32Result:
    __slots__ = ("energy", "forces", "virial")

    def __init__(self, energy, forces, virial=None):
        self.energy = energy
        self.forces = forces
        self.virial = virial


def _check_fp32_independent(metadata):
    if not isinstance(metadata, Mapping):
        raise ValueError("tensor workflow provider metadata must be a mapping")
    capabilities = metadata.get("capabilities", {})
    if not isinstance(capabilities, Mapping):
        raise ValueError("tensor workflow provider capabilities must be a mapping")
    if (metadata.get("batch_independent") is not True
            or metadata.get("trajectory_batch_safe") is False
            or any(metadata.get(key) for key in (
                "stateful", "history_dependent", "time_dependent",
                "coupled_frames", "ring_polymer_coupled"))
            or any(capabilities.get(key) for key in (
                "stateful", "history_dependent", "time_dependent"))):
        raise ValueError("tensor workflow requires an explicitly batch-independent, stateless provider")


class _FP32WorkflowPES:
    """Self-contained float32 tensor PES adapter for opt-in sampling.dtype='float32'."""

    slow = ()

    def __init__(self, provider, device):
        import torch
        from ..potentials.base import BackendUnavailableError
        from ..potentials.builtin import (
            DoubleWellPotential, FreePotential, HarmonicPotential, MorsePairPotential,
            PeriodicCosinePotential, _BUILTIN_EVALUATE,
        )
        from ..potentials.optional import TorchPotential
        from ..potentials.torch_workflow import _TORCH_EVALUATE

        try:
            requested = torch.device(device)
            self.device = torch.empty(0, device=requested).device
        except (TypeError, RuntimeError, AssertionError) as exc:
            raise BackendUnavailableError(
                f"requested tensor workflow device {device!r} is unavailable"
            ) from exc
        self.dtype = torch.float32
        self._provider = provider
        inner = provider.potential if hasattr(provider, "potential") and type(provider).__name__ == "_LivePotentialSpec" else provider
        self._inner = inner
        if getattr(inner, "closed", False):
            raise ValueError("tensor workflow cannot bind a closed provider")
        self._kind = None
        kind = type(inner)
        if kind in (FreePotential, HarmonicPotential, MorsePairPotential, DoubleWellPotential, PeriodicCosinePotential):
            if "evaluate" in inner.__dict__ or kind.evaluate is not _BUILTIN_EVALUATE[kind]:
                raise ValueError("overridden built-in evaluator requires an explicit tensor binding")
            if kind is FreePotential:
                self._kind = "free"
            elif kind is HarmonicPotential:
                self._kind = "harmonic"
                self._k = torch.as_tensor(np.asarray(inner.k, dtype=np.float32), dtype=torch.float32, device=self.device)
                self._center = torch.as_tensor(np.asarray(inner.center, dtype=np.float32), dtype=torch.float32, device=self.device)
            elif kind is MorsePairPotential:
                self._kind = "morse_pair"
                self._pair = tuple(int(i) for i in inner.atoms)
                self._depth = float(inner.depth)
                self._alpha = float(inner.alpha)
                self._equilibrium = float(inner.equilibrium)
            elif kind is DoubleWellPotential:
                self._kind = "double_well"
                self._dw_atom = int(inner.atom)
                self._dw_axis = int(inner.axis)
                self._dw_height = float(inner.height)
                self._dw_width = float(inner.width)
            else:
                self._kind = "periodic_cosine"
                self._height = torch.as_tensor(np.asarray(inner.height, dtype=np.float32), dtype=torch.float32, device=self.device)
                self._inverse = torch.as_tensor(np.asarray(inner.inverse, dtype=np.float32), dtype=torch.float32, device=self.device)
                self._perpendicular = torch.as_tensor(np.asarray(inner.perpendicular, dtype=np.float32), dtype=torch.float32, device=self.device)
                self._repeats = torch.as_tensor(np.asarray(inner.repeats, dtype=np.float32), dtype=torch.float32, device=self.device)
                self._confinement = float(inner.confinement)
                self._atoms = None if inner.atoms is None else torch.as_tensor(np.asarray(inner.atoms, dtype=np.int64), dtype=torch.long, device=self.device)
        elif type(inner) is TorchPotential or callable(getattr(inner, "as_torch_pes", None)):
            _check_fp32_independent(getattr(inner, "metadata", None))
            if not hasattr(inner, "device"):
                raise ValueError("a tensor workflow provider must declare its device")
            p_dev = torch.empty(0, device=torch.device(inner.device)).device
            if p_dev != self.device:
                raise ValueError(f"tensor workflow device {self.device} differs from provider device {p_dev}")
            declaration = inner.metadata.get("execution_device")
            if declaration is not None and torch.empty(0, device=torch.device(declaration)).device != p_dev:
                raise ValueError("tensor workflow provider device declaration is inconsistent")
            if callable(getattr(inner, "as_torch_pes", None)):
                self._kind = "bridge"
                try:
                    self._bridge = inner.as_torch_pes(allow_float32=True)
                except TypeError:
                    self._bridge = inner.as_torch_pes()
                _check_fp32_independent(getattr(self._bridge, "metadata", None))
                b_dev = torch.empty(0, device=torch.device(self._bridge.device)).device
                if b_dev != self.device:
                    raise ValueError(f"tensor provider device {b_dev} differs from requested {self.device}")
            else:
                if "evaluate" in inner.__dict__ or type(inner).evaluate is not _TORCH_EVALUATE:
                    raise ValueError("overridden Torch evaluator requires an explicit tensor binding")
                if inner.delegate is not None or not isinstance(inner.model, torch.nn.Module):
                    raise ValueError("tensor workflow requires a module-backed TorchPotential, not a NumPy delegate")
                self._kind = "torch_potential"
                try:
                    model_fp32 = copy.deepcopy(inner.model)
                    if hasattr(model_fp32, "to"):
                        model_fp32 = model_fp32.to(device=self.device, dtype=torch.float32)
                    if hasattr(model_fp32, "eval"):
                        model_fp32.eval()
                    if hasattr(model_fp32, "parameters"):
                        for param in model_fp32.parameters():
                            param.requires_grad_(False)
                    self._model = model_fp32
                    self._model_dtype = torch.float32
                except Exception:
                    self._model = inner.model
                    self._model_dtype = torch.float64
                self._periodic = bool(getattr(inner, "periodic", False))
                self._length_factor = float(getattr(inner, "length_factor", 1.0))
                self._energy_factor = float(getattr(inner, "energy_factor", 1.0))
                self._cell = (None if inner.cell is None else
                              torch.as_tensor(inner.cell / self._length_factor, dtype=self._model_dtype, device=self.device))
                self._pbc = torch.as_tensor(inner.pbc, dtype=torch.bool, device=self.device)
        else:
            raise ValueError("sampling.dtype='float32' requires a supported analytic or Torch tensor potential")

    def evaluate_tensor(self, q):
        import torch
        if getattr(self._inner, "closed", False):
            raise ValueError("borrowed tensor workflow provider is closed")
        batched = q.ndim == 4
        if batched:
            batch, beads, atoms, _ = q.shape
            x = q.reshape(batch * beads, atoms, 3)
        else:
            x = q
        if self._kind == "free":
            e = x.new_zeros(x.shape[0])
            f = torch.zeros_like(x)
        elif self._kind == "harmonic":
            diff = x - self._center
            e = 0.5 * (self._k * diff.square()).sum(dim=(1, 2))
            f = -self._k * diff
        elif self._kind == "morse_pair":
            i, j = self._pair
            d = x[:, i] - x[:, j]
            r = torch.linalg.vector_norm(d, dim=-1)
            safe_r = torch.where(r > 1e-14, r, torch.ones_like(r))
            exp_term = torch.exp(-self._alpha * (safe_r - self._equilibrium))
            one_minus = 1.0 - exp_term
            e = torch.where(r > 1e-14, self._depth * one_minus.square(), torch.full_like(r, float("nan")))
            dv_dr = 2.0 * self._depth * self._alpha * exp_term * one_minus / safe_r
            pair_f = -(dv_dr[:, None] * d)
            pair_f = torch.where((r > 1e-14)[:, None], pair_f, torch.full_like(pair_f, float("nan")))
            f = torch.zeros_like(x)
            f[:, i] = pair_f
            f[:, j] = -pair_f
        elif self._kind == "double_well":
            y = x[:, self._dw_atom, self._dw_axis] / self._dw_width
            y2m1 = y.square() - 1.0
            e = self._dw_height * y2m1.square()
            f = torch.zeros_like(x)
            f[:, self._dw_atom, self._dw_axis] = -4.0 * self._dw_height * y * y2m1 / self._dw_width
        elif self._kind == "periodic_cosine":
            selected = x if self._atoms is None else x[:, self._atoms]
            phase = (2.0 * math.pi) * (selected @ self._inverse) * self._repeats
            e = 0.5 * (self._height * (1.0 - torch.cos(phase))).sum(dim=(1, 2))
            grad = math.pi * self._height * self._repeats * torch.sin(phase)
            force = -(grad @ self._inverse.T)
            if self._confinement != 0.0:
                perp = selected @ self._perpendicular
                e = e + 0.5 * self._confinement * perp.square().sum(dim=(1, 2))
                force = force - self._confinement * perp
            if self._atoms is not None:
                f = torch.zeros_like(x)
                f[:, self._atoms] = force
            else:
                f = force
        elif self._kind == "torch_potential":
            with torch.enable_grad():
                xin = (x / self._length_factor).to(dtype=self._model_dtype).detach().requires_grad_(True)
                if self._periodic:
                    c = self._cell.unsqueeze(0).expand(xin.shape[0], 3, 3)
                    p = self._pbc.unsqueeze(0).expand(xin.shape[0], 3)
                    out = self._model(xin, c, p)
                else:
                    out = self._model(xin)
                direct = None
                if isinstance(out, dict):
                    e = out.get("energy", out.get("energies"))
                    direct = out.get("forces")
                elif isinstance(out, (tuple, list)):
                    e, direct = out[0], out[1]
                else:
                    e = out
                if e.ndim == 2 and e.shape[1] == 1:
                    e = e[:, 0]
                if direct is None:
                    f = -torch.autograd.grad(e.sum(), xin, create_graph=False)[0]
                else:
                    f = direct
            e = (e.detach() * self._energy_factor).to(dtype=torch.float32)
            f = (f.detach() * (self._energy_factor / self._length_factor)).to(dtype=torch.float32)
        else:
            out = self._bridge.evaluate_tensor(x.detach().to(dtype=getattr(self._bridge, "dtype", torch.float64)))
            e = out.energy.detach().to(dtype=torch.float32)
            f = out.forces.detach().to(dtype=torch.float32)
        if batched:
            e = e.reshape(batch, beads)
            f = f.reshape(batch, beads, atoms, 3)
        return _FP32Result(e.detach(), f.detach())


class _FP32TorchState:
    def __init__(self, q, p, step=0, time=0.0):
        import torch
        self.q = q.to(dtype=torch.float32).contiguous().clone()
        self.p = p.to(dtype=torch.float32).contiguous().clone()
        self.step = int(step)
        self.time = float(time)
        self._pes_cache = None

    @classmethod
    def from_arrays(cls, q, p, *, device, step=0, time=0.0):
        import torch
        return cls(
            torch.as_tensor(q, dtype=torch.float32, device=device),
            torch.as_tensor(p, dtype=torch.float32, device=device),
            step=step, time=time,
        )

    def _get_pes_cache(self, *, potential, bias=None, require_bias_match=False):
        if self._pes_cache is None or self._pes_cache["potential"] is not potential:
            return None
        return self._pes_cache

    def _set_pes_cache(self, *, potential, bias=None, physical=None, **extra):
        self._pes_cache = {"potential": potential, "bias": bias, "physical": physical, **extra}

    def snapshot(self):
        return {
            "q": self.q.detach().cpu().numpy().astype(np.float32, copy=True),
            "p": self.p.detach().cpu().numpy().astype(np.float32, copy=True),
            "step": np.int64(self.step),
            "time": np.float64(self.time),
        }


class _FP32TorchDynamics:
    """Device-resident float32 RPMD/PIMD propagator (Cayley BCOCB/BCB & NM-BAB)."""

    bias = None

    def __init__(self, potential, masses, beta, nbeads, dt, *,
                 integrator="cayley-bcocb", thermostat=None, gamma_centroid=0.0,
                 normal_mode_layout="rfft", seed=0):
        import torch
        self.potential = potential
        self.device = potential.device
        self.dtype = torch.float32
        self.beta = float(beta)
        self.nbeads = int(nbeads)
        self.dt = float(dt)
        self.integrator = integrator
        self.thermostat = thermostat
        self.gamma_centroid = float(gamma_centroid)
        self.normal_mode_layout = normal_mode_layout
        self._step_observer = None

        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed) & ((1 << 63) - 1))

        m = np.asarray(masses, dtype=np.float32)
        self._mass = torch.as_tensor(m, dtype=torch.float32, device=self.device).view(1, 1, -1, 1)
        self._inv_mass = 1.0 / self._mass
        self._theta = float(self.nbeads / self.beta)
        self._sqrt_theta_mass = torch.sqrt(self._theta * self._mass)

        k = np.arange(self.nbeads // 2 + 1, dtype=np.float64)
        omega = 2.0 * (self.nbeads / self.beta) * np.sin(np.pi * k / self.nbeads)
        cayley = integrator.startswith("cayley")
        half = integrator == "cayley-bcocb"
        h = 0.5 * self.dt if half else self.dt
        if cayley:
            t = 0.5 * self.dt * omega
            den = 1.0 + t * t
            if half:
                root = np.sqrt(den)
                a = 1.0 / root
                b = h / root
                c = h * omega * omega / root
            else:
                a = (1.0 - t * t) / den
                b = h / den
                c = h * omega * omega / den
        else:
            wt = h * omega
            a = np.cos(wt)
            b = np.where(omega == 0.0, h, np.sin(wt) / np.where(omega == 0.0, 1.0, omega))
            c = omega * np.sin(wt)
        self._a = torch.as_tensor(a, dtype=torch.float32, device=self.device).view(1, -1, 1, 1)
        self._b = torch.as_tensor(b, dtype=torch.float32, device=self.device).view(1, -1, 1, 1)
        self._c = torch.as_tensor(c, dtype=torch.float32, device=self.device).view(1, -1, 1, 1)

        if thermostat == "pile-l":
            rates = 2.0 * omega
            rates[0] = self.gamma_centroid
            decay = np.exp(-rates * self.dt)
            amp = np.sqrt(-np.expm1(-2.0 * rates * self.dt))
            self._pile_decay = torch.as_tensor(decay, dtype=torch.float32, device=self.device).view(1, -1, 1, 1)
            # For rfft(..., norm="ortho"), interior complex modes split variance 50/50 between Re and Im.
            scale = amp.copy()
            nyquist_idx = self.nbeads // 2 if self.nbeads % 2 == 0 else -1
            for idx in range(1, len(scale)):
                if idx != nyquist_idx:
                    scale[idx] *= math.sqrt(0.5)
            self._pile_scale = torch.as_tensor(scale, dtype=torch.float32, device=self.device).view(1, -1, 1, 1)
            self._nyquist_idx = nyquist_idx
        else:
            self._pile_decay = None

    @staticmethod
    def _clone_result(result):
        return _FP32Result(result.energy.clone(), result.forces.clone(),
                           None if result.virial is None else result.virial.clone())

    def sample_momenta(self, batch):
        import torch
        with torch.no_grad():
            shape = (int(batch), self.nbeads, self._mass.shape[2], 3)
            z = torch.randn(shape, dtype=torch.float32, device=self.device, generator=self.generator)
            return z * self._sqrt_theta_mass

    def _free_step(self, qm, pm):
        nq = self._a * qm + (self._b * self._inv_mass) * pm
        np_ = self._a * pm - (self._c * self._mass) * qm
        return nq, np_

    def _pile_step(self, pm):
        import torch
        zr = torch.randn(pm.shape, dtype=torch.float32, device=self.device, generator=self.generator)
        if pm.is_complex():
            zi = torch.randn(pm.shape, dtype=torch.float32, device=self.device, generator=self.generator)
            zi[:, 0] = 0.0
            if self._nyquist_idx > 0:
                zi[:, self._nyquist_idx] = 0.0
            noise = torch.complex(zr, zi)
        else:
            noise = zr
        return self._pile_decay * pm + (self._pile_scale * self._sqrt_theta_mass) * noise

    def propagate(self, state, steps):
        import torch
        if steps <= 0:
            return state
        with torch.no_grad():
            rng_state = self.generator.get_state()
            q = state.q.clone()
            p = state.p.clone()
            valid = torch.tensor(True, device=self.device)
            try:
                cached = state._get_pes_cache(potential=self.potential)
                res = (cached["physical"]
                       if cached is not None and cached["physical"] is not None
                       else self.potential.evaluate_tensor(q))
                valid = valid & torch.isfinite(res.energy).all() & torch.isfinite(res.forces).all()
                half_dt = 0.5 * self.dt
                use_bcocb = self.integrator == "cayley-bcocb"
                has_pile = self.thermostat == "pile-l"
                for local_step in range(1, steps + 1):
                    p = p + half_dt * res.forces
                    if self.nbeads == 1:
                        if use_bcocb:
                            q, p = self._free_step(q, p)
                            if has_pile:
                                p = self._pile_step(p)
                            q, p = self._free_step(q, p)
                        else:
                            q, p = self._free_step(q, p)
                    else:
                        qm = torch.fft.rfft(q, dim=1, norm="ortho")
                        pm = torch.fft.rfft(p, dim=1, norm="ortho")
                        if use_bcocb:
                            qm, pm = self._free_step(qm, pm)
                            if has_pile:
                                pm = self._pile_step(pm)
                            qm, pm = self._free_step(qm, pm)
                        else:
                            qm, pm = self._free_step(qm, pm)
                        q = torch.fft.irfft(qm, n=self.nbeads, dim=1, norm="ortho")
                        p = torch.fft.irfft(pm, n=self.nbeads, dim=1, norm="ortho")
                    res = self.potential.evaluate_tensor(q)
                    p = p + half_dt * res.forces
                    valid = (valid & torch.isfinite(res.energy).all() & torch.isfinite(res.forces).all()
                             & torch.isfinite(q).all() & torch.isfinite(p).all())
                    if self._step_observer is not None:
                        obs_ok = self._step_observer(local_step, q, p, res, res)
                        if obs_ok is not None:
                            valid = valid & obs_ok
                if not valid.item():
                    raise FloatingPointError("nonfinite float32 Torch materials state; block rolled back")
            except BaseException:
                self.generator.set_state(rng_state)
                raise
            state.q.copy_(q)
            state.p.copy_(p)
            state.step += steps
            state.time += steps * self.dt
            state._set_pes_cache(potential=self.potential, physical=self._clone_result(res))
            return state


def _engines(potential, config, system, options):
    seed = checked_integer(config.get("seed", 0), "seed", 0)
    seeds = [int(np.random.SeedSequence([seed, 1306, stream]).generate_state(1, dtype=np.uint64)[0])
             for stream in (0, 1)]
    if options["dtype"] == "float32":
        common = dict(potential=potential, masses=system.masses, beta=config["beta"],
                      nbeads=config["beads"], normal_mode_layout=options["normal_mode_layout"])
        sampler = _FP32TorchDynamics(**common, dt=options["sample_dt"], integrator="cayley-bcocb",
                                     thermostat="pile-l", gamma_centroid=options["gamma_centroid"], seed=seeds[0])
        production = _FP32TorchDynamics(**common, dt=options["production_dt"],
                                        integrator=options["production_integrator"], thermostat=None, seed=seeds[1])
        return sampler, production
    from ..torch_backend import TorchDynamics, TorchPES, TorchRPCTerm, TorchSplitPotential
    if isinstance(potential, TorchPES):
        potential = TorchSplitPotential([TorchRPCTerm(potential, config["beads"])])
    common = dict(potential=potential, masses=system.masses, beta=config["beta"],
                  nbeads=config["beads"], normal_mode_layout=options["normal_mode_layout"],
                  reuse_endpoint_forces=True)
    sampler = TorchDynamics(**common, dt=options["sample_dt"], integrator="cayley-bcocb",
                            thermostat="pile-l", gamma_centroid=options["gamma_centroid"], seed=seeds[0])
    production = TorchDynamics(**common, dt=options["production_dt"],
                               integrator=options["production_integrator"], thermostat=None, seed=seeds[1])
    return sampler, production


def _tensor_observables_from_result(q, p, result, dynamics):
    import torch
    beads, atoms = q.shape[1:3]
    mass = dynamics._mass
    offsets = q - q.mean(dim=1, keepdim=True)
    dq = q - torch.roll(q, -1, dims=1)
    spring = 0.5 * (beads / dynamics.beta)**2 * (mass * dq.square()).sum(dim=(1, 2, 3))
    potential = result.energy.mean(dim=1)
    primitive = 1.5 * atoms * beads / dynamics.beta - spring / beads
    virial = 1.5 * atoms / dynamics.beta - (offsets * result.forces).sum(dim=(1, 2, 3)) / (2 * beads)
    hamiltonian = result.energy.sum(dim=1) + spring + (p.square() / (2 * mass)).sum(dim=(1, 2, 3))
    values = torch.stack((potential, primitive, virial, potential + virial, hamiltonian), dim=1)
    radii = offsets.square().sum(dim=3).mean(dim=1)
    return dict(positions=q.mean(dim=1), velocities=(p / mass).mean(dim=1),
                observables=values, radii_gyration_squared=radii)


def tensor_observables(state, dynamics):
    """Quantum estimators and reduced transport records, all still on device."""
    cached = state._get_pes_cache(
        potential=dynamics.potential, bias=None, require_bias_match=False
    )
    if cached is not None and cached["physical"] is not None:
        result = cached["physical"]
    else:
        result = dynamics.potential.evaluate_tensor(state.q)
        if not dynamics.potential.slow and dynamics.bias is None:
            cloned = dynamics._clone_result(result)
            state._set_pes_cache(
                potential=dynamics.potential,
                bias=None,
                physical=cloned,
                fast_physical=cloned,
                fast_total=cloned,
                slow=None,
            )
    return _tensor_observables_from_result(state.q, state.p, result, dynamics)


def _pack_observables(values):
    import torch
    names = tuple(values)
    shapes = {name: value.shape[1:] for name, value in values.items()}
    packed = torch.cat([values[name].flatten(start_dim=1) for name in names], dim=1)
    return names, shapes, packed


def _write_packed_frames(steps, packed_np, names, shapes, writers):
    if not np.isfinite(packed_np).all():
        raise FloatingPointError("nonfinite Torch materials observable")
    for frame_idx, step_value in enumerate(steps):
        frame = packed_np[frame_idx]
        start = 0
        records = {"sample_steps": np.full(len(writers), step_value, dtype=np.int64)}
        for name in names:
            size = int(np.prod(shapes[name]))
            records[name] = frame[:, start:start + size].reshape(len(writers), *shapes[name])
            start += size
        for replica, writer in enumerate(writers):
            writer.append({name: value[replica] for name, value in records.items()})


def _record(state, dynamics, writers):
    import torch
    values = tensor_observables(state, dynamics)
    # One transfer of the reduced batch per observation, not B*P transfers of
    # atomic positions/forces. Full q,p stay on the selected device.
    names, shapes, packed = _pack_observables(values)
    packed_np = packed.detach().to(dtype=torch.float64).cpu().numpy()[None]
    _write_packed_frames((state.step,), packed_np, names, shapes, writers)


def _save(config, system, output, state, sampler, production, started, writers, runtime, sources):
    descriptors = [writer.prepare_commit() for writer in writers]
    snapshot = state.snapshot()
    # This single replace is the commit point for every replica and the
    # Maxwell refresh. Chunks prepared above remain uncommitted if it fails.
    atomic_savez(_path(output), kind=KIND, fingerprint=_identity(config, system),
                 sources=json.dumps(sources, sort_keys=True), runtime=json.dumps(runtime, sort_keys=True),
                 **snapshot, production_started=started,
                 rng_sampling=sampler.generator.get_state().cpu().numpy(),
                 rng_production=production.generator.get_state().cpu().numpy(),
                 trajectories=json.dumps(descriptors, sort_keys=True))


def _run_batch(config, system, output, options, *, saved=None, materialize=False):
    from .materials import _trajectory_schema, _stream_directory
    if saved is not None and saved["complete"]:
        return saved  # No provider construction or RNG consumption on replay.
    import torch
    from ..potentials import make_potential
    from ..potentials.torch_workflow import make_workflow_torch_pes
    from ..torch_backend import TorchState
    provider = make_potential(config["potential"], system)
    try:
        fp32 = options["dtype"] == "float32"
        torch_dtype = torch.float32 if fp32 else torch.float64
        state_cls = _FP32TorchState if fp32 else TorchState
        potential = (
            _FP32WorkflowPES(provider, device=options["device"])
            if fp32
            else make_workflow_torch_pes(provider, device=options["device"])
        )
        sampler, production = _engines(potential, config, system, options)
        runtime = _runtime(potential.device, options)
        if saved is not None and saved["runtime"] != runtime:
            raise CheckpointError("Torch materials exact resume requires the saved Torch/device/runtime configuration")
        sources = referenced_files(config)
        if saved is None:
            q = torch.as_tensor(system.geometry, dtype=torch_dtype, device=potential.device)
            q = q.expand(options["replicas"], config["beads"], system.natoms, 3)
            state = state_cls(q, sampler.sample_momenta(options["replicas"]))
            started = False
        else:
            state = state_cls.from_arrays(saved["q"], saved["p"], device=potential.device,
                                          step=saved["step"], time=saved["time"])
            sampler.generator.set_state(torch.from_numpy(saved["rng_sampling"]))
            production.generator.set_state(torch.from_numpy(saved["rng_production"]))
            started = saved["production_started"]
        writers = [TrajectoryStream(_stream_directory(output, replica),
                    schema=_trajectory_schema(system, options), chunk_frames=options["chunk_frames"],
                    descriptor=None if saved is None else saved["trajectories"][replica], validate=False)
                   for replica in range(options["replicas"])]
        def commit():
            _save(config, system, output, state, sampler, production, started, writers, runtime, sources)
        if saved is None:
            commit()
        total = options["neq"] + options["nprod"]
        while state.step < total:
            if state.step == options["neq"] and not started:
                if config["task"] == "diffusion":
                    # Endpoint BCOCB momenta have finite-step bias. A separate
                    # generator draws real-mass Maxwell momenta exactly once.
                    state.p.copy_(production.sample_momenta(options["replicas"]))
                _record(state, sampler, writers)
                started = True
                commit()
            equilibrating = state.step < options["neq"]
            engine = sampler if equilibrating or config["task"] == "pimd" else production
            stop = min(total, state.step + options["block_steps"],
                       (state.step // options["checkpoint_steps"] + 1) * options["checkpoint_steps"])
            if equilibrating:
                stop = min(stop, options["neq"])
                engine.propagate(state, stop - state.step)
                state.time = _time(state.step, options)  # Independent of block partition.
            else:
                max_span = 256 * options["interval"]
                stop = min(stop, state.step + max_span)
                block_start = state.step
                steps = stop - block_start
                interval = options["interval"]
                first_offset = interval - ((block_start - options["neq"]) % interval)
                observe_offsets = set(range(first_offset, steps + 1, interval)) if started else set()
                buffered_steps = []
                buffered_tensors = []
                meta = [None, None]

                def _observe_step(local_step, q_now, p_now, phys_res, _tot_res):
                    if local_step not in observe_offsets:
                        return None
                    vals = _tensor_observables_from_result(q_now, p_now, phys_res, sampler)
                    names, shapes, packed = _pack_observables(vals)
                    meta[0], meta[1] = names, shapes
                    buffered_steps.append(block_start + local_step)
                    buffered_tensors.append(packed)
                    return torch.isfinite(packed).all()

                if observe_offsets:
                    engine._step_observer = _observe_step
                try:
                    engine.propagate(state, steps)
                finally:
                    engine._step_observer = None
                state.time = _time(state.step, options)  # Independent of block partition.
                if buffered_tensors:
                    packed_np = torch.stack(buffered_tensors, dim=0).detach().to(dtype=torch.float64).cpu().numpy()
                    _write_packed_frames(buffered_steps, packed_np, meta[0], meta[1], writers)
            if state.step == total or state.step % options["checkpoint_steps"] == 0:
                commit()
        return _read_batch(config, system, output, options, analysis=True, materialize=materialize)
    finally:
        close = getattr(provider, "close", None)
        if callable(close):
            close()


def _streams(saved, config, system, output, options):
    from ..dynamics import State
    from .materials import _stream_directory
    sampling_steps = saved["step"] if config["task"] == "pimd" else min(saved["step"], options["neq"])
    propagation = {"backend": "torch", "device": saved["runtime"]["device"], "dtype": saved["runtime"]["dtype"],
                   "batch_replicas": options["replicas"], "sampling_integrator": "bcocb",
                   "normal_mode_layout": options["normal_mode_layout"],
                   "sampling": {"torch_steps": sampling_steps},
                   "production": {"torch_steps": saved["step"] - sampling_steps},
                   "production_integrator": options["production_integrator"] if config["task"] == "diffusion" else "bcocb",
                   "momentum_refresh": "independent_real_mass_maxwell" if config["task"] == "diffusion" else None}
    streams = [dict(replica=replica, state=State(saved["q"][replica], saved["p"][replica],
                                            saved["step"], saved["time"]),
                 elapsed=saved["step"], complete=saved["complete"], frames=saved["frames"],
                 storage="stream", trajectory=descriptor,
                 trajectory_directory=str(_stream_directory(output, replica)),
                 checkpoint=str(_path(output)), propagation=copy.deepcopy(propagation), barostat=None)
            for replica, descriptor in enumerate(saved["trajectories"])]
    if "analysis_data" in saved:
        for stream, data in zip(streams, saved["analysis_data"]):
            stream.update(data)
            stream["times"] = (stream["sample_steps"] - options["neq"]) * options["production_dt"]
    return streams


def analyze_torch_materials(config, system, output, return_data=False, *, saved=None):
    from .materials import _analyze
    options = resolve_torch_materials(config, system)
    if saved is None or "analysis_data" not in saved or (
            return_data and not saved.get("analysis_materialized", False)):
        saved = _read_batch(config, system, output, options, analysis=True, materialize=return_data)
    result = _analyze(_streams(saved, config, system, output, options), config, system, output,
                      return_data, stream_data_prepared=True)
    summary = result["summary"] if return_data else result
    summary.update(engine="torch", tensor_runtime=saved["runtime"],
                   batch_checkpoint=str(_path(output)), sampling_integrator="bcocb")
    if config["task"] == "pimd":
        summary["integrator"] = "cayley-bcocb"
    else:
        summary["production_momenta"] = "independent_real_mass_maxwell"
    write_json(Path(output) / "summary.json", summary)
    return result


def run_torch_materials(config, system, output, executor=None, return_data=False):
    options = resolve_torch_materials(config, system)
    if executor is not None:
        raise ValueError("Torch materials own one device batch; external trajectory executors are unsupported")
    def run():
        # A complete replay remains usable for analysis without importing
        # Torch or constructing the model (the file hashes are still checked).
        saved = (_read_batch(config, system, output, options, analysis=True,
                             materialize=return_data, only_complete=True)
                 if _path(output).exists() else None)
        if saved is None or not saved["complete"]:
            with _execution_context(options["threads"]):
                saved = _run_batch(config, system, output, options, saved=saved,
                                   materialize=return_data)
        return analyze_torch_materials(config, system, output, return_data, saved=saved)
    return root_call(run)


def check_torch_materials(config, system, provider):
    """Numerical preparation checks the same tensor contract, with no output."""
    options = resolve_torch_materials(config, system)
    import torch
    from ..potentials.torch_workflow import make_workflow_torch_pes
    with _execution_context(options["threads"]):
        fp32 = options["dtype"] == "float32"
        torch_dtype = torch.float32 if fp32 else torch.float64
        potential = (
            _FP32WorkflowPES(provider, device=options["device"])
            if fp32
            else make_workflow_torch_pes(provider, device=options["device"])
        )
        frames = options["replicas"] * config["beads"]
        q = torch.as_tensor(system.geometry, dtype=torch_dtype, device=potential.device)
        result = potential.evaluate_tensor(q.expand(frames, system.natoms, 3).contiguous())
        energy, forces = result.energy.detach().cpu().numpy(), result.forces.detach().cpu().numpy()
        if not np.isfinite(energy).all() or not np.isfinite(forces).all():
            raise FloatingPointError("nonfinite Torch materials preflight energy/force")
        return {"engine": "torch", "device": str(potential.device), "dtype": options["dtype"],
                "energy_hartree": energy.tolist(), "status": [0] * frames,
                "force_max_au": float(np.max(np.abs(forces))), "frames": frames, "step": 0}
