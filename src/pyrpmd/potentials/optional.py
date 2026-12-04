"""Optional ASE and PyTorch adapters. Imports occur only when requested."""

import numpy as np
from ..geometry import validate_cell_pbc
from .base import (
    Potential,
    PESResult,
    PotentialError,
    BackendUnavailableError,
    coordinates,
    validate_result,
)
from .python import (
    import_object,
    unit_factors,
    _resolve_units_kwargs,
    BOHR_ANGSTROM,
    EV_HARTREE,
    PythonPotential,
)


def _wrap_torch_callable(torch, fn):
    """Wrap a plain Python callable/lambda in a thin torch.nn.Module."""
    class _CallableTorchModule(torch.nn.Module):
        def __init__(self, target):
            super().__init__()
            self._fn = target
            md = getattr(target, "metadata", None)
            if isinstance(md, dict):
                self.metadata = dict(md)

        def forward(self, *args):
            return self._fn(*args)

    return _CallableTorchModule(fn)


class ASEPotential(Potential):
    metadata = {
        "provider": "ase",
        "thread_safety": "context_serial",
        "execution_device": "cpu",
        "periodic": True,
        "supports_pbc": True,
        "native_batch": False,
    }

    def __init__(self, symbols, calculator, *, cell=None, pbc=None,
                 trajectory_batch_safe=None, units=None,
                 position_unit=None, energy_unit=None):
        if units is not None or position_unit is not None or energy_unit is not None:
            resolved_units = _resolve_units_kwargs(
                units=units,
                position_unit=position_unit,
                energy_unit=energy_unit,
                default_positions="angstrom",
                default_energy="eV",
            )
            lf, ef = unit_factors(resolved_units)
            if not (np.isclose(lf, 1.0 / BOHR_ANGSTROM, rtol=1e-12, atol=0.0)
                    and np.isclose(ef, EV_HARTREE, rtol=1e-12, atol=0.0)):
                raise ValueError(
                    "ASEPotential uses fixed ASE units (positions='angstrom', energy='eV')"
                )
        try:
            from ase import Atoms
        except ImportError as exc:
            raise BackendUnavailableError(
                "ASE provider requires pip install 'pyrpmd[ase]'"
            ) from exc
        self.cell, self.pbc = validate_cell_pbc(cell, pbc)
        # Isotope masses are carried by Dynamics, while ASE calculators need
        # chemical element identities (ASE does not recognize D/T symbols).
        symbols = ("H" if symbols in ("D", "T") else symbols) if isinstance(symbols, str) else ["H" if s in ("D", "T") else s for s in symbols]
        self.atoms = Atoms(
            symbols=symbols,
            cell=None if self.cell is None else self.cell * BOHR_ANGSTROM,
            pbc=self.pbc,
        )
        self.atoms.calc = calculator
        # ASE loops over frames in one calculator context. This is not a
        # native accelerator batch, and an arbitrary calculator may retain
        # electronic/history state, so frame independence is never inferred.
        self.metadata = dict(ASEPotential.metadata)
        declared = getattr(calculator, "metadata", {}) or {}
        if isinstance(declared, dict):
            for key in ("trajectory_batch_safe", "batch_independent", "ring_polymer_coupled",
                        "coupled_frames", "stateful", "capabilities", "reuse_across_tasks"):
                if key in declared:
                    self.metadata[key] = declared[key]
        if trajectory_batch_safe is not None:
            self._declare_trajectory_batch_safe(trajectory_batch_safe)

    def _declare_trajectory_batch_safe(self, value):
        """Record a caller-audited independent-frame contract, never override a veto.

        This declaration concerns physical results under frame permutation and
        different call histories, not calculator thread safety or GPU speed.
        The rendezvous serializes all calls to this calculator.
        """
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError("trajectory_batch_safe must be a boolean")
        if value:
            self._check_trajectory_batch_contract()
        self.metadata["trajectory_batch_safe"] = bool(value)

    def _check_trajectory_batch_contract(self):
        """Check live calculator vetoes without changing any declarations."""
        for metadata in (self.metadata, getattr(self.atoms.calc, "metadata", {}) or {}):
            if not isinstance(metadata, dict):
                raise ValueError("ASE calculator batch metadata must be a mapping")
            capabilities = metadata.get("capabilities", {}) or {}
            if not isinstance(capabilities, dict):
                raise ValueError("ASE calculator capabilities must be a mapping")
            if (metadata.get("trajectory_batch_safe") is False
                    or metadata.get("batch_independent") is False
                    or metadata.get("stateful") is True
                    or capabilities.get("stateful") is True
                    or metadata.get("ring_polymer_coupled") is True
                    or metadata.get("coupled_frames") is True):
                raise ValueError("ASE calculator explicitly rejects independent, stateless trajectory batching")

    def bind_system(self, system):
        """Bind canonical-AU cell and boundary flags without wrapping positions."""
        from ..geometry import validate_cell

        def get(key, default=None):
            return system.get(key, default) if isinstance(system, dict) else getattr(system, key, default)

        cell, pbc = validate_cell_pbc(get("cell"), get("pbc"))
        symbols = get("symbols")
        if symbols is not None and ["H" if s in ("D", "T") else s for s in symbols] != self.atoms.get_chemical_symbols():
            raise PotentialError("ASE system atom identities differ from the provider")
        self.atoms.set_cell(np.zeros((3, 3)) if cell is None else cell * BOHR_ANGSTROM)
        self.atoms.set_pbc(pbc)
        self.cell, self.pbc = cell, pbc

    def evaluate(self, x):
        from ase.calculators.calculator import PropertyNotImplementedError

        x = coordinates(x)
        if x.shape[1] != len(self.atoms):
            raise PotentialError("ASE atom count mismatch")
        es = []
        fs = []
        virials = [] if self.cell is not None and "stress" in getattr(self.atoms.calc, "implemented_properties", ()) else None
        for frame in x:
            self.atoms.set_positions(frame * BOHR_ANGSTROM)
            try:
                # With electronic smearing, forces/stress differentiate the
                # free energy; ASE's default may be a zero-K extrapolation.
                energy = self.atoms.get_potential_energy(force_consistent=True)
            except PropertyNotImplementedError:
                # An engine which promises free_energy but cannot calculate it
                # has failed. Never mask that failure with a different energy.
                if "free_energy" in getattr(self.atoms.calc, "implemented_properties", ()):
                    raise
                energy = self.atoms.get_potential_energy()
            es.append(energy * EV_HARTREE)
            fs.append(self.atoms.get_forces() * EV_HARTREE * BOHR_ANGSTROM)
            if virials is not None:
                # ASE stress is tensile-positive eV/angstrom^3; W=-V*stress.
                virials.append(-self.atoms.get_stress(voigt=False) * self.atoms.get_volume() * EV_HARTREE)
        return validate_result(PESResult(es, fs, virial=virials), x.shape)

    def set_cell(self, cell):
        """Update the ASE cell in bohr, preserving unwrapped atom positions."""
        new_cell, _ = validate_cell_pbc(cell, self.pbc)
        if new_cell is None or not self.pbc.all():
            raise PotentialError("variable-cell ASE PES requires full periodicity")
        self.atoms.set_cell(new_cell * BOHR_ANGSTROM, scale_atoms=False)
        self.cell = new_cell

    def close(self):
        close = getattr(self.atoms.calc, "close", None)
        if close:
            close()


class TorchPotential(Potential):
    def __init__(
        self,
        model=None,
        *,
        factory=None,
        params=None,
        device="auto",
        units=None,
        position_unit=None,
        energy_unit=None,
        dtype="float64",
        cell=None,
        pbc=None,
        periodic=False,
        virial="auto",
        batch_independent=None,
    ):
        if not isinstance(periodic, (bool, np.bool_)):
            raise ValueError("Torch periodic must be a boolean")
        if virial not in ("auto", "autograd", "provided", "none"):
            raise ValueError("Torch virial must be auto, autograd, provided, or none")
        if batch_independent is not None and not isinstance(batch_independent, (bool, np.bool_)):
            raise ValueError("Torch batch_independent must be a boolean")
        self.cell, self.pbc = validate_cell_pbc(cell, pbc)
        self.periodic = bool(periodic)
        self.virial_mode = virial
        self.closed = False
        self._check_cell_contract()
        try:
            import torch
        except ImportError as exc:
            raise BackendUnavailableError(
                "Torch provider requires PyTorch; install pyrpmd[gpu] with the appropriate CUDA wheel"
            ) from exc
        if dtype != "float64":
            raise ValueError("PyRPMD reference Torch provider requires float64")
        self.torch = torch
        if device is None or (isinstance(device, str) and device.strip().lower() == "auto"):
            inferred_model_dev = None
            if isinstance(model, torch.nn.Module):
                first_tensor = next(model.parameters(), None)
                if first_tensor is None:
                    first_tensor = next(model.buffers(), None)
                if first_tensor is not None:
                    inferred_model_dev = str(first_tensor.device)
            device = (
                inferred_model_dev
                if inferred_model_dev is not None
                else ("cuda" if torch.cuda.is_available() else "cpu")
            )
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise BackendUnavailableError(
                "CUDA was requested but no CUDA device is available"
            )
        if self.device.type == "cuda":
            idx = 0 if self.device.index is None else self.device.index
            if idx >= torch.cuda.device_count():
                raise BackendUnavailableError(f"CUDA device index {idx} does not exist")
        resolved_units = _resolve_units_kwargs(
            units=units, position_unit=position_unit, energy_unit=energy_unit
        )
        self.delegate = None
        options = dict(params or {})
        options.pop("dtype", None)
        options.pop("forces", None)
        if factory:
            # Factories receive explicit device/model arguments; no cwd changes.
            options.setdefault("device", str(self.device))
            if model is not None:
                options.setdefault("model", model)
            candidate = import_object(factory)(**options)
            if hasattr(candidate, "evaluate") and not isinstance(
                candidate, torch.nn.Module
            ):
                try:
                    md = getattr(candidate, "metadata", {})
                    declared = str(
                        md.get("execution_device", md.get("device", "cpu"))
                        if isinstance(md, dict) else "cpu"
                    )
                    requested = str(self.device)
                    requested = "cuda:0" if requested == "cuda" else requested
                    actual = "cuda:0" if declared == "cuda" else declared
                    if actual != requested:
                        raise PotentialError(
                            f"Torch provider requested {requested}, but factory declares {declared!r}"
                        )
                    self.delegate = PythonPotential(
                        candidate, units=resolved_units, cell=self.cell, pbc=self.pbc
                    )
                except BaseException:
                    close = getattr(candidate, "close", None)
                    if callable(close):
                        close()
                    raise
                self.model = None
            elif isinstance(candidate, torch.nn.Module):
                self.model = candidate
            elif callable(candidate) and not isinstance(candidate, type):
                self.model = _wrap_torch_callable(torch, candidate)
            else:
                self.model = candidate
        else:
            if model is None:
                raise ValueError("Torch provider requires model or factory")
            if isinstance(model, torch.nn.Module):
                self.model = model
            elif callable(model) and not isinstance(model, type):
                self.model = _wrap_torch_callable(torch, model)
            else:
                self.model = torch.jit.load(str(model), map_location=self.device)
        if self.model is not None:
            if hasattr(self.model, "to"):
                self.model = self.model.to(device=self.device, dtype=torch.float64)
            if hasattr(self.model, "eval"):
                self.model.eval()
            if hasattr(self.model, "parameters"):
                for p in self.model.parameters():
                    p.requires_grad_(False)
        self.length_factor, self.energy_factor = unit_factors(resolved_units)
        self._eye3 = None
        self._analytic_fast_path = None
        self._detached_no_virial = False
        self.metadata = {
            "provider": "torch",
            "execution_device": str(self.device),
            "thread_safety": "context_serial",
            "native_batch": True,
            "dtype": "float64",
            "periodic": self.periodic,
            "supports_pbc": self.periodic,
        }
        # A model's independent-frame promise is distinct from accepting a
        # tensor batch. Preserve declarations for opt-in trajectory batching;
        # never infer independence merely from ``native_batch=True``.
        batch_metadata = getattr(self.delegate if self.delegate is not None else self.model,
                                 "metadata", {}) or {}
        if isinstance(batch_metadata, dict):
            for name in ("trajectory_batch_safe", "batch_independent", "ring_polymer_coupled",
                         "coupled_frames", "stateful", "capabilities", "reuse_across_tasks"):
                if name in batch_metadata:
                    self.metadata[name] = batch_metadata[name]
        if batch_independent is not None:
            if batch_independent:
                capabilities = self.metadata.get("capabilities", {}) or {}
                if (
                    self.metadata.get("batch_independent") is False
                    or self.metadata.get("trajectory_batch_safe") is False
                    or self.metadata.get("stateful") is True
                    or (isinstance(capabilities, dict) and capabilities.get("stateful") is True)
                    or self.metadata.get("ring_polymer_coupled") is True
                    or self.metadata.get("coupled_frames") is True
                ):
                    raise ValueError(
                        "Torch model explicitly rejects independent, stateless frame batching"
                    )
            self.metadata["batch_independent"] = bool(batch_independent)
            self.metadata["trajectory_batch_safe"] = bool(batch_independent)
        elif (
            self.metadata.get("batch_independent") is True
            and "trajectory_batch_safe" not in self.metadata
        ):
            capabilities = self.metadata.get("capabilities", {}) or {}
            if not (
                self.metadata.get("stateful") is True
                or (isinstance(capabilities, dict) and capabilities.get("stateful") is True)
                or self.metadata.get("ring_polymer_coupled") is True
                or self.metadata.get("coupled_frames") is True
            ):
                self.metadata["trajectory_batch_safe"] = True

    def _check_cell_contract(self):
        if self.pbc.any() and not self.periodic:
            raise PotentialError(
                "Periodic Torch models require periodic=True and forward(q, cell, pbc)"
            )
        if self.periodic and self.cell is None:
            raise PotentialError("Periodic Torch models require a nonsingular cell")

    def bind_system(self, system):
        get = system.get if isinstance(system, dict) else lambda key, default=None: getattr(system, key, default)
        cell, pbc = validate_cell_pbc(get("cell"), get("pbc"))
        old_cell, old_pbc = self.cell, self.pbc
        self.cell, self.pbc = cell, pbc
        try:
            self._check_cell_contract()
            if self.delegate is not None:
                self.delegate.bind_system(system)
        except BaseException:
            self.cell, self.pbc = old_cell, old_pbc
            raise

    def set_cell(self, cell):
        """Update a fully periodic cell in bohr for variable-cell (NPT) dynamics."""
        if self.closed:
            raise PotentialError("Torch provider is closed")
        new_cell, _ = validate_cell_pbc(cell, self.pbc)
        if new_cell is None or not self.periodic or not self.pbc.all():
            raise PotentialError("variable-cell Torch PES requires periodic=True and full periodicity")
        if self.delegate is not None:
            self.delegate.set_cell(new_cell)
        self.cell = new_cell

    def evaluate(self, x):
        if self.closed:
            raise PotentialError("Torch provider is closed")
        x = coordinates(x)
        if self.delegate is not None:
            return self.delegate.evaluate(x)
        torch = self.torch
        q_np = x if self.length_factor == 1.0 else (x / self.length_factor)
        if self._analytic_fast_path is True:
            with torch.no_grad():
                qe = torch.as_tensor(q_np, dtype=torch.float64, device=self.device)
                if self.periodic:
                    cell_base = torch.as_tensor(
                        self.cell if self.length_factor == 1.0 else (self.cell / self.length_factor),
                        dtype=torch.float64, device=self.device,
                    )
                    cell_t = cell_base.expand(len(x), 3, 3)
                    flags = torch.as_tensor(self.pbc, dtype=torch.bool, device=self.device).expand(len(x), 3)
                    out = self.model(qe, cell_t, flags)
                else:
                    out = self.model(qe)
            direct = provided_virial = stress = None
            if isinstance(out, dict):
                e = out.get("energy", out.get("energies"))
                direct = out.get("forces")
                provided_virial = out.get("virial")
                stress = out.get("stress")
                if provided_virial is not None and stress is not None:
                    raise PotentialError("Torch model must return either virial or stress")
            elif isinstance(out, (tuple, list)):
                if len(out) != 2:
                    raise PotentialError("Torch tuple must be (energy,forces)")
                e, direct = out
            else:
                e = out
            missing_virial = (
                self.virial_mode == "auto"
                and self.periodic
                and provided_virial is None
                and stress is None
                and not self._detached_no_virial
            )
            if direct is not None and not missing_virial:
                if not isinstance(e, torch.Tensor) or tuple(e.shape) not in (
                    (len(x),), (len(x), 1),
                ):
                    raise PotentialError("Torch energy must be a Tensor with shape [B] or [B,1]")
                if e.dtype != torch.float64:
                    raise PotentialError("Torch energy must retain float64 precision")
                e = e.reshape(-1)
                w = provided_virial
                if stress is not None:
                    if self.cell is None:
                        raise PotentialError("Torch stress requires a cell")
                    if (not isinstance(stress, torch.Tensor) or stress.dtype != torch.float64
                            or tuple(stress.shape) != (len(x), 3, 3)):
                        raise PotentialError("Torch stress must be a float64 Tensor [B,3,3]")
                    volume = abs(np.linalg.det(self.cell / self.length_factor))
                    w = -stress * volume
                f = direct
                if not isinstance(f, torch.Tensor) or f.dtype != torch.float64:
                    raise PotentialError("Torch forces must be a float64 Tensor")
                if self.virial_mode == "provided" and w is None:
                    raise PotentialError("Torch virial='provided' requires model virial or stress")
                if self.virial_mode == "none":
                    w = None
                if w is not None and (
                    not isinstance(w, torch.Tensor) or w.dtype != torch.float64
                    or tuple(w.shape) != (len(x), 3, 3)
                ):
                    raise PotentialError("Torch virial must be a float64 Tensor [B,3,3]")
                energy = e.detach().cpu().numpy() * self.energy_factor
                force = f.detach().cpu().numpy() * (self.energy_factor / self.length_factor)
                virial = None if w is None else w.detach().cpu().numpy() * self.energy_factor
                return validate_result(PESResult(energy, force, virial=virial), x.shape)
            self._analytic_fast_path = False

        with torch.enable_grad():
            q = torch.tensor(
                q_np,
                dtype=torch.float64,
                device=self.device,
                requires_grad=True,
            )
            # Each frame has its own strain, so batched virials do not mix beads.
            # Row-vector coordinates/cells deform as r' = r @ (I + eps).T.
            derive_virial = self.virial_mode == "autograd" or (
                self.virial_mode == "auto" and self.periodic
            )
            strain = None
            qe = q
            cell = None
            if self.cell is not None:
                cell_base = torch.as_tensor(
                    self.cell if self.length_factor == 1.0 else (self.cell / self.length_factor),
                    dtype=torch.float64, device=self.device,
                )
                cell = cell_base.expand(len(x), 3, 3)
            if derive_virial:
                if self._eye3 is None or self._eye3.device != self.device:
                    self._eye3 = torch.eye(3, dtype=torch.float64, device=self.device)
                strain = torch.zeros((len(x), 3, 3), dtype=torch.float64,
                                     device=self.device, requires_grad=True)
                transform = self._eye3 + strain
                qe = torch.matmul(q, transform.transpose(-1, -2))
                if cell is not None:
                    cell = torch.matmul(cell, transform.transpose(-1, -2))
            if self.periodic:
                flags = torch.as_tensor(self.pbc, dtype=torch.bool, device=self.device).expand(len(x), 3)
                out = self.model(qe, cell, flags)
            else:
                out = self.model(qe)
            direct = provided_virial = stress = None
            if isinstance(out, dict):
                e = out.get("energy", out.get("energies"))
                direct = out.get("forces")
                provided_virial = out.get("virial")
                stress = out.get("stress")
                if provided_virial is not None and stress is not None:
                    raise PotentialError("Torch model must return either virial or stress")
            elif isinstance(out, (tuple, list)):
                if len(out) != 2:
                    raise PotentialError("Torch tuple must be (energy,forces)")
                e, direct = out
            else:
                e = out
            if not isinstance(e, torch.Tensor) or tuple(e.shape) not in (
                (len(x),), (len(x), 1),
            ):
                raise PotentialError("Torch energy must be a Tensor with shape [B] or [B,1]")
            if e.dtype != torch.float64:
                raise PotentialError("Torch energy must retain float64 precision")
            e = e.reshape(-1)
            w = provided_virial
            if stress is not None:
                if self.cell is None:
                    raise PotentialError("Torch stress requires a cell")
                if (not isinstance(stress, torch.Tensor) or stress.dtype != torch.float64
                        or tuple(stress.shape) != (len(x), 3, 3)):
                    raise PotentialError("Torch stress must be a float64 Tensor [B,3,3]")
                volume = abs(np.linalg.det(self.cell / self.length_factor))
                w = -stress * volume
            needs_strain = strain is not None and (
                self.virial_mode == "autograd" or w is None
            )
            f = direct
            targets = ([q] if f is None else []) + ([strain] if needs_strain else [])
            used_autograd = False
            if targets:
                if not e.requires_grad:
                    if f is None or self.virial_mode == "autograd":
                        raise PotentialError(
                            "model detached energy; forces/virial require a differentiable input graph"
                        )
                else:
                    used_autograd = True
                    derivatives = torch.autograd.grad(
                        e.sum(), targets, allow_unused=True, create_graph=False,
                    )
                    if all(g is None for g in derivatives):
                        raise PotentialError("model energy graph is disconnected from coordinates/strain")
                    grads = iter(derivatives)
                    if f is None:
                        g = next(grads)
                        f = torch.zeros_like(q) if g is None else -g
                    if needs_strain:
                        g = next(grads)
                        w = torch.zeros_like(strain) if g is None else -g
            if not isinstance(f, torch.Tensor) or f.dtype != torch.float64:
                raise PotentialError("Torch forces must be a float64 Tensor")
            if self.virial_mode == "provided" and w is None:
                raise PotentialError("Torch virial='provided' requires model virial or stress")
            if self.virial_mode == "none":
                w = None
            if w is not None and (
                not isinstance(w, torch.Tensor) or w.dtype != torch.float64
                or tuple(w.shape) != (len(x), 3, 3)
            ):
                raise PotentialError("Torch virial must be a float64 Tensor [B,3,3]")
            if self._analytic_fast_path is None:
                if direct is not None and not used_autograd and self.virial_mode != "autograd":
                    self._analytic_fast_path = True
                    if self.virial_mode == "auto" and self.periodic and w is None:
                        self._detached_no_virial = True
                else:
                    self._analytic_fast_path = False
            energy = e.detach().cpu().numpy() * self.energy_factor
            force = f.detach().cpu().numpy() * (self.energy_factor / self.length_factor)
            virial = None if w is None else w.detach().cpu().numpy() * self.energy_factor
        return validate_result(PESResult(energy, force, virial=virial), x.shape)

    def close(self):
        if self.closed:
            return
        if self.delegate is not None:
            self.delegate.close()
        self.model = None
        self.closed = True
