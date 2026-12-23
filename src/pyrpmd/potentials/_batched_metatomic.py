"""Batched metatomic model evaluation with device-local neighbor lists.

The public re-export is in :mod:`pyrpmd.potentials.batched_ml`.  Imports of
metatomic, metatensor and vesin stay lazy so they remain optional dependencies.
"""

from __future__ import annotations

import importlib
import os

from ..core.system import ATOMIC_NUMBERS as _Z
from ._batched_ml_base import _TensorBatchPotential
from .base import BackendUnavailableError, PotentialError
from .python import BOHR_ANGSTROM, EV_HARTREE


class MetatomicBatchedPotential(_TensorBatchPotential):
    """Evaluate an exported metatomic energy model on all frames in one call.

    Supported models expose the standard ``energy`` output and differentiable
    coordinate dependence. Optional system-level ``charge`` and
    ``spin_multiplicity`` inputs follow the ASE adapter's charge/spin convention.
    Other requested inputs and non-conservative force heads are unsupported.

    ``dtype`` is an explicit precision choice and must agree with the exported
    model. Tensor inputs/outputs remain on the selected device and retain that
    dtype. The NumPy and tensor interfaces both use atomic units.
    """

    def __init__(self, symbols, model, *, device="cpu", dtype="float64", cell=None,
                 pbc=None, charge=0, multiplicity=1, virial=False,
                 check_consistency=True, max_batch_frames=None):
        self._setup(
            symbols, "metatomic", device=device, dtype=dtype, cell=cell, pbc=pbc,
            charge=charge, multiplicity=multiplicity, virial=virial,
            length_factor=1.0 / BOHR_ANGSTROM, energy_factor=EV_HARTREE,
            max_batch_frames=max_batch_frames,
        )
        if not isinstance(check_consistency, bool):
            raise ValueError("check_consistency must be a boolean")
        self.check_consistency = check_consistency
        self._compute_virial = virial
        try:
            self._mta = importlib.import_module("metatomic.torch")
            self._mts = importlib.import_module("metatensor.torch")
            self._torch = importlib.import_module("torch")
        except (ImportError, OSError) as exc:
            raise BackendUnavailableError(
                "metatomic provider requires its supported optional API; "
                "install 'pyrpmd[metatomic]'"
            ) from exc

        if isinstance(model, (str, bytes, os.PathLike)):
            try:
                model = self._mta.load_atomistic_model(os.fspath(model))
            except Exception as exc:
                raise PotentialError(f"could not load metatomic model: {exc}") from exc
        if not self._mta.is_atomistic_model(model):
            raise TypeError("model must be an exported metatomic AtomisticModel or its path")

        capabilities = model.capabilities()
        expected_dtype = str(self.dtype).removeprefix("torch.")
        if capabilities.dtype != expected_dtype:
            raise ValueError(
                f"metatomic model dtype is {capabilities.dtype!r}, but dtype="
                f"{expected_dtype!r} was requested; model precision is never changed"
            )
        if self.device.type not in capabilities.supported_devices:
            raise ValueError(
                f"metatomic model does not support device {self.device.type!r}"
            )
        if "energy" not in capabilities.outputs:
            raise ValueError("metatomic provider requires the standard 'energy' output")
        if not capabilities.length_unit or not capabilities.outputs["energy"].unit:
            raise ValueError("metatomic model must declare length and energy units")
        missing_types = sorted({_Z[s] for s in self.symbols} - set(capabilities.atomic_types))
        if missing_types:
            raise ValueError(f"metatomic model does not support atomic numbers {missing_types}")
        self.model = self._prepare_module(model)
        for value in list(self.model.parameters()) + list(self.model.buffers()):
            if value.is_floating_point() and value.dtype != self.dtype:
                raise ValueError("metatomic model tensors disagree with its declared dtype")
        self._types = self._torch.tensor(
            [_Z[s] for s in self.symbols], dtype=self._torch.int32, device=self.device,
        )
        self._options = self._mta.ModelEvaluationOptions(
            length_unit="angstrom",
            outputs={"energy": self._mta.ModelOutput(unit="eV", sample_kind="system")},
        )
        self._inputs = self._make_inputs(self.model.requested_inputs(use_new_names=True))

        requests = self.model.requested_neighbor_lists()
        self._neighbors = []
        self._neighbor_components = None
        self._neighbor_properties = None
        self._neighbor_sample_names = (
            "first_atom", "second_atom", "cell_shift_a", "cell_shift_b", "cell_shift_c",
        )
        if requests:
            try:
                importlib.import_module("vesin.metatomic")
                NeighborList = importlib.import_module("vesin_torch").NeighborList
                # Stateless O(N + E) cell-list topology per frame: changing batch
                # order or batch size never alters the interactions of any frame,
                # and displacement vectors are differentiated across the whole
                # batch in one PyTorch autograd graph without per-pair host syncs.
                self._neighbors = [
                    (
                        request,
                        NeighborList(
                            cutoff=float(request.engine_cutoff("angstrom")),
                            full_list=bool(request.full_list),
                            algorithm="cell_list",
                            skin=0.0,
                        ),
                    )
                    for request in requests
                ]
            except (ImportError, AttributeError, OSError) as exc:
                raise BackendUnavailableError(
                    "metatomic neighbor lists require vesin and vesin-torch; "
                    "install 'pyrpmd[metatomic]'"
                ) from exc
            self._neighbor_components = [
                self._mts.Labels(
                    ["xyz"],
                    self._torch.tensor(
                        [[0], [1], [2]], dtype=self._torch.int32, device=self.device,
                    ),
                )
            ]
            self._neighbor_properties = self._mts.Labels(
                ["distance"],
                self._torch.zeros((1, 1), dtype=self._torch.int32, device=self.device),
            )
        self.metadata = dict(
            self.metadata, neighbor_device=str(self.device),
            neighbor_backend="vesin-cell-list" if requests else "none",
            force_consistent_energy=True, check_consistency=check_consistency,
        )

    def _make_inputs(self, requested):
        """Construct immutable per-system electronic-state input TensorMaps."""
        torch, mts = self._torch, self._mts
        inputs = {}
        values = {"charge": self.charge, "spin_multiplicity": self.multiplicity}
        for name, option in requested.items():
            if name not in values or option.sample_kind != "system":
                raise ValueError(
                    "metatomic supports only system-level charge and spin_multiplicity "
                    f"inputs; model requested {name!r} ({option.sample_kind})"
                )
            zero = torch.zeros((1, 1), dtype=torch.int32, device=self.device)
            block = mts.TensorBlock(
                values=torch.tensor([[values[name]]], dtype=self.dtype, device=self.device),
                samples=mts.Labels(["system"], zero), components=[],
                properties=mts.Labels([name], zero),
            )
            data = mts.TensorMap(mts.Labels(["_"], zero), [block])
            data.set_info("unit", "e" if name == "charge" else "")
            inputs[name] = data
        if self.charge != 0 and "charge" not in inputs:
            raise ValueError("metatomic model does not request charge; nonzero charge is unsupported")
        if self.multiplicity != 1 and "spin_multiplicity" not in inputs:
            raise ValueError(
                "metatomic model does not request spin_multiplicity; multiplicity != 1 is unsupported"
            )
        return inputs

    def _neighbor_topologies_on_current_stream(self, raw_coordinates, unstrained_cell, pbc):
        torch = self._torch
        frames = raw_coordinates.shape[0]
        topologies = []
        for request, calculator in self._neighbors:
            pairs_list = []
            shifts_list = []
            counts = []
            for frame in range(frames):
                pairs, shifts = calculator.compute(
                    raw_coordinates[frame], unstrained_cell, periodic=pbc,
                    quantities="PS", copy=False,
                )
                count = int(pairs.shape[0])
                counts.append(count)
                if count:
                    # Copy out of Vesin's reused internal buffers immediately.
                    pairs_list.append(pairs.clone())
                    shifts_list.append(shifts.clone())
            if pairs_list:
                all_pairs = torch.cat(pairs_list, dim=0)
                all_shifts = torch.cat(shifts_list, dim=0)
                counts_gpu = torch.tensor(counts, dtype=torch.long, device=self.device)
            else:
                all_pairs = all_shifts = counts_gpu = None
            topologies.append((request, all_pairs, all_shifts, counts, counts_gpu))
        return topologies

    def _neighbor_topologies(self, raw_coordinates, unstrained_cell, pbc):
        torch = self._torch
        if self.device.type == "cuda":
            caller = torch.cuda.current_stream(self.device)
            default = torch.cuda.default_stream(self.device)
            if caller != default:
                # Vesin launches CUDA topology kernels on the legacy default
                # stream. Order topology inputs and buffer copies on default
                # while keeping autograd and model evaluation on caller.
                default.wait_stream(caller)
                raw_coordinates.record_stream(default)
                unstrained_cell.record_stream(default)
                pbc.record_stream(default)
                try:
                    with torch.cuda.stream(default):
                        topologies = self._neighbor_topologies_on_current_stream(
                            raw_coordinates, unstrained_cell, pbc,
                        )
                finally:
                    caller.wait_stream(default)
                for _, all_pairs, all_shifts, _, counts_gpu in topologies:
                    if all_pairs is not None:
                        all_pairs.record_stream(caller)
                        all_shifts.record_stream(caller)
                        counts_gpu.record_stream(caller)
                return topologies
        return self._neighbor_topologies_on_current_stream(
            raw_coordinates, unstrained_cell, pbc,
        )

    def _attach_neighbor_lists(self, systems, coordinates, strained_cells,
                               unstrained_cell, topologies):
        torch, mts = self._torch, self._mts
        frames, atoms, _ = coordinates.shape
        flat_coords = coordinates.reshape(frames * atoms, 3)
        empty_ps = None
        empty_d = None
        for request, all_pairs, all_shifts, counts, counts_gpu in topologies:
            if all_pairs is not None:
                all_ps = torch.cat(
                    (all_pairs.to(dtype=torch.int32), all_shifts.to(dtype=torch.int32)),
                    dim=1,
                )
                frame_ids = torch.repeat_interleave(
                    torch.arange(frames, device=self.device), counts_gpu,
                )
                flat_ij = all_pairs.to(dtype=torch.long) + (frame_ids * atoms).unsqueeze(1)
                shifts_float = all_shifts.to(dtype=self.dtype)
                if strained_cells is None:
                    shift_vectors = shifts_float @ unstrained_cell
                else:
                    shift_vectors = torch.bmm(
                        shifts_float.unsqueeze(1),
                        strained_cells.index_select(0, frame_ids),
                    ).squeeze(1)
                all_vectors = (
                    flat_coords.index_select(0, flat_ij[:, 1])
                    - flat_coords.index_select(0, flat_ij[:, 0])
                    + shift_vectors
                ).unsqueeze(-1)
                ps_chunks = torch.split(all_ps, counts, dim=0)
                d_chunks = torch.split(all_vectors, counts, dim=0)
                for system, ps_chunk, d_chunk in zip(systems, ps_chunks, d_chunks, strict=False):
                    block = mts.TensorBlock(
                        values=d_chunk,
                        samples=mts.Labels(
                            self._neighbor_sample_names, ps_chunk, assume_unique=True,
                        ),
                        components=self._neighbor_components,
                        properties=self._neighbor_properties,
                    )
                    system.add_neighbor_list(request, block)
            else:
                if empty_ps is None:
                    empty_ps = torch.empty((0, 5), dtype=torch.int32, device=self.device)
                    empty_d = flat_coords[:0].unsqueeze(-1)
                for system in systems:
                    block = mts.TensorBlock(
                        values=empty_d,
                        samples=mts.Labels(
                            self._neighbor_sample_names, empty_ps, assume_unique=True,
                        ),
                        components=self._neighbor_components,
                        properties=self._neighbor_properties,
                    )
                    system.add_neighbor_list(request, block)

    def _evaluate_tensor(self, positions):
        from .base import make_tensor_pes_result

        torch = self._torch
        if torch.is_inference_mode_enabled():
            raise ValueError("metatomic forces require autograd; use no_grad, not inference_mode")
        with torch.enable_grad():
            q = positions.detach().requires_grad_(True)
            coordinates = q * BOHR_ANGSTROM
            frames = q.shape[0]
            cell = self._cell_tensor()
            if cell is None:
                cell = torch.zeros((3, 3), dtype=self.dtype, device=self.device)
            pbc = self._pbc_tensor()
            # metatomic represents nonperiodic directions by zero lattice rows.
            # Coordinates stay unwrapped, including in partially periodic cells.
            unstrained_cell = (cell * pbc[:, None]).detach()
            topologies = (
                self._neighbor_topologies(coordinates.detach().contiguous(), unstrained_cell, pbc)
                if self._neighbors else ()
            )
            strain = None
            strained_cells = None
            if self._compute_virial:
                strain = torch.eye(3, dtype=self.dtype, device=self.device).expand(
                    frames, 3, 3,
                ).clone().requires_grad_(True)
                coordinates = torch.bmm(coordinates, strain.transpose(-1, -2))
                strained_cells = torch.bmm(
                    unstrained_cell.expand(frames, 3, 3), strain.transpose(-1, -2),
                )
                systems = [
                    self._mta.System(
                        types=self._types, positions=coordinates[i],
                        cell=strained_cells[i], pbc=pbc,
                    ) for i in range(frames)
                ]
            else:
                systems = [
                    self._mta.System(
                        types=self._types, positions=coordinates[i],
                        cell=unstrained_cell, pbc=pbc,
                    ) for i in range(frames)
                ]
            for system in systems:
                for name, value in self._inputs.items():
                    system.add_data(name, value)
            if topologies:
                self._attach_neighbor_lists(
                    systems, coordinates, strained_cells, unstrained_cell, topologies,
                )
            outputs = self.model(
                systems=systems, options=self._options,
                check_consistency=self.check_consistency,
            )
            block = outputs["energy"].block()
            if (tuple(block.values.shape) != (frames, 1)
                    or list(block.samples.names) != ["system"] or len(block.components)):
                raise PotentialError("metatomic energy must contain one scalar per system")
            indices = block.samples.column("system").to(dtype=torch.long)
            order = torch.argsort(indices)
            if not torch.equal(indices[order], torch.arange(frames, device=indices.device)):
                raise PotentialError("metatomic energy samples must identify each system exactly once")
            energy = block.values[:, 0][order] * EV_HARTREE
            if not energy.requires_grad:
                raise PotentialError(
                    "metatomic energy is detached; this provider requires an autograd energy model"
                )
            differentiated = (q,) if strain is None else (q, strain)
            gradients = torch.autograd.grad(energy.sum(), differentiated, allow_unused=True)
            if any(value is None for value in gradients):
                raise PotentialError("metatomic energy is disconnected from positions or strain")
            forces = -gradients[0]
            virial = None if strain is None else -gradients[1]
            return make_tensor_pes_result(
                energy=energy.detach(), forces=forces.detach(),
                virial=None if virial is None else virial.detach(),
            )

    def close(self):
        if not self.closed:
            super().close()
            self.model = None
            self._neighbors.clear()
            self._neighbor_components = None
            self._neighbor_properties = None
            self._inputs.clear()
            self._types = None
