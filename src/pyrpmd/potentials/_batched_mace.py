"""MACE inference on one disconnected graph containing all physical frames."""

from __future__ import annotations

from importlib.metadata import version
import math
from pathlib import Path

import numpy as np

from ..core.system import ATOMIC_NUMBERS as _Z
from ._batched_ml_base import _TensorBatchPotential, _optional
from .base import PotentialError
from .python import BOHR_ANGSTROM, EV_HARTREE


_BATCHED_NL_MAX_ATOMS = 1024
_BATCHED_NL_MAX_SHIFTS = 27
_BATCHED_NL_MAX_PAIRS = 1_048_576


class MACEBatchedPotential(_TensorBatchPotential):
    """Native energy MACE/ScaleShiftMACE batch inference (MACE 0.3.17 API).

    ``model`` is a local ``.model`` file or an initialized MACE module.  The
    module is owned by this provider, moved to the explicitly selected device,
    put in eval mode and frozen. Its stored precision is never changed.
    Cell-list neighbor construction runs on that same device; no ASE Atoms or
    per-frame model/force calls are made. A single cached composition template
    is reused while the number of frames is unchanged.
    """

    def __init__(self, symbols, model, *, device="cpu", dtype="float64", cell=None,
                 pbc=None, charge=0, multiplicity=1, virial=False, head=None,
                 max_batch_frames=None):
        self._setup(symbols, "mace-batched", device=device, dtype=dtype, cell=cell,
                    pbc=pbc, charge=charge, multiplicity=multiplicity, virial=virial,
                    length_factor=1 / BOHR_ANGSTROM, energy_factor=EV_HARTREE,
                    max_batch_frames=max_batch_frames)
        if self.charge != 0 or self.multiplicity != 1:
            raise ValueError("mace-batched energy models do not select charge/spin; require charge=0, multiplicity=1")
        modules = _optional("mace.modules", "mace-batched")
        neighbors = _optional("vesin_torch", "mace-batched")
        if isinstance(model, (str, Path)):
            path = Path(model)
            if not path.is_file():
                raise ValueError(f"MACE model must be an existing local file: {path}")
            model = self.torch.load(str(path), map_location=self.device, weights_only=False)
        if type(model) not in (modules.MACE, modules.ScaleShiftMACE):
            raise ValueError("mace-batched supports energy MACE and ScaleShiftMACE modules; polar/magnetic/dipole models need a separate contract")
        if hasattr(model, "joint_embedding"):
            raise ValueError("MACE models with additional embedding inputs are not supported by mace-batched")
        self.model = self._prepare_module(model)
        self.cutoff = float(self.model.r_max.item())
        if not 0 < self.cutoff < float("inf"):
            raise ValueError("MACE model cutoff must be positive and finite")
        species = self.model.atomic_numbers.detach().cpu().tolist()
        if len(set(species)) != len(species) or any(_Z[s] not in species for s in self.symbols):
            raise ValueError("MACE model atomic numbers must uniquely cover every system element")
        heads = list(getattr(self.model, "heads", ["Default"]))
        if head is None:
            if "Default" in heads:
                head = "Default"
            elif len(heads) == 1:
                head = heads[0]
            else:
                raise ValueError("multi-head MACE requires an explicit params.head")
        if head not in heads:
            raise ValueError(f"MACE head {head!r} is not one of {heads!r}")
        self.head = head
        self._head_index = heads.index(head)
        atom_types = self.torch.tensor([species.index(_Z[s]) for s in self.symbols],
                                      dtype=self.torch.long, device=self.device)
        self._node_attributes = self.torch.nn.functional.one_hot(
            atom_types, num_classes=len(species)
        ).to(dtype=self.dtype)
        self._numbers = self.torch.tensor([_Z[s] for s in self.symbols],
                                         dtype=self.torch.long, device=self.device)
        self._neighbors = neighbors.NeighborList(self.cutoff, full_list=True, sorted=True,
                                                algorithm="cell_list", skin=0.0)
        self._batch_cache = {}
        self._nl_cache_cell = None
        self._nl_cache_pbc = None
        self._nl_cache_natoms = -1
        self._nl_plan = None
        self._eye_cache = None
        self._force_neighbor_backend = "auto"
        self.metadata.update(
            model_version=version("mace-torch"),
            head=self.head,
            neighbor_backend="vesin-cell-list",
            **({"model_calls_per_batch": 1} if self.max_batch_frames is None else {}),
        )

    def _template(self, frames):
        template = self._batch_cache.get(frames)
        if template is None:
            if len(self._batch_cache) >= 4:
                self._batch_cache.pop(next(iter(self._batch_cache)))
            torch, atoms = self.torch, len(self.symbols)
            template = {
                "batch": torch.arange(frames, device=self.device).repeat_interleave(atoms),
                "ptr": torch.arange(frames + 1, device=self.device) * atoms,
                "node_attrs": self._node_attributes.repeat(frames, 1),
                "atomic_numbers": self._numbers.repeat(frames),
                "head": torch.full((frames,), self._head_index, dtype=torch.long, device=self.device),
            }
            self._batch_cache[frames] = template
        return dict(template)

    def _eye_mask(self, atoms):
        if self._eye_cache is None or self._eye_cache.shape[-1] != atoms:
            self._eye_cache = self.torch.eye(
                atoms, dtype=self.torch.bool, device=self.device
            ).unsqueeze(0)
        return self._eye_cache

    def _resolve_batched_nl(self, cell, flags):
        atoms = len(self.symbols)
        if (self._nl_plan is not None
                and self._nl_cache_cell is cell
                and self._nl_cache_pbc is flags
                and self._nl_cache_natoms == atoms):
            return self._nl_plan
        torch = self.torch
        pbc_flags = tuple(bool(x) for x in self.pbc)
        if atoms > _BATCHED_NL_MAX_ATOMS:
            plan = {"eligible": False}
        elif not any(pbc_flags):
            plan = {"eligible": True, "mode": "non_pbc"}
        elif self.cell is None:
            plan = {"eligible": False}
        else:
            cell_ang = np.asarray(self.cell, dtype=np.float64) / self.length_factor
            det = float(np.linalg.det(cell_ang))
            if not np.isfinite(det) or abs(det) <= 1e-12:
                plan = {"eligible": False}
            else:
                inv_cell_np = np.linalg.inv(cell_ang)
                col_norms = np.linalg.norm(inv_cell_np, axis=0)
                # Cauchy-Schwarz exact sufficient shift bound for centered
                # minimum-image fractional differences in [-0.5, 0.5] on any
                # triclinic cell (with 1e-5 margin for float32 rounding).
                bounds = tuple(
                    int(math.floor(self.cutoff * col_norms[d] + 0.5 + 1e-5))
                    if pbc_flags[d] else 0
                    for d in range(3)
                )
                num_shifts = (2 * bounds[0] + 1) * (2 * bounds[1] + 1) * (2 * bounds[2] + 1)
                if num_shifts > _BATCHED_NL_MAX_SHIFTS:
                    plan = {"eligible": False}
                elif num_shifts > 1 and atoms * atoms * num_shifts > _BATCHED_NL_MAX_PAIRS:
                    plan = {"eligible": False}
                else:
                    diag = np.diag(cell_ang)
                    is_ortho = bool(np.allclose(cell_ang - np.diag(diag), 0.0, atol=1e-14))
                    inv_cell = torch.tensor(inv_cell_np, dtype=self.dtype, device=self.device)
                    cell_scale = float(np.max(np.linalg.norm(cell_ang, axis=1)))
                    if num_shifts == 1:
                        plan = {
                            "eligible": True,
                            "mode": "pbc_mic",
                            "is_ortho": is_ortho,
                            "inv_cell": inv_cell,
                            "pbc_flags": pbc_flags,
                            "cell_scale": cell_scale,
                        }
                        if is_ortho:
                            inv_l_np = np.array(
                                [1.0 / diag[d] if pbc_flags[d] else 0.0 for d in range(3)],
                                dtype=np.float64,
                            )
                            plan["diag_L"] = torch.tensor(diag, dtype=self.dtype, device=self.device)
                            plan["inv_L"] = torch.tensor(inv_l_np, dtype=self.dtype, device=self.device)
                            plan["diag_L_f32"] = torch.tensor(diag, dtype=torch.float32, device=self.device)
                            plan["inv_L_f32"] = torch.tensor(inv_l_np, dtype=torch.float32, device=self.device)
                        else:
                            plan["cell_f32"] = cell.to(dtype=torch.float32)
                            plan["inv_cell_f32"] = torch.tensor(inv_cell_np, dtype=torch.float32, device=self.device)
                    else:
                        k_grid_np = np.array(
                            [(sx, sy, sz)
                             for sx in range(-bounds[0], bounds[0] + 1)
                             for sy in range(-bounds[1], bounds[1] + 1)
                             for sz in range(-bounds[2], bounds[2] + 1)],
                            dtype=np.int64,
                        )
                        zero_k_idx = int(np.where((k_grid_np == 0).all(axis=1))[0][0])
                        k_grid = torch.tensor(k_grid_np, dtype=torch.int64, device=self.device)
                        k_cart = k_grid.to(dtype=self.dtype) @ cell
                        plan = {
                            "eligible": True,
                            "mode": "pbc_multi",
                            "inv_cell": inv_cell,
                            "k_grid": k_grid,
                            "k_cart": k_cart,
                            "zero_k_idx": zero_k_idx,
                        }
        self._nl_cache_cell = cell
        self._nl_cache_pbc = flags
        self._nl_cache_natoms = atoms
        self._nl_plan = plan
        return plan

    def _should_use_batched_nl(self, plan):
        mode = self._force_neighbor_backend
        if mode == "vesin":
            return False
        if mode == "batched":
            return bool(plan["eligible"])
        return self.device.type == "cuda" and bool(plan["eligible"])

    def _batched_neighbors(self, positions, cell, flags, plan):
        """Vectorized device-resident batched neighbor list (exact vs vesin)."""
        torch = self.torch
        frames, atoms, _ = positions.shape
        dtype, device = self.dtype, self.device
        cutoff = self.cutoff
        cutoff_sq = cutoff * cutoff
        mode = plan["mode"]

        with torch.no_grad():
            if mode == "non_pbc":
                if atoms <= 1:
                    empty_idx = torch.empty((2, 0), dtype=torch.long, device=device)
                    empty_s = torch.empty((0, 3), dtype=dtype, device=device)
                    return empty_idx, empty_s, empty_s.clone()
                eye = self._eye_mask(atoms)
                chunk_b = max(1, min(frames, _BATCHED_NL_MAX_PAIRS // (atoms * atoms)))
                edge_chunks = []
                for start in range(0, frames, chunk_b):
                    pos = positions[start:start + chunk_b]
                    if atoms <= 128:
                        diff = pos[:, None, :, :] - pos[:, :, None, :]
                        mask = ((diff * diff).sum(dim=-1) < cutoff_sq) & (~eye)
                    else:
                        dist = torch.cdist(pos, pos, compute_mode="donot_use_mm_for_euclid_dist")
                        mask = (dist < cutoff) & (~eye)
                    idx = torch.nonzero(mask)
                    offset = (idx[:, 0] + start) * atoms
                    edge_chunks.append(torch.stack((offset + idx[:, 1], offset + idx[:, 2]), dim=0))
                edge_index = (edge_chunks[0] if len(edge_chunks) == 1
                              else torch.cat(edge_chunks, dim=1)).contiguous()
                zeros = torch.zeros((edge_index.shape[1], 3), dtype=dtype, device=device)
                return edge_index, zeros, zeros.clone()

            if mode == "pbc_mic":
                if atoms <= 1:
                    empty_idx = torch.empty((2, 0), dtype=torch.long, device=device)
                    empty_s = torch.empty((0, 3), dtype=dtype, device=device)
                    return empty_idx, empty_s, empty_s.clone()
                eye = self._eye_mask(atoms)
                pbc_flags = plan["pbc_flags"]
                use_f32_screen = (dtype == torch.float64 and atoms >= 128)
                screen_dtype = torch.float32 if use_f32_screen else dtype
                cutoff_coarse = (cutoff + max(1e-3, 1e-3 * plan["cell_scale"])
                                 if use_f32_screen else cutoff)
                cutoff_coarse_sq = cutoff_coarse * cutoff_coarse
                edge_chunks, shift_chunks = [], []
                if plan["is_ortho"]:
                    diag_l, inv_l = plan["diag_L"], plan["inv_L"]
                    scaled = positions * inv_l
                    wrap_int = torch.where(flags, torch.floor(scaled), torch.zeros_like(scaled)).to(torch.int64)
                    wrapped_pos = positions - wrap_int.to(dtype=dtype) * diag_l
                    wp_screen = wrapped_pos.to(dtype=screen_dtype) if use_f32_screen else wrapped_pos
                    diag_s = plan["diag_L_f32"] if use_f32_screen else diag_l
                    inv_s = plan["inv_L_f32"] if use_f32_screen else inv_l
                    # Per-axis scalar accumulation uses only 2 [C,N,N] buffers
                    # (~2 MiB/frame at N=512 FP32), enabling large frame chunks.
                    max_scalar_pairs = _BATCHED_NL_MAX_PAIRS * (8 if screen_dtype == torch.float32 else 4)
                    chunk_b = max(1, min(frames, max_scalar_pairs // (atoms * atoms)))
                    for start in range(0, frames, chunk_b):
                        wp = wp_screen[start:start + chunk_b]
                        c_frames = wp.shape[0]
                        dist2 = torch.zeros((c_frames, atoms, atoms), dtype=screen_dtype, device=device)
                        for axis in range(3):
                            coord = wp[:, :, axis]
                            delta = coord[:, None, :] - coord[:, :, None]
                            if pbc_flags[axis]:
                                delta.sub_(torch.round(delta * inv_s[axis]) * diag_s[axis])
                            dist2.addcmul_(delta, delta)
                        mask = (dist2 < cutoff_coarse_sq) & (~eye)
                        idx = torch.nonzero(mask)
                        global_b = idx[:, 0] + start
                        i_idx, j_idx = idx[:, 1], idx[:, 2]
                        # Compute exact shifts (and exact FP64 cutoff check when screened)
                        # on only the sparse surviving edges (~0.5-2% of N^2).
                        diff_e = wrapped_pos[global_b, j_idx] - wrapped_pos[global_b, i_idx]
                        mic_raw = -torch.round(diff_e * inv_l)
                        mic_e = torch.where(flags, mic_raw, torch.zeros_like(mic_raw))
                        if use_f32_screen:
                            dr_e = diff_e + mic_e * diag_l
                            keep = (dr_e * dr_e).sum(dim=-1) < cutoff_sq
                            global_b = global_b[keep]
                            i_idx = i_idx[keep]
                            j_idx = j_idx[keep]
                            mic_e = mic_e[keep]
                        offset = global_b * atoms
                        edge_chunks.append(torch.stack((offset + i_idx, offset + j_idx), dim=0))
                        shift_int = mic_e.to(torch.int64) + wrap_int[global_b, i_idx] - wrap_int[global_b, j_idx]
                        shift_chunks.append(shift_int.to(dtype=dtype))
                else:
                    inv_cell = plan["inv_cell"]
                    frac = positions @ inv_cell
                    wrap_int = torch.where(flags, torch.floor(frac), torch.zeros_like(frac)).to(torch.int64)
                    wrap_f = wrap_int.to(dtype=dtype)
                    wrapped_frac = frac - wrap_f
                    wrapped_pos = positions - wrap_f @ cell
                    wf_screen = wrapped_frac.to(dtype=screen_dtype) if use_f32_screen else wrapped_frac
                    wp_screen = wrapped_pos.to(dtype=screen_dtype) if use_f32_screen else wrapped_pos
                    cell_s = plan["cell_f32"] if use_f32_screen else cell
                    max_pairs = _BATCHED_NL_MAX_PAIRS * (2 if screen_dtype == torch.float32 else 1)
                    chunk_b = max(1, min(frames, max_pairs // (atoms * atoms)))
                    for start in range(0, frames, chunk_b):
                        wf = wf_screen[start:start + chunk_b]
                        wp = wp_screen[start:start + chunk_b]
                        df = wf[:, None, :, :] - wf[:, :, None, :]
                        mic_raw = -torch.round(df)
                        mic_shift = torch.where(flags, mic_raw, torch.zeros_like(mic_raw))
                        dr = (wp[:, None, :, :] - wp[:, :, None, :]) + mic_shift @ cell_s
                        mask = ((dr * dr).sum(dim=-1) < cutoff_coarse_sq) & (~eye)
                        idx = torch.nonzero(mask)
                        global_b = idx[:, 0] + start
                        i_idx, j_idx = idx[:, 1], idx[:, 2]
                        if use_f32_screen:
                            df_e = wrapped_frac[global_b, j_idx] - wrapped_frac[global_b, i_idx]
                            mic_e = torch.where(flags, -torch.round(df_e), torch.zeros_like(df_e))
                            dr_e = (wrapped_pos[global_b, j_idx] - wrapped_pos[global_b, i_idx]) + mic_e @ cell
                            keep = (dr_e * dr_e).sum(dim=-1) < cutoff_sq
                            global_b = global_b[keep]
                            i_idx = i_idx[keep]
                            j_idx = j_idx[keep]
                            mic_int = mic_e[keep].to(torch.int64)
                        else:
                            mic_int = mic_shift[idx[:, 0], i_idx, j_idx].to(torch.int64)
                        offset = global_b * atoms
                        edge_chunks.append(torch.stack((offset + i_idx, offset + j_idx), dim=0))
                        shift_int = mic_int + wrap_int[global_b, i_idx] - wrap_int[global_b, j_idx]
                        shift_chunks.append(shift_int.to(dtype=dtype))
                edge_index = (edge_chunks[0] if len(edge_chunks) == 1
                              else torch.cat(edge_chunks, dim=1)).contiguous()
                unit_shifts = (shift_chunks[0] if len(shift_chunks) == 1
                               else torch.cat(shift_chunks, dim=0)).contiguous()
                shifts = (unit_shifts @ cell).contiguous()
                return edge_index, unit_shifts, shifts

            # mode == "pbc_multi": exact multi-image periodic search (includes self-images).
            inv_cell = plan["inv_cell"]
            k_grid = plan["k_grid"]
            k_cart = plan["k_cart"]
            zero_k_idx = plan["zero_k_idx"]
            num_shifts = k_grid.shape[0]
            frac = positions @ inv_cell
            wrap_int = torch.where(flags, torch.floor(frac), torch.zeros_like(frac)).to(torch.int64)
            wrap_f = wrap_int.to(dtype=dtype)
            wrapped_frac = frac - wrap_f
            wrapped_pos = positions - wrap_f @ cell
            chunk_b = max(1, min(frames, _BATCHED_NL_MAX_PAIRS // max(1, atoms * atoms * num_shifts)))
            diag_idx = torch.arange(atoms, device=device)
            edge_chunks, shift_chunks = [], []
            for start in range(0, frames, chunk_b):
                wf = wrapped_frac[start:start + chunk_b]
                wp = wrapped_pos[start:start + chunk_b]
                df = wf[:, None, :, :] - wf[:, :, None, :]
                mic_raw = -torch.round(df)
                mic_shift = torch.where(flags, mic_raw, torch.zeros_like(mic_raw))
                dr_base = (wp[:, None, :, :] - wp[:, :, None, :]) + mic_shift @ cell
                dr_all = dr_base[:, :, :, None, :] + k_cart[None, None, None, :, :]
                mask = (dr_all * dr_all).sum(dim=-1) < cutoff_sq
                mask[:, diag_idx, diag_idx, zero_k_idx] = False
                idx = torch.nonzero(mask)
                global_b = idx[:, 0] + start
                offset = global_b * atoms
                edge_chunks.append(torch.stack((offset + idx[:, 1], offset + idx[:, 2]), dim=0))
                shift_int = (
                    mic_shift[idx[:, 0], idx[:, 1], idx[:, 2]].to(torch.int64)
                    + k_grid[idx[:, 3]]
                    + wrap_int[global_b, idx[:, 1]]
                    - wrap_int[global_b, idx[:, 2]]
                )
                shift_chunks.append(shift_int.to(dtype=dtype))
            edge_index = (edge_chunks[0] if len(edge_chunks) == 1
                          else torch.cat(edge_chunks, dim=1)).contiguous()
            unit_shifts = (shift_chunks[0] if len(shift_chunks) == 1
                           else torch.cat(shift_chunks, dim=0)).contiguous()
            shifts = (unit_shifts @ cell).contiguous()
            return edge_index, unit_shifts, shifts

    def _vesin_neighbors(self, positions, cell, flags):
        torch = self.torch
        frames, atoms = positions.shape[:2]
        indices, shifts = [], []
        # Vesin's native cell list is O(N + E), supports triclinic/partial PBC
        # and runs on CPU or CUDA without moving coordinates to the host.
        for frame in range(frames):
            pairs, shift = self._neighbors.compute(positions[frame], cell, flags,
                                                   quantities="PS", copy=False)
            # Own data before Vesin reuses its buffers. Adding the offset also
            # copies both index columns in one operation. The final cat makes
            # edge_index contiguous; shifts go directly to the model dtype.
            indices.append((pairs + frame * atoms).T)
            shifts.append(shift.to(dtype=self.dtype, copy=True))
        unit_shifts = torch.cat(shifts)
        return torch.cat(indices, dim=1).contiguous(), unit_shifts, unit_shifts @ cell

    def _graph(self, q):
        """Build one disconnected graph with owned neighbor tensors."""
        torch = self.torch
        cell, flags = self._cell_tensor(), self._pbc_tensor()
        plan = self._resolve_batched_nl(cell, flags)
        if self._should_use_batched_nl(plan):
            # Native PyTorch tensor neighbor list runs directly on the caller's
            # current CUDA stream with zero per-frame Python loops or stream bounces.
            positions = (q.detach() / self.length_factor).contiguous()
            edge_index, unit_shifts, shifts = self._batched_neighbors(positions, cell, flags, plan)
            frames = len(q)
            graph = self._template(frames)
            graph.update(positions=positions.reshape(-1, 3),
                         edge_index=edge_index,
                         unit_shifts=unit_shifts, shifts=shifts,
                         cell=cell.expand(frames, 3, 3).reshape(-1, 3),
                         pbc=flags.expand(frames, 3))
            return graph
        if self.device.type == "cuda":
            caller = torch.cuda.current_stream(self.device)
            default = torch.cuda.default_stream(self.device)
            if caller != default:
                # Vesin 0.6.2 launches on the legacy default stream. Its
                # completion sync follows output writes, so it cannot protect
                # borrowed buffers from copies queued on another stream.
                # Keep topology inputs, dtype promotion and ownership copies
                # on its stream; inference still runs on the caller's stream.
                default.wait_stream(caller)
                q.record_stream(default)
                try:
                    with torch.cuda.stream(default):
                        graph = self._graph_on_current_stream(q)
                finally:
                    caller.wait_stream(default)
                for value in graph.values():
                    value.record_stream(caller)
                return graph
        return self._graph_on_current_stream(q)

    def _graph_on_current_stream(self, q):
        frames = len(q)
        positions = (q.detach() / self.length_factor).contiguous()
        cell, flags = self._cell_tensor(), self._pbc_tensor()
        edge_index, unit_shifts, shifts = self._vesin_neighbors(positions, cell, flags)
        graph = self._template(frames)
        graph.update(positions=positions.reshape(-1, 3),
                     edge_index=edge_index,
                     unit_shifts=unit_shifts, shifts=shifts,
                     cell=cell.expand(frames, 3, 3).reshape(-1, 3),
                     pbc=flags.expand(frames, 3))
        return graph

    def _evaluate_tensor(self, q):
        from .base import make_tensor_pes_result

        frames, atoms = len(q), len(self.symbols)
        graph = self._graph(q)
        output = self.model(graph, training=False, compute_force=True,
                            compute_virials=self.virial, compute_stress=False)
        if not isinstance(output, dict) or output.get("energy") is None or output.get("forces") is None:
            raise PotentialError("MACE energy model must return energy and energy-gradient forces")
        energy = output["energy"].detach() * self.energy_factor
        forces = output["forces"].detach().reshape(frames, atoms, 3) * (
            self.energy_factor / self.length_factor
        )
        virial = output.get("virials") if self.virial else None
        if virial is not None:
            virial = virial.detach() * self.energy_factor
        del output, graph
        return make_tensor_pes_result(energy, forces, virial)

    def _second_derivatives(self, positions, direction=None):
        """Use second-order force autograd on one disconnected MACE graph.

        Compute a full Cartesian Hessian with 3N VJPs (one per coordinate
        shared across independent frames), or one VJP for a matrix-free
        Hessian-vector product. No force finite differences or dense HVP
        allocation. The graph neighbor list is fixed for each derivative.
        """
        from .base import coordinates

        raw_positions = np.asarray(positions)
        if raw_positions.dtype != np.dtype("float64"):
            raise PotentialError("MACE second-derivative positions must be float64; no implicit precision conversion")
        x = coordinates(raw_positions)
        if x.shape[1] != len(self.symbols):
            raise PotentialError("MACE second-derivative atom count mismatch")
        if self.closed:
            raise PotentialError("mace-batched provider is closed")
        torch = self.torch
        if self.dtype != torch.float64:
            raise PotentialError("MACE second derivatives require float64 model precision")
        if torch.is_inference_mode_enabled():
            raise PotentialError("inference_mode is unsupported for MACE second derivatives")
        if torch.is_autocast_enabled(self.device.type):
            raise PotentialError("autocast is unsupported for MACE second derivatives")
        v = None
        if direction is not None:
            raw = np.asarray(direction)
            if (raw.dtype != np.dtype("float64")
                    or raw.shape != x.shape or not np.isfinite(raw).all()):
                raise PotentialError("HVP direction must be finite float64 [B,N,3], matching coordinates")
            v = torch.as_tensor(raw, dtype=self.dtype, device=self.device)
        try:
            with torch.enable_grad():
                # _graph owns detached topology input; MACE activates gradients
                # on graph["positions"], so the position tensor is the VJP target.
                graph = self._graph(torch.as_tensor(x, dtype=self.dtype, device=self.device))
                point = graph["positions"]
                output = self.model(graph, training=True, compute_force=True,
                                    compute_virials=False, compute_stress=False)
                forces = output.get("forces") if isinstance(output, dict) else None
                frames, n, dimension = x.shape[0], x.shape[1], x.shape[1] * 3
                if (not isinstance(forces, torch.Tensor)
                        or forces.dtype != torch.float64
                        or tuple(forces.shape) != (frames * n, 3)
                        or not forces.requires_grad):
                    raise PotentialError("MACE second derivatives require differentiable float64 forces")
                if not torch.isfinite(forces).all().item():
                    raise PotentialError("MACE forces contain NaN/Inf")
                # The MACE forward takes positions as an input leaf and makes
                # them require grad in prepare_graph. The only reverse-mode
                # target is this flattened model position tensor.
                if v is not None:
                    product = torch.autograd.grad(
                        forces, point, grad_outputs=v.reshape(-1, 3),
                        create_graph=False, retain_graph=False, allow_unused=False,
                    )[0]
                    result = -product.reshape(frames, n, 3)
                else:
                    f = forces.reshape(frames, dimension)
                    rows = []
                    for component in range(dimension):
                        seed = torch.zeros_like(f)
                        seed[:, component] = 1.0
                        row = torch.autograd.grad(
                            f, point, grad_outputs=seed,
                            create_graph=False, retain_graph=component < dimension - 1,
                            allow_unused=False,
                        )[0]
                        rows.append(-row.reshape(frames, dimension))
                    result = torch.stack(rows, dim=1)
                factor = self.energy_factor / self.length_factor**2
                result = (result * factor).detach().cpu().numpy()
            if not np.isfinite(result).all():
                raise PotentialError("MACE second derivatives returned NaN/Inf")
            if v is None:
                if not np.allclose(
                    result, result.transpose(0, 2, 1), rtol=1e-8, atol=1e-12,
                ):
                    raise PotentialError("MACE Hessian is not symmetric within float64 tolerance")
                result = (result + result.transpose(0, 2, 1)) * 0.5
            return np.ascontiguousarray(result)
        except PotentialError:
            raise
        except Exception as exc:
            raise PotentialError(f"MACE second-derivative evaluation failed: {exc}") from exc

    def hessian(self, x):
        """float64[B,3N,3N] Cartesian PES Hessians in hartree/bohr**2."""
        return self._second_derivatives(x)

    def hessian_vector_product(self, x, v):
        """float64[B,N,3] exact Hessian-vector products, v in bohr."""
        return self._second_derivatives(x, v)

    def _reset_engine(self):
        self._batch_cache.clear()
        self._nl_cache_cell = self._nl_cache_pbc = self._nl_plan = self._eye_cache = None
        self._nl_cache_natoms = -1

    def close(self):
        super().close()
        self._nl_cache_cell = self._nl_cache_pbc = self._nl_plan = self._eye_cache = None
        self.model = self._neighbors = None
