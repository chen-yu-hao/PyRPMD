"""Device-resident rate CVs and fixed umbrella forces.

Only algebraic built-in rate coordinates are accepted.  The objects in this
module operate on ``[B,P,N,3]`` tensors and return the full-ring derivative,
so umbrella and flux-metric forces can be added to :class:`TorchDynamics`
without converting coordinates to NumPy.

All hot-path evaluations are 100% device-resident tensor operations with zero
per-step ``.item()`` or host-synchronization calls. Domain violations
(coincident atoms, zero COM separation, singular/non-regular RPMDrate branch,
nonpositive mass metric) propagate ``NaN`` through the affected trajectories so
block-boundary finiteness checks reject and roll back the block atomically.
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .torch_backend import TensorPESResult


def _distance_with_valid(q: Tensor, a: int, b: int):
    delta = q[:, a] - q[:, b]
    radius = torch.linalg.vector_norm(delta, dim=-1)
    valid = torch.isfinite(radius) & (radius >= 1e-12)
    safe_radius = torch.where(valid, radius, 1.0)
    unit = delta / safe_radius[:, None]
    gradient = torch.zeros((*q.shape[:2], 3), dtype=q.dtype, device=q.device)
    gradient[:, a] = unit
    gradient[:, b] = -unit
    return safe_radius, gradient, valid, unit


def _distance(q: Tensor, a: int, b: int):
    safe_radius, gradient, valid, _ = _distance_with_valid(q, a, b)
    return (torch.where(valid, safe_radius, float("nan")),
            torch.where(valid[:, None, None], gradient, float("nan")))


def _norm_hvp(unit: Tensor, safe_radius: Tensor, direction: Tensor) -> Tensor:
    proj = (unit * direction).sum(dim=-1, keepdim=True)
    return (direction - proj * unit) / safe_radius[:, None]


def _quotient_hvp(a: Tensor, ga: Tensor, ha: Tensor,
                  b: Tensor, gb: Tensor, hb: Tensor, v: Tensor) -> Tensor:
    da = (ga * v).sum(dim=(1, 2))
    db = (gb * v).sum(dim=(1, 2))
    b1 = b[:, None, None]
    b2 = b1 * b1
    b3 = b2 * b1
    return (ha / b1
            - (ga * db[:, None, None] + gb * da[:, None, None] + a[:, None, None] * hb) / b2
            + 2.0 * (a * db)[:, None, None] * gb / b3)


class TorchCV:
    dimension = 1

    def evaluate_centroid(self, centroid):
        raise NotImplementedError

    def _evaluate_centroid_with_valid(self, centroid):
        value, gradient = self.evaluate_centroid(centroid)
        valid = torch.isfinite(value) & torch.isfinite(gradient).all(dim=(1, 2))
        return value, gradient, valid

    def _evaluate_value_centroid_with_valid(self, centroid):
        value, _, valid = self._evaluate_centroid_with_valid(centroid)
        return value, valid

    def evaluate_value_centroid(self, centroid):
        value, valid = self._evaluate_value_centroid_with_valid(centroid)
        return torch.where(valid, value, torch.full_like(value, float("nan")))

    def evaluate_tensor(self, q):
        if q.ndim != 4 or q.shape[-1] != 3:
            raise ValueError("Torch rate CV expects [B,P,N,3]")
        value, gradient = self.evaluate_centroid(q.mean(dim=1))
        jacobian = gradient[:, None, None].expand(-1, 1, q.shape[1], -1, -1) / q.shape[1]
        return value[:, None], jacobian


class TorchDistanceCV(TorchCV):
    def __init__(self, atoms):
        if len(atoms) != 2 or atoms[0] == atoms[1]:
            raise ValueError("distance CV needs two distinct atoms")
        self.atoms = tuple(int(x) for x in atoms)
        if any(a < 0 for a in self.atoms):
            raise ValueError("distance CV atom indices must be nonnegative")

    def _evaluate_centroid_with_valid(self, centroid):
        safe_radius, gradient, valid, _ = _distance_with_valid(centroid, *self.atoms)
        return safe_radius, gradient, valid

    def _evaluate_value_centroid_with_valid(self, centroid):
        delta = centroid[:, self.atoms[0]] - centroid[:, self.atoms[1]]
        radius = torch.linalg.vector_norm(delta, dim=-1)
        valid = torch.isfinite(radius) & (radius >= 1e-12)
        return torch.where(valid, radius, torch.ones_like(radius)), valid

    def evaluate_centroid(self, centroid):
        return _distance(centroid, *self.atoms)

    def _evaluate_centroid_metric_hvp_with_valid(self, centroid, masses):
        a, b = self.atoms
        safe_radius, gradient, valid, unit = _distance_with_valid(centroid, a, b)
        direction = gradient / masses[None, :, None]
        h = _norm_hvp(unit, safe_radius, direction[:, a] - direction[:, b])
        hvp = torch.zeros_like(centroid)
        hvp[:, a] = h
        hvp[:, b] = -h
        return safe_radius, gradient, hvp, valid


class TorchCartesianCV(TorchCV):
    def __init__(self, atom, axis=0):
        self.atom, self.axis = int(atom), int(axis)
        if self.axis not in (0, 1, 2) or self.atom < 0:
            raise ValueError("invalid Cartesian CV")

    def _evaluate_centroid_with_valid(self, centroid):
        value = centroid[:, self.atom, self.axis]
        gradient = torch.zeros_like(centroid)
        gradient[:, self.atom, self.axis] = 1.0
        return value, gradient, torch.isfinite(value)

    def _evaluate_value_centroid_with_valid(self, centroid):
        value = centroid[:, self.atom, self.axis]
        return value, torch.isfinite(value)

    def evaluate_centroid(self, centroid):
        value = centroid[:, self.atom, self.axis]
        gradient = torch.zeros_like(centroid)
        gradient[:, self.atom, self.axis] = 1.0
        return value, gradient

    def _evaluate_centroid_metric_hvp_with_valid(self, centroid, masses):
        value, gradient, valid = self._evaluate_centroid_with_valid(centroid)
        return value, gradient, torch.zeros_like(centroid), valid


class TorchBondDifferenceCV(TorchCV):
    """Device-resident bond difference ``|r_a - r_b| - |r_c - r_d|``."""

    def __init__(self, bonds):
        if len(bonds) != 2 or any(len(b) != 2 or b[0] == b[1] for b in bonds):
            raise ValueError("bond_difference CV needs two distinct atom pairs")
        self.bonds = tuple((int(b[0]), int(b[1])) for b in bonds)
        if any(a < 0 or b < 0 for a, b in self.bonds):
            raise ValueError("bond_difference CV atom indices must be nonnegative")

    def _evaluate_centroid_with_valid(self, centroid):
        r0, g0, v0, _ = _distance_with_valid(centroid, *self.bonds[0])
        r1, g1, v1, _ = _distance_with_valid(centroid, *self.bonds[1])
        return r0 - r1, g0 - g1, v0 & v1

    def _evaluate_value_centroid_with_valid(self, centroid):
        a0, b0 = self.bonds[0]
        a1, b1 = self.bonds[1]
        r0 = torch.linalg.vector_norm(centroid[:, a0] - centroid[:, b0], dim=-1)
        r1 = torch.linalg.vector_norm(centroid[:, a1] - centroid[:, b1], dim=-1)
        valid = (torch.isfinite(r0) & (r0 >= 1e-12)
                 & torch.isfinite(r1) & (r1 >= 1e-12))
        return torch.where(valid, r0 - r1, 0.0), valid

    def evaluate_centroid(self, centroid):
        value, gradient, valid = self._evaluate_centroid_with_valid(centroid)
        return (torch.where(valid, value, float("nan")),
                torch.where(valid[:, None, None], gradient, float("nan")))

    def _evaluate_centroid_metric_hvp_with_valid(self, centroid, masses):
        a0, b0 = self.bonds[0]
        a1, b1 = self.bonds[1]
        r0, g0, v0, u0 = _distance_with_valid(centroid, a0, b0)
        r1, g1, v1, u1 = _distance_with_valid(centroid, a1, b1)
        gradient = g0 - g1
        direction = gradient / masses[None, :, None]
        h0 = _norm_hvp(u0, r0, direction[:, a0] - direction[:, b0])
        h1 = _norm_hvp(u1, r1, direction[:, a1] - direction[:, b1])
        hvp = torch.zeros_like(centroid)
        hvp[:, a0] += h0
        hvp[:, b0] -= h0
        hvp[:, a1] -= h1
        hvp[:, b1] += h1
        return r0 - r1, gradient, hvp, v0 & v1


class TorchCOMDistanceCV(TorchCV):
    """Device-resident centre-of-mass separation ``||sum_i w_i r_i||``."""

    def __init__(self, weights):
        arr = np.asarray(weights, dtype=np.float64)
        if arr.ndim != 1 or not len(arr) or not np.isfinite(arr).all():
            raise ValueError("COM distance weights must be a finite 1-D array")
        self._weights_np = arr.copy()
        self._device_cache: dict[tuple[torch.device, torch.dtype], Tensor] = {}

    def _weights_tensor(self, q: Tensor) -> Tensor:
        if q.shape[1] != len(self._weights_np):
            raise ValueError(
                f"COMDistance atom count mismatch: got {q.shape[1]}, expected {len(self._weights_np)}"
            )
        key = (q.device, q.dtype)
        cached = self._device_cache.get(key)
        if cached is None:
            cached = torch.as_tensor(self._weights_np, dtype=q.dtype, device=q.device)
            self._device_cache[key] = cached
        return cached

    def _evaluate_centroid_with_valid(self, centroid):
        w = self._weights_tensor(centroid)
        com = (centroid * w[None, :, None]).sum(dim=1)
        radius = torch.linalg.vector_norm(com, dim=-1)
        valid = torch.isfinite(radius) & (radius >= 1e-12)
        safe_radius = torch.where(valid, radius, 1.0)
        unit = com / safe_radius[:, None]
        gradient = w[None, :, None] * unit[:, None, :]
        return safe_radius, gradient, valid

    def _evaluate_value_centroid_with_valid(self, centroid):
        w = self._weights_tensor(centroid)
        com = (centroid * w[None, :, None]).sum(dim=1)
        radius = torch.linalg.vector_norm(com, dim=-1)
        valid = torch.isfinite(radius) & (radius >= 1e-12)
        return torch.where(valid, radius, 1.0), valid

    def evaluate_centroid(self, centroid):
        value, gradient, valid = self._evaluate_centroid_with_valid(centroid)
        return (torch.where(valid, value, float("nan")),
                torch.where(valid[:, None, None], gradient, float("nan")))

    def _evaluate_centroid_metric_hvp_with_valid(self, centroid, masses):
        w = self._weights_tensor(centroid)
        com = (centroid * w[None, :, None]).sum(dim=1)
        radius = torch.linalg.vector_norm(com, dim=-1)
        valid = torch.isfinite(radius) & (radius >= 1e-12)
        safe_radius = torch.where(valid, radius, 1.0)
        unit = com / safe_radius[:, None]
        gradient = w[None, :, None] * unit[:, None, :]
        direction = gradient / masses[None, :, None]
        com_dir = (w[None, :, None] * direction).sum(dim=1)
        hvp = w[None, :, None] * _norm_hvp(unit, safe_radius, com_dir)[:, None, :]
        return safe_radius, gradient, hvp, valid


class TorchAffineCV(TorchCV):
    """Device-resident affine centroid coordinate ``sum(G * r) - origin``."""

    def __init__(self, gradient, origin=0.0):
        arr = np.asarray(gradient, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[-1] != 3 or not len(arr) or not np.isfinite(arr).all():
            raise ValueError("affine CV gradient must be a finite [N,3] array")
        self._gradient_np = arr.copy()
        self.origin = float(origin)
        if not math.isfinite(self.origin):
            raise ValueError("affine CV origin must be finite")
        self._device_cache: dict[tuple[torch.device, torch.dtype], Tensor] = {}

    def _gradient_tensor(self, q: Tensor) -> Tensor:
        if q.shape[1] != self._gradient_np.shape[0]:
            raise ValueError(
                f"Affine CV atom count mismatch: got {q.shape[1]}, expected {self._gradient_np.shape[0]}"
            )
        key = (q.device, q.dtype)
        cached = self._device_cache.get(key)
        if cached is None:
            cached = torch.as_tensor(self._gradient_np, dtype=q.dtype, device=q.device)
            self._device_cache[key] = cached
        return cached

    def _evaluate_centroid_with_valid(self, centroid):
        grad = self._gradient_tensor(centroid)
        value = (centroid * grad[None]).sum(dim=(1, 2)) - self.origin
        gradient = grad[None].expand(centroid.shape[0], -1, -1)
        return value, gradient, torch.isfinite(value)

    def _evaluate_value_centroid_with_valid(self, centroid):
        grad = self._gradient_tensor(centroid)
        value = (centroid * grad[None]).sum(dim=(1, 2)) - self.origin
        return value, torch.isfinite(value)

    def evaluate_centroid(self, centroid):
        value, gradient, valid = self._evaluate_centroid_with_valid(centroid)
        return (torch.where(valid, value, float("nan")),
                torch.where(valid[:, None, None], gradient, float("nan")))

    def _evaluate_centroid_metric_hvp_with_valid(self, centroid, masses):
        value, gradient, valid = self._evaluate_centroid_with_valid(centroid)
        return value, gradient, torch.zeros_like(centroid), valid


class TorchSurfaceHeightCV(TorchAffineCV):
    """Device-resident ``SurfaceHeight`` projection."""

    def __init__(self, cv_or_gradient, origin=0.0):
        if hasattr(cv_or_gradient, "_affine_gradient") and hasattr(cv_or_gradient, "origin"):
            super().__init__(cv_or_gradient._affine_gradient(), cv_or_gradient.origin)
        else:
            super().__init__(cv_or_gradient, origin)


class TorchRPMDrateCV(TorchCV):
    """Vectorized, zero-sync tensor implementation of ``RPMDrateCoordinate``."""

    def __init__(self, coordinate):
        self.rinf = float(coordinate.rinf)
        self.weights = None
        self.paths = tuple(coordinate.paths)
        self.reference_difference = tuple(float(x) for x in coordinate.reference_difference)
        self.regular_branch_only = bool(getattr(coordinate, "regular_branch_only", False))
        self._weights_np = np.asarray(coordinate.com.weights, dtype=np.float64)
        natoms = len(self._weights_np)
        n_paths = len(self.paths)
        n_bonds = len(self.reference_difference)
        form_a = np.empty((n_paths, n_bonds), dtype=np.int64)
        form_b = np.empty((n_paths, n_bonds), dtype=np.int64)
        break_a = np.empty((n_paths, n_bonds), dtype=np.int64)
        break_b = np.empty((n_paths, n_bonds), dtype=np.int64)
        form_coeff = np.zeros((n_paths, n_bonds, natoms), dtype=np.float64)
        break_coeff = np.zeros((n_paths, n_bonds, natoms), dtype=np.float64)
        for s_idx, (forming, breaking) in enumerate(self.paths):
            if len(forming) != n_bonds or len(breaking) != n_bonds:
                raise ValueError("RPMDrate equivalent paths must match reference bond count")
            for m_idx, (f_pair, b_pair) in enumerate(zip(forming, breaking)):
                fa, fb = int(f_pair[0]), int(f_pair[1])
                ba, bb = int(b_pair[0]), int(b_pair[1])
                form_a[s_idx, m_idx], form_b[s_idx, m_idx] = fa, fb
                break_a[s_idx, m_idx], break_b[s_idx, m_idx] = ba, bb
                form_coeff[s_idx, m_idx, fa] += 1.0
                form_coeff[s_idx, m_idx, fb] -= 1.0
                break_coeff[s_idx, m_idx, ba] += 1.0
                break_coeff[s_idx, m_idx, bb] -= 1.0
        self._single_bond = (n_paths == 1 and n_bonds == 1)
        self._fa0 = int(form_a[0, 0])
        self._fb0 = int(form_b[0, 0])
        self._ba0 = int(break_a[0, 0])
        self._bb0 = int(break_b[0, 0])
        self._ref0 = float(self.reference_difference[0])
        self._form_a_np = form_a
        self._form_b_np = form_b
        self._break_a_np = break_a
        self._break_b_np = break_b
        self._form_coeff_np = form_coeff
        self._break_coeff_np = break_coeff
        self._ref_diff_np = np.asarray(self.reference_difference, dtype=np.float64).reshape(1, 1, n_bonds)
        self._device_cache: dict[tuple[torch.device, torch.dtype], tuple] = {}

    def _device_tensors(self, q: Tensor):
        key = (q.device, q.dtype)
        cached = self._device_cache.get(key)
        if cached is None:
            weights = torch.as_tensor(self._weights_np, dtype=q.dtype, device=q.device)
            form_a = torch.as_tensor(self._form_a_np, dtype=torch.long, device=q.device)
            form_b = torch.as_tensor(self._form_b_np, dtype=torch.long, device=q.device)
            break_a = torch.as_tensor(self._break_a_np, dtype=torch.long, device=q.device)
            break_b = torch.as_tensor(self._break_b_np, dtype=torch.long, device=q.device)
            ref_diff = torch.as_tensor(self._ref_diff_np, dtype=q.dtype, device=q.device)
            form_coeff = torch.as_tensor(self._form_coeff_np, dtype=q.dtype, device=q.device)
            break_coeff = torch.as_tensor(self._break_coeff_np, dtype=q.dtype, device=q.device)
            cached = (weights, form_a, form_b, break_a, break_b, ref_diff, form_coeff, break_coeff)
            self._device_cache[key] = cached
            self.weights = weights
        return cached

    def _weights(self, q: Tensor) -> Tensor:
        return self._device_tensors(q)[0]

    def _surfaces_core(self, centroid: Tensor, *, need_gradients: bool = True,
                       check_branch: bool = True):
        weights, form_a, form_b, break_a, break_b, ref_diff, form_coeff, break_coeff = self._device_tensors(centroid)
        com = (centroid * weights[None, :, None]).sum(dim=1)
        radius = torch.linalg.vector_norm(com, dim=-1)
        valid_com = torch.isfinite(radius) & (radius >= 1e-12)
        safe_radius = torch.where(valid_com, radius, 1.0)
        s0 = self.rinf - radius

        if self._single_bond:
            df = centroid[:, self._fa0] - centroid[:, self._fb0]   # [B,3]
            rf = torch.linalg.vector_norm(df, dim=-1)              # [B]
            db = centroid[:, self._ba0] - centroid[:, self._bb0]   # [B,3]
            rb = torch.linalg.vector_norm(db, dim=-1)              # [B]
            valid_rf = torch.isfinite(rf) & (rf >= 1e-12)
            valid_rb = torch.isfinite(rb) & (rb >= 1e-12)
            valid_pairs = valid_rf & valid_rb
            s1 = self._ref0 - rf + rb
            b = s0 - s1
            if check_branch:
                if self.regular_branch_only:
                    valid_b = torch.isfinite(b) & (b > 1e-10)
                else:
                    valid_b = torch.isfinite(b) & (torch.abs(b) >= 1e-10)
                valid = valid_com & valid_pairs & valid_b
                safe_b = torch.where(valid_b, b, 1.0)
            else:
                valid = valid_com & valid_pairs & torch.isfinite(s0) & torch.isfinite(s1)
                safe_b = torch.ones_like(b)
            if not need_gradients:
                return s0, s1, safe_b, valid
            com_unit = com / safe_radius[:, None]
            gs0 = -weights[None, :, None] * com_unit[:, None, :]
            rf_win = torch.where(valid_rf, rf, 1.0)
            rb_win = torch.where(valid_rb, rb, 1.0)
            uf = df / rf_win[:, None]
            ub = db / rb_win[:, None]
            gf_coeff = form_coeff[0, 0][None, :, None]             # [1,N,1]
            gb_coeff = break_coeff[0, 0][None, :, None]            # [1,N,1]
            g1 = -gf_coeff * uf[:, None, :] + gb_coeff * ub[:, None, :]
            aux = (True, weights, com_unit, safe_radius,
                   self._fa0, self._fb0, self._ba0, self._bb0,
                   uf, rf_win, ub, rb_win, gf_coeff, gb_coeff)
            return s0, gs0, s1, g1, safe_b, valid, aux

        batch = centroid.shape[0]
        df = centroid[:, form_a] - centroid[:, form_b]       # [B,S,M,3]
        rf = torch.linalg.vector_norm(df, dim=-1)            # [B,S,M]
        db = centroid[:, break_a] - centroid[:, break_b]     # [B,S,M,3]
        rb = torch.linalg.vector_norm(db, dim=-1)            # [B,S,M]
        valid_rf = torch.isfinite(rf) & (rf >= 1e-12)
        valid_rb = torch.isfinite(rb) & (rb >= 1e-12)
        valid_pairs = valid_rf.all(dim=(1, 2)) & valid_rb.all(dim=(1, 2))

        values = ref_diff - rf + rb                          # [B,S,M]
        maxima = values.amax(dim=1)                          # [B,M]
        bond = maxima.argmin(dim=1)                          # [B]
        rows = torch.arange(batch, device=centroid.device)
        s1 = maxima[rows, bond]                              # [B]
        path = values[rows, :, bond].argmax(dim=1)           # [B]

        b = s0 - s1
        if check_branch:
            if self.regular_branch_only:
                valid_b = torch.isfinite(b) & (b > 1e-10)
            else:
                valid_b = torch.isfinite(b) & (torch.abs(b) >= 1e-10)
            valid = valid_com & valid_pairs & valid_b
            safe_b = torch.where(valid_b, b, 1.0)
        else:
            valid = valid_com & valid_pairs & torch.isfinite(s0) & torch.isfinite(s1)
            safe_b = torch.ones_like(b)

        if not need_gradients:
            return s0, s1, safe_b, valid

        com_unit = com / safe_radius[:, None]
        gs0 = -weights[None, :, None] * com_unit[:, None, :]

        fa = form_a[path, bond]
        fb = form_b[path, bond]
        ba = break_a[path, bond]
        bb = break_b[path, bond]
        safe_rf = torch.where(valid_rf, rf, 1.0)
        safe_rb = torch.where(valid_rb, rb, 1.0)
        rf_win = safe_rf[rows, path, bond]
        rb_win = safe_rb[rows, path, bond]
        uf = df[rows, path, bond] / rf_win[:, None]
        ub = db[rows, path, bond] / rb_win[:, None]

        gf_coeff = form_coeff[path, bond]                    # [B,N]
        gb_coeff = break_coeff[path, bond]                   # [B,N]
        g1 = (-gf_coeff[:, :, None] * uf[:, None, :]
              + gb_coeff[:, :, None] * ub[:, None, :])
        aux = (False, weights, com_unit, safe_radius, rows, fa, fb, ba, bb,
               uf, rf_win, ub, rb_win, gf_coeff, gb_coeff)
        return s0, gs0, s1, g1, safe_b, valid, aux

    @staticmethod
    def _surface_hvps(aux, direction: Tensor):
        if aux[0]:
            (_, weights, com_unit, safe_radius, fa0, fb0, ba0, bb0,
             uf, rf_win, ub, rb_win, gf_coeff, gb_coeff) = aux
            com_dir = (weights[None, :, None] * direction).sum(dim=1)
            h_s0 = -weights[None, :, None] * _norm_hvp(com_unit, safe_radius, com_dir)[:, None, :]
            vf = direction[:, fa0] - direction[:, fb0]
            vb = direction[:, ba0] - direction[:, bb0]
            h_s1 = (-gf_coeff * _norm_hvp(uf, rf_win, vf)[:, None, :]
                    + gb_coeff * _norm_hvp(ub, rb_win, vb)[:, None, :])
            return h_s0, h_s1
        (_, weights, com_unit, safe_radius, rows, fa, fb, ba, bb,
         uf, rf_win, ub, rb_win, gf_coeff, gb_coeff) = aux
        com_dir = (weights[None, :, None] * direction).sum(dim=1)
        h_s0 = -weights[None, :, None] * _norm_hvp(com_unit, safe_radius, com_dir)[:, None, :]
        vf = direction[rows, fa] - direction[rows, fb]
        vb = direction[rows, ba] - direction[rows, bb]
        h_s1 = (-gf_coeff[:, :, None] * _norm_hvp(uf, rf_win, vf)[:, None, :]
                + gb_coeff[:, :, None] * _norm_hvp(ub, rb_win, vb)[:, None, :])
        return h_s0, h_s1

    def evaluate_surfaces_centroid(self, centroid):
        s0, gs0, s1, g1, _, valid, _ = self._surfaces_core(centroid, need_gradients=True, check_branch=True)
        nan_s = torch.full_like(s0, float("nan"))
        nan_g = torch.full_like(gs0, float("nan"))
        mask_g = valid[:, None, None]
        return (torch.where(valid, s0, nan_s),
                torch.where(mask_g, gs0, nan_g),
                torch.where(valid, s1, nan_s),
                torch.where(mask_g, g1, nan_g))

    def _evaluate_centroid_with_valid(self, centroid):
        s0, gs0, s1, g1, safe_b, valid, _ = self._surfaces_core(centroid, need_gradients=True, check_branch=True)
        gb = gs0 - g1
        value = s0 / safe_b
        gradient = gs0 / safe_b[:, None, None] - s0[:, None, None] * gb / safe_b.square()[:, None, None]
        return value, gradient, valid

    def _evaluate_value_centroid_with_valid(self, centroid):
        s0, _, safe_b, valid = self._surfaces_core(centroid, need_gradients=False, check_branch=True)
        return s0 / safe_b, valid

    def evaluate_centroid(self, centroid):
        value, gradient, valid = self._evaluate_centroid_with_valid(centroid)
        nan_v = torch.full_like(value, float("nan"))
        nan_g = torch.full_like(gradient, float("nan"))
        return (torch.where(valid, value, nan_v),
                torch.where(valid[:, None, None], gradient, nan_g))

    def _evaluate_centroid_metric_hvp_with_valid(self, centroid, masses):
        s0, gs0, s1, g1, safe_b, valid, aux = self._surfaces_core(centroid, need_gradients=True, check_branch=True)
        gb = gs0 - g1
        value = s0 / safe_b
        gradient = gs0 / safe_b[:, None, None] - s0[:, None, None] * gb / safe_b.square()[:, None, None]
        direction = gradient / masses[None, :, None]
        h_s0, h_s1 = self._surface_hvps(aux, direction)
        hvp = _quotient_hvp(s0, gs0, h_s0, safe_b, gb, h_s0 - h_s1, direction)
        return value, gradient, hvp, valid


class TorchRateSurface(TorchCV):
    def __init__(self, surface):
        self.xi = float(surface.xi)
        self.coordinate = TorchRPMDrateCV(surface.coordinate)

    def _evaluate_centroid_with_valid(self, centroid):
        s0, g0, s1, g1, _, valid, _ = self.coordinate._surfaces_core(
            centroid, need_gradients=True, check_branch=False
        )
        return ((1.0 - self.xi) * s0 + self.xi * s1,
                (1.0 - self.xi) * g0 + self.xi * g1,
                valid)

    def _evaluate_value_centroid_with_valid(self, centroid):
        s0, s1, _, valid = self.coordinate._surfaces_core(
            centroid, need_gradients=False, check_branch=False
        )
        return (1.0 - self.xi) * s0 + self.xi * s1, valid

    def evaluate_centroid(self, centroid):
        value, gradient, valid = self._evaluate_centroid_with_valid(centroid)
        nan_v = torch.full_like(value, float("nan"))
        nan_g = torch.full_like(gradient, float("nan"))
        return (torch.where(valid, value, nan_v),
                torch.where(valid[:, None, None], gradient, nan_g))

    def _evaluate_centroid_metric_hvp_with_valid(self, centroid, masses):
        s0, g0, s1, g1, _, valid, aux = self.coordinate._surfaces_core(
            centroid, need_gradients=True, check_branch=False
        )
        value = (1.0 - self.xi) * s0 + self.xi * s1
        gradient = (1.0 - self.xi) * g0 + self.xi * g1
        direction = gradient / masses[None, :, None]
        h_s0, h_s1 = self.coordinate._surface_hvps(aux, direction)
        hvp = (1.0 - self.xi) * h_s0 + self.xi * h_s1
        return value, gradient, hvp, valid


class TorchCVStack(TorchCV):
    def __init__(self, cvs):
        self.cvs = tuple(cvs)
        if not self.cvs:
            raise ValueError("Torch CV stack cannot be empty")
        self.dimension = len(self.cvs)

    def _evaluate_centroid_with_valid(self, centroid):
        if len(self.cvs) == 1:
            value, gradient, valid = self.cvs[0]._evaluate_centroid_with_valid(centroid)
            return value[:, None], gradient[:, None], valid
        results = [cv._evaluate_centroid_with_valid(centroid) for cv in self.cvs]
        values = torch.stack([r[0] for r in results], dim=1)
        gradients = torch.stack([r[1] for r in results], dim=1)
        valid = results[0][2]
        for r in results[1:]:
            valid = valid & r[2]
        return values, gradients, valid

    def _evaluate_value_centroid_with_valid(self, centroid):
        if len(self.cvs) == 1:
            value, valid = self.cvs[0]._evaluate_value_centroid_with_valid(centroid)
            return value[:, None], valid
        results = [cv._evaluate_value_centroid_with_valid(centroid) for cv in self.cvs]
        values = torch.stack([r[0] for r in results], dim=1)
        valid = results[0][1]
        for r in results[1:]:
            valid = valid & r[1]
        return values, valid

    def evaluate_centroid(self, centroid):
        values, gradients, valid = self._evaluate_centroid_with_valid(centroid)
        nan_v = torch.full_like(values, float("nan"))
        nan_g = torch.full_like(gradients, float("nan"))
        return (torch.where(valid[:, None], values, nan_v),
                torch.where(valid[:, None, None, None], gradients, nan_g))

    def evaluate_tensor(self, q):
        values, gradient = self.evaluate_centroid(q.mean(dim=1))
        jacobian = gradient[:, :, None].expand(-1, -1, q.shape[1], -1, -1) / q.shape[1]
        return values, jacobian


def torch_cv_from_cpu(cv):
    """Convert a checked built-in PyRPMD CV into its tensor counterpart."""
    from .cv import (
        BondDifference, COMDistance, Cartesian, CVStack, Distance,
        RPMDrateCoordinate, RateSurface, SurfaceHeight, SurfaceLateral,
    )
    from .workflows.surface import SurfaceCoordinate, _AffineSurface

    if type(cv) is CVStack:
        return TorchCVStack([torch_cv_from_cpu(component) for component in cv.cvs])
    if getattr(cv, "estimator", "centroid") != "centroid":
        raise ValueError(
            f"GPU rate path supports only estimator='centroid' CVs, got {getattr(cv, 'estimator', None)!r}"
        )
    if type(cv) is RateSurface:
        return TorchRateSurface(cv)
    if type(cv) in (_AffineSurface, SurfaceCoordinate):
        return TorchAffineCV(cv.gradient, -cv.offset)
    if type(cv) is RPMDrateCoordinate:
        return TorchRPMDrateCV(cv)
    if type(cv) is Distance:
        return TorchDistanceCV(cv.atoms)
    if type(cv) is BondDifference:
        return TorchBondDifferenceCV(cv.bonds)
    if type(cv) is COMDistance:
        return TorchCOMDistanceCV(cv.weights)
    if type(cv) is SurfaceHeight:
        return TorchSurfaceHeightCV(cv)
    if type(cv) is SurfaceLateral:
        return TorchAffineCV(cv._affine_gradient(), cv.origin)
    if type(cv) is Cartesian:
        return TorchCartesianCV(cv.atom, cv.axis)
    raise ValueError(f"GPU rate path does not support CV type {type(cv).__name__}")


def _displacement(value, center, periods):
    delta = value - center
    for i, period in enumerate(periods):
        if period is not None:
            delta[:, i] = torch.remainder(delta[:, i] + period / 2, period) - period / 2
    return delta


class TorchUmbrellaBias:
    def __init__(self, cv, center, stiffness, periods=()):
        self.cv = cv
        center_arr = np.asarray(center, dtype=np.float64)
        if center_arr.ndim not in (1, 2):
            raise ValueError("GPU umbrella center must have shape [D] or [B,D]")
        dim = center_arr.shape[-1]
        matrix = np.asarray(stiffness, dtype=np.float64)
        if center_arr.ndim == 1:
            if matrix.ndim == 0:
                matrix = np.eye(dim) * matrix
            elif matrix.ndim == 1:
                matrix = np.diag(matrix)
            if matrix.shape != (dim, dim):
                raise ValueError("GPU umbrella stiffness has the wrong dimension")
            if not np.allclose(matrix, matrix.T) or np.linalg.eigvalsh(matrix).min() <= 0:
                raise ValueError("GPU umbrella stiffness must be positive definite")
        else:
            batch = center_arr.shape[0]
            if matrix.ndim == 0:
                matrix = np.broadcast_to(np.eye(dim) * matrix, (batch, dim, dim)).copy()
            elif matrix.ndim == 1 and matrix.shape == (dim,):
                matrix = np.broadcast_to(np.diag(matrix), (batch, dim, dim)).copy()
            elif matrix.ndim == 2 and matrix.shape == (dim, dim):
                matrix = np.broadcast_to(matrix, (batch, dim, dim)).copy()
            elif matrix.ndim == 2 and matrix.shape == (batch, dim):
                out = np.zeros((batch, dim, dim), dtype=np.float64)
                idx = np.arange(dim)
                out[:, idx, idx] = matrix
                matrix = out
            if matrix.shape != (batch, dim, dim):
                raise ValueError("GPU umbrella stiffness has the wrong dimension")
            for k_mat in matrix:
                if not np.allclose(k_mat, k_mat.T) or np.linalg.eigvalsh(k_mat).min() <= 0:
                    raise ValueError("GPU umbrella stiffness must be positive definite")
        self.center_np = center_arr
        self.stiffness_np = matrix
        self.periods = tuple(periods)
        self._center = self._matrix = None

    def _params(self, q: Tensor):
        if (self._center is None or self._center.device != q.device
                or self._center.dtype != q.dtype):
            self._center = torch.as_tensor(self.center_np, dtype=q.dtype, device=q.device)
            self._matrix = torch.as_tensor(self.stiffness_np, dtype=q.dtype, device=q.device)
        return self._center, self._matrix

    def _centroid_energy_force(self, values: Tensor, centroid_grad: Tensor,
                               valid: Tensor | None = None):
        center, matrix = self._params(values)
        delta = _displacement(values, center, self.periods)
        if matrix.ndim == 2:
            kd = delta @ matrix.T
        else:
            kd = torch.einsum("bij,bj->bi", matrix, delta)
        physical = 0.5 * (kd * delta).sum(dim=1)
        # Centroid Jacobian is centroid_grad / beads; force = -beads * kd @ (centroid_grad / beads)
        force_centroid = -torch.einsum("bd,bdna->bna", kd, centroid_grad)
        if valid is not None:
            physical = torch.where(valid, physical, torch.full_like(physical, float("nan")))
            force_centroid = torch.where(valid[:, None, None], force_centroid,
                                         torch.full_like(force_centroid, float("nan")))
        return physical, force_centroid

    def _from_centroid_values(self, values: Tensor, centroid_grad: Tensor,
                              beads: int, valid: Tensor | None = None) -> TensorPESResult:
        physical, force_centroid = self._centroid_energy_force(values, centroid_grad, valid)
        return TensorPESResult(
            physical[:, None].expand(-1, beads),
            force_centroid[:, None].expand(-1, beads, -1, -1),
        )

    def evaluate_tensor(self, q):
        if hasattr(self.cv, "_evaluate_centroid_with_valid"):
            values, centroid_grad, valid = self.cv._evaluate_centroid_with_valid(q.mean(dim=1))
            if values.ndim == 1:
                values = values[:, None]
                centroid_grad = centroid_grad[:, None]
            return self._from_centroid_values(values, centroid_grad, q.shape[1], valid)
        values, jacobian = self.cv.evaluate_tensor(q)
        center, matrix = self._params(values)
        delta = _displacement(values, center, self.periods)
        kd = delta @ matrix.T if matrix.ndim == 2 else torch.einsum("bij,bj->bi", matrix, delta)
        physical = 0.5 * (kd * delta).sum(dim=1)
        beads = q.shape[1]
        force = -beads * torch.einsum("bd,bdpna->bpna", kd, jacobian)
        return TensorPESResult(physical[:, None].expand(-1, beads), force)


class TorchFluxMetricBias:
    def __init__(self, cv, masses, beta):
        self.cv = cv
        self.masses_np = np.asarray(masses, dtype=np.float64)
        self.beta = float(beta)
        self._masses = None

    def _masses_tensor(self, q: Tensor) -> Tensor:
        if (self._masses is None or self._masses.device != q.device
                or self._masses.dtype != q.dtype):
            self._masses = torch.as_tensor(self.masses_np, dtype=q.dtype, device=q.device)
        return self._masses

    def _centroid_energy_force(self, gradient: Tensor, hvp: Tensor, masses: Tensor,
                               cv_valid: Tensor):
        metric = (gradient.square() / masses[None, :, None]).sum(dim=(1, 2))
        valid = cv_valid & torch.isfinite(metric) & (metric > 1e-30)
        safe_metric = torch.where(valid, metric, torch.ones_like(metric))
        fs = torch.sqrt(safe_metric / (2.0 * math.pi * self.beta))
        physical = torch.where(valid, -torch.log(fs) / self.beta,
                               torch.full_like(metric, float("nan")))
        force = torch.where(valid[:, None, None],
                            hvp / (self.beta * safe_metric)[:, None, None],
                            torch.full_like(hvp, float("nan")))
        return physical, force

    def _from_metric_hvp(self, gradient: Tensor, hvp: Tensor, masses: Tensor,
                         cv_valid: Tensor, beads: int) -> TensorPESResult:
        physical, force = self._centroid_energy_force(gradient, hvp, masses, cv_valid)
        return TensorPESResult(
            physical[:, None].expand(-1, beads),
            force[:, None].expand(-1, beads, -1, -1),
        )

    def evaluate_tensor(self, q):
        masses = self._masses_tensor(q)
        beads = q.shape[1]
        centroid = q.mean(dim=1)
        analytic = getattr(self.cv, "_evaluate_centroid_metric_hvp_with_valid", None)
        if callable(analytic):
            _, gradient, hvp, cv_valid = analytic(centroid, masses)
            return self._from_metric_hvp(gradient, hvp, masses, cv_valid, beads)

        # Fallback for custom differentiable TorchCV subclasses: local autograd
        # with zero per-step host syncs.
        with torch.enable_grad():
            c_leaf = centroid.detach().requires_grad_(True)
            _, gradient, cv_valid = self.cv._evaluate_centroid_with_valid(c_leaf)
            metric = (gradient.square() / masses[None, :, None]).sum(dim=(1, 2))
            valid = cv_valid & torch.isfinite(metric) & (metric > 1e-30)
            safe_metric = torch.where(valid, metric, torch.ones_like(metric))
            if safe_metric.requires_grad:
                grad_out = torch.autograd.grad(
                    safe_metric.sum(), c_leaf, create_graph=False, allow_unused=True
                )[0]
                hvp = torch.zeros_like(c_leaf) if grad_out is None else grad_out / 2.0
            else:
                hvp = torch.zeros_like(c_leaf)
            fs = torch.sqrt(safe_metric / (2.0 * math.pi * self.beta))
            physical = torch.where(valid, -torch.log(fs) / self.beta,
                                   torch.full_like(metric, float("nan")))
            force = torch.where(valid[:, None, None],
                                hvp / (self.beta * safe_metric)[:, None, None],
                                torch.full_like(hvp, float("nan")))
            return TensorPESResult(
                physical.detach()[:, None].expand(-1, beads),
                force.detach()[:, None].expand(-1, beads, -1, -1),
            )


class TorchBiasStack:
    def __init__(self, biases):
        self.biases = tuple(biases)
        self._fused_umbrella_flux = self._detect_fused_pair()

    def _detect_fused_pair(self):
        if len(self.biases) != 2:
            return None
        first, second = self.biases
        if not (isinstance(first, TorchUmbrellaBias) and isinstance(second, TorchFluxMetricBias)):
            return None
        if not callable(getattr(second.cv, "_evaluate_centroid_metric_hvp_with_valid", None)):
            return None
        u_cv = first.cv
        if u_cv is second.cv:
            return first, second
        if isinstance(u_cv, TorchCVStack) and len(u_cv.cvs) == 1 and u_cv.cvs[0] is second.cv:
            return first, second
        return None

    def evaluate_tensor(self, q):
        if self._fused_umbrella_flux is not None:
            umbrella, flux = self._fused_umbrella_flux
            masses = flux._masses_tensor(q)
            beads = q.shape[1]
            value, gradient, hvp, cv_valid = flux.cv._evaluate_centroid_metric_hvp_with_valid(
                q.mean(dim=1), masses
            )
            u_e, u_f = umbrella._centroid_energy_force(
                value[:, None], gradient[:, None], cv_valid
            )
            f_e, f_f = flux._centroid_energy_force(gradient, hvp, masses, cv_valid)
            total_e = (u_e + f_e)[:, None].expand(-1, beads)
            total_f = (u_f + f_f)[:, None].expand(-1, beads, -1, -1)
            return TensorPESResult(total_e, total_f)

        energy = torch.zeros(q.shape[:2], dtype=q.dtype, device=q.device)
        force = torch.zeros_like(q)
        for bias in self.biases:
            result = bias.evaluate_tensor(q)
            energy.add_(result.energy)
            force.add_(result.forces)
        return TensorPESResult(energy, force)


__all__ = [
    "TorchCVStack", "TorchDistanceCV", "TorchCartesianCV",
    "TorchBondDifferenceCV", "TorchCOMDistanceCV", "TorchAffineCV", "TorchSurfaceHeightCV",
    "TorchRPMDrateCV", "TorchRateSurface", "TorchUmbrellaBias",
    "TorchFluxMetricBias", "TorchBiasStack", "torch_cv_from_cpu",
]
