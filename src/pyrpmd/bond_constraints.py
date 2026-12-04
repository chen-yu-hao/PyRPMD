"""Per-bead, mass-weighted SHAKE/RATTLE for fixed pair distances.

Distances and coordinates are in bohr, masses in electron masses, and momenta
in atomic units. These constraints define a constrained Cartesian ring
Hamiltonian; they do not supply a rigid-rotor path integral or a Fixman term.
"""

from __future__ import annotations

from collections.abc import Mapping
import numbers

import numpy as np

from .geometry import FixedCellGeometry
from .units import parse_quantity


class ConstraintError(ValueError):
    """A constrained state or a SHAKE/RATTLE solve is invalid."""


def normalize_bond_constraints(value, natoms):
    """Return sorted ``(i, j, length_bohr)`` triples with unique atom pairs.

    Input mappings contain exactly ``atoms=[i,j]`` and ``length``. Numeric
    lengths are atomic units; explicit strings such as ``'0.96 angstrom'``
    are accepted. The Python API also accepts triples in atomic units.
    """
    if isinstance(value, (str, bytes, Mapping)) or value is None:
        raise ValueError("bond_constraints must be a sequence of pair-distance constraints")
    result, seen = [], set()
    for item in value:
        if isinstance(item, Mapping):
            if set(item) != {"atoms", "length"}:
                raise ValueError("a bond constraint requires exactly atoms and length")
            atoms, length = item["atoms"], item["length"]
        else:
            if not isinstance(item, (tuple, list, np.ndarray)) or len(item) != 3:
                raise ValueError("a bond constraint must be an atoms/length mapping or (i,j,length)")
            atoms, length = item[:2], item[2]
        if (not isinstance(atoms, (tuple, list, np.ndarray)) or len(atoms) != 2
                or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, numbers.Integral)
                       or not 0 <= i < natoms for i in atoms) or atoms[0] == atoms[1]):
            raise ValueError("bond constraint atoms must be two distinct in-range integer indices")
        pair = tuple(sorted(int(i) for i in atoms))
        if pair in seen:
            raise ValueError("duplicate bond constraint atom pair")
        if isinstance(length, (bool, np.bool_)):
            raise ValueError("bond constraint length must be positive and finite")
        length = parse_quantity(length, "length")
        if not np.isfinite(length) or length <= 0:
            raise ValueError("bond constraint length must be positive and finite")
        seen.add(pair)
        result.append((*pair, float(length)))
    return tuple(sorted(result))


class BondConstraints:
    """SHAKE position and RATTLE momentum projections on every bead.

    ``tolerance`` bounds relative bond-length error and the fractional bond
    extension rate in inverse atomic time. Every solve is bounded. Callers
    use working copies and commit only after all constraints and PES calls
    succeed. Periodic bonds use one fixed nearest image during each drift.
    """

    def __init__(self, masses, bonds, *, cell=None, pbc=None, tolerance=1e-12,
                 max_iterations=1000):
        raw = np.asarray(masses)
        if raw.ndim != 1 or raw.dtype.kind not in "iuf" or not np.isfinite(raw).all() or np.any(raw <= 0):
            raise ValueError("constraint masses must be finite and positive")
        self.masses = np.array(raw, dtype=float, copy=True)
        self.masses.flags.writeable = False
        self.bonds = normalize_bond_constraints(bonds, len(raw))
        self.geometry = FixedCellGeometry(cell, pbc)
        if (isinstance(tolerance, (bool, np.bool_)) or not isinstance(tolerance, numbers.Real)
                or not np.isfinite(tolerance) or not 0 < tolerance < 1e-2):
            raise ValueError("constraint tolerance must be finite and in (0, 0.01)")
        if (isinstance(max_iterations, (bool, np.bool_))
                or not isinstance(max_iterations, numbers.Integral) or max_iterations < 1):
            raise ValueError("constraint max_iterations must be a positive integer")
        self.tolerance = float(tolerance)
        self.max_iterations = int(max_iterations)
        if self.geometry.pbc.any():
            heights = 1.0 / np.linalg.norm(np.linalg.inv(self.geometry.cell), axis=0)
            limit = 0.5 * heights[self.geometry.pbc].min()
            if any(length >= limit for _, _, length in self.bonds):
                raise ValueError("bond constraints must be shorter than half the periodic cell height")
        self._inv_masses = 1.0 / self.masses
        self._i = np.array([b[0] for b in self.bonds], dtype=np.intp)
        self._j = np.array([b[1] for b in self.bonds], dtype=np.intp)
        self._lengths = np.array([b[2] for b in self.bonds], dtype=np.float64)
        self._lengths_sq = self._lengths * self._lengths
        self._inv_mi = self._inv_masses[self._i] if len(self._i) else np.empty(0)
        self._inv_mj = self._inv_masses[self._j] if len(self._j) else np.empty(0)
        self._inv_m_sum = self._inv_mi + self._inv_mj
        self._small_groups, self._large_colors = self._build_solver_plan()

    def _build_solver_plan(self):
        """Partition constraints into connected components for batched matrix solves."""
        nb = len(self.bonds)
        if nb == 0:
            return (), ()
        # Union-Find over bond indices sharing atoms.
        parent = list(range(nb))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        atom_owner = {}
        for idx, (i, j, _) in enumerate(self.bonds):
            for atom in (i, j):
                if atom in atom_owner:
                    ra, rb = find(atom_owner[atom]), find(idx)
                    if ra != rb:
                        parent[rb] = ra
                else:
                    atom_owner[atom] = idx

        comp_map = {}
        for idx in range(nb):
            comp_map.setdefault(find(idx), []).append(idx)

        small_by_k = {}
        large_bonds = []
        for bond_ids in comp_map.values():
            k = len(bond_ids)
            if k <= 6:
                small_by_k.setdefault(k, []).append(bond_ids)
            else:
                large_bonds.extend(bond_ids)

        small_groups = []
        for k, comps in sorted(small_by_k.items()):
            m = len(comps)
            bidx = np.array(comps, dtype=np.intp)  # [M, K]
            ai = self._i[bidx]                     # [M, K]
            aj = self._j[bidx]                     # [M, K]
            d = self._lengths[bidx]                # [M, K]
            d2 = self._lengths_sq[bidx]            # [M, K]
            inv_mi = self._inv_masses[ai]          # [M, K]
            inv_mj = self._inv_masses[aj]          # [M, K]
            # Coupling matrix C[m, a, b] = delta(ia,ib)/mia - delta(ia,jb)/mia - delta(ja,ib)/mja + delta(ja,jb)/mja
            C = np.zeros((m, k, k), dtype=np.float64)
            for a in range(k):
                ia, ja = ai[:, a], aj[:, a]
                ima, jma = inv_mi[:, a], inv_mj[:, a]
                for b in range(k):
                    ib, jb = ai[:, b], aj[:, b]
                    C[:, a, b] = (
                        np.where(ia == ib, ima, 0.0)
                        - np.where(ia == jb, ima, 0.0)
                        - np.where(ja == ib, jma, 0.0)
                        + np.where(ja == jb, jma, 0.0)
                    )
            small_groups.append({
                "k": k, "bidx": bidx, "ai": ai, "aj": aj,
                "d": d, "d2": d2, "inv_mi": inv_mi, "inv_mj": inv_mj, "C": C,
            })

        # Edge-color large components so every color class updates disjoint atoms simultaneously.
        large_colors = []
        if large_bonds:
            color_lists = []
            color_atoms = []
            for idx in large_bonds:
                i, j = int(self._i[idx]), int(self._j[idx])
                placed = False
                for c_bonds, c_used in zip(color_lists, color_atoms):
                    if i not in c_used and j not in c_used:
                        c_bonds.append(idx)
                        c_used.add(i)
                        c_used.add(j)
                        placed = True
                        break
                if not placed:
                    color_lists.append([idx])
                    color_atoms.append({i, j})
            for c_bonds in color_lists:
                arr = np.array(c_bonds, dtype=np.intp)
                large_colors.append({
                    "bidx": arr,
                    "ai": self._i[arr], "aj": self._j[arr],
                    "d": self._lengths[arr], "d2": self._lengths_sq[arr],
                    "inv_mi": self._inv_masses[self._i[arr]],
                    "inv_mj": self._inv_masses[self._j[arr]],
                    "inv_sum": self._inv_m_sum[arr],
                })
        return tuple(small_groups), tuple(large_colors)

    def _check_arrays(self, q, p=None):
        arrays = (q,) if p is None else (q, p)
        for array in arrays:
            if (not isinstance(array, np.ndarray) or array.dtype != np.float64
                    or array.ndim != 3 or array.shape[1:] != (len(self.masses), 3)
                    or array.shape[0] < 1 or not np.isfinite(array).all()):
                raise ConstraintError("constraints require finite float64 arrays [P,N,3]")
        if p is not None and (p.shape != q.shape or np.shares_memory(q, p)):
            raise ConstraintError("constraint positions and momenta must be separate equal-shaped arrays")

    def residuals(self, q, p=None):
        self._check_arrays(q, p)
        if not len(self.bonds):
            return 0.0, 0.0
        r = self.geometry.minimum_image(q[:, self._i] - q[:, self._j])
        r_norm = np.sqrt(np.sum(r * r, axis=-1))
        position = float(np.max(np.abs(r_norm / self._lengths[None, :] - 1.0)))
        velocity = 0.0
        if p is not None:
            v = p[:, self._i] * self._inv_mi[None, :, None] - p[:, self._j] * self._inv_mj[None, :, None]
            velocity = float(np.max(np.abs(np.sum(r * v, axis=-1)) / self._lengths_sq[None, :]))
        return position, velocity

    def check(self, q, p=None):
        position, velocity = self.residuals(q, p)
        # A small roundoff allowance avoids rejecting a just-converged solve.
        if position > self.tolerance * 1.05 or velocity > self.tolerance * 1.05:
            raise ConstraintError("state violates bond constraints; initialize positions/momenta explicitly")

    def _gs_positions_color(self, q, momenta, dt, bidx, ai, aj, d, d2, inv_mi, inv_mj, inv_sum,
                            ref_all, img_all, use_ref):
        r = q[:, ai] - q[:, aj] - img_all[:, bidx]
        sq = np.sum(r * r, axis=-1)
        err = np.abs(np.sqrt(np.maximum(sq, 0.0)) / d[None, :] - 1.0)
        active = ~(err <= self.tolerance) | ~np.isfinite(sq)
        if not active.any():
            return False
        direction = ref_all[:, bidx] if use_ref else r
        dot = np.sum(r * direction, axis=-1)
        thresh = 1e-14 * np.broadcast_to(d2[None, :], dot.shape)
        if np.any(~(dot[active] > thresh[active])):
            raise ConstraintError("SHAKE bond turned through 90 degrees; reduce the timestep")
        scale = np.where(active, -(sq - d2[None, :]) / (2.0 * inv_sum[None, :] * np.where(active, dot, 1.0)), 0.0)
        if not np.isfinite(scale).all():
            raise ConstraintError("nonfinite SHAKE position update")
        imp = scale[..., None] * direction
        q[:, ai] += imp * inv_mi[None, :, None]
        q[:, aj] -= imp * inv_mj[None, :, None]
        if momenta is not None:
            inv_dt = 1.0 / dt
            momenta[:, ai] += imp * inv_dt
            momenta[:, aj] -= imp * inv_dt
        return True

    def project_positions(self, q, *, previous=None, momenta=None, dt=None):
        """Solve distances; old gradients give the SHAKE impulse during drift.

        With ``previous=None`` this explicitly prepares an initial geometry.
        During integration the position impulse also corrects momenta by
        ``mass * displacement / dt``; omitting that impulse is not RATTLE.
        """
        self._check_arrays(q, momenta)
        if previous is not None:
            self._check_arrays(previous)
            if previous.shape != q.shape or momenta is None or not np.isfinite(dt) or dt == 0:
                raise ConstraintError("SHAKE drift needs previous positions, momenta and nonzero finite dt")
        elif momenta is not None:
            raise ConstraintError("initial position projection does not accept a drift momentum")
        if not len(self.bonds):
            return
        old = q if previous is None else previous
        raw_old = old[:, self._i] - old[:, self._j]
        ref_all = self.geometry.minimum_image(raw_old)
        if np.any(np.sum(ref_all * ref_all, axis=-1) <= (1e-14 * self._lengths[None, :]) ** 2):
            raise ConstraintError("coincident constrained atoms have no defined bond direction")
        img_all = raw_old - ref_all
        use_ref = previous is not None
        inv_dt = (1.0 / dt) if momenta is not None else 0.0
        tol = self.tolerance

        for _ in range(self.max_iterations):
            any_active = False
            for grp in self._small_groups:
                k = grp["k"]
                bidx = grp["bidx"]
                ai, aj = grp["ai"], grp["aj"]
                d, d2 = grp["d"], grp["d2"]
                r = q[:, ai] - q[:, aj] - img_all[:, bidx]  # [P, M, K, 3]
                sq = np.sum(r * r, axis=-1)                 # [P, M, K]
                err = np.abs(np.sqrt(np.maximum(sq, 0.0)) / d[None, :, :] - 1.0)
                active_bond = ~(err <= tol) | ~np.isfinite(sq)
                if not active_bond.any():
                    continue
                any_active = True
                direction = ref_all[:, bidx] if use_ref else r
                if k == 1:
                    # Exact closed-form dimer step (no linear-solve overhead).
                    dot = np.sum(r * direction, axis=-1)
                    thresh = 1e-14 * np.broadcast_to(d2[None, :, :], dot.shape)
                    if np.any(~(dot[active_bond] > thresh[active_bond])):
                        raise ConstraintError("SHAKE bond turned through 90 degrees; reduce the timestep")
                    inv_sum = grp["C"][None, :, 0, 0]
                    scale = np.where(
                        active_bond,
                        -0.5 * (sq - d2[None, :, :]) / (inv_sum[:, :, None] * np.where(active_bond, dot, 1.0)),
                        0.0,
                    )
                    if not np.isfinite(scale).all():
                        raise ConstraintError("nonfinite SHAKE position update")
                    imp = scale[:, :, 0, None] * direction[:, :, 0, :]
                    i0, j0 = ai[:, 0], aj[:, 0]
                    q[:, i0] += imp * grp["inv_mi"][None, :, 0, None]
                    q[:, j0] -= imp * grp["inv_mj"][None, :, 0, None]
                    if momenta is not None:
                        momenta[:, i0] += imp * inv_dt
                        momenta[:, j0] -= imp * inv_dt
                    continue
                dot_diag = np.sum(r * direction, axis=-1)
                thresh_diag = 1e-14 * np.broadcast_to(d2[None, :, :], dot_diag.shape)
                if np.any(~(dot_diag[active_bond] > thresh_diag[active_bond])):
                    raise ConstraintError("SHAKE bond turned through 90 degrees; reduce the timestep")
                active_comp = np.any(active_bond, axis=-1)  # [P, M]
                r_act = r[active_comp]                      # [A, K, 3]
                dir_act = direction[active_comp]            # [A, K, 3]
                _, m_idx = np.nonzero(active_comp)
                J = grp["C"][m_idx] * (r_act @ np.swapaxes(dir_act, -1, -2))  # [A, K, K]
                rhs = -0.5 * (sq[active_comp] - d2[m_idx])                    # [A, K]
                solved = True
                try:
                    lam_act = np.linalg.solve(J, rhs[..., None])[..., 0]
                except np.linalg.LinAlgError:
                    solved = False
                if not solved or not np.isfinite(lam_act).all():
                    # Singular/ill-conditioned molecular Jacobian: fall back to single-bond Gauss-Seidel sweep.
                    for slot in range(k):
                        sb = bidx[:, slot]
                        self._gs_positions_color(
                            q, momenta, dt, sb, ai[:, slot], aj[:, slot],
                            d[:, slot], d2[:, slot], grp["inv_mi"][:, slot], grp["inv_mj"][:, slot],
                            grp["inv_mi"][:, slot] + grp["inv_mj"][:, slot], ref_all, img_all, use_ref,
                        )
                    continue
                lam = np.zeros((*active_comp.shape, k), dtype=np.float64)
                lam[active_comp] = lam_act
                for slot in range(k):
                    imp = lam[:, :, slot, None] * direction[:, :, slot, :]
                    i_s, j_s = ai[:, slot], aj[:, slot]
                    q[:, i_s] += imp * grp["inv_mi"][None, :, slot, None]
                    q[:, j_s] -= imp * grp["inv_mj"][None, :, slot, None]
                    if momenta is not None:
                        momenta[:, i_s] += imp * inv_dt
                        momenta[:, j_s] -= imp * inv_dt

            for col in self._large_colors:
                changed = self._gs_positions_color(
                    q, momenta, dt, col["bidx"], col["ai"], col["aj"],
                    col["d"], col["d2"], col["inv_mi"], col["inv_mj"], col["inv_sum"],
                    ref_all, img_all, use_ref,
                )
                any_active = any_active or changed

            if not any_active:
                if not np.isfinite(q).all() or (momenta is not None and not np.isfinite(momenta).all()):
                    raise ConstraintError("nonfinite SHAKE bond state")
                return
            r_check = q[:, self._i] - q[:, self._j] - img_all
            sq_check = np.sum(r_check * r_check, axis=-1)
            if (np.isfinite(sq_check).all()
                    and float(np.max(np.abs(np.sqrt(sq_check) / self._lengths[None, :] - 1.0))) <= tol):
                return
        raise ConstraintError("SHAKE bond positions did not converge within max_iterations")

    def project_momenta(self, q, p):
        """Condition a Maxwell draw or final kick onto the mass-metric tangent."""
        self._check_arrays(q, p)
        if not len(self.bonds):
            return
        r_all = self.geometry.minimum_image(q[:, self._i] - q[:, self._j])
        r_sq_all = np.sum(r_all * r_all, axis=-1)
        if np.any(~(r_sq_all > 1e-28 * self._lengths_sq[None, :])):
            raise ConstraintError("coincident constrained atoms have no defined tangent")
        tol = self.tolerance

        for _ in range(self.max_iterations):
            any_active = False
            for grp in self._small_groups:
                k = grp["k"]
                bidx = grp["bidx"]
                ai, aj = grp["ai"], grp["aj"]
                d2 = grp["d2"]
                r = r_all[:, bidx]  # [P, M, K, 3]
                v = p[:, ai] * grp["inv_mi"][None, :, :, None] - p[:, aj] * grp["inv_mj"][None, :, :, None]
                dot = np.sum(r * v, axis=-1)  # [P, M, K]
                active_bond = ~(np.abs(dot) / d2[None, :, :] <= tol)
                if not active_bond.any():
                    continue
                any_active = True
                sq = r_sq_all[:, bidx]
                thresh = 1e-28 * np.broadcast_to(d2[None, :, :], sq.shape)
                if np.any(~(sq[active_bond] > thresh[active_bond])):
                    raise ConstraintError("coincident constrained atoms have no defined tangent")
                if k == 1:
                    inv_sum = grp["C"][None, :, 0, 0]
                    mu = np.where(active_bond, dot / (inv_sum[:, :, None] * np.where(active_bond, sq, 1.0)), 0.0)
                    if not np.isfinite(mu).all():
                        raise ConstraintError("nonfinite RATTLE momentum update")
                    imp = mu[:, :, 0, None] * r[:, :, 0, :]
                    p[:, ai[:, 0]] -= imp
                    p[:, aj[:, 0]] += imp
                    continue
                active_comp = np.any(active_bond, axis=-1)
                r_act = r[active_comp]
                _, m_idx = np.nonzero(active_comp)
                A = grp["C"][m_idx] * (r_act @ np.swapaxes(r_act, -1, -2))
                rhs = dot[active_comp]
                solved = True
                try:
                    mu_act = np.linalg.solve(A, rhs[..., None])[..., 0]
                except np.linalg.LinAlgError:
                    solved = False
                if not solved or not np.isfinite(mu_act).all():
                    for slot in range(k):
                        rs = r[:, :, slot, :]
                        vs = p[:, ai[:, slot]] * grp["inv_mi"][None, :, slot, None] - p[:, aj[:, slot]] * grp["inv_mj"][None, :, slot, None]
                        ds = np.sum(rs * vs, axis=-1)
                        act = ~(np.abs(ds) / d2[None, :, slot] <= tol)
                        if act.any():
                            sqs = np.sum(rs * rs, axis=-1)
                            ts = 1e-28 * np.broadcast_to(d2[None, :, slot], sqs.shape)
                            if np.any(~(sqs[act] > ts[act])):
                                raise ConstraintError("coincident constrained atoms have no defined tangent")
                            inv_s = grp["inv_mi"][None, :, slot] + grp["inv_mj"][None, :, slot]
                            scale = np.where(act, ds / (inv_s * np.where(act, sqs, 1.0)), 0.0)
                            if not np.isfinite(scale).all():
                                raise ConstraintError("nonfinite RATTLE momentum update")
                            imp = scale[..., None] * rs
                            p[:, ai[:, slot]] -= imp
                            p[:, aj[:, slot]] += imp
                    continue
                mu = np.zeros((*active_comp.shape, k), dtype=np.float64)
                mu[active_comp] = mu_act
                for slot in range(k):
                    imp = mu[:, :, slot, None] * r[:, :, slot, :]
                    p[:, ai[:, slot]] -= imp
                    p[:, aj[:, slot]] += imp

            for col in self._large_colors:
                bidx = col["bidx"]
                ai, aj = col["ai"], col["aj"]
                r = r_all[:, bidx]
                v = p[:, ai] * col["inv_mi"][None, :, None] - p[:, aj] * col["inv_mj"][None, :, None]
                dot = np.sum(r * v, axis=-1)
                active = ~(np.abs(dot) / col["d2"][None, :] <= tol)
                if not active.any():
                    continue
                any_active = True
                sq = r_sq_all[:, bidx]
                thresh = 1e-28 * np.broadcast_to(col["d2"][None, :], sq.shape)
                if np.any(~(sq[active] > thresh[active])):
                    raise ConstraintError("coincident constrained atoms have no defined tangent")
                scale = np.where(active, dot / (col["inv_sum"][None, :] * np.where(active, sq, 1.0)), 0.0)
                if not np.isfinite(scale).all():
                    raise ConstraintError("nonfinite RATTLE momentum update")
                imp = scale[..., None] * r
                p[:, ai] -= imp
                p[:, aj] += imp

            if not any_active:
                if not np.isfinite(p).all():
                    raise ConstraintError("nonfinite RATTLE bond momenta")
                return
            v_check = p[:, self._i] * self._inv_mi[None, :, None] - p[:, self._j] * self._inv_mj[None, :, None]
            res_check = np.abs(np.sum(r_all * v_check, axis=-1)) / self._lengths_sq[None, :]
            if np.isfinite(res_check).all() and float(np.max(res_check)) <= tol:
                return
        raise ConstraintError("RATTLE bond momenta did not converge within max_iterations")
