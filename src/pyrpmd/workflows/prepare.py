"""Transparent transition-state preparation from a validated PES.

Finite-difference Hessian and mass-weighted downhill traces are numerical
preparation, not a claim of a converged quantum-chemistry IRC. Directional
ambiguities are returned explicitly rather than assigned an arbitrary rate.
"""

from __future__ import annotations
import copy
from collections import Counter
from collections.abc import Mapping
import numpy as np
from ..covalent import COVALENT_RADII_ANGSTROM, covalent_radii
from ..units import parse_quantity

# Kept for the dRPMD pilot classifier, which shares this connectivity table.
_COVALENT_ANG = {**COVALENT_RADII_ANGSTROM, "D": 0.31, "T": 0.31}


def bonding_graph(geometry, symbols, scale=1.25, radii=None):
    """Heuristic connectivity using sourced or explicitly overridden radii."""
    from ..constants import BOHR_ANGSTROM

    q = np.asarray(geometry)
    symbols = tuple(symbols)
    if q.dtype.kind not in "fiu" or q.shape != (len(symbols), 3) or not np.isfinite(q).all():
        raise ValueError("Connectivity requires finite real geometry[N,3] and N symbols")
    if isinstance(scale, (bool, np.bool_)) or not np.isscalar(scale):
        raise ValueError("bond_scale must be positive and finite")
    scale = float(scale)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("bond_scale must be positive and finite")
    q = np.asarray(q, float) * BOHR_ANGSTROM
    radii = covalent_radii(symbols, radii)
    bonds = set()
    for i in range(len(q)):
        for j in range(i + 1, len(q)):
            if np.linalg.norm(q[i] - q[j]) < scale * (
                radii[i] + radii[j]
            ):
                bonds.add((i, j))
    return bonds


def graph_fragments(natoms, bonds):
    neighbors = [set() for _ in range(natoms)]
    for i, j in bonds:
        neighbors[i].add(j)
        neighbors[j].add(i)
    unseen = set(range(natoms))
    groups = []
    while unseen:
        start = min(unseen)
        unseen.remove(start)
        stack = [start]
        group = []
        while stack:
            i = stack.pop()
            group.append(i)
            for j in sorted(neighbors[i] & unseen):
                unseen.remove(j)
                stack.append(j)
        groups.append(sorted(group))
    return groups


def _potential_values(provider, q):
    from ..potentials import as_potential
    from ..potentials.base import PotentialError, coordinates, evaluate_checked

    wrapped = as_potential(provider)
    try:
        batch = coordinates(np.asarray(q)[None])
        r = evaluate_checked(wrapped, batch)
    except PotentialError as error:
        raise ValueError(f"PES failed during transition-state preparation: {error}") from error
    # Retain this evaluation across later PES calls. Compiled and Python
    # providers may overwrite their force buffers when evaluating the next
    # finite-difference displacement.
    return float(r.energy[0]), np.array(r.forces[0], dtype=float, copy=True)


def _can_batch_independent_frames(potential):
    """Return True when stacking arbitrary independent frames into one evaluate() call is safe."""
    from collections.abc import Mapping

    meta = getattr(potential, "metadata", None)
    if isinstance(meta, Mapping):
        caps = meta.get("capabilities", {})
        caps = caps if isinstance(caps, Mapping) else {}
        if (
            meta.get("batch_independent") is False
            or meta.get("trajectory_batch_safe") is False
            or any(
                src.get(key) is True
                for src in (meta, caps)
                for key in (
                    "stateful",
                    "history_dependent",
                    "time_dependent",
                    "coupled_frames",
                    "ring_polymer_coupled",
                )
            )
        ):
            return False
    if getattr(potential, "batched", None) is False or getattr(potential, "_resolved_batched", None) is False:
        return False
    return True


def _potential_batch(provider, coords):
    """Evaluate a batch of geometries in one PES call, copying outputs immediately."""
    from ..potentials import as_potential
    from ..potentials.base import PotentialError, coordinates, evaluate_checked

    wrapped = as_potential(provider)
    batch = coordinates(np.asarray(coords, dtype=float))
    if len(batch) > 1 and not _can_batch_independent_frames(wrapped):
        energies = np.empty(len(batch), dtype=float)
        forces = np.empty_like(batch)
        for idx in range(len(batch)):
            energies[idx], forces[idx] = _potential_values(wrapped, batch[idx])
        return energies, forces
    try:
        r = evaluate_checked(wrapped, batch)
        return np.array(r.energy, dtype=float, copy=True), np.array(r.forces, dtype=float, copy=True)
    except PotentialError as error:
        if len(batch) > 1 and "shape mismatch" in str(error):
            energies = np.empty(len(batch), dtype=float)
            forces = np.empty_like(batch)
            for idx in range(len(batch)):
                energies[idx], forces[idx] = _potential_values(wrapped, batch[idx])
            return energies, forces
        raise ValueError(f"PES failed during transition-state preparation: {error}") from error
    except (ValueError, TypeError):
        if len(batch) <= 1:
            raise
        energies = np.empty(len(batch), dtype=float)
        forces = np.empty_like(batch)
        for idx in range(len(batch)):
            energies[idx], forces[idx] = _potential_values(wrapped, batch[idx])
        return energies, forces


def numerical_hessian(provider, geometry, step=1e-4):
    from ..potentials import as_potential
    from ..potentials.base import coordinates

    q = coordinates(np.asarray(geometry)[None])[0]
    if isinstance(step, (bool, np.bool_)) or not np.isscalar(step) or not np.isfinite(step) or step <= 0:
        raise ValueError("Hessian displacement must be positive and finite")
    wrapped = as_potential(provider)
    analytic = getattr(wrapped, "hessian", getattr(provider, "hessian", None))
    if callable(analytic):
        n = len(q)
        raw = np.asarray(analytic(q[None]))
        if raw.shape == (1, n, 3, n, 3) or raw.shape == (n, 3, n, 3):
            mat = raw.reshape(3 * n, 3 * n)
        elif raw.shape == (1, 3 * n, 3 * n) or raw.shape == (3 * n, 3 * n):
            mat = raw.reshape(3 * n, 3 * n)
        else:
            raise ValueError("potential.hessian returned an invalid Hessian shape")
        mat = np.array(mat, dtype=float, copy=True)
        if not np.isfinite(mat).all():
            raise ValueError("potential.hessian returned nonfinite values")
        if not np.allclose(mat, mat.T, rtol=1e-8, atol=1e-12):
            raise ValueError("potential.hessian returned a nonsymmetric matrix")
        return 0.5 * (mat + mat.T)
    flat = q.ravel()
    dim = flat.size
    batch = np.broadcast_to(flat, (2 * dim, dim)).copy()
    idx = np.arange(dim)
    batch[idx, idx] += step
    batch[dim + idx, idx] -= step
    _, forces = _potential_batch(wrapped, batch.reshape((2 * dim,) + q.shape))
    fp = forces[:dim].reshape(dim, dim)
    fm = forces[dim:].reshape(dim, dim)
    h = -(fp - fm).T / (2.0 * step)
    return 0.5 * (h + h.T)


def downhill_trace(
    provider,
    geometry,
    masses,
    direction,
    displacement=0.1,
    step=0.06,
    max_steps=400,
    gradient_tolerance=1e-5,
):
    from ..potentials import as_potential

    wrapped = as_potential(provider)
    q = np.asarray(geometry, float).copy() + displacement * np.asarray(direction, float)
    mass = np.asarray(masses, float)[:, None]
    path = [q.copy()]
    energies = []
    cached = None
    for _ in range(max_steps):
        if cached is None:
            e, f = _potential_values(wrapped, q)
        else:
            e, f = cached
            cached = None
        energies.append(e)
        if np.max(np.abs(f)) < gradient_tolerance:
            break
        v = f / mass
        norm = np.max(np.linalg.norm(v, axis=1))
        if norm < 1e-20:
            break
        delta = v * (step / norm)
        accepted = False
        for scale in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
            trial = q + scale * delta
            en, fn = _potential_values(wrapped, trial)
            if en <= e:
                q = trial
                cached = (en, fn)
                path.append(q.copy())
                accepted = True
                break
        if not accepted:
            break
    return {"geometry": q, "path": np.asarray(path), "energies": np.asarray(energies)}


def _species_key(fragments, symbols, bonds):
    # Composition plus within-fragment bond element pairs distinguishes common
    # valence isomers while retaining atom-permutation-equivalent directions.
    keys = []
    for frag in fragments:
        s = set(frag)
        composition = tuple(sorted(Counter(symbols[i] for i in frag).items()))
        bond_types = tuple(
            sorted(
                tuple(sorted((symbols[i], symbols[j])))
                for i, j in bonds
                if i in s and j in s
            )
        )
        keys.append((composition, bond_types))
    return tuple(sorted(keys))


def _same_channel(fragments_a, fragments_b, symbols, bonds_a, bonds_b, masses=None):
    """Labeled connectivity isomorphism, not composition-only equivalence."""
    if _species_key(fragments_a, symbols, bonds_a) != _species_key(
        fragments_b, symbols, bonds_b
    ):
        return False

    def same_graph(a, b):
        if len(a) != len(b):
            return False
        na = {i: {j for j in a if tuple(sorted((i, j))) in bonds_a} for i in a}
        nb = {i: {j for j in b if tuple(sorted((i, j))) in bonds_b} for i in b}
        candidates = {
            i: [
                j
                for j in b
                if symbols[i] == symbols[j]
                and len(na[i]) == len(nb[j])
                and (
                    masses is None
                    or np.isclose(masses[i], masses[j], rtol=1e-10, atol=1e-8)
                )
            ]
            for i in a
        }
        order = sorted(a, key=lambda i: (len(candidates[i]), -len(na[i])))
        mapping = {}
        used = set()

        def match(depth):
            if depth == len(order):
                return True
            i = order[depth]
            for j in candidates[i]:
                if j in used:
                    continue
                if any((k in na[i]) != (v in nb[j]) for k, v in mapping.items()):
                    continue
                mapping[i] = j
                used.add(j)
                if match(depth + 1):
                    return True
                used.remove(j)
                del mapping[i]
            return False

        return match(0)

    return any(
        same_graph(fragments_a[0], fragments_b[p[0]])
        and same_graph(fragments_a[1], fragments_b[p[1]])
        for p in ((0, 1), (1, 0))
    )


def preparation_options(reaction):
    """Validate numerical search controls without constructing a PES."""
    raw = reaction.get("preparation", {})
    if not isinstance(raw, Mapping):
        raise ValueError("reaction.preparation must be a table")
    allowed = {
        "refine", "max_steps", "max_step", "gradient_tolerance", "hessian_step",
        "negative_eigenvalue_tolerance", "displacement", "trace_step", "trace_steps",
        "bond_scale", "covalent_radii", "neb", "ts_action", "check_channel",
    }
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"Unknown reaction.preparation fields: {sorted(unknown)}")
    result = dict(raw)
    if "refine" in raw and not isinstance(raw["refine"], (bool, np.bool_)):
        raise ValueError("reaction.preparation.refine must be boolean")
    if "ts_action" in raw:
        if "refine" in raw:
            raise ValueError("preparation.ts_action and preparation.refine are mutually exclusive")
        if raw["ts_action"] not in ("validate", "refine", "none"):
            raise ValueError("preparation.ts_action must be validate, refine or none")
        result["refine"] = raw["ts_action"] == "refine"
    if "check_channel" in raw and not isinstance(raw["check_channel"], (bool, np.bool_)):
        raise ValueError("preparation.check_channel must be boolean")

    def positive(value, name, dimension=None):
        if isinstance(value, np.bool_):
            raise ValueError(f"{name} must be positive and finite")
        value = parse_quantity(value, dimension)
        if value <= 0:
            raise ValueError(f"{name} must be positive and finite")
        return value

    def count(value, name, minimum=1):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
        return int(value)

    quantities = {
        "max_step": (0.2, "length"),
        "gradient_tolerance": (1e-5, "force"),
        "hessian_step": (1e-4, "length"),
        "negative_eigenvalue_tolerance": (1e-8, (-2, 1, 0, -1, 0, 0)),
        "displacement": (0.1, "length"),
        "trace_step": (0.06, "length"),
        "bond_scale": (1.25, "dimensionless"),
    }
    for key, (default, dimension) in quantities.items():
        result[key] = positive(raw.get(key, default), f"preparation.{key}", dimension)
    for key, default in (("max_steps", 100), ("trace_steps", 400)):
        result[key] = count(raw.get(key, default), f"preparation.{key}")
    # Check overrides even if no connectivity calculation is needed yet.
    covalent_radii((), raw.get("covalent_radii"))
    neb = raw.get("neb", {})
    if not isinstance(neb, Mapping):
        raise ValueError("reaction.preparation.neb must be a table")
    unknown = set(neb) - {
        "images", "spring_constant", "max_steps", "gradient_tolerance",
        "max_step", "climb_after", "initial_path",
    }
    if unknown:
        raise ValueError(f"Unknown reaction.preparation.neb fields: {sorted(unknown)}")
    resolved_neb = dict(neb)
    for key, default, minimum in (("images", 7, 3), ("max_steps", 1000, 1), ("climb_after", 20, 0)):
        resolved_neb[key] = count(neb.get(key, default), f"preparation.neb.{key}", minimum)
    for key, default, dimension in (
        ("spring_constant", 0.1, "spring"),
        ("gradient_tolerance", 1e-4, "force"),
        ("max_step", 0.1, "length"),
    ):
        resolved_neb[key] = positive(neb.get(key, default), f"preparation.neb.{key}", dimension)
    if "initial_path" in neb:
        path = np.asarray(neb["initial_path"])
        if (path.dtype.kind not in "fiu" or path.ndim != 3 or path.shape[-1] != 3
                or path.shape[0] != resolved_neb["images"] or path.shape[1] < 1
                or not np.isfinite(path).all()):
            raise ValueError("preparation.neb.initial_path must be finite real [images,N,3] coordinates in bohr")
    result["neb"] = resolved_neb
    return result


def prepared_system(system, prepared):
    """Return the optimized molecular identity without mutating the input."""
    if "transition_state" not in prepared:
        return system
    from ..system import System

    return System.from_dict({**system.to_dict(), "geometry": prepared["transition_state"]})


def prepare_rate(config, system, potential=None, numerical=False):
    """Prepare a bimolecular rate from a TS guess or atom-mapped endpoints.

    Reaction identity, saddle validation/refinement and channel checking have
    separate controls. Only legacy schema-1 inputs without those controls keep
    the historical explicit-reaction shortcut. All coordinates are in bohr.
    """
    from ..io import jsonable
    from ..input_reaction import normalize_reaction_input
    from ..system import reaction_endpoints

    from . import validate_bond_constraint_workflow
    validate_bond_constraint_workflow(system, "rate preparation")
    # Also accept new controls from callers of this low-level preparation API.
    # Normalization is structural and never changes the caller's input mapping.
    config = {**config, "reaction": copy.deepcopy(config.get("reaction", {}))}
    normalize_reaction_input(config)
    reaction = config["reaction"]
    options = preparation_options(reaction)
    reaction["rinf"] = reaction.get(
        "rinf_au", reaction.get("rinf", reaction.get("Rinf", "12 angstrom"))
    )
    if "fragments" not in reaction and getattr(system, "fragments", None):
        reaction["fragments"] = [list(f) for f in system.fragments]
    required = ("fragments", "forming_bonds", "breaking_bonds")
    definition = reaction.get("definition")
    explicit = definition == "explicit" if definition is not None else all(reaction.get(k) for k in required)
    action = options.get("ts_action")
    status = {
        "reaction_definition": definition or ("explicit" if explicit else "infer"),
        "ts_action": action or "legacy",
        "saddle_valid": None,
        "channel_consistent": None,
        "refinement_performed": False,
    }
    _validate_product_fragments(reaction, system.natoms)
    spec = config.get("system", {})
    endpoints = None
    if isinstance(spec, Mapping) and ("reactant" in spec or "product" in spec):
        endpoints = reaction_endpoints(spec)
        if endpoints[0].symbols != system.symbols or not np.array_equal(endpoints[0].masses, system.masses):
            raise ValueError("Reactant/product atom identities and masses must match the supplied System")
    if "neb" in reaction.get("preparation", {}) and endpoints is None:
        raise ValueError("reaction.preparation.neb requires system.reactant and system.product")
    check_channel = options.get("check_channel", not explicit or endpoints is not None)
    if explicit:
        _validate_reaction(reaction, system.natoms)
        reaction["rinf"] = parse_quantity(reaction["rinf"], "length")
        if endpoints is None and (
            action == "none" or (action is None and not options.get("refine", False))
        ):
            _validate_equivalent_paths(reaction, system)
            return {
                **status,
                "ready": True,
                "reaction": reaction,
                "diagnostics": [
                    "explicit reaction definition; saddle/channel were not checked"
                    if action == "none" else "explicit reaction definition (legacy unchecked TS)"
                ],
                "candidates": [],
            }
    if not numerical:
        return {
            **status,
            "ready": False,
            "reaction": reaction,
            "requires_numerical_preparation": True,
            "diagnostics": [
                "Numerical TS preparation (CI-NEB for endpoints, P-RFO refinement, "
                "Hessian and downhill traces) is needed; use prepare --pilot or run."
            ],
            "candidates": [],
        }
    if any(system.pbc) or system.fixed_atoms:
        raise ValueError("Automatic rate preparation requires a nonperiodic system without fixed atoms")
    owned = potential is None
    if owned:
        from ..potentials import make_potential

        potential = make_potential(config["potential"], system)
    try:
        q = system.geometry.copy()
        diagnostics = []
        result = {
            **status,
            "ready": False, "reaction": reaction, "diagnostics": diagnostics,
            "candidates": [], "transition_state": q.tolist(),
        }
        initial_mode = None
        if endpoints is not None:
            from .neb import climbing_image_neb

            band = climbing_image_neb(
                potential, endpoints[0].geometry, endpoints[1].geometry, **options["neb"]
            )
            result["neb"] = jsonable(band)
            q = band["geometry"].copy()
            result["transition_state"] = q.tolist()
            diagnostics.extend(band["diagnostics"])
            if not band["converged"]:
                return result
            initial_mode = band["tangent"]
        _, f = _potential_values(potential, q)
        maximum = float(np.max(np.abs(f)))
        threshold = options["gradient_tolerance"]
        if options.get("refine", True) and (
            maximum > threshold or endpoints is not None or options.get("refine", False)
        ):
            from .saddle import refine_transition_state

            refined = refine_transition_state(
                potential, q, masses=system.masses, initial_mode=initial_mode,
                max_steps=options["max_steps"], max_step=options["max_step"],
                gradient_tolerance=threshold, hessian_step=options["hessian_step"],
                negative_eigenvalue_tolerance=options["negative_eigenvalue_tolerance"],
            )
            result["refinement"] = jsonable(refined)
            result["refinement_performed"] = True
            q = refined["geometry"].copy()
            result["transition_state"] = q.tolist()
            diagnostics.extend(refined["diagnostics"])
            result["hessian_eigenvalues"] = list(refined["hessian_eigenvalues"])
            if not refined["converged"]:
                result["saddle_valid"] = False
                return result
            maximum = refined["max_force"]
        if maximum > threshold:
            raise ValueError(
                f"supplied TS is not stationary: max force {maximum:g} > {threshold:g} hartree/bohr; "
                "set preparation.ts_action='refine' (or legacy reaction.preparation.refine)"
            )
        h = numerical_hessian(potential, q, options["hessian_step"])
        repeated = np.repeat(system.masses, 3)
        weighted = h / np.sqrt(repeated[:, None] * repeated[None, :])
        vals, vecs = np.linalg.eigh(weighted)
        negative = np.flatnonzero(vals < -options["negative_eigenvalue_tolerance"])
        diagnostics.extend([
            f"max TS force = {maximum:.6g} hartree/bohr",
            f"negative mass-weighted Hessian eigenvalues = {len(negative)}",
        ])
        result["hessian_eigenvalues"] = vals.tolist()
        result["saddle_valid"] = len(negative) == 1
        if len(negative) != 1:
            diagnostics.append(
                "Automatic preparation requires exactly one resolved unstable mode; "
                "provide a better TS guess or a reactant/product path."
            )
            return result
        optimized_system = prepared_system(system, result)
        if explicit and not check_channel:
            _validate_equivalent_paths(reaction, optimized_system)
            result["ready"] = True
            diagnostics.append("explicit reaction definition with validated TS; channel check not requested")
            return result
        direction = (vecs[:, negative[0]] / np.sqrt(repeated)).reshape(q.shape)
        direction /= np.max(np.linalg.norm(direction, axis=1))
        traces = [
            downhill_trace(
                potential, q, system.masses, sign * direction,
                displacement=options["displacement"], step=options["trace_step"],
                max_steps=options["trace_steps"],
            )
            for sign in (-1, 1)
        ]
        bonds = [
            bonding_graph(t["geometry"], system.symbols, options["bond_scale"],
                          radii=options.get("covalent_radii"))
            for t in traces
        ]
        fragments = [graph_fragments(system.natoms, b) for b in bonds]
        candidates = []
        for side in (0, 1):
            if len(fragments[side]) != 2:
                continue
            forming = sorted(bonds[1 - side] - bonds[side])
            breaking = sorted(bonds[side] - bonds[1 - side])
            if not forming or len(forming) != len(breaking):
                continue
            candidates.append({
                "fragments": fragments[side],
                "forming_bonds": [list(b) for b in forming],
                "breaking_bonds": [list(b) for b in breaking],
                "entry_side": side,
                "rinf": parse_quantity(reaction["rinf"], "length"),
            })
        if endpoints is not None:
            endpoint_bonds = [
                bonding_graph(endpoint.geometry, system.symbols, options["bond_scale"],
                              radii=options.get("covalent_radii"))
                for endpoint in endpoints
            ]
            candidates = [
                c for c in candidates
                if bonds[c["entry_side"]] == endpoint_bonds[0]
                and bonds[1 - c["entry_side"]] == endpoint_bonds[1]
            ]
            diagnostics.append(
                "Entrance direction checked against labeled reactant/product endpoint connectivity."
            )
            if not candidates:
                diagnostics.append("TS downhill traces do not connect the supplied endpoint bond graphs.")
        if "entry_side" in reaction:
            side = reaction["entry_side"]
            if isinstance(side, (bool, np.bool_)) or not isinstance(side, (int, np.integer)) or int(side) not in (0, 1):
                raise ValueError("reaction.entry_side must be 0 or 1")
            candidates = [c for c in candidates if c["entry_side"] == int(side)]
        if reaction.get("fragments"):
            requested = {frozenset(f) for f in reaction["fragments"]}
            candidates = [c for c in candidates if {frozenset(f) for f in c["fragments"]} == requested]
        if explicit or definition == "infer":
            for key in ("forming_bonds", "breaking_bonds"):
                if not reaction.get(key):
                    continue
                requested = {tuple(sorted(b)) for b in reaction[key]}
                candidates = [c for c in candidates if {tuple(sorted(b)) for b in c[key]} == requested]
        if reaction.get("product_fragments"):
            requested = {frozenset(f) for f in reaction["product_fragments"]}
            candidates = [
                c for c in candidates
                if {frozenset(f) for f in fragments[1 - c["entry_side"]]} == requested
            ]
        if len(candidates) == 2 and _same_channel(
            fragments[0], fragments[1], system.symbols, bonds[0], bonds[1], system.masses,
        ):
            candidates = [
                min(
                    candidates,
                    key=lambda c: (c["fragments"], c["forming_bonds"], c["breaking_bonds"]),
                )
            ]
            diagnostics.append(
                "Permutation-equivalent forward/reverse reactant identities: canonical direction selected."
            )
        if len(candidates) == 1:
            # Connectivity checks compare unordered bond sets, but a supplied
            # forming/breaking list defines *paired* branches of the RPMDrate
            # coordinate. Independently sorting those lists would change xi.
            # Keep declared chemistry when validating or filling in a new
            # inference request; only legacy implicit inference adopts all
            # candidate fields unconditionally.
            declared = {
                key: reaction[key]
                for key in ("fragments", "forming_bonds", "breaking_bonds")
                if reaction.get(key) and (explicit or definition == "infer")
            }
            reaction.update(candidates[0])
            reaction.update(declared)
            if definition == "infer" and "product_fragments" not in reaction:
                reaction["product_fragments"] = fragments[1 - candidates[0]["entry_side"]]
            inferred_paths = _infer_equivalent_paths(
                reaction["fragments"],
                bonds[candidates[0]["entry_side"]],
                reaction["forming_bonds"],
                reaction["breaking_bonds"],
                optimized_system.symbols,
                optimized_system.masses,
            )
            rejected_paths = []
            if (inferred_paths
                    and "equivalent_paths" not in reaction
                    and float(reaction.get("symmetry_factor", 1.0)) == 1.0):
                inferred_paths, rejected_paths = _filter_pes_symmetric_paths(
                    potential,
                    q,
                    inferred_paths,
                    reactant_geometry=traces[candidates[0]["entry_side"]]["geometry"],
                )
            if (not explicit and "equivalent_paths" not in reaction
                    and float(reaction.get("symmetry_factor", 1.0)) == 1.0
                    and inferred_paths):
                reaction["equivalent_paths"] = inferred_paths
                diagnostics.append(
                    f"Inferred {len(inferred_paths)} PES-verified equivalent reactant-permutation path(s) "
                    f"({len(inferred_paths) + 1} total symmetry-equivalent reaction channels)."
                )
            elif (explicit and "equivalent_paths" not in reaction
                    and float(reaction.get("symmetry_factor", 1.0)) == 1.0
                    and inferred_paths):
                diagnostics.append(
                    f"Note: {len(inferred_paths)} PES-verified symmetry-equivalent reactant permutation(s) exist "
                    f"({inferred_paths}); supply reaction.equivalent_paths or reaction.symmetry_factor "
                    "if exchange path multiplicity should be included."
                )
            if rejected_paths:
                details = "; ".join(
                    f"{item['permutation']} ({item['reason']})"
                    for item in rejected_paths
                )
                diagnostics.append(
                    f"Warning: excluded {len(rejected_paths)} structurally inferred equivalent path(s) "
                    f"that break PES permutation invariance: {details}."
                )
            _validate_reaction(reaction, system.natoms)
            _validate_equivalent_paths(reaction, optimized_system)
        else:
            diagnostics.append(
                "Entrance/channel is ambiguous; select reaction.entry_side or provide fragments and bond changes."
            )
        result.update(
            ready=len(candidates) == 1, candidates=candidates,
            channel_consistent=len(candidates) == 1,
            trace_endpoints=[t["geometry"].tolist() for t in traces],
        )
        return result
    finally:
        if owned and hasattr(potential, "close"):
            potential.close()


def _validate_product_fragments(reaction, natoms):
    if "product_fragments" not in reaction:
        return
    groups = reaction["product_fragments"]
    if not isinstance(groups, (list, tuple)) or not groups or any(not group for group in groups):
        raise ValueError("reaction.product_fragments requires nonempty atom-index lists")
    flat = [atom for group in groups for atom in group]
    if (any(isinstance(atom, (bool, np.bool_)) or not isinstance(atom, (int, np.integer)) for atom in flat)
            or sorted(flat) != list(range(natoms))):
        raise ValueError("reaction.product_fragments must partition all atoms")


def _validate_reaction(reaction, natoms):
    fs = reaction["fragments"]
    if len(fs) != 2 or any(not f for f in fs):
        raise ValueError("bimolecular rate requires two nonempty fragments")
    flat = [i for f in fs for i in f]
    if sorted(flat) != list(range(natoms)):
        raise ValueError("reaction fragments must partition all atoms")
    _validate_product_fragments(reaction, natoms)
    forming = reaction["forming_bonds"]
    breaking = reaction["breaking_bonds"]
    if not forming or len(forming) != len(breaking):
        raise ValueError(
            "paired forming/breaking bond lists must have equal nonzero length"
        )
    for bond in forming + breaking:
        if len(bond) != 2 or bond[0] == bond[1] or min(bond) < 0 or max(bond) >= natoms:
            raise ValueError("invalid forming/breaking bond atom index")


def _infer_equivalent_paths(fragments, reactant_bonds, forming_bonds, breaking_bonds,
                            symbols, masses, *, max_paths=128):
    """Enumerate distinct symmetry-equivalent reaction channels from reactant automorphisms.

    Each returned permutation preserves the unordered reactant fragment
    partition, element symbols, isotope masses, and reactant bond graph, while
    producing a distinct (forming_bonds, breaking_bonds) channel signature.
    """
    natoms = len(symbols)
    if len(fragments) != 2 or natoms == 0:
        return []
    masses = np.asarray(masses, float)
    bonds = {tuple(sorted((int(u), int(v)))) for u, v in reactant_bonds}
    adj = [set() for _ in range(natoms)]
    for u, v in bonds:
        adj[u].add(v)
        adj[v].add(u)
    frag_id = {}
    for idx, group in enumerate(fragments):
        for atom in group:
            frag_id[int(atom)] = idx

    def signature(mapping):
        return tuple(
            (tuple(sorted((mapping[f[0]], mapping[f[1]]))),
             tuple(sorted((mapping[b[0]], mapping[b[1]]))))
            for f, b in zip(forming_bonds, breaking_bonds)
        )

    identity = list(range(natoms))
    seen = {signature(identity)}
    active = sorted({int(a) for b in list(forming_bonds) + list(breaking_bonds) for a in b})
    active_set = set(active)
    spectators = [a for a in range(natoms) if a not in active_set]
    order = active + spectators
    k_active = len(active)
    paths = []

    swap_options = [False]
    if len(fragments[0]) == len(fragments[1]):
        swap_options.append(True)

    for swap_frags in swap_options:
        compatible = {}
        possible = True
        for u in order:
            target_frag = 1 - frag_id[u] if swap_frags else frag_id[u]
            choices = [
                v for v in fragments[target_frag]
                if symbols[u] == symbols[v]
                and len(adj[u]) == len(adj[v])
                and np.isclose(masses[u], masses[v], rtol=1e-10, atol=1e-8)
            ]
            if not choices:
                possible = False
                break
            # Prefer fixing spectator atoms in place for clean transposition output.
            if u not in active_set and u in choices:
                choices.remove(u)
                choices.insert(0, u)
            compatible[u] = choices
        if not possible:
            continue

        mapping = [-1] * natoms
        used = [False] * natoms
        assigned = []

        def consistent(u, v):
            adj_u, adj_v = adj[u], adj[v]
            for w in assigned:
                if (w in adj_u) != (mapping[w] in adj_v):
                    return False
            return True

        def extend_spectators(pos):
            if pos == natoms:
                return True
            u = order[pos]
            for v in compatible[u]:
                if used[v] or not consistent(u, v):
                    continue
                mapping[u] = v
                used[v] = True
                assigned.append(u)
                if extend_spectators(pos + 1):
                    assigned.pop()
                    used[v] = False
                    return True
                assigned.pop()
                used[v] = False
                mapping[u] = -1
            return False

        def search_active(pos):
            if len(paths) >= max_paths:
                return
            if pos == k_active:
                sig = signature(mapping)
                if sig in seen:
                    return
                if extend_spectators(k_active):
                    seen.add(sig)
                    paths.append(list(mapping))
                    for s in spectators:
                        mapping[s] = -1
                return
            u = order[pos]
            for v in compatible[u]:
                if used[v] or not consistent(u, v):
                    continue
                mapping[u] = v
                used[v] = True
                assigned.append(u)
                search_active(pos + 1)
                assigned.pop()
                used[v] = False
                mapping[u] = -1
                if len(paths) >= max_paths:
                    return

        search_active(0)
    return paths


def _permute_geometry(geometry, permutation):
    """Apply an equivalent-path atom mapping (old atom i -> new index perm[i])."""
    q = np.asarray(geometry, dtype=float)
    permuted = np.empty_like(q)
    permuted[list(permutation)] = q
    return permuted


def _asymmetric_perturbation(geometry, *, seed, amplitude_factor=1.0):
    """Build a small deterministic zero-COM displacement that breaks spatial symmetry."""
    q = np.asarray(geometry, dtype=float)
    natoms = len(q)
    if natoms >= 2:
        i, j = np.triu_indices(natoms, 1)
        dists = np.linalg.norm(q[i] - q[j], axis=-1)
        positive = dists[dists > 0]
        min_dist = float(np.min(positive)) if positive.size else 1.0
    else:
        min_dist = 1.0
    scale = min(0.03, 0.05 * min_dist) * float(amplitude_factor)
    rng = np.random.default_rng(seed)
    delta = rng.uniform(-1.0, 1.0, size=q.shape)
    delta -= delta.mean(axis=0, keepdims=True)
    max_norm = float(np.max(np.linalg.norm(delta, axis=1)))
    if max_norm > 0:
        delta *= scale / max_norm
    return q + delta


def _filter_pes_symmetric_paths(
    potential,
    ts_geometry,
    candidate_paths,
    *,
    reactant_geometry=None,
    atol=1e-6,
    rtol=1e-7,
):
    """Verify PES permutation invariance |V(P*q) - V(q)| for candidate equivalent paths.

    Checks both the transition-state geometry and a deterministic asymmetric
    perturbation of the TS (plus an asymmetrically perturbed reactant geometry
    when distinct from the TS) so coincidental degeneracy at a symmetric saddle
    cannot mask a non-permutationally-invariant PES.
    """
    if not candidate_paths:
        return [], []

    q_ts = np.asarray(ts_geometry, dtype=float)
    probes = []
    e_ts, _ = _potential_values(potential, q_ts)
    probes.append(("ts", q_ts, e_ts))

    for factor in (1.0, 0.1):
        q_asym = _asymmetric_perturbation(q_ts, seed=20261201, amplitude_factor=factor)
        try:
            e_asym, _ = _potential_values(potential, q_asym)
        except ValueError:
            continue
        probes.append(("ts_perturbed", q_asym, e_asym))
        break

    if reactant_geometry is not None:
        q_react = np.asarray(reactant_geometry, dtype=float)
        if q_react.shape == q_ts.shape and not np.allclose(q_react, q_ts, atol=1e-8, rtol=0.0):
            for factor in (1.0, 0.1):
                q_r_asym = _asymmetric_perturbation(q_react, seed=20261202, amplitude_factor=factor)
                try:
                    e_r_asym, _ = _potential_values(potential, q_r_asym)
                except ValueError:
                    continue
                probes.append(("reactant_perturbed", q_r_asym, e_r_asym))
                break

    accepted = []
    rejected = []
    for perm in candidate_paths:
        max_delta = 0.0
        failed_reason = None
        for label, probe_q, ref_e in probes:
            perm_q = _permute_geometry(probe_q, perm)
            try:
                perm_e, _ = _potential_values(potential, perm_q)
            except ValueError as exc:
                failed_reason = f"PES evaluation failed at {label} ({exc})"
                break
            delta = abs(perm_e - ref_e)
            if delta > max_delta:
                max_delta = delta
            tol = atol + rtol * max(abs(ref_e), abs(perm_e))
            if not np.isfinite(delta) or delta > tol:
                failed_reason = f"|dV|={delta:.3e} Eh at {label} (tol={tol:.2e} Eh)"
                break
        if failed_reason is None:
            accepted.append(perm)
        else:
            rejected.append({
                "permutation": list(perm),
                "max_delta_hartree": float(max_delta),
                "reason": failed_reason,
            })
    return accepted, rejected


def _validate_equivalent_paths(reaction, system):
    if not reaction.get("equivalent_paths"):
        return
    from ..cv import RPMDrateCoordinate

    cv = RPMDrateCoordinate(
        reaction["fragments"],
        system.masses,
        system.geometry,
        reaction["forming_bonds"],
        reaction["breaking_bonds"],
        parse_quantity(reaction["rinf"], "length"),
        equivalent_paths=reaction["equivalent_paths"],
    )
    for permutation in cv.permutations[1:]:
        if any(
            system.symbols[i] != system.symbols[j] for i, j in enumerate(permutation)
        ):
            raise ValueError(
                "equivalent atom permutation must preserve element identities"
            )
