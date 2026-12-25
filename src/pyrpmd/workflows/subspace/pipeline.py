"""One-command subspace quantum correction of a saved PyRPMD rate run.

    rate run (output.centroid_path = true)
      -> ring-polymer mean path xbar(xi) from the umbrella windows
      -> path to both asymptotes (sampled core + steepest-descent continuation,
         followed without a step budget until the energy is flat)
      -> curvature x width: Sigma(xi) where sampled, harmonic width elsewhere
      -> 1D vibrationally adiabatic path model           -> C_S(1D)
      -> if kappa*rho > threshold: 2D plane through the TS spanned by the
         rate dividing-surface normal and the curvature normal at the peak
         (the collinear plane for a collinear atom transfer)  -> C_S(2D)
      -> nested sensitivity ln(C_2D/C_1D), recommended C_S
      -> rate_quantum_corrected.json next to the run

Validity gates decide whether a model may carry a factor at all: the path
must have reached both asymptotes, the transverse (normal-plane) Hessian of
the path model must be stable, and the ring-polymer estimator must not have
sampled a gridded ``V_S`` outside its grid.  A model that fails is recorded
with its diagnostics and never applied; ``validity.* = "allow"`` is the
explicit override.

:func:`run_subspace_pipeline` takes a mapping or a TOML file (the
``pyrpmd subspace-correct`` command).  Every intermediate quantity is written
to ``subspace_pipeline.json`` in the output directory.  Nothing here marks a
rate as physically converged; the grid, absorber, bead and sampling settings
are recorded so a caller can converge them.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ...analysis.centroid_path import mean_path_from_rate_run
from ...analysis.subspace_correction import (CORRECTED_SCHEMA, SubspaceCorrection, correct_rate_run, full_instanton_defect,
                                  instanton_anchor, nested_subspace_sensitivity, subspace_correction, validity_gates,
                                  validity_policy)
from ...analysis.subspace_model import (SubspaceModel, linear_bath_stability as _linear_bath_stability, assemble_reaction_path,
                             path_curvature, project_linear_subspace, project_path_subspace)
from ...analysis.subspace_paths import rigid_modes
from ...analysis.subspace_quantum import json_safe as _json_safe, quantum_solver_plan, sinc_dvr_kinetic


def crossover_temperature(*args, **kwargs):
    """Lazy instanton crossover helper, kept patchable for pipeline tests."""
    from ...engine.instanton import crossover_temperature as _crossover_temperature

    return _crossover_temperature(*args, **kwargs)


def optimize_instanton(*args, **kwargs):
    """Lazy instanton optimizer helper, kept patchable for pipeline tests."""
    from ...engine.instanton import optimize_instanton as _optimize_instanton

    return _optimize_instanton(*args, **kwargs)


def steepest_descent_defect(*args, **kwargs):
    """Lazy steepest-descent defect helper, kept patchable for pipeline tests."""
    from ...engine.instanton import steepest_descent_defect as _steepest_descent_defect

    return _steepest_descent_defect(*args, **kwargs)

DEFAULTS = {
    "source": {"rate_run": None},
    # max_steps = None: the continuations run until the asymptote criterion
    # is met.  A finite value is a hard budget whose exhaustion fails the path gate.
    # reactant_xi: where a reactant continuation that climbs out of a
    # pre-reaction complex ends (xi = 0 is the rate's R_inf reference).
    "path": {"source": "mep", "step": 10.0, "max_steps": None, "spread_factor": 2.0,
             "asymptote_tolerance": 1e-6, "asymptote_patience": 50, "smoothing": 1.5,
             "least_action_points": 9, "reactant_xi": 0.0},
    # hessian_displacement (bohr) is the largest Cartesian displacement of the
    # lightest atom in the finite-difference normal-plane Hessian.
    # model_2d: "rph" (MEP arc length x curvature normal, corner cutting) or
    # "plane" (the fixed plane through the transition state).
    "subspace": {"dimension": "auto", "threshold": 0.5, "environment": "adiabatic", "curvature": "none",
                 "model_2d": "rph", "anchor": "none",
                 "zero_point": "harmonic", "dvr_points": 81, "dvr_half_width": None,
                 "dvr_spacing": None, "hessian_displacement": 5e-3},
    # on_invalid = "stop": a model whose path or bath gate fails is not solved;
    # "diagnose": solve it anyway and keep the component rates (never applied).
    "validity": {"unconverged_path": "reject", "unstable_bath": "reject", "outside_grid": "reject",
                 "max_outside_fraction": 0.01, "tight_truncation": "reject", "min_truncation_quanta": 2.5,
                 "soft_mode_frequency": 2.3e-4, "on_invalid": "stop"},
    "quantum": {"spacing_1d": None, "spacing_2d": None, "refinement": 3, "absorber_fraction": 0.2,
                "threshold_margin": 1.0, "truncation_kt": 30.0, "truncation_min": 0.0, "padding": None,
                "dense_limit": 8000,
                "reference_kt": 0.3, "reference_density_tolerance": 1e-2, "product_drop_kt": 15.0},
    "rpmd": {"nbeads": None, "windows": 48, "walkers": 32, "burn_in": 200, "sweeps": 400,
             "trajectories": 512, "seed": 0},
    "output": {"directory": None, "reuse": False},
}


def _merge(base, override):
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, Mapping) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


@dataclass
class RateRun:
    """Saved rate run: resolved input, system, reaction coordinate and PES."""

    root: Path
    config: dict
    system: Any
    reaction: dict
    coordinate: Any
    provider: Any
    beta: float
    nbeads: int
    xi_star: float

    @property
    def cartesian_masses(self):
        return np.repeat(np.asarray(self.system.masses, dtype=float), 3)

    def energy(self, x):
        result = self.provider.evaluate(np.asarray(x, dtype=float).reshape(1, -1, 3))
        status = getattr(result, "status", None)
        if status is not None and int(np.asarray(status).ravel()[0]) != 0:
            return float("nan")
        return float(np.asarray(result.energy).ravel()[0])

    def energies(self, configs):
        arr = np.asarray(configs, dtype=float)
        n_atoms = len(np.asarray(self.system.masses))
        frames = arr.reshape(-1, n_atoms, 3)
        if len(frames) == 0:
            return np.empty(0, dtype=float)
        result = self.provider.evaluate(frames)
        out = np.asarray(result.energy, dtype=float).reshape(len(frames))
        status = getattr(result, "status", None)
        if status is not None:
            bad = np.asarray(status).reshape(len(frames)) != 0
            if np.any(bad):
                out = out.copy()
                out[bad] = np.nan
        return out

    energy_batch = energies

    def gradient(self, x):
        result = self.provider.evaluate(np.asarray(x, dtype=float).reshape(1, -1, 3))
        return -np.asarray(result.forces, dtype=float).ravel()

    def xi(self, x):
        return float(np.asarray(self.coordinate.centroid_value_gradient(np.asarray(x).reshape(-1, 3))[0]))

    def xi_gradient(self, x):
        return np.asarray(self.coordinate.centroid_value_gradient(np.asarray(x).reshape(-1, 3))[1]).ravel()

    def xi_value_gradient(self, x):
        value, derivative = self.coordinate.centroid_value_gradient(np.asarray(x).reshape(-1, 3))[:2]
        return float(np.asarray(value)), np.asarray(derivative, dtype=float).ravel()

    def close(self) -> None:
        provider = self.provider
        self.provider = None
        if provider is not None and callable(getattr(provider, "close", None)):
            provider.close()

    def __enter__(self) -> RateRun:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def load_rate_run(directory) -> RateRun:
    """Rebuild the PES, system and RPMDrate coordinate of a saved rate run."""
    from ...potentials import make_potential
    from ...core.system import System
    from ..rate_constraints import rate_coordinate
    from ...analysis.rate_io import rate_root as _root

    root = _root(directory, "input/resolved.json")
    config = json.loads((root / "input" / "resolved.json").read_text(encoding="utf-8"))
    system = System.from_dict(json.loads((root / "input" / "system.json").read_text(encoding="utf-8")))
    preparation = (
        json.loads((root / "preparation.json").read_text(encoding="utf-8"))
        if (root / "preparation.json").is_file()
        else {}
    )
    from ..prepare import prepared_system

    system = prepared_system(system, preparation)
    reaction = dict(config.get("reaction", {}))
    reaction.update(preparation.get("reaction", {}))
    if "fragments" not in reaction and "reactant_fragments" in reaction:
        reaction["fragments"] = reaction["reactant_fragments"]
    if isinstance(reaction.get("rinf"), str):
        from ...core.units import parse_quantity

        reaction["rinf"] = parse_quantity(reaction["rinf"], "length")
    for key in ("fragments", "forming_bonds", "breaking_bonds"):
        if key not in reaction:
            raise ValueError(f"the rate run does not record reaction.{key}")
    coordinate = rate_coordinate(dict(config, reaction=reaction), system)
    provider = make_potential(config["potential"], system)
    xi_star = 1.0
    pmf_path = root / "rate_pmf.json"
    if pmf_path.is_file():
        xi_star = float(json.loads(pmf_path.read_text(encoding="utf-8")).get("xi_star") or 1.0)
    return RateRun(root, config, system, reaction, coordinate, provider, float(config["beta"]),
                   int(config["beads"]), xi_star)


def _rigid(run) -> bool:
    """Atomic Cartesians with rigid-body modes (rate runs), or abstract model coordinates."""
    return bool(getattr(run, "rigid_body", True))


def _harmonic_bead_width(omega, beta):
    """sqrt(2) x RMS bead spread about the centroid of a harmonic mode (P -> inf)."""
    omega = max(float(omega), 1e-12)
    variance = 0.5 / omega / np.tanh(0.5 * beta * omega) - 1.0 / (beta * omega**2)
    return float(np.sqrt(2.0 * max(variance, 0.0)))


def _static_curvature_width(run, path, threshold):
    """kappa(s) along the whole path, rho from the harmonic mode along the normal."""
    masses = run.cartesian_masses
    sqrt_m = np.sqrt(masses)
    mw = path * sqrt_m
    arc, kappa = path_curvature(path, masses, samples=len(path))
    chord = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(mw, axis=0), axis=1))]
    rho = np.zeros(len(path))
    normals = np.zeros_like(mw)
    for k in range(1, len(path) - 1):
        t = mw[k + 1] - mw[k - 1]
        t /= np.linalg.norm(t)
        a = (mw[k + 1] - mw[k]) / max(chord[k + 1] - chord[k], 1e-12) - (mw[k] - mw[k - 1]) / max(chord[k] - chord[k - 1], 1e-12)
        a = a - (a @ t) * t
        rigid = rigid_modes(path[k], masses, _rigid(run))
        a = a - rigid @ (rigid.T @ a)
        if np.linalg.norm(a) == 0:
            continue
        n = a / np.linalg.norm(a)
        normals[k] = n
        dx = 1e-3 * n / sqrt_m
        curvature = n @ ((run.gradient(path[k] + dx) - run.gradient(path[k] - dx)) / 2e-3 / sqrt_m)
        rho[k] = _harmonic_bead_width(np.sqrt(max(curvature, 1e-12)), run.beta)
    kappa_points = np.interp(chord, np.linspace(0, chord[-1], len(kappa)), kappa)
    product = kappa_points * rho
    peak = int(np.argmax(product))
    return {"arc_length": chord.tolist(), "curvature": kappa_points.tolist(), "width": rho.tolist(),
            "curvature_width": product.tolist(), "maximum": float(product[peak]),
            "maximum_arc_length": float(chord[peak]), "threshold": float(threshold),
            "recommended_dimension": 2 if product[peak] > threshold else 1,
            "candidate_direction": normals[peak].tolist(), "width_source": "harmonic mode along the normal"}


def _ordered_locked_indices(mean, mask):
    """Return the original window indices in increasing reaction-coordinate order."""
    order = np.argsort(np.asarray(mean.xi, dtype=float))
    return order[np.asarray(mask, dtype=bool)[order]]


def _path_tangent_and_curvature(points, masses):
    """Finite-difference tangent and curvature vectors in mass-weighted space."""
    points = np.asarray(points, dtype=float)
    sqrt_m = np.sqrt(np.asarray(masses, dtype=float))
    weighted = points * sqrt_m[None, :]
    tangent = np.zeros_like(weighted)
    curvature = np.zeros_like(weighted)
    for i in range(len(points)):
        if i == 0:
            tangent[i] = weighted[1] - weighted[0]
        elif i == len(points) - 1:
            tangent[i] = weighted[-1] - weighted[-2]
        else:
            tangent[i] = weighted[i + 1] - weighted[i - 1]
            curvature[i] = weighted[i + 1] - 2 * weighted[i] + weighted[i - 1]
        norm = np.linalg.norm(tangent[i])
        if norm > 0:
            tangent[i] /= norm
    for i in range(len(points)):
        curvature[i] -= (curvature[i] @ tangent[i]) * tangent[i]
    return tangent, curvature


def _bead_weighted_core(mean, mask, masses):
    """Shift each centroid towards the local corner using bead covariance.

    ``bead_covariance`` is already mass weighted and is the covariance of
    bead displacements about the centroid.  The displacement along its
    largest transverse eigenvector is therefore the bead RMS
    ``sqrt(lambda_max)`` in mass-weighted coordinates.  (The curvature-width
    diagnostic uses a separate ``sqrt(2)`` quantum-width convention.)  The
    arbitrary eigenvector sign is fixed by the local curvature vector, so the
    shift points into the bend.
    """
    indices = _ordered_locked_indices(mean, mask)
    if hasattr(mean, "mean_centroid"):
        core = np.asarray(mean.mean_centroid[indices], dtype=float).copy()
    else:
        core = np.asarray(mean.path(mask), dtype=float).copy()
    tangent, curvature = _path_tangent_and_curvature(core.reshape(len(core), -1),
                                                     np.repeat(np.asarray(masses, dtype=float), 3))
    sqrt_m = np.sqrt(np.repeat(np.asarray(masses, dtype=float), 3))
    shifts = np.zeros((len(indices), core.shape[1] * core.shape[2]))
    eigenvalues = []
    for k, index in enumerate(indices):
        covariance = np.asarray(mean.bead_covariance[index], dtype=float)
        if covariance.shape != (core.shape[1] * core.shape[2],) * 2 or not np.isfinite(covariance).all():
            eigenvalues.append(0.0)
            continue
        covariance = 0.5 * (covariance + covariance.T)
        # Project the covariance before diagonalizing: projecting a full-space
        # eigenvector but retaining its eigenvalue overcounts tangential spread
        # and need not select the largest transverse mode.
        projector = np.eye(len(tangent[k])) - np.outer(tangent[k], tangent[k])
        transverse = projector @ covariance @ projector
        values, vectors = np.linalg.eigh(0.5 * (transverse + transverse.T))
        vector, eigenvalue = vectors[:, -1], max(float(values[-1]), 0.0)
        sign = float(np.sign(vector @ curvature[k]))
        if sign == 0.0:
            # A locally straight section has no curvature sign.  Keep the
            # orientation deterministic and continuous with the previous
            # selected mode when possible.
            if k and np.dot(vector, shifts[k - 1]) != 0:
                sign = -1.0 if np.dot(vector, shifts[k - 1]) < 0 else 1.0
            else:
                dominant = int(np.argmax(np.abs(vector)))
                sign = -1.0 if vector[dominant] < 0 else 1.0
        shifts[k] = sign * np.sqrt(eigenvalue) * vector
        eigenvalues.append(eigenvalue)
    shifted = (core.reshape(len(core), -1) * sqrt_m[None, :] + shifts) / sqrt_m[None, :]
    return shifted.reshape(core.shape), {
        "windows": int(len(indices)),
        "principal_variance_range": [float(min(eigenvalues or [0.0])), float(max(eigenvalues or [0.0]))],
        "bead_rms_range": [float(np.sqrt(min(eigenvalues or [0.0]))),
                           float(np.sqrt(max(eigenvalues or [0.0])))],
        "shift_max_mass_weighted": float(np.max(np.linalg.norm(shifts, axis=1))) if len(shifts) else 0.0,
        "shift_convention": "sqrt(lambda_max) bead RMS along transverse principal mode; curvature sign",
    }


def _wkb_action(points, run, reference_energy=None):
    """One-dimensional Euclidean WKB action along a Cartesian path."""
    masses = run.cartesian_masses
    weighted = np.asarray(points, dtype=float).reshape(len(points), -1) * np.sqrt(masses)[None, :]
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(weighted, axis=0), axis=1))]
    energies = np.asarray([run.energy(point) for point in np.asarray(points)], dtype=float)
    if reference_energy is None:
        reference_energy = float(min(energies[0], energies[-1]))
    integrand = np.sqrt(2.0 * np.maximum(energies - float(reference_energy), 0.0))
    from scipy.integrate import trapezoid

    return float(trapezoid(integrand, arc)), energies, arc


def _least_action_core(core, run, options):
    """Scan a MEP-to-chord family and return the minimum-action member."""
    core = np.asarray(core, dtype=float)
    flat = core.reshape(len(core), -1)
    chord = np.linspace(flat[0], flat[-1], len(flat)).reshape(core.shape)
    count = max(2, int(options.get("least_action_points", 9)))
    alphas = np.linspace(0.0, 1.0, count)
    records = []
    best = None
    for alpha in alphas:
        candidate = (1.0 - alpha) * core + alpha * chord
        action, energies, arc = _wkb_action(candidate, run)
        record = {"alpha": float(alpha), "action_hbar": float(action),
                  "barrier": float(np.max(energies) - min(energies[0], energies[-1])),
                  "arc_length": float(arc[-1])}
        records.append(record)
        if best is None or action < best[0]:
            best = (action, candidate, record)
    return best[1], {"criterion": "minimum one-dimensional WKB action",
                     "selected_alpha": float(best[2]["alpha"]), "selected_action_hbar": float(best[0]),
                     "scan": records}


def _instanton_seed_from_core(core, nbeads):
    """Create a noncollapsed link-reflected instanton seed from a path core."""
    core = np.asarray(core, dtype=float)
    p = max(8, int(nbeads))
    if p % 2:
        p += 1
    half = p // 2
    # Use the barrier-centred portion of the MEP; preserving endpoint
    # separation gives the optimizer a noncollapsed orbit without guessing a
    # transition-state normal mode.
    # The energy is not available here; use the middle of the sampled core.
    centre = len(core) // 2
    span = min(len(core), max(4, half))
    start = max(0, min(len(core) - span, centre - span // 2))
    sample = core[start:start + span]
    parameter = np.linspace(0.0, 1.0, len(sample))
    target = np.linspace(0.0, 1.0, half)
    folded_half = np.empty((half,) + sample.shape[1:])
    for atom in range(sample.shape[1]):
        for component in range(3):
            folded_half[:, atom, component] = np.interp(target, parameter, sample[:, atom, component])
    return np.concatenate([folded_half, folded_half[::-1]], axis=0)


def _instanton_core(run, core, options):
    """Optimize a thermal instanton, or return centroid core with diagnostics."""
    from ...core.constants import KB_AU

    temperature = 1.0 / (KB_AU * run.beta)
    details = {"temperature_kelvin": float(temperature), "method": "instanton"}
    try:
        crossover = float(crossover_temperature(run.provider, run.system.geometry,
                                                run.system.masses))
        details["crossover_temperature_kelvin"] = crossover
    except Exception as error:
        details["crossover_temperature_error"] = str(error)
        crossover = options.get("crossover_temperature")
        if crossover is not None:
            crossover = float(crossover)
            details["crossover_temperature_kelvin"] = crossover
    if crossover is not None and temperature >= crossover:
        details.update({"fallback": "centroid", "fallback_reason": "temperature_at_or_above_crossover"})
        return core, details
    beads = int(options.get("instanton_beads") or run.nbeads or 16)
    # Keep the requested ring size explicit in the persisted diagnostics.  A
    # folded half-ring is what the path builder consumes, but the full bead
    # number is the quantity needed to reproduce an optimizer run and to
    # interpret the physical mode count.
    seed = _instanton_seed_from_core(core, beads)
    details["requested_bead_number"] = beads
    details["bead_number"] = int(len(seed))
    try:
        result = optimize_instanton(run.provider, run.system.masses, temperature, seed,
                                    transition_state=run.system.geometry,
                                    max_iterations=int(options.get("instanton_max_iterations", 200)),
                                    raise_on_failure=False)
    except Exception as error:
        message = str(error)
        reason = ("temperature_at_or_above_crossover"
                  if "temperature below crossover" in message.lower()
                  else "optimizer_failure")
        details.update({"fallback": "centroid", "fallback_reason": reason, "error": message})
        return core, details
    details.update({"converged": bool(result.converged), "gradient_max": float(result.gradient_max),
                    "negative_modes": int(result.negative_modes),
                    "physical_negative_modes": int(result.negative_modes)})
    if not result.converged:
        details.update({"fallback": "centroid", "fallback_reason": "optimizer_not_converged",
                        "optimizer_message": str(result.message)})
        return core, details
    orbit = np.asarray(result.path_bohr, dtype=float)
    folded = orbit[:len(orbit) // 2]
    # Orient the folded chain from reactants to products to match assemble's
    # continuation convention.
    masses = run.cartesian_masses
    if np.linalg.norm((folded[0] - core[0]).ravel() * np.sqrt(masses)) > \
            np.linalg.norm((folded[-1] - core[0]).ravel() * np.sqrt(masses)):
        folded = folded[::-1]
    details.update({"folded_beads": int(len(folded)), "fallback": None,
                    "core_source": "optimized folded half-ring"})
    return folded, details


# Where the core of the reaction path comes from (``path.source``).  The
# default is the minimum-energy path: the normal-cut adiabatic model and the
# reaction-path Hamiltonian assume one, and a centroid core is a thermal
# average, not a geometry (before 0.2.x the default was "centroid").
PATH_SOURCES = frozenset({"centroid", "centroid_all", "bead_weighted", "least_action", "instanton",
                          "mep", "pmf_minimum"})


def build_path(run: RateRun, options: Mapping[str, Any]):
    """Build and extend a reaction path selected by ``path.source``.

    Centroid-based cores (thermal averages of the umbrella windows):
    ``centroid`` (historical; orientation-locked windows only),
    ``centroid_all`` (every window, the full sampled PMF range),
    ``bead_weighted``, ``least_action`` and ``instanton``.  Potential-based
    cores, free of centroid contraction (:mod:`.subspace_paths`): ``mep``
    (IRC from the refined saddle) and ``pmf_minimum`` (minimum of ``V`` on
    every window's ``xi`` surface).  All of them use the same
    :func:`assemble_reaction_path` continuation and therefore the same
    asymptotic reference geometry and potential.  ``options['product_drop_kt']``
    (set by the pipeline from ``quantum.product_drop_kt``) lets the product
    continuation end in a well that deep below the barrier top.
    """
    options = dict(options or {})
    source = str(options.get("source", "mep")).lower()
    if source not in PATH_SOURCES:
        raise ValueError(f"path.source must be one of {sorted(PATH_SOURCES)}")
    if source == "mep" and (getattr(run, "root", None) is None or not (Path(run.root) / "centroid_path.npz").is_file()):
        from ...analysis.subspace_paths import mep_core

        core, details = mep_core(run, options)
        sampled = {"source": source, "mep": details}
        return None, None, *_assemble(run, core, options, sampled)
    mean = mean_path_from_rate_run(run.root)
    # The locked mask also feeds the sampled curvature x width diagnostic.
    mask = mean.locked(factor=float(options.get("spread_factor", 2.0)))
    sampled = {"source": source, "windows": int(len(mean.xi)), "locked_windows": int(mask.sum()),
               "orientation_spread": np.asarray(mean.orientation_spread).tolist()}
    if source in ("mep", "pmf_minimum"):
        from ...analysis.subspace_paths import mep_core, pmf_minimum_core

        if source == "mep":
            core, details = mep_core(run, options)
        else:
            core, details = pmf_minimum_core(run, mean.xi, options)
        sampled[source] = details
        return mean, mask, *_assemble(run, core, options, sampled)
    selected = np.ones(len(mean.xi), dtype=bool) if source == "centroid_all" else mask
    indices = _ordered_locked_indices(mean, selected)
    centroids = np.asarray(mean.mean_centroid[indices] if hasattr(mean, "mean_centroid")
                           else mean.path(selected), dtype=float)
    core = centroids.reshape(int(selected.sum()), -1)
    xi_core = np.sort(mean.xi[selected])
    sampled["locked_xi" if source != "centroid_all" else "window_xi"] = [float(v) for v in xi_core]
    if len(core) < 2:
        raise ValueError("fewer than two orientation-locked windows; add umbrella windows near the transition state")

    if source == "bead_weighted":
        core, details = _bead_weighted_core(mean, mask, run.system.masses)
        core = core.reshape(len(core), -1)
        sampled["bead_weighted"] = details
    elif source == "instanton":
        core, details = _instanton_core(run, core.reshape(len(core), -1, 3), options)
        core = np.asarray(core).reshape(len(core), -1)
        sampled["instanton"] = details

    smoothing = options.get("smoothing")
    if smoothing and len(core) >= 5 and source != "instanton":
        # Fit xbar(xi) against the sampling coordinate itself: window means
        # carry transverse noise, and a chord-length parametrization of noisy
        # points zig-zags.  Local quadratic regression in xi, evaluated on a
        # uniform xi grid, gives a smooth, monotonically parametrized core.
        bandwidth = float(smoothing) * 2.0 * float(np.median(np.diff(xi_core)))
        if bandwidth <= 0:
            raise ValueError("locked reaction-coordinate windows must have distinct xi values")
        grid = np.linspace(xi_core[0], xi_core[-1], 4 * len(xi_core))
        fitted = np.empty((len(grid), core.shape[1]))
        for i, centre in enumerate(grid):
            delta = xi_core - centre
            weight = np.sqrt(np.exp(-0.5 * (delta / bandwidth) ** 2))
            design = np.column_stack([np.ones_like(delta), delta, delta * delta]) * weight[:, None]
            fitted[i] = np.linalg.lstsq(design, core * weight[:, None], rcond=None)[0][0]
        # Local fits are one-sided at the ends; drop half a bandwidth there
        # and let the continuation take over.
        inner = (grid >= xi_core[0] + 0.5 * bandwidth) & (grid <= xi_core[-1] - 0.5 * bandwidth)
        core = fitted[inner] if inner.sum() >= 4 else fitted
        sampled["smoothing_bandwidth_xi"] = bandwidth
    if source == "least_action":
        # Optimize the same smoothed core used by the centroid source.  Any
        # smoothing after the scan would change the selected action and path.
        core, details = _least_action_core(core.reshape(len(core), -1, 3), run, options)
        core = np.asarray(core).reshape(len(core), -1)
        sampled["least_action"] = details
    return mean, mask, *_assemble(run, core, options, sampled)


def _assemble(run, core, options, sampled):
    """Continue a core to both ends and record where the core came from."""
    # A product continuation may end in a well once it lies as far below the
    # barrier as the quantum box absorbs products (quantum.product_drop_kt).
    # A reactant continuation that falls into a pre-reaction complex climbs
    # out along decreasing xi, to the rate's own reactant reference xi = 0
    # (fragments R_inf apart) unless path.reactant_xi says otherwise.
    drop_kt = options.get("product_drop_kt")
    ref_kt = float(options.get("reference_kt", 0.3))
    path, info = assemble_reaction_path(
        core, run.energy, run.gradient, run.cartesian_masses, step=float(options.get("step", 10.0)),
        max_steps=None if options.get("max_steps") is None else int(options["max_steps"]), rigid_body=_rigid(run),
        asymptote_tolerance=float(options.get("asymptote_tolerance", 1e-6)),
        patience=int(options.get("asymptote_patience", 50)),
        product_well_drop=None if drop_kt is None else float(drop_kt) / run.beta,
        product_asymptote_tolerance=None if drop_kt is None else ref_kt / run.beta,
        reactant_coordinate=lambda x: run.xi_value_gradient(x),
        reactant_target=float(options.get("reactant_xi", 0.0)),
    )
    info.update(sampled)
    return path, info


def _arc(path, masses):
    mw = path * np.sqrt(masses)
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(mw, axis=0), axis=1))]


def _dividing_arc(run, path, arc):
    xi = np.array([run.xi(p) for p in path])
    above = np.flatnonzero(xi >= run.xi_star)
    if not len(above) or above[0] == 0:
        return float(arc[int(np.argmin(abs(xi - run.xi_star)))]), xi
    k = above[0]
    w = (run.xi_star - xi[k - 1]) / (xi[k] - xi[k - 1])
    return float(arc[k - 1] + w * (arc[k] - arc[k - 1])), xi


def _truncation_offset(options, beta):
    """Truncation energy above the energy floor: max(truncation_kt / beta, truncation_min).

    The removed DVR points are hard walls; the rate converges once the margin above
    the valley floor is about six quanta of the stiffest transverse mode, which
    ``truncation_min`` (Eh) enforces independently of temperature.
    """
    return max(float(options["truncation_kt"]) / beta, float(options.get("truncation_min", 0.0) or 0.0))


def _hessian_step(options, masses):
    """Mass-weighted finite-difference step for a Cartesian displacement in bohr.

    A unit mass-weighted displacement moves an atom by ``1/sqrt(m)``; a fixed
    mass-weighted step of 1e-3 is therefore ~2e-5 bohr for hydrogen, where the
    gradient difference of a soft mode is comparable to the evaluation noise
    of a fitted (single-precision) potential and the sign of a small
    transverse curvature is not determined.
    """
    return float(options.get("hessian_displacement", 5e-3)) * float(np.sqrt(np.min(masses)))


def _model_provenance(path_info, validity, **extra):
    """What the validity gates need to travel with a model to its correction."""
    provenance = dict(extra)
    if path_info is not None:
        provenance["path_termination"] = {
            "reactant": path_info.get("reactant_termination"),
            "product": path_info.get("product_termination"),
        }
    provenance["validity_policy"] = validity_policy(validity)
    return provenance


def path_model(run: RateRun, path, options: Mapping[str, Any], *, path_source: str = "centroid"):
    """1D vibrationally adiabatic model on the arc length of the assembled path.

    ``options['path_info']`` (from :func:`build_path`) and ``options['validity']``
    travel into the model provenance, where the validity gates read them.
    """
    masses = run.cartesian_masses
    path_info, validity = options.get("path_info"), dict(options.get("validity") or {})
    arc = _arc(path, masses)
    energies = np.array([run.energy(p) for p in path])
    spacing = options.get("spacing_1d")
    if spacing is None:
        emax = float(np.ptp(energies)) + 30.0 / run.beta
        spacing = 0.5 * np.pi / np.sqrt(2.0 * emax) / float(options.get("refinement", 3))
    axis = np.arange(0.0, arc[-1] - 1e-9, float(spacing))
    rate_surface, _ = _dividing_arc(run, path, arc)
    # Bennett--Chandler needs a dividing surface the dynamics must cross: use
    # the barrier top of V_S (the quantum rate does not depend on it).
    environment = options.get("environment", "adiabatic")
    model = project_path_subspace(
        run.energy, run.gradient, path, masses, axis, environment=environment,
        dividing_surface=None, rigid_body=_rigid(run),
        beta=run.beta if environment == "free_energy" else None,
        curvature=options.get("curvature", "none"),
        provenance=_model_provenance(path_info, validity, path_source=str(path_source)),
        zero_point=options.get("zero_point", "harmonic"),
        dvr_points=options.get("dvr_points", 81),
        dvr_half_width=options.get("dvr_half_width"),
        dvr_spacing=options.get("dvr_spacing"),
        finite_difference_step=_hessian_step(options, masses),
        soft_mode_frequency=float(validity.get("soft_mode_frequency", 2.3e-4)),
    )
    surface = model.dividing_surface
    fraction = float(options["absorber_fraction"])
    model_axis = model.axes[0]
    length = model_axis[-1] - model_axis[0]
    # Both rates are normalized per unit length on the reference slice, which
    # must lie in the free reactant channel.  As for the 2D model this is
    # judged on the potential along the path: V_S also carries the zero-point
    # energy of soft fragment rotations, whose noise is of order 0.3 kT at
    # low temperature.
    mismatch = _density_mismatch(arc, energies, run.beta)
    reactant_default = min(fraction * length, 0.85 * max(float(surface - model_axis[0]), 0.0))
    reactant = _reactant_reference(model_axis, np.interp(model_axis, arc, energies), surface,
                                   reactant_default, min(0.05 * length, 0.1 * max(float(surface - model_axis[0]), 0.0)),
                                   run.beta,
                                   float(options.get("reference_kt", 0.3)),
                                   mismatch=np.interp(model_axis, arc, mismatch),
                                   density_tolerance=float(options.get("reference_density_tolerance", 1e-2)))
    reference = reactant["reference"]
    model = type(model)(model.axes, model.values, model.masses, model.dividing_surface, model.reactant,
                        reference, dict(model.provenance, reactant_reference=reactant),
                        model.function, model.gradient, model.metric, model.bare_values)
    product_default = min(fraction * length, 0.85 * max(float(model_axis[-1] - surface), 0.0))
    product_cap = _product_cap(model_axis, model.values, surface, product_default,
                               float(options.get("product_drop_kt", 15.0)) / run.beta)
    if product_cap["width"] < fraction * length:
        # The product channel ends in a well: absorb from where it is committed.
        product_reference = model_axis[-1] - product_cap["width"]
    else:
        product_reference = model_axis[-1] - (fraction + 0.05) * length
    widths = (reactant["width"], product_cap["width"])
    cap_width = widths[0] if widths[0] == widths[1] else list(widths)
    thresholds = [float(np.interp(reference, model_axis, model.values)),
                  float(np.interp(product_reference, model_axis, model.values))]
    floor = max(thresholds) - float(options["threshold_margin"]) / run.beta
    quantum = {"cap_width": cap_width, "energy_floor": floor, "dense_limit": int(options["dense_limit"])}
    info = {"grid_points": int(len(model_axis)), "spacing": float(model.spacing[0]), "dividing_surface": surface,
            "rate_dividing_surface_arc": rate_surface,
            "reactant_reference": reference, "channel_thresholds": thresholds, "energy_floor": floor,
            "product_absorber": product_cap,
            "model_construction": dict(model.provenance)}
    return model, quantum, info


def _density_mismatch(arc, energies, beta):
    """Leading quantum correction to the reactant density along the path.

    Both rates of ``C_S`` are normalized per unit length on the reference
    slice: the quantum rate by the quantum (or classical) density, the RPMD
    rate by the centroid density.  They agree only where the channel is
    free.  On a slope they differ at order hbar^2 (Wigner--Kirkwood:
    ``rho_Q / rho_cl = 1 - beta^2 V''/12 + beta^3 V'^2/24``, the centroid
    density has ``- beta^2 V''/24``; unit mass, hbar = 1, mass-weighted arc),
    which does not cancel in ``C_S``.  Returns
    ``beta^2 |V''| / 12 + beta^3 V'^2 / 24`` at the path points: at the
    0.3 kT edge of an Eckart-like tail at 300 K it is ~0.1, a 5% error in
    ``C_S`` on the curved-valley test model.
    """
    arc, energies = np.asarray(arc, dtype=float), np.asarray(energies, dtype=float)
    first = np.gradient(energies, arc)
    second = np.gradient(first, arc)
    return beta**2 * np.abs(second) / 12.0 + beta**3 * first**2 / 24.0


def _free_channel(energies, mismatch, beta, reference_kt, density_tolerance):
    """Path points in the free reactant channel: flat to ``reference_kt`` and quantum-free."""
    energies = np.asarray(energies, dtype=float)
    return (np.abs(energies - energies[0]) <= float(reference_kt) / float(beta)) & \
        (np.asarray(mismatch, dtype=float) <= float(density_tolerance))


def _reactant_reference(axis, values, surface, default_width, gap, beta, reference_kt, *, mismatch=None,
                        density_tolerance=1e-2):
    """Reactant absorber and reference slice of a 1D path model.

    The default absorber covers ``default_width`` from the reactant end and
    the reference slice lies ``gap`` beyond it.  The slice must be in the
    free reactant channel: the potential along the path (``values`` on the
    model axis) there within ``reference_kt`` (in kT) of its value at the
    reactant end, and the quantum correction to the density (``mismatch``,
    :func:`_density_mismatch`) below ``density_tolerance``.  If the default slice is not, the slice
    moves to the last point of the flat channel that starts at the reactant
    end and the absorber shrinks in front of it (``rule = "free_channel"``).
    With no flat channel long enough to hold an absorber
    (``rule = "not_free"``) the default placement is kept and the path gate
    rejects the model.
    """
    values = np.asarray(values, dtype=float)
    mismatch = np.zeros_like(values) if mismatch is None else np.asarray(mismatch, dtype=float)
    default = float(axis[0] + default_width + gap)
    free = _free_channel(values, mismatch, beta, reference_kt, density_tolerance) & (axis < surface)

    def record(reference, width, rule):
        offset = abs(float(np.interp(reference, axis, values)) - float(values[0]))
        return {"reference": float(reference), "width": float(width), "rule": rule,
                "offset_kt": offset * float(beta), "reference_kt": float(reference_kt),
                "density_mismatch": float(np.interp(reference, axis, mismatch)),
                "density_tolerance": float(density_tolerance)}

    k_default = int(np.clip(np.searchsorted(axis, default), 0, len(axis) - 1))
    if free[: k_default + 1].all():
        return record(default, default_width, "default")
    flat = free
    last = int(np.argmin(flat)) - 1 if not flat.all() else len(axis) - 1
    width = float(axis[last] - axis[0] - gap) if last >= 0 else 0.0
    if width >= 4.0 * float(axis[1] - axis[0]):
        return record(axis[last], width, "free_channel")
    return record(default, default_width, "not_free")


def _product_cap(axis, values, surface, default, drop):
    """Product absorber of a 1D path model: ``default`` wide unless the channel ends sooner.

    Products are committed once ``V_S`` has fallen ``drop`` below its value
    at the dividing surface (the 2D model uses the same rule).  When the path
    ends in a product well closer to that point than ``default``, the
    absorber covers only the committed part of the well; otherwise it keeps
    the default width, so models whose product channel runs on are unchanged.
    """
    values = np.asarray(values, dtype=float)
    top = float(np.interp(surface, axis, values))
    committed = np.flatnonzero((axis > surface) & (values <= top - drop))
    if not len(committed):
        return {"width": float(default), "committed_arc": None, "rule": "default"}
    start = float(axis[committed[0]])
    available = float(axis[-1] - start)
    if available >= default:
        return {"width": float(default), "committed_arc": start, "rule": "default"}
    if available < 4.0 * float(axis[1] - axis[0]):
        # Too few grid points to absorb anything: keep the default and let the
        # solver reject an absorber that reaches the dividing surface.
        return {"width": float(default), "committed_arc": start, "rule": "product_well_unresolved"}
    return {"width": available, "committed_arc": start, "rule": "committed_product_well"}


def _saved_model_matches_options(saved: SubspaceCorrection, dimension: int,
                                 subspace_options: Mapping[str, Any]) -> bool:
    """Guard ``output.reuse`` against silently reusing a different H_S.

    The correction record stores :meth:`SubspaceModel.describe`, including the
    path construction provenance.  A selector change (harmonic/RPH/DVR), or a
    DVR grid change, changes H_S and therefore invalidates an old C_S record.
    Older records predate ``zero_point`` and are treated as historical
    harmonic projections for backwards compatibility.
    """
    construction = dict(saved.model.get("construction", {}))
    if int(saved.dimension) != int(dimension):
        return False
    expected_anchor = subspace_options.get("anchor", "none")
    diagnostics = getattr(saved, "diagnostics", None) or {}
    saved_anchor = "skeleton" if isinstance(diagnostics.get("instanton_anchor"), Mapping) else "none"
    if saved_anchor != expected_anchor:
        return False
    if dimension == 1:
        expected_environment = subspace_options.get("environment", "adiabatic")
        if construction.get("environment", "adiabatic") != expected_environment:
            return False
        expected_zero_point = subspace_options.get("zero_point", "harmonic")
        if construction.get("zero_point", "harmonic") != expected_zero_point:
            return False
        if expected_zero_point in ("rph", "dvr") and construction.get("zero_point_definition") != "linear-normal-cuts-v2":
            return False
        if expected_zero_point == "dvr":
            if construction.get("dvr_points") != subspace_options.get("dvr_points", 81):
                return False
            for key in ("dvr_half_width", "dvr_spacing"):
                old, new = construction.get(key), subspace_options.get(key)
                if old is None or new is None:
                    if old is not None or new is not None:
                        return False
                elif not np.isclose(float(old), float(new), rtol=0.0, atol=1e-14):
                    return False
    elif construction.get("environment", "adiabatic") != subspace_options.get("environment", "adiabatic"):
        return False
    elif construction.get("model_2d", "plane") != subspace_options.get("model_2d", "rph"):
        return False
    return True


def _in_plane_threshold(model, center, direction, *, window=0.05):
    """Lowest level of ``V_S`` across one channel along an in-plane line.

    The line through ``center`` along ``direction`` is restricted to the
    contiguous segment around ``center`` with ``V <= V(center) + window``
    (hartree), so a hairpin's other channel, which the same line may cross,
    is excluded.  Unit mass (mass-weighted coordinates).
    """
    step = 0.5 * float(min(model.spacing))
    extent = float(np.linalg.norm([a[-1] - a[0] for a in model.axes]))
    s = np.arange(-extent, extent + step, step)
    points = center[None, :] + s[:, None] * direction[None, :]
    inside = np.all((points >= [a[0] for a in model.axes]) & (points <= [a[-1] for a in model.axes]), axis=1)
    s, points = s[inside], points[inside]
    values = model.energy(points)
    middle = int(np.argmin(abs(s)))
    cap = values[middle] + window
    lo = hi = middle
    while lo > 0 and values[lo - 1] <= cap:
        lo -= 1
    while hi < len(s) - 1 and values[hi + 1] <= cap:
        hi += 1
    segment = slice(lo, hi + 1)
    if hi - lo < 8:
        raise ValueError("channel cross-section too short for a threshold; enlarge the 2D grid")
    levels = np.linalg.eigvalsh(sinc_dvr_kinetic(s[segment], 1.0) + np.diag(values[segment]))
    return float(levels[0])


def _product_absorber_start(energies, k_ts, beta, drop_kt, reference_kt):
    """Path index where the 2D product absorber starts, and the criterion that placed it.

    Products are absorbed once the path has dropped ``drop_kt`` kT below its
    maximum beyond the dividing surface (``product_drop``).  A channel cannot
    drop further than to its own asymptote: once ``drop_kt`` kT exceeds that
    drop (a thermoneutral or endothermic reaction at high temperature; H + H2
    on BKMP2 above about 320 K with 15 kT), the absorber starts where the
    product channel has settled within ``reference_kt`` kT of its asymptote
    (``product_asymptote``), the same criterion as the reactant reference
    slice.  The former fallback, the last path point, is kept only when
    neither criterion is met (``path_end``): the path length is set by the
    asymptote tolerance of the continuation, not by the physics, and the box
    (and the dense grid) jumped there discontinuously in temperature.  The
    earlier of the two points is used, so the threshold
    ``max(top - drop, end + tolerance)`` is continuous in temperature.
    """
    energies = np.asarray(energies, dtype=float)
    n = len(energies)
    k_ts = int(k_ts)
    top_index = k_ts + int(np.argmax(energies[k_ts:])) if k_ts < n else int(np.argmax(energies))
    top, end = float(energies[top_index]), float(energies[-1])
    drop, tolerance = float(drop_kt) / beta, float(reference_kt) / beta
    index = np.arange(n)
    found = {}
    dropped = np.flatnonzero((index > k_ts) & (energies < top - drop))
    if len(dropped):
        found["product_drop"] = int(dropped[0])
    # First point after which the channel stays within the tolerance of its asymptote.
    unsettled = np.flatnonzero(np.abs(energies - end) > tolerance)
    settled = int(unsettled[-1]) + 1 if len(unsettled) else 0
    if top_index < settled < n:
        found["product_asymptote"] = settled
    criterion = min(found, key=found.get) if found else "path_end"
    k_p = found.get(criterion, n - 1)
    return k_p, {"criterion": criterion, "index": int(k_p), "path_points": int(n),
                 "top_energy": top, "end_energy": end, "drop": drop, "available_drop": top - end,
                 "asymptote_tolerance": tolerance, "energy_above_end": float(energies[k_p] - end)}


def plane_model(run: RateRun, path, direction, options: Mapping[str, Any]):
    """2D plane through the TS: rate dividing-surface normal x curvature normal."""
    path_info, validity = options.get("path_info"), dict(options.get("validity") or {})
    from scipy.spatial import cKDTree

    masses = run.cartesian_masses
    sqrt_m = np.sqrt(masses)
    ts = np.asarray(run.system.geometry, dtype=float).ravel()
    rigid = rigid_modes(ts, masses, _rigid(run))
    e0 = run.xi_gradient(ts) / sqrt_m
    e0 -= rigid @ (rigid.T @ e0)
    e0 /= np.linalg.norm(e0)
    mw_path = (path - ts) * sqrt_m
    # Second axis: principal direction of the path displacement orthogonal to
    # the dividing-surface normal (and the rigid-body modes).  For a planar
    # path, e.g. a collinear atom transfer, this is exactly its plane.  The
    # curvature-normal candidate is reported as a cross-check.
    displaced = mw_path - np.outer(mw_path @ e0, e0)
    displaced -= (displaced @ rigid) @ rigid.T
    _, _, vt = np.linalg.svd(displaced, full_matrices=False)
    e1 = vt[0] - (vt[0] @ e0) * e0
    e1 /= np.linalg.norm(e1)
    candidate = np.asarray(direction, dtype=float)
    candidate = candidate - rigid @ (rigid.T @ candidate) - (candidate @ e0) * e0
    candidate_overlap = float(abs(candidate @ e1) / max(np.linalg.norm(candidate), 1e-300))
    plane = np.column_stack([mw_path @ e0, mw_path @ e1])
    off_plane = mw_path - plane @ np.vstack([e0, e1])
    off_plane = np.array([v - (r := rigid_modes(p, masses, _rigid(run))) @ (r.T @ v)
                          for v, p in zip(off_plane, path, strict=False)])
    residual = np.linalg.norm(off_plane, axis=1)
    arc = _arc(path, masses)
    energies = np.array([run.energy(p) for p in path])
    surface_arc, _ = _dividing_arc(run, path, arc)
    k_ts = int(np.argmin(abs(arc - surface_arc)))
    beta = run.beta
    # Box along the path.  C_S needs the quantum and RPMD rates normalized on
    # the same reference slice, so the slice only has to lie where the
    # reactant channel is (nearly) free, not at the asymptote: the first
    # point, going out from the TS, within `reference_kt` of the asymptote.
    # Absorbers are two de Broglie wavelengths long; products are absorbed
    # once the path has dropped `product_drop_kt` below its maximum or, if the
    # channel cannot drop that far, once it is within `reference_kt` of its
    # asymptote (`_product_absorber_start`).
    # The free channel that starts at the reactant end (not the last flat
    # point before the TS, which for a profile with a pre-reaction complex
    # can lie between the complex and the TS).
    free = _free_channel(energies[:k_ts], _density_mismatch(arc, energies, beta)[:k_ts], beta,
                         float(options.get("reference_kt", 0.3)),
                         float(options.get("reference_density_tolerance", 1e-2)))
    k_ref = (int(np.argmin(free)) - 1) if not free.all() else k_ts - 1
    if k_ref < 0:
        raise ValueError("the path has no free reactant channel for the 2D reference slice")
    reference_arc = float(arc[k_ref])
    thermal_wavelength = 2.0 * np.pi / np.sqrt(2.0 / beta)
    absorb_lo = reference_arc - 0.25 * thermal_wavelength
    box_lo = absorb_lo - 2.0 * thermal_wavelength
    k_p, product_absorber = _product_absorber_start(energies, k_ts, beta, float(options.get("product_drop_kt", 15.0)),
                                                    float(options.get("reference_kt", 0.3)))
    top = product_absorber["top_energy"]
    product_absorber["arc"] = float(arc[k_p])
    product_wavelength = 2.0 * np.pi / np.sqrt(2.0 * max(top - energies[-1], 1.0 / beta))
    absorb_hi = float(arc[k_p])
    box_hi = absorb_hi + 2.0 * product_wavelength
    inside = (arc >= box_lo) & (arc <= box_hi)
    padding = options.get("padding")
    if padding is None:
        padding = 40.0
    # The absorbers run to box_lo / box_hi, which can lie beyond the ends of
    # the path (a reference slice near the reactant end): continue the path
    # straight along its end directions, for the box and for the arc length
    # the absorber is keyed to.
    out_start = plane[0] - plane[1]
    out_start /= np.linalg.norm(out_start)
    out_end = plane[-1] - plane[-2]
    out_end /= np.linalg.norm(out_end)
    ends = np.vstack([plane[0] + max(arc[0] - box_lo, 0.0) * out_start,
                      plane[-1] + max(box_hi - arc[-1], 0.0) * out_end])
    lo = np.vstack([plane[inside], ends]).min(axis=0) - padding
    hi = np.vstack([plane[inside], ends]).max(axis=0) + padding
    spacing = options.get("spacing_2d")
    floor_guess = float(max(energies[k_ref], energies[-1]))
    if spacing is None:
        # Transfer axis: a third of the narrowest transverse width along the
        # path (harmonic, in-plane); path axis: a quarter of the shortest de
        # Broglie wavelength up to the truncation energy.
        widths = []
        for k in np.flatnonzero(inside)[::5]:
            t = plane[min(k + 1, len(arc) - 1)] - plane[max(k - 1, 0)]
            n = np.array([-t[1], t[0]]) / np.linalg.norm(t)
            v = (n[0] * e0 + n[1] * e1)
            dx = 1e-3 * v / sqrt_m
            curvature = v @ ((run.gradient(path[k] + dx) - run.gradient(path[k] - dx)) / 2e-3 / sqrt_m)
            if curvature > 0:
                widths.append(1.0 / np.sqrt(2.0 * np.sqrt(curvature)))
        sigma = float(min(widths)) if widths else 5.0
        emax = (floor_guess - energies[inside].min()) + _truncation_offset(options, beta)
        spacing = [sigma / 3.0, max(sigma / 3.0, 0.5 * np.pi / np.sqrt(2.0 * emax))]
    spacing = np.broadcast_to(np.asarray(spacing, dtype=float), (2,))
    # One V_S for both halves of C_S: it is projected on a grid `refinement`
    # times finer than the quantum DVR grid.  The DVR uses every
    # `refinement`-th node (exact V_S values); RPMD uses the cubic spline of
    # the fine grid, which resolves the narrow transverse valleys that a
    # spline through the DVR nodes alone would ring across.
    refinement = max(1, int(options.get("refinement", 3)))
    fine = spacing / refinement
    counts = [int(np.ceil((hi[i] - lo[i]) / spacing[i])) * refinement + 1 for i in range(2)]
    axes = [lo[i] + fine[i] * np.arange(counts[i]) for i in range(2)]
    h_step = _hessian_step(options, masses)

    def _in_plane_normal_frequency(k_idx):
        t = plane[min(k_idx + 1, len(arc) - 1)] - plane[max(k_idx - 1, 0)]
        t_norm = float(np.linalg.norm(t))
        if t_norm <= 0.0:
            return 0.0
        n = np.array([-t[1], t[0]]) / t_norm
        v = n[0] * e0 + n[1] * e1
        dx = h_step * v / sqrt_m
        curv = float(v @ ((run.gradient(path[k_idx] + dx) - run.gradient(path[k_idx] - dx)) / (2.0 * h_step) / sqrt_m))
        return float(np.sqrt(max(curv, 0.0)))

    omega_ref = _in_plane_normal_frequency(k_ref)
    omega_div = _in_plane_normal_frequency(k_ts)
    soft_freq = float(validity.get("soft_mode_frequency", 2.3e-4))
    skip = (floor_guess + max(2.0 * _truncation_offset(options, run.beta), 6.0 * max(omega_ref, omega_div)) + 0.05)
    environment = options.get("environment", "adiabatic")
    fine_model, bath_arrays = project_linear_subspace(
        run.energy, run.gradient, ts, masses, np.column_stack([e0, e1]), axes,
        environment=environment, dividing_surface=0.0, rigid_body=_rigid(run),
        skip_above=skip, wall_energy=skip + 1.0,
        finite_difference_step=h_step,
        beta=run.beta if environment == "free_energy" else None,
        soft_mode_frequency=soft_freq,
        _return_bath_arrays=True,
    )
    reference_point = np.array([np.interp(reference_arc, arc, plane[:, 0]), np.interp(reference_arc, arc, plane[:, 1])])
    reference_point[0] = _grid_reference(fine_model.axes[0][::refinement], reference_point[0])
    provenance = dict(fine_model.provenance, plane_basis=[e0.tolist(), e1.tolist()], refinement=refinement,
                      model_2d="plane", soft_mode_frequency=soft_freq,
                      transverse_frequencies={"reference": omega_ref, "dividing_surface": omega_div},
                      **_model_provenance(path_info, validity))
    rpmd_model = type(fine_model)(fine_model.axes, fine_model.values, fine_model.masses, 0.0, "asymptotic",
                                  float(reference_point[0]), provenance,
                                  bare_values=fine_model.bare_values)
    model = type(fine_model)(tuple(a[::refinement] for a in fine_model.axes),
                             fine_model.values[::refinement, ::refinement], fine_model.masses, 0.0, "asymptotic",
                             float(reference_point[0]), provenance,
                             bare_values=(None if fine_model.bare_values is None
                                          else fine_model.bare_values[::refinement, ::refinement]))
    tree = cKDTree(plane)
    width_lo, width_hi = absorb_lo - box_lo, box_hi - absorb_hi
    strength = 30.0 * np.sqrt(2.0 / run.beta)

    def _projected_arc(points):
        _, index = tree.query(points)
        s = arc[index].copy()
        # Beyond the path ends the arc length continues along the end directions
        # (it used to stop at the end point, cutting the absorber ramp short:
        # reactant waves reflected off the grid edge, k_QM 22% low on the
        # curved-valley test model).
        first, last = index == 0, index == len(arc) - 1
        s[first] = arc[0] - np.maximum((points[first] - plane[0]) @ out_start, 0.0)
        s[last] = arc[-1] + np.maximum((points[last] - plane[-1]) @ out_end, 0.0)
        return s

    def absorber(points):
        s = _projected_arc(points)
        eps = np.zeros(len(points))
        left = (s < absorb_lo) & (points[:, 0] < -float(spacing[0]))
        right = (s > absorb_hi) & (points[:, 0] > float(spacing[0]))
        eps[left] = strength / width_lo * ((absorb_lo - s[left]) / width_lo) ** 2
        eps[right] = strength / width_hi * ((s[right] - absorb_hi) / width_hi) ** 2
        return eps

    def tangent_normal(at):
        k = int(np.clip(np.searchsorted(arc, at), 1, len(arc) - 2))
        t = plane[k + 1] - plane[k - 1]
        t /= np.linalg.norm(t)
        return np.array([plane[k, 0], plane[k, 1]]), np.array([-t[1], t[0]])

    thresholds = []
    product_reference = min(absorb_hi + product_wavelength, float(arc[-1]))
    for at in (reference_arc, product_reference):
        center, normal = tangent_normal(at)
        thresholds.append(_in_plane_threshold(rpmd_model, center, normal))
    floor = max(thresholds) - float(options["threshold_margin"]) / run.beta
    truncation = floor + _truncation_offset(options, run.beta)
    if environment in ("adiabatic", "free_energy") and fine_model.provenance.get("complement_dimension", 0) > 0:
        fine_pts = fine_model.grid_points().reshape(-1, 2)
        s_fine = _projected_arc(fine_pts).reshape(fine_model.shape)
        in_channel = (s_fine >= reference_arc) & (s_fine <= absorb_hi)
        active_bath = _linear_bath_stability(
            fine_model.axes, fine_model.values, *bath_arrays,
            soft_mode_frequency=soft_freq, active_mask=in_channel, active_energy_ceiling=truncation,
        )
        provenance.update(active_bath)
        rpmd_model.provenance.update(active_bath)
        model.provenance.update(active_bath)
    quantum = {"absorber": absorber, "normalization": "slice", "energy_floor": floor,
               "truncation_energy": truncation, "dense_limit": int(options["dense_limit"])}
    retained = int(np.sum(model.values <= truncation))
    info = {"shape": list(model.shape), "spacing": spacing.tolist(), "retained_points": retained,
            "rpmd_grid_shape": list(rpmd_model.shape), "refinement": refinement,
            "curvature_normal_in_plane_overlap": candidate_overlap,
            "path_off_plane_max": float(residual.max()), "path_off_plane_rms": float(np.sqrt(np.mean(residual**2))),
            "absorber_arc": [float(absorb_lo), float(absorb_hi)], "box_arc": [float(box_lo), float(box_hi)],
            "reference_arc": reference_arc, "reactant_reference": float(reference_point[0]),
            "channel_thresholds": thresholds, "energy_floor": floor, "truncation_energy": truncation,
            "product_absorber": product_absorber,
            "model_construction": {k: v for k, v in model.provenance.items() if k != "significant_unstable"}}
    return model, quantum, info, rpmd_model


def _grid_reference(axis0, reference):
    """The axis-0 node of the quantum (DVR) grid nearest ``reference``.

    The quantum rate is normalized on the DVR grid line nearest the reference
    slice and the ring-polymer TI starts exactly at the reference.  Unless
    the reference is a node, the two normalize on different slices, which
    matters wherever the channel is only flat to ``reference_kt``.  The RPMD
    grid is ``refinement`` times finer and contains every DVR node.
    """
    axis0 = np.asarray(axis0, dtype=float)
    return float(axis0[int(np.argmin(np.abs(axis0 - float(reference))))])


def _barrier_peak_index(energies, arc=None, target_arc=None) -> int:
    """Interior barrier index by topographic prominence (handles submerged barriers)."""
    arr = np.asarray(energies, dtype=float)
    if len(arr) < 3:
        return int(np.argmax(arr))
    prom = arr - np.maximum(np.minimum.accumulate(arr), np.minimum.accumulate(arr[::-1])[::-1])
    peaks = [
        i for i in range(1, len(arr) - 1)
        if arr[i] >= arr[i - 1] and arr[i] >= arr[i + 1]
        and (arr[i] > arr[i - 1] or arr[i] > arr[i + 1])
    ]
    if not peaks:
        return int(np.argmax(arr))
    max_prom = max(float(prom[i]) for i in peaks)
    prominent = [i for i in peaks if float(prom[i]) >= max(1e-6, 0.05 * max_prom)] or peaks
    if arc is not None and target_arc is not None:
        return min(prominent, key=lambda i: abs(float(arc[i]) - float(target_arc)))
    return max(prominent, key=lambda i: float(prom[i]))


def _rph_product_start(energies, k_top, beta, drop_kt, reference_kt):
    """First path index where products are committed (as for the 2D plane model, issue #195).

    The earlier of: ``drop_kt`` below the barrier top, or settled within
    ``reference_kt`` of the product end; the last point if neither.
    """
    energies = np.asarray(energies, dtype=float)
    top, end = float(energies[k_top]), float(energies[-1])
    index = np.arange(len(energies))
    found = {}
    dropped = np.flatnonzero((index > k_top) & (energies < top - float(drop_kt) / beta))
    if len(dropped):
        found["product_drop"] = int(dropped[0])
    unsettled = np.flatnonzero(np.abs(energies - end) > float(reference_kt) / beta)
    settled = int(unsettled[-1]) + 1 if len(unsettled) else 0
    if k_top < settled < len(energies):
        found["product_asymptote"] = settled
    criterion = min(found, key=found.get) if found else "path_end"
    return found.get(criterion, len(energies) - 1), criterion


def _run_batch_energy(run):
    """Return a vectorized ``configs -> energies`` callable for ``run`` when safe."""
    run_dict = getattr(run, "__dict__", {})
    if (isinstance(run, RateRun) and "energy" in run_dict
            and "energies" not in run_dict and "energy_batch" not in run_dict):
        return None
    for attr in ("energies", "energy_batch"):
        fn = getattr(run, attr, None)
        if callable(fn):
            return fn
    provider = getattr(run, "provider", None)
    if (_rigid(run) and provider is not None
            and callable(getattr(provider, "evaluate", None))
            and "energy" not in run_dict):
        n_atoms = len(np.asarray(run.system.masses))

        def _eval_batch(configs):
            arr = np.asarray(configs, dtype=float)
            frames = arr.reshape(-1, n_atoms, 3)
            if len(frames) == 0:
                return np.empty(0, dtype=float)
            result = provider.evaluate(frames)
            out = np.asarray(result.energy, dtype=float).reshape(len(frames))
            status = getattr(result, "status", None)
            if status is not None:
                bad = np.asarray(status).reshape(len(frames)) != 0
                if np.any(bad):
                    out = out.copy()
                    out[bad] = np.nan
            return out

        return _eval_batch
    return None


def _ribbon_fold(development, arcs, normal_curvature, start, stop) -> dict:
    """Largest ``|kappa| * sigma`` between ``start`` and ``stop`` on the path.

    The ribbon coordinates ``x = w(s) + q n(s)`` fold at ``q = 1 / kappa``.  The
    transverse ground state has width ``sigma = 1 / sqrt(2 omega_n)``, so with
    ``kappa * sigma`` near one the fold lies inside the wavefunction and the RPH
    Hamiltonian does not describe the system there (the large-curvature regime).
    """
    arcs = np.asarray(arcs, dtype=float)
    keep = (arcs >= start) & (arcs <= stop) & (np.asarray(normal_curvature) > 0)
    if not keep.any():
        return {"max_curvature_width": None, "arc": None, "radius": None, "width": None}
    kappa = np.abs(np.interp(arcs[keep], development.s, development.kappa))
    width = 1.0 / np.sqrt(2.0 * np.sqrt(np.asarray(normal_curvature)[keep]))
    product = kappa * width
    k = int(np.argmax(product))
    return {"max_curvature_width": float(product[k]), "arc": float(arcs[keep][k]),
            "radius": float(1.0 / kappa[k]) if kappa[k] > 0 else None, "width": float(width[k]),
            "definition": "max |kappa| / sqrt(2 omega_n) from the reference slice to the product absorber"}


def rph_model(run: RateRun, path, options: Mapping[str, Any]):
    """2D reaction-path Hamiltonian on the MEP: arc length x the curvature normal (:mod:`.subspace_rph`).

    The ribbon ``x(s, q) = w(s) + q n(s)`` around the path, with ``n`` a
    Bishop normal chosen to carry the curvature near the barrier, is unrolled
    into a plane, where the reaction-path kinetic energy is flat; corner
    cutting is then an ordinary 2D tunnelling path.  The box runs from the
    reactant reference slice -- the end of the flat channel that starts at
    the reactant end, judged on the path potential within ``reference_kt`` --
    to two de Broglie wavelengths past the product absorber (products are
    committed ``product_drop_kt`` below the barrier, or where the channel has
    settled).  Absorbers are keyed to arc length; the rates are normalized on
    the reference slice, and the dividing line passes through the barrier
    top.  The developed plane is turned so that axis 0 bisects the path
    direction at the reference slice and at the product absorber start
    (falling back to the barrier tangent when they are nearly opposite); the
    path must advance along axis 0 through the whole box.
    """
    from ...analysis.subspace_rph import develop_path, project_rph_values, rph_bath

    path_info, validity = options.get("path_info"), dict(options.get("validity") or {})
    masses = run.cartesian_masses
    beta = run.beta
    rigid = _rigid(run)
    environment = options.get("environment", "adiabatic")
    arc = _arc(path, masses)
    energies = np.array([run.energy(p) for p in path])
    try:
        div_arc, _ = _dividing_arc(run, path, arc)
    except Exception:
        div_arc = None
    k_top = _barrier_peak_index(energies, arc=arc, target_arc=div_arc)
    if not 0 < k_top < len(path) - 1:
        raise ValueError("the RPH model needs a barrier inside the path")
    free = _free_channel(energies[:k_top], _density_mismatch(arc, energies, beta)[:k_top], beta,
                         float(options.get("reference_kt", 0.3)),
                         float(options.get("reference_density_tolerance", 1e-2)))
    k_ref = (int(np.argmin(free)) - 1) if not free.all() else k_top - 1
    if k_ref < 0:
        raise ValueError("the path has no free reactant channel for the 2D reference slice")
    reference_arc, top_arc = float(arc[k_ref]), float(arc[k_top])
    k_p, product_rule = _rph_product_start(energies, k_top, beta, float(options.get("product_drop_kt", 15.0)),
                                           float(options.get("reference_kt", 0.3)))
    thermal_wavelength = 2.0 * np.pi / np.sqrt(2.0 / beta)
    product_wavelength = 2.0 * np.pi / np.sqrt(2.0 * max(energies[k_top] - energies[-1], 1.0 / beta))
    absorb_lo = reference_arc - 0.25 * thermal_wavelength
    box_lo = absorb_lo - 2.0 * thermal_wavelength
    absorb_hi = float(arc[k_p])
    box_hi = absorb_hi + 2.0 * product_wavelength
    padding = float(options.get("padding") or 40.0)
    extend = max(0.0, -box_lo, box_hi - float(arc[-1])) + padding
    weights = np.exp(-beta * np.maximum(energies[k_top] - energies, 0.0))
    development = develop_path(path, masses, rigid_body=rigid, weights=weights, extend=extend)

    # Axis 0 bisects the reactant reference and product absorber tangents so
    # symmetric bends (e.g. 120 deg triatomic exchange) keep +/-60 deg advance.
    def _bisector_axis(dev):
        _, t_ref, _ = dev.point(reference_arc)
        _, t_top, _ = dev.point(top_arc)
        _, t_prod, _ = dev.point(absorb_hi)
        candidate = t_ref[0] + t_prod[0]
        if np.linalg.norm(candidate) < 1e-2 or float(candidate @ t_top[0]) <= 0.0:
            return t_top[0]
        return candidate

    axis = _bisector_axis(development)
    development.orient(top_arc, axis)
    inside = (development.s >= box_lo) & (development.s <= box_hi)
    advance = development.tangent2[inside, 0]
    if advance.min() <= 0.05:
        raise ValueError("the developed path does not advance along axis 0 through the box (it turns by "
                         f"{development.record['turn_angle_degrees']:.0f} degrees); the RPH model needs a "
                         "smaller box or the plane model")
    # Bath on the path, at most ~200 Hessians.
    count = int(min(200, max(20, (box_hi - box_lo) / 2.0)))
    bath_arcs = np.linspace(box_lo, box_hi, count)
    bath = rph_bath(run.gradient, development, bath_arcs, masses, rigid_body=rigid, environment=environment,
                    beta=beta, displacement=float(options.get("hessian_displacement", 5e-3)),
                    soft_mode_frequency=float(validity.get("soft_mode_frequency", 2.3e-4)))
    positive = bath["normal_curvature"][bath["normal_curvature"] > 0]
    sigma = float(np.min(1.0 / np.sqrt(2.0 * np.sqrt(positive)))) if positive.size else 5.0
    ribbon_fold = _ribbon_fold(development, bath_arcs, bath["normal_curvature"], reference_arc, absorb_hi)
    # Exclude flat asymptotic regions where soft hindered-rotation/translation
    # modes have near-zero curvature and would inflate half_width into empty space.
    soft_freq = float(validity.get("soft_mode_frequency", 2.3e-4))
    ref_kt = float(options.get("reference_kt", 0.3))
    k_min_r = k_ref + int(np.argmin(energies[k_ref:k_top + 1]))
    k_min_p = k_top + int(np.argmin(energies[k_top:k_p + 1]))
    e_top = float(energies[k_top])
    e_min_r, e_min_p = float(energies[k_min_r]), float(energies[k_min_p])
    e_asym_r, e_asym_p = float(energies[k_ref]), float(energies[k_p])
    bath_energies = np.interp(bath_arcs, arc, energies)
    e_floor_side = np.where(bath_arcs <= top_arc, e_min_r, e_min_p)
    e_asym_side = np.where(bath_arcs <= top_arc, e_asym_r, e_asym_p)
    in_barrier = (
        (bath_arcs >= float(arc[k_min_r]))
        & (bath_arcs <= float(arc[k_min_p]))
        & (bath_energies >= e_floor_side + 0.2 * (e_top - e_floor_side))
    )
    in_complex = (
        (bath_arcs >= reference_arc)
        & (bath_arcs <= absorb_hi)
        & (bath_energies <= e_asym_side - max(ref_kt, 1.0) / beta)
    )
    active_region = in_barrier | in_complex
    if not np.any(active_region):
        active_region = np.arange(len(bath_arcs)) == int(np.argmin(np.abs(bath_arcs - top_arc)))
    bound_curvature_floor = max((2.0 * soft_freq) ** 2, 1.0e-6)
    bound_positive = bath["normal_curvature"][active_region & (bath["normal_curvature"] > bound_curvature_floor)]
    half_width = max(
        padding,
        6.0 * float(np.max(1.0 / np.sqrt(2.0 * np.sqrt(bound_positive)))) if bound_positive.size else padding,
    )
    emax = float(np.ptp(energies[(arc >= box_lo) & (arc <= box_hi)])) + _truncation_offset(options, beta)
    spacing = options.get("spacing_2d")
    if spacing is None:
        # A third of the narrowest width of the n mode on both axes: in the
        # developed plane the axes mix the path and the n mode wherever the
        # path bends, and a de Broglie spacing along axis 0 (as in the plane
        # model) left the curved-valley test model 15% off its full rate.
        spacing = [min(sigma / 3.0, 0.5 * np.pi / np.sqrt(2.0 * emax))] * 2
    spacing = np.broadcast_to(np.asarray(spacing, dtype=float), (2,))
    _, t_ends, _ = development.point([box_lo, box_hi])

    def _endcap_pad(t_vec):
        ax, ay = abs(float(t_vec[0])), abs(float(t_vec[1]))
        return half_width * (min(ax, ay) / max(max(ax, ay), 1e-12))

    pad_lo, pad_hi = _endcap_pad(t_ends[0]), _endcap_pad(t_ends[1])
    needed_extend = max(0.0, -(box_lo - pad_lo), (box_hi + pad_hi) - float(arc[-1])) + 1.5 * half_width
    if needed_extend > extend + 1e-9:
        extend = needed_extend
        development = develop_path(path, masses, rigid_body=rigid, weights=weights, extend=extend)
        axis = _bisector_axis(development)
        development.orient(top_arc, axis)
    edge = development.s[(development.s >= box_lo - pad_lo) & (development.s <= box_hi + pad_hi)]
    c, _, normal = development.point(edge)
    corners = np.vstack([c + half_width * normal, c - half_width * normal])
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    refinement = max(1, int(options.get("refinement", 3)))
    fine = spacing / refinement
    counts = [int(np.ceil((hi[i] - lo[i]) / spacing[i])) * refinement + 1 for i in range(2)]
    axes = [lo[i] + fine[i] * np.arange(counts[i]) for i in range(2)]
    reference_point, _, _ = development.point(reference_arc)
    surface_point, _, _ = development.point(top_arc)
    reference_point[0, 0] = _grid_reference(axes[0][::refinement], reference_point[0, 0])
    floor_guess = float(max(energies[k_ref], energies[-1]))
    omega_ref = float(np.sqrt(max(float(np.interp(reference_arc, bath_arcs, bath["normal_curvature"])), 0.0)))
    omega_div = float(np.sqrt(max(float(np.interp(top_arc, bath_arcs, bath["normal_curvature"])), 0.0)))
    skip = floor_guess + max(2.0 * _truncation_offset(options, beta), 6.0 * max(omega_ref, omega_div)) + 0.05
    values, bare = project_rph_values(run.energy, development, axes, bath, arc_range=(box_lo, box_hi),
                                      half_width=half_width, wall_energy=skip + 1.0, return_bare=True,
                                      batch_potential=_run_batch_energy(run))
    bare_used = bare if environment != "frozen" else None
    provenance = dict(environment=environment, model_2d="rph", refinement=refinement,
                      bath_stable=bath["bath_stable"], significant_unstable=bath["significant_unstable"],
                      unstable_characters=bath["unstable_characters"],
                      minimum_complement_curvature=bath["minimum_complement_curvature"],
                      soft_complement_points=bath["soft_complement_points"],
                      soft_mode_frequency=soft_freq,
                      transverse_frequencies={"reference": omega_ref, "dividing_surface": omega_div},
                      captured_curvature=development.captured_curvature, ribbon_fold=ribbon_fold,
                      **_model_provenance(path_info, validity))
    rpmd_model = SubspaceModel(tuple(axes), values, (1.0, 1.0), float(surface_point[0, 0]), "asymptotic",
                               float(reference_point[0, 0]), provenance, bare_values=bare_used)
    model = SubspaceModel(tuple(a[::refinement] for a in axes), values[::refinement, ::refinement], (1.0, 1.0),
                          float(surface_point[0, 0]), "asymptotic", float(reference_point[0, 0]), provenance,
                          bare_values=None if bare_used is None else bare_used[::refinement, ::refinement])
    width_lo, width_hi = absorb_lo - box_lo, box_hi - absorb_hi
    strength = 30.0 * np.sqrt(2.0 / beta)

    div_x = float(surface_point[0, 0])

    def absorber(points):
        pts = np.atleast_2d(np.asarray(points, dtype=float))
        s_point, _ = development.locate(pts)
        eps = np.zeros(len(pts))
        left = (s_point < absorb_lo) & (pts[:, 0] < div_x - float(spacing[0]))
        right = (s_point > absorb_hi) & (pts[:, 0] > div_x + float(spacing[0]))
        eps[left] = strength / width_lo * np.minimum((absorb_lo - s_point[left]) / width_lo, 1.0) ** 2
        eps[right] = strength / width_hi * np.minimum((s_point[right] - absorb_hi) / width_hi, 1.0) ** 2
        return eps

    thresholds = []
    product_reference = min(absorb_hi + product_wavelength, float(arc[-1]))
    for at in (reference_arc, product_reference):
        center, _, normal_at = development.point(at)
        thresholds.append(_in_plane_threshold(rpmd_model, center[0], normal_at[0]))
    floor = max(thresholds) - float(options["threshold_margin"]) / beta
    truncation = floor + _truncation_offset(options, beta)
    quantum = {"absorber": absorber, "normalization": "slice", "energy_floor": floor,
               "truncation_energy": truncation, "dense_limit": int(options["dense_limit"])}
    info = {"model_2d": "rph", "shape": list(model.shape), "spacing": spacing.tolist(),
            "retained_points": int(np.sum(model.values <= truncation)), "rpmd_grid_shape": list(rpmd_model.shape),
            "refinement": refinement, "development": development.record,
            "captured_curvature": development.captured_curvature, "half_width": half_width,
            "absorber_arc": [float(absorb_lo), float(absorb_hi)], "box_arc": [float(box_lo), float(box_hi)],
            "product_absorber": product_rule, "reference_arc": reference_arc, "barrier_arc": top_arc,
            "reactant_reference": float(reference_point[0, 0]), "dividing_surface": float(surface_point[0, 0]),
            "channel_thresholds": thresholds, "energy_floor": floor, "truncation_energy": truncation,
            "model_construction": {k: v for k, v in provenance.items() if k != "significant_unstable"}}
    return model, quantum, info, rpmd_model


def _auto_rpmd_md_time(model: SubspaceModel | None, beta: float, nbeads: int) -> dict | None:
    """Bound automatic RPMD recrossing duration inside open gridded channels.

    When ``rpmd.md_time`` is omitted, :func:`ring_polymer_rate` defaults to
    ``0.3 * L * sqrt(beta * m_0)`` (thermal diffusion across the whole box).
    On a barrier-crossing subspace grid, committed trajectories accelerate down
    ``Delta V`` to ``v ~ sqrt(2 * Delta V + 2 / beta)`` and overrun compact
    channel ends long after ``kappa(t)`` has plateaued (~6-8 ``1 / omega_b``).

    Returns ``None`` whenever ``model`` is analytic, carries a position-dependent
    metric, has no resolved interior barrier, or has an outward-rising boundary
    slope on either side -- preserving the full default propagation so genuinely
    truncated or walled boxes still fail the ``grid`` validity gate.  Even on
    open channels, ``md_time`` is never reduced below the barrier-recrossing
    floor ``c_min / omega_b`` (4 in 1D, 6 in 2D/3D), so boxes too short to hold
    barrier recrossing still exit and fail ``outside_grid``.
    """
    if model is None or getattr(model, "function", None) is not None or getattr(model, "metric", None) is not None:
        return None
    axis0 = np.asarray(model.axes[0], dtype=float)
    m0 = float(model.masses[0])
    beta = float(beta)
    if len(axis0) < 8 or not np.isfinite(beta) or beta <= 0.0 or not np.isfinite(m0) or m0 <= 0.0:
        return None
    default_time = 0.3 * float(axis0[-1] - axis0[0]) * float(np.sqrt(beta * m0))
    if not np.isfinite(default_time) or default_time <= 0.0:
        return None

    n0 = len(axis0)
    i_div = int(np.argmin(np.abs(axis0 - float(model.dividing_surface))))
    if not (2 <= i_div <= n0 - 3):
        return None

    values = np.asarray(model.values, dtype=float)
    if model.dimension == 1:
        v_valley = values.copy()
        s_valley = (axis0 - axis0[i_div]) * np.sqrt(m0)
        i_lo, i_hi = 0, n0 - 1
    else:
        wmax = float(values.max())
        has_wall = np.count_nonzero(values == wmax) >= 4
        trans_shape = values.shape[1:]
        coords = np.zeros((n0, model.dimension), dtype=float)
        coords[:, 0] = axis0 * np.sqrt(m0)
        v_valley = np.empty(n0, dtype=float)

        if model.dimension == 2:
            axis1 = np.asarray(model.axes[1], dtype=float)
            n1 = len(axis1)
            center1 = 0.0 if axis1[0] <= 0.0 <= axis1[-1] else 0.5 * float(axis1[0] + axis1[-1])
            row_div = values[i_div]
            local_mins = [
                j for j in range(1, n1 - 1)
                if row_div[j] <= row_div[j - 1] and row_div[j] <= row_div[j + 1]
                and (not has_wall or row_div[j] < wmax - 1e-9 * max(1.0, abs(wmax)))
            ]
            j_div = (min(local_mins, key=lambda j: abs(float(axis1[j]) - center1))
                     if local_mins else int(np.argmin(row_div)))
            div_idx = (j_div,)
        else:
            div_idx = np.unravel_index(int(np.argmin(values[i_div])), trans_shape)

        v_valley[i_div] = float(values[(i_div, *div_idx)])
        if has_wall and v_valley[i_div] >= wmax:
            return None
        for a, idx_a in enumerate(div_idx):
            coords[i_div, a + 1] = float(model.axes[a + 1][idx_a]) * np.sqrt(float(model.masses[a + 1]))

        dx0 = float(axis0[1] - axis0[0]) * np.sqrt(m0)
        radii = [
            max(6, int(np.ceil(6.0 * dx0 / (float(model.spacing[a + 1]) * np.sqrt(float(model.masses[a + 1]))))))
            for a in range(model.dimension - 1)
        ]

        def _track(indices):
            prev = div_idx
            last_valid = i_div
            for i in indices:
                slices = tuple(
                    slice(max(0, prev[a] - radii[a]), min(trans_shape[a], prev[a] + radii[a] + 1))
                    for a in range(model.dimension - 1)
                )
                sub = values[(i, *slices)]
                local = np.unravel_index(int(np.argmin(sub)), sub.shape)
                cur = tuple(slices[a].start + local[a] for a in range(len(local)))
                val = float(values[(i, *cur)])
                if has_wall and val >= wmax:
                    break
                v_valley[i] = val
                for a, idx_a in enumerate(cur):
                    coords[i, a + 1] = float(model.axes[a + 1][idx_a]) * np.sqrt(float(model.masses[a + 1]))
                prev = cur
                last_valid = i
                if any(cur[a] == 0 or cur[a] == trans_shape[a] - 1 for a in range(len(cur))):
                    break
            return last_valid

        i_lo = _track(range(i_div - 1, -1, -1))
        i_hi = _track(range(i_div + 1, n0))
        if i_div - i_lo < 3 or i_hi - i_div < 3:
            return None

        sub_coords = coords[i_lo:i_hi + 1].copy()
        win = min(7, max(1, len(sub_coords) // 12))
        if win >= 3:
            if win % 2 == 0:
                win += 1
            pad = win // 2
            kernel = np.ones(win, dtype=float) / win
            for d_idx in range(1, model.dimension):
                padded = np.pad(sub_coords[:, d_idx], pad, mode="edge")
                sub_coords[:, d_idx] = np.convolve(padded, kernel, mode="valid")
        seg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(sub_coords, axis=0), axis=1))]
        s_valley = np.zeros(n0, dtype=float)
        s_valley[i_lo:i_hi + 1] = seg - seg[i_div - i_lo]

    v_div = float(v_valley[i_div])
    v_left = v_valley[i_lo:i_div + 1][::-1]
    u_left = -s_valley[i_lo:i_div + 1][::-1]
    v_right = v_valley[i_div:i_hi + 1]
    u_right = s_valley[i_div:i_hi + 1]
    if u_left[-1] <= 0.0 or u_right[-1] <= 0.0:
        return None

    from ...analysis.subspace_rpmd import EDGE_SLOPE_TOLERANCE as _EDGE_SLOPE_TOLERANCE

    v_min_l, v_min_r = float(np.min(v_left)), float(np.min(v_right))
    if v_div - max(v_min_l, v_min_r) <= 0.5 / beta:
        return None
    slope_scale = beta * float(np.sqrt(beta))
    for u_side, v_side in ((u_left, v_left), (u_right, v_right)):
        u_max = float(u_side[-1])
        du_step = float(np.median(np.diff(u_side))) if len(u_side) > 1 else u_max
        v_inner_wide = float(np.interp(0.85 * u_max, u_side, v_side))
        if float(v_side[-1]) - v_inner_wide > 0.5 / beta:
            return None
        for span in (0.15 * u_max, max(4.0 * du_step, 0.08 * u_max)):
            u_inner = max(0.0, u_max - span)
            if u_max - u_inner <= 0.0:
                continue
            mask_tail = u_side >= u_inner
            u_tail = (np.r_[u_inner, u_side[mask_tail]]
                      if float(u_side[mask_tail][0]) > u_inner else u_side[mask_tail])
            v_tail = np.interp(u_tail, u_side, v_side)
            if len(u_tail) >= 3 and np.ptp(u_tail) > 0.0:
                slope = float(np.polyfit(u_tail, v_tail, 1)[0])
            else:
                slope = (float(v_side[-1]) - float(np.interp(u_inner, u_side, v_side))) / (u_max - u_inner)
            if slope_scale * slope > _EDGE_SLOPE_TOLERANCE:
                return None

    i_peak = i_lo + _barrier_peak_index(v_valley[i_lo:i_hi + 1], arc=s_valley[i_lo:i_hi + 1], target_arc=0.0)
    if not (i_lo < i_peak < i_hi):
        return None
    v_top = float(v_valley[i_peak])
    cap_drop = min(0.20 * max(v_top - max(v_min_l, v_min_r), 1e-12), 3.0 / beta)
    lo_c = hi_c = i_peak
    while lo_c > i_lo and v_valley[lo_c - 1] >= v_top - cap_drop:
        lo_c -= 1
    while hi_c < i_hi and v_valley[hi_c + 1] >= v_top - cap_drop:
        hi_c += 1
    lo_c = min(lo_c, max(i_lo, i_peak - 2))
    hi_c = max(hi_c, min(i_hi, i_peak + 2))
    if hi_c - lo_c < 2:
        return None
    ds_cap = s_valley[lo_c:hi_c + 1] - s_valley[i_peak]
    if np.ptp(ds_cap) <= 0.0:
        return None
    a2 = float(np.polyfit(ds_cap, v_valley[lo_c:hi_c + 1], 2)[0])
    if not np.isfinite(a2) or a2 >= -1e-16:
        return None
    omega_b = float(np.sqrt(-2.0 * a2))

    # Exact free P-bead ring-polymer coordinate variance: beta * (1 - 1/P^2) / 12.
    p = max(1, int(nbeads))
    sigma_bead = float(np.sqrt(beta * (1.0 - 1.0 / (p * p)) / 12.0)) if p > 1 else 0.0
    r_bead = 2.0 * sigma_bead

    from scipy.integrate import trapezoid

    exit_times = []
    for u_side, v_side in ((u_left, v_left), (u_right, v_right)):
        u_stop = float(u_side[-1]) - r_bead
        if u_stop <= 0.0:
            exit_times.append(0.0)
            continue
        mask = u_side < u_stop
        u_seg = np.r_[u_side[mask], u_stop]
        v_seg = np.interp(u_seg, u_side, v_side)
        speed = np.sqrt(2.0 * np.maximum(v_div + 3.0 / beta - v_seg, 0.5 / beta))
        exit_times.append(float(trapezoid(1.0 / speed, u_seg)))

    t_exit = min(exit_times)
    t_min = (4.0 if model.dimension == 1 else 6.0) / omega_b
    t_target = (8.0 if model.dimension == 1 else 10.0) / omega_b
    bounded = min(default_time, max(t_min, min(t_target, t_exit)))
    return {
        "md_time": float(bounded),
        "default_md_time": float(default_time),
        "barrier_frequency": omega_b,
        "min_plateau_time": float(t_min),
        "target_plateau_time": float(t_target),
        "edge_transit_time": float(t_exit),
        "bead_margin": float(r_bead),
    }


def _rpmd_options(options, run, model=None):
    rpmd = {k: v for k, v in options.items() if k != "nbeads"}
    nbeads = int(options.get("nbeads") or run.nbeads)
    if model is not None and rpmd.get("md_time") is None:
        auto = _auto_rpmd_md_time(model, run.beta, nbeads)
        if auto is not None and auto["md_time"] < auto["default_md_time"]:
            rpmd["md_time"] = auto["md_time"]
    return rpmd, nbeads


def pipeline_identity(root, options):
    """Bind cached factors to samples, geometry, PES files and numerical settings."""
    from ... import __version__
    from ...core.io import file_sha256, fingerprint_payload, referenced_files

    names = ("input/resolved.json", "input/system.json", "preparation.json", "centroid_path.npz", "rate_pmf.json")
    files = {name: file_sha256(root / name) for name in names if (root / name).is_file()}
    saved = json.loads((root / "input" / "resolved.json").read_text(encoding="utf-8"))
    numerical = {k: v for k, v in options.items()
                 if k not in {"enabled", "mode", "reuse", "output", "source"}}
    # Hash the implementations too: a source checkout can change without a
    # version bump, and its old numerical result must not silently be reused.
    pkg_root = Path(__file__).resolve().parents[2]
    analysis = pkg_root / "analysis"
    implementation = {"subspace_pipeline.py": file_sha256(Path(__file__).resolve())}
    for name in ("subspace_model.py", "subspace_rph.py", "subspace_quantum.py",
                 "subspace_rpmd.py", "subspace_correction.py", "centroid_path.py"):
        implementation[name] = file_sha256(analysis / name)
    implementation["instanton.py"] = file_sha256(pkg_root / "engine" / "instanton.py")
    return fingerprint_payload({"schema": 1, "version": __version__, "files": files,
                                "potential_files": referenced_files({"potential": saved["potential"]}),
                                "options": numerical, "implementation": implementation})


_SUBSPACE_SECTIONS = {
    "source": {"rate_run"},
    "path": set(DEFAULTS["path"]) | {
        "mep_displacement", "ts_gradient_tolerance", "pmf_constraint_tolerance",
        "instanton_beads", "instanton_max_iterations", "crossover_temperature",
    },
    "subspace": set(DEFAULTS["subspace"]),
    "validity": set(DEFAULTS["validity"]) | {
        "submerged_surface", "max_submerged_kt", "folded_ribbon", "max_curvature_width",
    },
    "quantum": set(DEFAULTS["quantum"]) | {"memory_limit_mb"},
    "rpmd": set(DEFAULTS["rpmd"]) | {
        "leapfrog_steps", "hmc_dt", "md_dt", "md_time", "plateau_fraction", "bootstrap",
        "backend", "threads",
    },
    "output": set(DEFAULTS["output"]),
    "execution": {
        "backend", "cpus", "workers", "blas_threads", "memory_limit_mb", "checkpoint_dir", "resume",
    },
}


def read_specification(specification):
    from ...config.input_schema import InputError, unknown_fields

    base = None
    if isinstance(specification, (str, Path)):
        path = Path(specification)
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".json":
            spec = json.loads(text)
        else:
            import tomllib

            spec = tomllib.loads(text)
        base = path.resolve().parent
    else:
        if not isinstance(specification, Mapping):
            raise InputError("subspace-correct specification must be a table/object")
        spec = dict(specification)
    if not isinstance(spec, Mapping):
        raise InputError("subspace-correct specification must be a table/object")
    unknown = set(spec) - set(_SUBSPACE_SECTIONS)
    if unknown:
        raise unknown_fields(unknown, set(_SUBSPACE_SECTIONS), "subspace-correct")
    for section, value in spec.items():
        if section == "execution" and value is None:
            continue
        if not isinstance(value, Mapping):
            hint = ", e.g. [source] rate_run = 'path/to/run'" if section == "source" else ""
            raise InputError(f"subspace-correct '{section}' must be a table{hint}")
        bad = set(value) - _SUBSPACE_SECTIONS[section]
        if bad:
            raise unknown_fields(bad, _SUBSPACE_SECTIONS[section], section)
    return _merge(DEFAULTS, spec), base


def _prepare_pipeline(options, base, reuse_key, run=None):
    """Open the saved run (or bind an in-memory ``run``) before any model is built."""
    owned = run is None
    if owned:
        source = options["source"].get("rate_run")
        if not source:
            raise ValueError("source.rate_run is required")
        source = Path(source)
        if base is not None and not source.is_absolute():
            source = base / source
        run = load_rate_run(source)
    out_dir = options["output"].get("directory")
    if out_dir:
        out_dir = Path(out_dir)
    elif getattr(run, "root", None) is not None:
        out_dir = Path(run.root) / "subspace"
    else:
        raise ValueError("output.directory is required when running from an in-memory RateRun")
    if base is not None and not out_dir.is_absolute():
        out_dir = base / out_dir
    try:
        if reuse_key is None:
            root_path = getattr(run, "root", None)
            if root_path is not None and (Path(root_path) / "input" / "resolved.json").is_file():
                reuse_key = pipeline_identity(Path(root_path), options)
            else:
                reuse_key = "in_memory_run"
        return {"run": run, "owned_run": owned, **_build_cases(run, out_dir, options, base, reuse_key)}
    except BaseException:
        if owned:
            _close_run(run)
        raise


def _build_cases(run, out_dir, options, base, reuse_key):
    """Build the path and subspace models and list the corrections still to solve."""
    from ...core.io import file_sha256

    out_dir.mkdir(parents=True, exist_ok=True)
    mean, mask, path, path_info = build_path(
        run, dict(options["path"], product_drop_kt=options["quantum"].get("product_drop_kt", 15.0),
                  reference_kt=options["quantum"].get("reference_kt", 0.3)))
    np.save(out_dir / "path.npy", path)
    threshold = float(options["subspace"]["threshold"])
    sampled_cw = None
    if mean is not None:
        try:
            sampled_cw = mean.curvature_width(mask, threshold=threshold)
        except ValueError as error:
            sampled_cw = {"error": str(error)}
    static_cw = _static_curvature_width(run, path, threshold)
    sampled_max = sampled_cw.get("maximum", 0.0) if isinstance(sampled_cw, dict) else 0.0
    verdict = 2 if max(static_cw["maximum"], sampled_max or 0.0) > threshold else 1
    requested = options["subspace"]["dimension"]
    dimensions = [1, 2] if requested == "auto" and verdict == 2 else ([1] if requested == "auto" else
                                                                     ([int(requested)] if np.ndim(requested) == 0 else
                                                                      [int(d) for d in requested]))
    rpmd_options, nbeads = _rpmd_options(options["rpmd"], run)
    explicit_md_time = options["rpmd"].get("md_time") is not None
    corrections, models, cases = {}, {}, {}
    validity = dict(options.get("validity") or {})
    diagnose = validity.get("on_invalid", "stop") == "diagnose"
    if validity.get("on_invalid", "stop") not in ("stop", "diagnose"):
        raise ValueError("validity.on_invalid must be 'stop' or 'diagnose'")
    rejected, escalation, capacity = {}, None, {}
    gating = {"path_info": path_info, "validity": validity,
              "hessian_displacement": options["subspace"].get("hessian_displacement", 5e-3)}
    budget = None
    if options.get("execution") is not None:
        from .execution import _options as execution_options

        budget = execution_options(options["execution"])["memory_limit_mb"]

    def admit(dimension, case, info):
        """Gate a model on what is known before any rate is solved (path, bath, truncation, solver capacity).

        A model whose solves cannot run (route or memory) is refused here,
        with its plan, also under ``on_invalid = "diagnose"``: solving it
        would only fail later.
        """
        rpmd_target = case.get("rpmd_model") if case.get("rpmd_model") is not None else case["model"]
        auto_md = None if explicit_md_time else _auto_rpmd_md_time(rpmd_target, case["beta"], case["nbeads"])
        case_rpmd = dict(case.get("rpmd_options") or {})
        if auto_md is not None and auto_md["md_time"] < auto_md["default_md_time"]:
            case_rpmd["md_time"] = auto_md["md_time"]
        case = dict(case, rpmd_options=case_rpmd)
        if auto_md is not None:
            info["auto_rpmd_md_time"] = auto_md
        plan = _solver_plan(dimension, case, budget, explicit_md_time=explicit_md_time, auto_md_time=auto_md)
        info["solver_plan"] = plan
        gates = validity_gates(case["model"].provenance, quantum_diagnostics=plan)
        if not plan["feasible"]:
            capacity[dimension] = plan
            gates = _with_solver_gate(gates, plan)
        info["validity"] = gates
        models[dimension] = info
        if plan["feasible"] and (gates["valid"] or diagnose):
            cases[dimension] = case
        else:
            rejected[dimension] = gates
        return gates

    # With an execution table the task scheduler owns reuse through its own
    # identity-checked checkpoints; saved C_S records are reused only on the
    # ordinary sequential route.
    previous_anchor = None
    if options["output"].get("reuse") and options.get("execution") is None:
        previous = {}
        report_path = out_dir / "subspace_pipeline.json"
        if report_path.is_file():
            try:
                loaded = json.loads(report_path.read_text(encoding="utf-8"))
                previous = loaded if isinstance(loaded, dict) else {}
            except (OSError, ValueError):
                pass  # A damaged report is not reusable evidence.
        matched = reuse_key is None or previous.get("reuse_key") == reuse_key
        if matched and isinstance(previous.get("instanton_anchor"), Mapping):
            previous_anchor = previous["instanton_anchor"]
        for d in list(dimensions) if matched else []:
            record = out_dir / f"C_S_{d}d.json"
            if not record.is_file():
                continue
            if reuse_key is not None and previous.get("correction_files", {}).get(record.name) != file_sha256(record):
                continue
            try:
                saved = SubspaceCorrection.read(record)
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if (saved.dimension == d and saved.nbeads == nbeads
                    and np.isclose(saved.beta, run.beta, rtol=1e-9, atol=0)
                    and _saved_model_matches_options(saved, d, options["subspace"])):
                corrections[d] = saved
                models[d] = previous.get("models", {}).get(str(d), {"reused": True})
                dimensions.remove(d)
    if 1 in dimensions:
        environment = {k: options["subspace"].get(k) for k in
                       ("environment", "curvature", "zero_point", "dvr_points", "dvr_half_width", "dvr_spacing")}
        model1, quantum1, info1 = path_model(
            run, path, {**options["quantum"], **environment, **gating},
            path_source=path_info.get("source", "mep"),
        )
        gates1 = admit(1, dict(model=model1, beta=run.beta, nbeads=nbeads, quantum_options=quantum1,
                               rpmd_options=rpmd_options), info1)
        bath = [g for g in gates1["gates"] if g["gate"] == "bath" and not g["passed"] and not g["overridden"]]
        if bath and requested == "auto" and 2 not in dimensions and 2 not in corrections:
            # An unstable normal plane means a transverse coordinate is not a
            # bath mode of this path: it belongs in S, whatever kappa*rho says.
            dimensions.append(2)
            escalation = {"from": 1, "to": 2, "reason": bath[0]["reason"]}
    if 2 in dimensions:
        candidate = None
        if isinstance(sampled_cw, dict) and "candidate_direction" in sampled_cw and sampled_max >= static_cw["maximum"]:
            candidate = np.asarray(sampled_cw["candidate_direction"])
        if candidate is None:
            candidate = np.asarray(static_cw["candidate_direction"])
        environment = {"environment": options["subspace"].get("environment", "adiabatic")}
        if options["subspace"].get("model_2d", "rph") == "rph":
            model2, quantum2, info2, rpmd_model2 = rph_model(run, path, {**options["quantum"], **environment, **gating})
        else:
            model2, quantum2, info2, rpmd_model2 = plane_model(run, path, candidate,
                                                               {**options["quantum"], **environment, **gating})
        admit(2, dict(model=model2, beta=run.beta, nbeads=nbeads, quantum_options=quantum2,
                      rpmd_options=rpmd_options, rpmd_model=rpmd_model2), info2)
    execution = options.get("execution")
    if execution is not None:
        execution = dict(execution)
        directory = Path(execution.get("checkpoint_dir") or out_dir / "tasks")
        if execution.get("checkpoint_dir") and base is not None and not directory.is_absolute():
            directory = base / directory
        execution["checkpoint_dir"] = str(directory)
    return dict(out_dir=out_dir, nbeads=nbeads, options=options, cases=cases, execution=execution,
                corrections=corrections, models=models, path=path, path_info=path_info, sampled_cw=sampled_cw,
                static_cw=static_cw, verdict=verdict, reuse_key=reuse_key, rejected=rejected,
                escalation=escalation, capacity=capacity, previous_anchor=previous_anchor)


def _solver_plan(dimension, case, memory_limit_mb=None, *, explicit_md_time: bool | None = None,
                 auto_md_time: Mapping[str, Any] | None = None):
    """What the solves of one model will need, decided before any of them starts.

    The quantum route and size come from :func:`quantum_solver_plan`.  With an
    execution table, ``memory_limit_mb`` is its whole budget and both task
    estimates are checked against it (the scheduler would refuse them).
    ``recommendations`` name the input keys that change the plan.
    """
    from .execution import _memory_mb

    quantum = dict(case.get("quantum_options") or {})
    limits = [float(v) for v in (quantum.pop("memory_limit_mb", None), memory_limit_mb) if v is not None]
    plan = quantum_solver_plan(case["model"], **quantum, memory_limit_mb=min(limits) if limits else None)
    rpmd_model = case.get("rpmd_model") if case.get("rpmd_model") is not None else case["model"]
    rpmd_opts = dict(case.get("rpmd_options") or {})
    if rpmd_opts.get("md_time") is not None:
        planned_md = float(rpmd_opts["md_time"])
    else:
        axis0 = np.asarray(rpmd_model.axes[0], dtype=float)
        planned_md = 0.3 * float(axis0[-1] - axis0[0]) * float(np.sqrt(float(case["beta"]) * float(rpmd_model.masses[0])))
    if explicit_md_time is None:
        explicit_md_time = rpmd_opts.get("md_time") is not None and auto_md_time is None
    bounded_auto = (
        not explicit_md_time
        and auto_md_time is not None
        and float(auto_md_time["md_time"]) < float(auto_md_time["default_md_time"])
    )
    plan["rpmd_md_time"] = planned_md
    plan["rpmd_md_time_source"] = "explicit" if explicit_md_time else ("bounded_auto" if bounded_auto else "default")
    if memory_limit_mb is not None:
        rpmd_mb = float(_memory_mb("rpmd", rpmd_model, case["beta"], case["nbeads"], rpmd_opts))
        plan["rpmd_estimated_memory_mb"] = rpmd_mb
        if plan["feasible"] and rpmd_mb > float(memory_limit_mb):
            plan.update(feasible=False, status="memory_limit_exceeded",
                        reason=(f"the RPMD task needs about {rpmd_mb:.1f} MiB; the execution budget is "
                                f"{float(memory_limit_mb):.1f} MiB"))
    shrink = ("quantum.padding, quantum.spacing_2d, quantum.product_drop_kt or quantum.truncation_min"
              if dimension == 2 else "quantum.spacing_1d")
    recommendations = []
    if plan["status"] in ("dense_limit_exceeded", "dense_route_required"):
        recommendations.append(f"set quantum.dense_limit = {plan['required_dense_limit']} if about "
                               f"{plan['dense_memory_mb'] / 1024:.1f} GiB is available for one dense solve")
    if plan["status"] == "memory_limit_exceeded":
        recommendations.append("raise execution.memory_limit_mb, or run the subspace stage without an "
                               "execution table on a node with enough memory")
    if not plan["feasible"]:
        recommendations.append(f"or shrink the {dimension}D grid with {shrink}, then check that C_S is "
                               "converged with respect to it (truncation_margin, box and spacing)")
    tc = plan.get("truncation_confinement")
    if isinstance(tc, Mapping) and tc.get("truncation_quanta") is not None:
        if float(tc["truncation_quanta"]) < float(tc["min_truncation_quanta"]):
            recommendations.append(
                f"set quantum.truncation_min = {tc['recommended_truncation_min']:.3g} "
                f"(at least {tc['required_truncation_min']:.3g}) and quantum.dense_limit = "
                f"{tc['recommended_dense_limit']} (about {tc['recommended_dense_memory_mb'] / 1024:.1f} GiB) "
                "to avoid transverse wall confinement"
            )
    plan["recommendations"] = recommendations
    return plan


def _grid_exit_recommendations(dimension: int, detail: Mapping[str, Any], options: Mapping[str, Any],
                               *, md_time: float | None = None) -> list[str]:
    """Actionable input remedies when a solved model fails the ``outside_grid`` gate."""
    detail = dict(detail or {})
    q_opts = dict((options or {}).get("quantum") or {})
    limit = float(detail.get("max_outside_fraction") if detail.get("max_outside_fraction") is not None else 0.01)
    ti_out = float(detail.get("ti_sample_outside_fraction") or 0.0)
    surf_out = float(detail.get("surface_sample_outside_fraction") or 0.0)
    rec_out = float(detail.get("recrossing_contaminated_flux_fraction") or 0.0)
    padding = float(q_opts.get("padding") if q_opts.get("padding") is not None else 40.0)
    next_padding = max(padding + 20.0, round(1.5 * padding, 1))
    drop_kt = float(q_opts.get("product_drop_kt", 15.0))
    dense_limit = int(q_opts.get("dense_limit", 8000))
    md_note = f" (currently {float(md_time):.0f} a.u.)" if md_time is not None and np.isfinite(float(md_time)) else ""

    recs = []
    if ti_out > limit or surf_out > limit:
        if int(dimension) == 2:
            recs.append(
                f"increase quantum.padding (currently {padding:g}, e.g. {next_padding:g}) to widen the 2D box "
                f"for TI/dividing-surface ring-polymer beads, and check solver_plans['2'] / quantum.dense_limit "
                f"(currently {dense_limit}) or quantum.spacing_2d as retained DVR points grow"
            )
        else:
            recs.append(
                "extend the 1D reaction path so TI/dividing-surface ring-polymer beads remain inside the grid "
                f"(lower path.asymptote_tolerance, lower path.reactant_xi, or raise quantum.product_drop_kt "
                f"above {drop_kt:g})"
            )
    if rec_out > limit or not recs:
        if int(dimension) == 2:
            recs.append(
                f"increase quantum.padding (currently {padding:g}, e.g. {next_padding:g}) or "
                f"quantum.product_drop_kt (currently {drop_kt:g}) to extend the 2D box, checking "
                f"solver_plans['2'] / quantum.dense_limit (currently {dense_limit}) for solver capacity"
            )
            recs.append(
                f"or set a shorter rpmd.md_time{md_note} (~6-8 barrier timescales 1/omega_b) once kappa(t) "
                "has plateaued so committed ballistic trajectories do not overrun the grid boundary"
            )
        else:
            recs.append(
                f"set a shorter rpmd.md_time{md_note} (~6-8 barrier timescales 1/omega_b) if kappa(t) has "
                "already plateaued inside the 1D grid, or extend the path ends via quantum.product_drop_kt "
                f"(currently {drop_kt:g}), path.reactant_xi, or path.asymptote_tolerance"
            )
    return recs


def _with_solver_gate(gates, plan):
    """Add the refused solver plan to a validity record as a gate that cannot be overridden."""
    reason = f"solver capacity: {plan['reason']}"
    gate = {"gate": "solver", "passed": False, "policy": "reject", "overridden": False,
            "reason": reason, "detail": plan}
    return dict(gates, valid=False, failures=[reason] + list(gates.get("failures", [])),
                gates=list(gates.get("gates", [])) + [gate])


def _failure_record(error):
    record = {"type": type(error).__name__, "message": str(error)}
    if isinstance(getattr(error, "diagnostic", None), dict):
        record["diagnostic"] = error.diagnostic
    return record


_read_specification = read_specification


def _close_run(run):
    if run is not None and callable(getattr(run, "close", None)):
        run.close()
    elif run is not None and getattr(run, "provider", None) is not None:
        close = getattr(run.provider, "close", None)
        if callable(close):
            close()


def _full_instanton_defect(run, path, options, nbeads: int) -> dict:
    """Compute ``eps_SD(H)`` for ``run`` at ``run.beta`` for instanton anchoring."""
    path_opts = dict(options.get("path") or {})
    subspace_opts = dict(options.get("subspace") or {})
    path_info = options.get("_path_info") if isinstance(options.get("_path_info"), Mapping) else {}
    beads = max(8, int(path_opts.get("instanton_beads") or max(int(nbeads), 64)))
    if beads % 2:
        beads += 1
    pts = np.asarray(path, dtype=float)
    if "mep" in path_info and "core_slice" in path_info:
        saddle_guess = pts[int(path_info["core_slice"][0]) + 1]
    elif len(pts) >= 3:
        energies = np.array([run.energy(p) for p in pts])
        arc = _arc(pts, run.cartesian_masses)
        try:
            div_arc, _ = _dividing_arc(run, pts, arc)
        except Exception:
            div_arc = None
        k_peak = _barrier_peak_index(energies, arc=arc, target_arc=div_arc)
        if 0 < k_peak < len(pts) - 1:
            saddle_guess = pts[k_peak]
        else:
            saddle_guess = np.asarray(run.system.geometry, dtype=float).ravel()
    else:
        saddle_guess = np.asarray(run.system.geometry, dtype=float).ravel()

    rigid = _rigid(run)
    provider = getattr(run, "provider", None)
    gradient_batch = None
    if rigid and provider is not None and callable(getattr(provider, "evaluate", None)):
        def gradient_batch(q_b):
            q_arr = np.asarray(q_b, dtype=float)
            res = provider.evaluate(q_arr.reshape(len(q_arr), -1, 3))
            return -np.asarray(res.forces, dtype=float).reshape(len(q_arr), -1)

    return full_instanton_defect(
        run.energy,
        run.gradient,
        run.cartesian_masses,
        run.beta,
        saddle_guess,
        rigid_body=rigid,
        refine=True,
        nbeads=beads,
        gradient_batch=gradient_batch,
        hessian_displacement=float(subspace_opts.get("hessian_displacement", 5e-3)),
        ts_gradient_tolerance=float(path_opts.get("ts_gradient_tolerance", 1e-5)),
        max_iterations=int(path_opts.get("instanton_max_iterations", 300)),
    )


def _finish_pipeline(state, computed, apply):
    from ...core.io import file_sha256, write_json

    run, out_dir, nbeads = state["run"], state["out_dir"], state["nbeads"]
    options, models, corrections = state["options"], state["models"], state["corrections"]
    path_info, sampled_cw, static_cw = state["path_info"], state["sampled_cw"], state["static_cw"]
    verdict, reuse_key = state["verdict"], state["reuse_key"]
    rejected, escalation = state.get("rejected", {}), state.get("escalation")
    capacity, solve_failures = state.get("capacity", {}), state.get("solve_failures", {})
    anchor_mode = options["subspace"].get("anchor", "none")
    if anchor_mode not in ("none", "skeleton"):
        raise ValueError("subspace.anchor must be 'none' or 'skeleton'")
    anchor_report = None
    if anchor_mode == "skeleton":
        anchor_beads = max(8, int((options.get("path") or {}).get("instanton_beads") or max(int(nbeads), 64)))
        if anchor_beads % 2:
            anchor_beads += 1
        full_defect = None
        by_dimension = {
            str(d): dict(c.diagnostics["instanton_anchor"])
            for d, c in corrections.items()
            if isinstance(c.diagnostics.get("instanton_anchor"), Mapping)
        }
        cases = state.get("cases", {})
        for dimension, correction in list(computed.items()):
            if not correction.valid:
                continue
            if full_defect is None:
                full_defect = _full_instanton_defect(run, state["path"], dict(options, _path_info=path_info), anchor_beads)
            case = cases.get(dimension, {})
            ref_model = case.get("rpmd_model") if case.get("rpmd_model") is not None else case.get("model")
            anchored = instanton_anchor(correction, full_defect, ref_model, nbeads=max(anchor_beads, 128))
            computed[dimension] = anchored["anchored_correction"]
            by_dimension[str(dimension)] = {k: v for k, v in anchored.items() if k != "anchored_correction"}
        if full_defect is None and isinstance(state.get("previous_anchor"), Mapping):
            prev_full = state["previous_anchor"].get("full_defect")
            if isinstance(prev_full, Mapping):
                full_defect = dict(prev_full)
        anchor_report = {"mode": anchor_mode, "nbeads": anchor_beads, "full_defect": full_defect,
                         "dimensions": by_dimension}
    for dimension, correction in computed.items():
        correction.write(out_dir / f"C_S_{dimension}d.json")
        corrections[dimension] = correction
    # Only models that passed every gate are evidence about the defect; the
    # others keep their record (and component rates) but decide nothing.
    usable = {d: c for d, c in corrections.items() if c.valid}
    sensitivity = nested_subspace_sensitivity(list(usable.values())) if len(usable) > 1 else None
    gates_2d = (rejected.get(2) or (corrections[2].validity if 2 in corrections else {})).get("gates", [])
    truncation_blocked_2d = (
        options["subspace"].get("dimension") == "auto"
        and verdict == 2
        and 2 not in usable
        and 2 not in capacity
        and any(g.get("gate") == "truncation" and not g.get("passed") and not g.get("overridden") for g in gates_2d)
    )
    if not usable:
        chosen, reason = None, "no subspace model passed the validity gates"
        if capacity:
            reason = "no subspace model passed; the solver plan refused " + ", ".join(f"{d}D" for d in sorted(capacity))
        elif solve_failures:
            reason = "no subspace model passed; solving failed for " + ", ".join(f"{d}D" for d in sorted(solve_failures))
    elif truncation_blocked_2d:
        chosen = None
        reason = ("curvature x width requires a 2D subspace, and the 2D model failed the truncation gate "
                  "(raise quantum.truncation_min and quantum.dense_limit)")
    elif sensitivity is None:
        chosen = max(usable)
        attempted = len(corrections) + len(rejected) + len(solve_failures)
        reason = "only dimension computed" if attempted == 1 else "only valid dimension"
    elif sensitivity["recommended_dimension"] in usable:
        chosen, reason = sensitivity["recommended_dimension"], "nested sensitivity"
    else:
        # Undetermined nested step: fall back on curvature x width.
        chosen = verdict if verdict in usable else max(usable)
        reason = "nested sensitivity undetermined; curvature x width verdict"
    target = out_dir / "rate_quantum_corrected.json"
    corrected = correct_rate_run(run.root, usable[chosen], output=target) if apply and chosen is not None else None
    if chosen is None and target.is_file():
        # A corrected rate from an earlier run must not outlive the model it came from.
        try:
            stale = json.loads(target.read_text(encoding="utf-8")).get("schema") == CORRECTED_SCHEMA
        except (OSError, ValueError, AttributeError):
            stale = False
        if stale:
            target.unlink()
    saved_corrections = {str(d): json.loads((out_dir / f"C_S_{d}d.json").read_text(encoding="utf-8")) for d in corrections}
    dimension_validity = {str(d): copy.deepcopy(dict(c.validity)) for d, c in corrections.items()}
    dimension_validity.update({str(d): copy.deepcopy(dict(gates)) for d, gates in rejected.items()})
    for d, failure in solve_failures.items():
        dimension_validity[str(d)] = {"valid": False, "failures": [f"solve failed: {failure['type']}: {failure['message']}"],
                                      "overrides": [], "gates": [], "solve_failure": failure}
    if chosen is not None:
        status = "complete"
    elif capacity:
        status = "solver_capacity_exceeded"
    elif solve_failures:
        status = "failed"
    else:
        status = "invalid_model"
    warnings = []
    attempted = set(corrections) | set(rejected) | set(solve_failures)
    if chosen is not None and verdict > chosen and verdict in attempted:
        warnings.append(f"curvature x width recommends a {verdict}D subspace, but only {chosen}D passed; "
                        f"the applied factor is the {chosen}D one")
    solver_plans = {str(d): info["solver_plan"] for d, info in models.items()
                    if isinstance(info, dict) and "solver_plan" in info}
    validity_recommendations = {}
    for d_str in sorted(dimension_validity, key=int):
        dim_int = int(d_str)
        dim_rec = list(solver_plans.get(d_str, {}).get("recommendations") or [])
        v_entry = dimension_validity[d_str]
        corr_obj = corrections.get(dim_int)
        used_md = None
        if corr_obj is not None and getattr(corr_obj, "rpmd", None) is not None:
            used_md = (corr_obj.rpmd.diagnostics or {}).get("md_time")
        elif d_str in saved_corrections:
            used_md = ((saved_corrections[d_str].get("rpmd") or {}).get("diagnostics") or {}).get("md_time")
        for gate in v_entry.get("gates", []):
            if gate.get("gate") == "grid" and not gate.get("passed") and not gate.get("overridden"):
                grid_recs = _grid_exit_recommendations(dim_int, gate.get("detail") or {}, options, md_time=used_md)
                gate["detail"] = dict(gate.get("detail") or {}, recommendations=grid_recs)
                for rec in grid_recs:
                    if rec not in dim_rec:
                        dim_rec.append(rec)
                warnings.append(f"{dim_int}D model failed the outside_grid validity gate ({gate['reason']}): "
                                + "; ".join(grid_recs))
        if dim_rec:
            v_entry["recommendations"] = dim_rec
            validity_recommendations[d_str] = dim_rec
    failures = {d: v.get("failures", []) for d, v in dimension_validity.items() if v.get("failures")}
    report = {
        "schema": "pyrpmd.subspace_pipeline", "schema_version": 1,
        "status": status,
        "rate_run": str(run.root), "beta": run.beta, "nbeads": nbeads, "xi_star": run.xi_star,
        "path": path_info, "curvature_width_sampled": sampled_cw, "curvature_width_path": static_cw,
        "recommended_dimension_from_curvature_width": verdict, "dimensions_computed": sorted(corrections),
        "dimension_escalation": escalation,
        "validity": {"valid": chosen is not None, "valid_dimensions": sorted(usable),
                     "rejected_before_solving": sorted(rejected), "failures": failures,
                     "recommendations": validity_recommendations,
                     "refused_by_solver_plan": sorted(capacity), "failed_to_solve": sorted(solve_failures),
                     "dimensions": dimension_validity, "policy": options.get("validity")},
        "models": models,
        # Route, retained points and memory of each model's solves, decided before solving.
        "solver_plans": solver_plans,
        "solve_failures": {str(d): failure for d, failure in solve_failures.items()},
        "warnings": warnings,
        # Keep the saved quantum/RPMD curves when reusing a scalar correction
        # object (SubspaceCorrection.read deliberately loads only its summary).
        "corrections": saved_corrections,
        "nested_sensitivity": sensitivity,
        "applied_dimension": None if chosen is None else int(chosen), "applied_dimension_reason": reason,
        "corrected_rate": corrected,
        "mode": "apply" if apply else "factor_only",
        "reuse_key": reuse_key,
        "correction_files": {f"C_S_{d}d.json": file_sha256(out_dir / f"C_S_{d}d.json") for d in corrections},
        "options": {k: v for k, v in options.items()},
    }
    if anchor_report is not None:
        report["instanton_anchor"] = anchor_report
    report = _json_safe(report)
    write_json(out_dir / "subspace_pipeline.json", report)
    return report


def run_subspace_pipeline(specification, *, apply=True, reuse_key=None, run=None) -> dict:
    """Run from a mapping or TOML/JSON; ``apply=False`` writes factors only.

    Cached factors are tied to source data, numerical settings and solver
    implementations for native and standalone callers alike. With
    ``execution.backend='mpi'`` every rank participates in the rate solves.
    """
    from ...parallel import root_call
    from ...parallel.execution import optional_world as _optional_world
    from .execution import subspace_corrections

    # Only small options/reports cross these collectives. The preparation state
    # contains a live PES and stays on root; task models travel through the task
    # scheduler after its absorber closures have been evaluated on the DVR grid.
    call = root_call if _optional_world() is not None else lambda function, *args: function(*args)
    options, base = call(read_specification, specification)
    state = {}

    def prepare():
        state.update(_prepare_pipeline(options, base, reuse_key, run=run))
        return state["execution"]

    def release():
        if "run" in state and state.get("owned_run", True):
            _close_run(state["run"])

    try:
        execution = call(prepare)
        if execution is not None and execution.get("backend") == "mpi":
            computed = subspace_corrections(state.get("cases"), execution=execution)
        else:
            def compute():
                if execution is not None:
                    return subspace_corrections(state["cases"], execution=execution)
                computed, failed = {}, {}
                for key, case in state["cases"].items():
                    try:
                        computed[key] = subspace_correction(**case)
                    except Exception as error:
                        # One dimension's failure is recorded; it does not discard the others.
                        failed[key] = _failure_record(error)
                state["solve_failures"] = failed
                return computed

            computed = call(compute)
        effective_apply = bool(apply and (run is None or getattr(run, "root", None) is not None))
        return call(_finish_pipeline, state, computed, effective_apply)
    finally:
        call(release)


__all__ = ["RateRun", "build_path", "load_rate_run", "path_model", "plane_model", "run_subspace_pipeline"]
