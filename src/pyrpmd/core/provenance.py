"""Pure dictionary-level provenance and scientific-identity helpers."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy

from .errors import InputError

LIVE_POTENTIAL_PROVIDER = "live_potential"
BATCHED_ML_PROVIDERS = frozenset({
    "mace-batched",
    "nequip-batched",
    "allegro-batched",
    "fairchem-batched",
    "deepmd-batched",
    "metatomic",
    "metatomic-batched",
})


def is_live_potential(obj) -> bool:
    """Return True for a live Potential instance or Python callable (not a mapping or class)."""
    if isinstance(obj, (Mapping, type)):
        return False
    return callable(getattr(obj, "evaluate", None)) or callable(obj)


def is_live_potential_spec(obj) -> bool:
    """Return True for a ``_LivePotentialSpec`` wrapper without importing potentials."""
    return bool(getattr(obj, "_is_live_potential_spec", False))


def copy_job_data(mapping):
    """Deep-copy a job mapping while keeping live non-serializable potentials intact."""
    copied = {}
    for key, value in mapping.items():
        if key == "potential" and is_live_potential(value):
            copied[key] = value
        else:
            copied[key] = deepcopy(value)
    return copied


def geometry_convention_identity(config, system):
    """Disambiguate the precursor branches' conflicting periodic CV meanings.

    A periodic materials ``distance`` used minimum images before integration,
    while the surface branch used unwrapped geometry for the same declaration.
    Only affected jobs gain a fingerprint field; molecular and explicitly
    periodic inputs retain their historical checkpoint identities.
    """
    if not any(getattr(system, "pbc", ())):
        return None
    specs = config.get("cvs", [])
    if isinstance(specs, dict):
        specs = specs.values()
    if any(
        isinstance(spec, dict)
        and spec.get("kind", "distance") in ("distance", "difference", "bond_difference", "angle")
        for spec in specs
    ):
        return "explicit-periodic-v1"
    return None


def energy_convention_identity(config):
    """Identify the ASE energy convention without constructing a calculator.

    All named ASE-backed adapters now request force-consistent free energy.
    Conservatively distinguish every such run from older default-energy runs,
    even if a particular calculator returns the same value for both. Opaque
    Python factories remain responsible for declaring their own provenance.
    """
    potential = config.get("potential", {})
    if config.get("resume") and (
        is_live_potential_spec(potential)
        or (isinstance(potential, dict) and potential.get("provider") == LIVE_POTENTIAL_PROVIDER)
    ):
        raise InputError(
            "Checkpoint resume is unsupported for non-serializable live Potential instances "
            "or Python callables; use an importable factory or [potential] table for resumable runs"
        )
    if is_live_potential_spec(potential):
        if potential.metadata.get("provider") in ("ase", "mace", "nequip", "fairchem"):
            return "ase-force-consistent-v1"
        return None
    if isinstance(potential, dict) and potential.get("provider", potential.get("type")) in (
        "ase",
        "mace",
        "nequip",
        "fairchem",
    ):
        return "ase-force-consistent-v1"
    if config.get("task") == "network":
        # Resolved networks store effective PES specifications in path jobs;
        # arbitrary plugin parameters are not potential declarations.
        for job in config.get("network", {}).get("jobs", []):
            if energy_convention_identity(job["config"]) is not None:
                return "ase-force-consistent-v1"
    return None


def scientific_config(config):
    """Remove execution/postprocessing controls from trajectory identity."""
    result = copy_job_data(config)
    if "dynamics" in result:
        result["dynamics"].pop("loop_backend", None)
        result["dynamics"].pop("block_steps", None)
        result["dynamics"].pop("electronic_backend", None)
        result["dynamics"].pop("electronic_device", None)
        if not result["dynamics"]:
            result.pop("dynamics")
    # These controls change resource ownership / launch grouping only, never
    # momenta, force definitions, estimator weights or the sampling measure.
    if "parallel" in result:
        result["parallel"].pop("reuse_potentials", None)
        result["parallel"].pop("trajectory_batch_size", None)
        if not result["parallel"]:
            result.pop("parallel")

    def strip_batch_contract(spec):
        if not isinstance(spec, dict):
            return
        kind = spec.get("provider", spec.get("type", "builtin"))
        if kind in ("ase", "mace", "nequip", "fairchem"):
            # The opt-in promises frame independence; it does not change the
            # calculator, Hamiltonian or units. Keep opaque model params intact.
            spec.pop("trajectory_batch_safe", None)
        elif kind in BATCHED_ML_PROVIDERS:
            # Deterministic frame sub-batching controls peak memory / launch
            # grouping without changing model weights, precision or units.
            spec.pop("max_batch_frames", None)
            params = spec.get("params")
            if isinstance(params, dict) and "max_batch_frames" in params:
                params.pop("max_batch_frames", None)
                if not params:
                    spec.pop("params", None)
        elif kind == "committee":
            for member in spec.get("members", ()):
                strip_batch_contract(member)
        elif kind == "delta":
            strip_batch_contract(spec.get("reference"))
            strip_batch_contract(spec.get("correction"))

    strip_batch_contract(result.get("potential"))
    for parent in (result, result.get("rate", {})):
        recrossing = parent.get("recrossing")
        if isinstance(recrossing, dict) and "child_batch_pairs" in recrossing:
            recrossing.pop("child_batch_pairs")
            if not recrossing:
                parent.pop("recrossing")
    if (
        result.get("rate") == {}
        and "child_batch_pairs" in config.get("rate", {}).get("recrossing", {})
    ):
        result.pop("rate")
    rate = result.get("rate", {})
    # Subspace calculations consume saved samples; they never alter the RPMD
    # Hamiltonian or trajectories. Keep their numerical identity separately.
    if "subspace_correction" in rate:
        rate.pop("subspace_correction")
        if not rate:
            result.pop("rate", None)
    request = rate.get("pmf")
    if isinstance(request, dict) and isinstance(request.get("dynamics"), dict):
        for key in ("loop_backend", "block_steps", "electronic_backend", "electronic_device"):
            request["dynamics"].pop(key, None)
        if not request["dynamics"]:
            request.pop("dynamics")
    stage = rate.get("pmf_stage")
    if isinstance(stage, dict) and isinstance(stage.get("config"), dict):
        # A saved PMF stage is a second simulation, with its own physical
        # clock and operators. Apply the same explicit execution exclusions
        # as a top-level run, without recursively dropping scientific keys.
        stage["config"] = scientific_config(stage["config"])
        for key in (
            "output",
            "parallel",
            "resume",
            "_resume",
            "_warnings",
            "_input_path",
            "_base_directory",
        ):
            stage["config"].pop(key, None)
    return result
