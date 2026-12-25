"""Input schema and error contracts shared by both frontends."""

from __future__ import annotations

from collections.abc import Mapping
from difflib import get_close_matches
import numpy as np
from functools import partial

from ..core.validation import checked_integer, finite_positive
from ..core.potential_spec import POTENTIAL_SPEC_FIELDS


from ..core.errors import InputError

# Importable module name -> the PyRPMD extra that provides it.
OPTIONAL_MODULES = {
    "torch": "gpu", "jax": "jax", "equinox": "jaxpip",
    "ase": "ase", "mpi4py": "mpi", "openmm": "openmm", "lammps": "lammps",
    "matplotlib": "plots", "pymbar": "analysis", "pyscf": "pyscf", "tblite": "tblite",
    "mace": "mace", "nequip": "nequip", "deepmd": "deepmd", "fairchem": "fairchem",
    "metatomic": "metatomic", "vesin": "mace-batched",
}


def missing_dependency_hint(error):
    """Turn "No module named 'torch'" into the install command for its extra."""
    import re

    match = re.search(r"No module named '([A-Za-z0-9_]+)", str(error))
    extra = OPTIONAL_MODULES.get(match.group(1)) if match else None
    if extra is None:
        return None
    return (
        f"The optional dependency {match.group(1)!r} is not installed. From the source "
        f"checkout run: python -m pip install -e '.[{extra}]' (extra 'pyrpmd[{extra}]'). "
        "See the Installation chapter for MPI, CUDA and other builds that must match "
        "your system."
    )


def unknown_fields(unknown, allowed, section):
    """Describe a misspelled field without silently accepting a different input."""
    names = sorted(str(key) for key in unknown)
    message = f"Unknown {section} fields: {', '.join(names)}"
    suggestions = []
    for name in names:
        matches = get_close_matches(name, sorted(allowed), n=1, cutoff=0.7)
        if matches:
            suggestions.append(f"{name!r} → {matches[0]!r}")
    if suggestions:
        message += ". Did you mean " + "; ".join(suggestions) + "?"
    return InputError(message)


_unknown_fields = unknown_fields


# Every ``task`` value accepted by ``pyrpmd run``. ``metadynamics`` and ``opes``
# are deprecated aliases of task="fes" with the corresponding [fes] method.
TASKS = (
    "rate", "drpmd", "fes", "network", "pcet", "pimd", "diffusion", "site_rate",
    "surface_rate", "nonadiabatic", "spectroscopy", "path_sampling", "plumed",
    "metadynamics", "opes",
)


def _standalone_command_hint(data):
    """Identify standalone PyRPMD workflow specs passed to ``pyrpmd validate``/``run``."""
    if not isinstance(data, Mapping):
        return None
    task = data.get("task")
    if isinstance(task, str):
        norm = task.strip().lower().replace("-", "_")
        if norm == "nonadiabatic_rate":
            return (
                f"task={task!r} uses the standalone command: "
                "pyrpmd nonadiabatic-rate INPUT --output DIR"
            )
        if norm == "instanton":
            return f"task={task!r} uses the standalone command: pyrpmd instanton INPUT [--output FILE]"
        if norm == "vtst":
            return f"task={task!r} uses the standalone command: pyrpmd vtst INPUT --output DIR"
        if norm == "subspace_correct":
            return f"task={task!r} uses the standalone command: pyrpmd subspace-correct INPUT"
        return None
    if task is not None:
        return None
    schema = data.get("schema")
    if isinstance(schema, str):
        if schema.startswith("pyrpmd.pesgen/"):
            return (
                f"Input declares schema={schema!r}; run it with: "
                "pyrpmd pesgen generate INPUT --output DIR"
            )
        if schema.startswith("pyrpmd.jaxpip-data/"):
            return (
                f"Input declares schema={schema!r}; run it with: "
                "pyrpmd pesgen jaxpip-data INPUT --output DIR"
            )
        if schema.startswith("pyrpmd.jaxpip-fit/"):
            return (
                f"Input declares schema={schema!r}; run it with: "
                "pyrpmd pesgen jaxpip-fit INPUT --output DIR"
            )
    if data.get("schema_version") == "native-ensembles/1":
        return (
            "Input declares schema_version='native-ensembles/1'; run it with: "
            "pyrpmd-native INPUT [--output DIR]"
        )
    if data.get("format") == "PyRPMD.precision.request.v1":
        return (
            "Input is a precision request specification; pass it via: "
            "pyrpmd precision plan RATE_INPUT --spec SPEC --output DIR"
        )
    if "bead_counts" in data and ("potential_identity" in data or "initial_path" in data):
        return (
            "Input looks like an instanton convergence study; run it with: "
            "pyrpmd instanton INPUT [--output FILE]"
        )
    if "job" in data and set(data) <= {
        "schema_version", "job", "temperatures", "isotopologues", "convergence", "replicates",
        "seed", "design", "relative_tolerance", "absolute_tolerance", "confidence_z", "kie_reference",
    }:
        return (
            "Input looks like a rate study specification; inspect or run it with: "
            "pyrpmd study INPUT --plan (or --output DIR)"
        )
    if isinstance(data.get("source"), Mapping) and "rate_run" in data["source"]:
        return (
            "Input looks like a subspace-correction specification; run it with: "
            "pyrpmd subspace-correct INPUT"
        )
    if ("objects" in data or "compiler" in data) and "system" not in data:
        return (
            "Input looks like a C ABI PES build manifest, not a simulation task; use: "
            "pyrpmd pes build OBJECT --manifest MANIFEST"
        )
    return None


def _unknown_task(task):
    """Describe a missing or misspelled task before any task-specific check runs."""
    choices = ", ".join(TASKS[:-2])
    if task is None:
        return InputError(f"Input needs a top-level task; choose one of: {choices}")
    message = f"Unknown task {task!r}; choose one of: {choices}"
    if isinstance(task, str):
        matches = get_close_matches(task.strip().lower().replace("-", "_"), TASKS, n=1, cutoff=0.6)
        if matches:
            message += f". Did you mean {matches[0]!r}?"
    return InputError(message)


_ROOT = set(
    "schema_version task preset temperature beads seed system potential dynamics sampling reaction preparation collision outcomes cvs umbrella analysis parallel output native description rate recrossing network metadynamics opes abf eabf steered ves adaptive_umbrella pcet diffusion site_rate surface nonadiabatic replica_exchange tempering barostat electronic_friction initial_ensemble fes path_integral active_learning".split()
)
_SECTIONS = {
    "path_integral": set("method alpha fd_step beta_fd_step groups projection_time trial periodic_mode block_size minimum_average_sign sign_sigma winding_tolerance winding_max_terms".split()),
    "active_learning": set("interval_steps force_threshold energy_threshold directory max_frames".split()),
    "electronic_friction": set("method provider gamma tensor factory params".split()),
    "initial_ensemble": set("method beta fragments j0_energy_policy".split()),
    "nonadiabatic": set("method nstates initial_state state_labels initialization asymptotic_coupling_tolerance".split()),
    "system": set(
        "geometry transition_state reactant product reactants separation geometry_unit isotopes masses masses_amu symbols fragments charge multiplicity cell cell_unit pbc fixed_atoms bond_constraints".split()
    ),
    "dynamics": set("timestep integrator native loop_backend block_steps".split()),
    "sampling": set(
        "engine device dtype normal_mode_layout integrator thermostat timestep equilibration production save_interval interval interval_steps sample_interval equilibration_steps production_steps andersen_interval andersen_schedule thermostat_params gamma_centroid replicas parents monitor_pair_distances".split()
    ),
    "potential": POTENTIAL_SPEC_FIELDS,
    "parallel": set(
        "backend mode trajectory_groups trajectory_workers trajectory_batch_size workers bead_workers pes_ranks threads_per_rank devices trajectories_per_gpu coordinator_ranks scheduling reuse_potentials".split()
    ),
    "collision": set(
        "sampling impact_sampling bmax trajectories max_time max_steps energy orientation".split()
    ),
    "outcomes": set(
        "factory params channels exit_distance persistence persistence_steps check_interval bond_cutoffs".split()
    ),
    "output": set(
        "directory checkpoint_interval checkpoint_steps trajectory_stride trajectory_storage chunk_frames diagnostics store_configurations centroid_path".split()
    ),
    "reaction": set(
        "definition fragments product_fragments forming_bonds breaking_bonds electronic_weight electronic rinf Rinf equivalent_paths symmetry_factor preparation entry_side".split()
    ),
    "analysis": set(
        "method measure flux_axis bins bootstrap_samples bootstrap_replicates bootstrap bootstrap_workers seed overlap_threshold ranges min_count max_grid_points".split()
    ),
    "umbrella": set(
        "cvs coordinate grid centers centers_au regions windows force_constant force_matrix kappa stiffness stiffness_au start stop count sampling analysis".split()
    ),
    "rate": set(
        "recrossing pmf_points pmf_method pmf_search_range dividing_surface compare_ui pmf_source pmf "
        "pmf_min_weight_ess pmf_min_endpoint_ess pmf_max_window_displacement subspace_correction auto".split()
    ),
    "recrossing": set(
        "parent_replicas parent_samples equilibration equilibration_steps parent_interval parent_interval_steps child_pairs child_pairs_per_parent child_steps child_time dividing_surface plateau_fraction plateau_tolerance bootstrap constraint_tolerance child_batch_pairs dynamics friction_scale integrator parent children analysis parent_thermostat".split()
    ),
    "surface": set("reactant_basin dividing_surface product_side max_relative_standard_error normalization free_energy".split()),
    "metadynamics": set(
        "cvs mode sigma sigma_au height height_au pace bias_factor walls walls_during_equilibration grid multiple_walkers block_steps shared_walkers freeze_after_steps freeze_equilibration_steps walkers_mode".split()
    ),
    "opes": set(
        "cvs sigma sigma_au barrier barrier_au bias_factor pace freeze_after_steps freeze_equilibration_steps mode adaptive_sigma sigma_min sigma_min_au walkers_mode".split()
    ),
    "abf": set("cvs ranges ranges_au bins full_samples pace wall_stiffness wall_stiffness_au derivative fd_step".split()),
    "eabf": set("cvs ranges ranges_au bins full_samples pace wall_stiffness wall_stiffness_au coupling coupling_au extended_mass extended_mass_au friction friction_au".split()),
    "steered": set("cvs centers centers_au start start_au end end_au stiffness stiffness_au direction thermostat gamma gamma_au initial_equilibrium".split()),
    "ves": set("cvs ranges ranges_au orders target bias_factor learning_rate learning_rate_au pace target_update_interval quadrature_order wall_stiffness wall_stiffness_au freeze_after_steps freeze_equilibration_steps".split()),
    "replica_exchange": set("enabled interval_steps pairs".split()),
    "tempering": set(
        "mode temperatures temperature_min temperature_max replicas spacing lambdas target exchange_interval_steps exchange_interval pairing seed".split()
    ),
    "barostat": set("method pressure time_constant friction mode tau gamma compressibility cell_mask reference_cell reference_cell_unit stress".split()),
    "adaptive_umbrella": set(
        "enabled adapt_stiffness pilot_steps pilot_equilibration_steps max_rounds max_windows max_pilot_steps target_overlap min_effective_samples min_spacing coverage_bins coverage_ranges min_bin_effective_samples target_coverage continuation".split()
    ),
    "diffusion": set(
        "atom_indices axes reference_atoms fit_range max_lag bootstrap seed block_length".split()
    ),
    "site_rate": set("cv basin dividing_surface direction".split()),
}


# Bind the input-specific exception contract without duplicating validation.
_integer = partial(checked_integer, error_type=InputError)
_positive = partial(
    finite_positive, error_type=InputError, allow_bool=True, allow_strings=False,
    message="{name} must be positive and finite",
)

ROOT = _ROOT
SECTIONS = _SECTIONS

_TASK_RESOLVERS: dict[str, object] = {}
_TASK_PRE_HOOKS: dict[str, object] = {}
_CONFIG_HOOKS: dict[str, object] = {}


def register_task_resolver(task: str, resolver, *, pre_resolve=None) -> None:
    if resolver is not None:
        _TASK_RESOLVERS[task] = resolver
    if pre_resolve is not None:
        _TASK_PRE_HOOKS[task] = pre_resolve


def register_config_hook(name: str, hook) -> None:
    _CONFIG_HOOKS[name] = hook


def _ensure_task_registry() -> None:
    if not _TASK_RESOLVERS or not _CONFIG_HOOKS:
        import importlib

        importlib.import_module("pyrpmd.workflows.registry")


def get_config_hook(name: str):
    if name not in _CONFIG_HOOKS:
        _ensure_task_registry()
    return _CONFIG_HOOKS[name]


def validate_input_preflight(d):
    # These nested tables are consumed before provider construction. Reject
    # malformed values here, rather than leaking AttributeError or creating
    # an output directory before a later workflow fails.
    for section, fields in (
        ("potential", ("params", "initializer_params")),
        ("sampling", ("thermostat_params",)),
        ("outcomes", ("params", "bond_cutoffs")),
    ):
        table = d.get(section, {})
        for field in fields:
            if (section == "potential" and field == "initializer_params"
                    and table.get(field) is None):
                # Python RPMDrate inputs use None for the default initializer.
                continue
            if field in table and not isinstance(table[field], Mapping):
                raise InputError(f"{section}.{field} must be a table")
    for table, label in ((d, "native"), (d.get("dynamics", {}), "dynamics.native")):
        if "native" in table:
            value = table["native"]
            if isinstance(value, (bool, np.bool_)):
                table["native"] = bool(value)
            elif value is not None and not (isinstance(value, str) and value == "required"):
                raise InputError(f"{label} must be a boolean, None or 'required'")
    sampling = d.get("sampling", {})
    parameters = sampling.get("thermostat_params", {})
    if "rng" in parameters:
        rng = parameters["rng"]
        if not isinstance(rng, str) or rng not in ("mt19937_64", "philox-v1"):
            raise InputError("sampling.thermostat_params.rng must be mt19937_64 or philox-v1")
        if sampling.get("engine") != "native":
            raise InputError("sampling.thermostat_params.rng requires sampling.engine='native'")
