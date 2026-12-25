"""Normalize systems and potential providers without starting production dynamics."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np

from .input_paths import _path, _nested_potential_paths, _resolve_potential_files
from .input_schema import InputError
from ..core.system import System, system_from_config
from ..core.units import parse_quantity


def resolve_system(d, base, runtime, *, initial_ensemble, source_pmf):
    task = d["task"]
    selected = initial_ensemble is not None
    beads, beta = runtime.beads, runtime.beta
    sys_spec = deepcopy(d.get("system", {}))
    if isinstance(sys_spec, System):
        system = sys_spec
        sys_spec = system.to_dict()
    else:
        if ("reactant" in sys_spec or "product" in sys_spec) and task != "rate":
            raise InputError("Paired system.reactant/product geometries require task='rate'")
        if "transition_state" in sys_spec and not isinstance(sys_spec["transition_state"], (str, Path)):
            raise InputError(
                "system.transition_state must be an XYZ file path "
                "(use system.geometry with system.symbols for inline coordinates)"
            )
        for k in ("reactant", "product"):
            if k in sys_spec and not isinstance(sys_spec[k], (str, Path)):
                if "symbols" not in sys_spec or not isinstance(sys_spec[k], (list, tuple, np.ndarray)):
                    raise InputError(
                        f"system.{k} must be an XYZ file path "
                        "or inline (N, 3) coordinates with system.symbols"
                    )
        for k in ("geometry", "transition_state", "reactant", "product"):
            if isinstance(sys_spec.get(k), (str, Path)):
                sys_spec[k] = _path(base, sys_spec[k])
        if "reactants" in sys_spec:
            if (
                not isinstance(sys_spec["reactants"], (list, tuple))
                or not all(isinstance(x, (str, Path)) for x in sys_spec["reactants"])
            ):
                raise InputError("system.reactants must be a list of two XYZ file paths")
            sys_spec["reactants"] = [_path(base, x) for x in sys_spec["reactants"]]
        if "separation" in sys_spec:
            sys_spec["separation_au"] = parse_quantity(
                sys_spec["separation"], "length"
            )
        if "reaction" in d and "fragments" in d["reaction"]:
            sys_spec["fragments"] = d["reaction"]["fragments"]
        try:
            system = system_from_config(sys_spec)
        except (ValueError, TypeError, KeyError, OSError) as e:
            raise InputError(str(e)) from e
    if task == "drpmd" and len(system.fragments) != 2:
        raise InputError("dRPMD requires two disjoint reactant fragments")
    if system.bond_constraints and task not in ("pimd", "diffusion"):
        raise InputError("bond constraints currently require task='pimd' or 'diffusion'")
    if task in ("rate", "drpmd") and (any(system.pbc) or system.fixed_atoms):
        raise InputError(
            "Gas-phase rate/drpmd normalization does not apply to periodic or fixed-atom systems; "
            "use fes, surface_rate or site_rate for a fixed cell"
        )
    if selected:
        from .input_schema import get_config_hook
        prepare_initial_ensemble = get_config_hook('prepare_initial_ensemble')

        try:
            prepare_initial_ensemble(initial_ensemble, system, beads, beta)
        except (ValueError, TypeError, KeyError) as error:
            raise InputError(str(error)) from error
    if task == "surface_rate":
        from .input_schema import get_config_hook
        surface_definition = get_config_hook("surface_definition")

        try:
            if source_pmf:
                source_paths = get_config_hook("surface_source_paths")
                d["surface"]["free_energy"] = source_paths(d["surface"]["free_energy"], base)
            surface_definition(d, system)
        except (ValueError, KeyError, TypeError) as e:
            raise InputError(str(e)) from e
    return system, sys_spec


def resolve_potential(d, base, system, *, beads):
    from ..core.errors import PotentialError
    from ..core.provenance import is_live_potential
    from .input_schema import get_config_hook

    LivePotentialSpec = get_config_hook("LivePotentialSpec")
    as_potential = get_config_hook("as_potential")
    validate_periodic_spec = get_config_hook("validate_periodic_spec")

    raw = d.get("potential")
    if isinstance(raw, LivePotentialSpec):
        raw = raw.potential
    if is_live_potential(raw):
        try:
            wrapped = as_potential(raw, cell=system.cell, pbc=system.pbc)
            spec = LivePotentialSpec(wrapped)
            validate_periodic_spec(spec, system)
        except (ValueError, TypeError, PotentialError) as error:
            raise InputError(str(error)) from error
        return spec
    potential = deepcopy(d.get("potential", {}))
    if not potential:
        raise InputError("Specify [potential] or --pes; no PES is guessed")
    kind = potential.get("provider", potential.get("type"))
    if kind in ("committee", "delta"):
        _nested_potential_paths(potential, base, beads)
    else:
        _resolve_potential_files(potential, kind, base)
    if kind == "lammps":
        assets = potential.get("params", {}).get("asset_files", [])
        if not isinstance(assets, (list, tuple)) or not all(isinstance(p, str) for p in assets):
            raise InputError("LAMMPS params.asset_files must be a list of external input-file paths")
        if "asset_files" in potential.get("params", {}):
            potential["params"]["asset_files"] = [_path(base, p) for p in assets]
    try:
        validate_periodic_spec(potential, system)
    except (ValueError, PotentialError) as error:
        raise InputError(str(error)) from error
    return potential
