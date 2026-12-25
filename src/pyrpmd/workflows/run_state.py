"""Run output initialization and resume provenance validation."""

from __future__ import annotations

import copy
import importlib.metadata
import json
import platform
from pathlib import Path
import re
import shutil
import sys

from .. import __version__
from ..config.input import InputError, JobSpec, normalize_fes_task
from ..core.io import (
    fingerprint,
    referenced_files,
    scoped_sys_path,
    windows_drive_files,
    write_json,
)
from ..core.provenance import energy_convention_identity, geometry_convention_identity
from ..core.system import System

_HEX_COMMIT_RE = re.compile(r"[0-9a-fA-F]{40,64}")


def checkout_git_commit(anchor: str | Path | None = None) -> str | None:
    """Return the Git commit SHA when running from a PyRPMD checkout, else None."""
    start = Path(__file__ if anchor is None else anchor).resolve()
    candidates = (start, *start.parents) if start.is_dir() else tuple(start.parents)
    for root in candidates:
        dot_git = root / ".git"
        if not dot_git.exists():
            continue
        if anchor is None and not (
            (root / "pyproject.toml").is_file() and (root / "src" / "pyrpmd").is_dir()
        ):
            return None
        try:
            if dot_git.is_file():
                first = dot_git.read_text(encoding="utf-8").splitlines()[0].strip()
                if not first.startswith("gitdir:"):
                    return None
                gitdir = (root / first[7:].strip()).resolve()
            elif dot_git.is_dir():
                gitdir = dot_git
            else:
                return None
            commondir = gitdir
            commondir_file = gitdir / "commondir"
            if commondir_file.is_file():
                commondir = (gitdir / commondir_file.read_text(encoding="utf-8").strip()).resolve()
            head = (gitdir / "HEAD").read_text(encoding="utf-8").strip()
            if _HEX_COMMIT_RE.fullmatch(head):
                return head.lower()
            if not head.startswith("ref:"):
                return None
            ref = head[4:].strip()
            for base in (gitdir, commondir):
                ref_file = base / ref
                if ref_file.is_file():
                    value = ref_file.read_text(encoding="utf-8").strip()
                    if _HEX_COMMIT_RE.fullmatch(value):
                        return value.lower()
            packed = commondir / "packed-refs"
            if packed.is_file():
                for line in packed.read_text(encoding="utf-8").splitlines():
                    stripped = line.strip()
                    if not stripped or stripped.startswith(("#", "^")):
                        continue
                    parts = stripped.split(None, 1)
                    if len(parts) == 2 and parts[1].strip() == ref and _HEX_COMMIT_RE.fullmatch(parts[0]):
                        return parts[0].lower()
        except (OSError, IndexError, UnicodeDecodeError):
            return None
        return None
    return None


def _read_identity(config, directory):
    """Restore a molecular System or the explicit system-free PCET model."""
    path = Path(directory) / "input"
    if config["task"] == "pcet":
        from ..config.pcet_input import PCETModelIdentity

        return PCETModelIdentity.from_dict(json.loads((path / "model.json").read_text()))
    return System.from_dict(json.loads((path / "system.json").read_text()))


def _spec(value):
    if isinstance(value, JobSpec):
        return value
    if isinstance(value, (str, Path)):
        return JobSpec.from_file(value)
    return JobSpec.from_mapping(value)


def _validate_resume_identity(
    config, system, path, old, hashes, digest, *, allow_mutable_input=False
):
    """Authenticate a resume without changing saved inputs or manifest bytes."""
    from ..engine.propagation import scientific_config

    schema = old.get("schema_version", 1)
    if type(schema) is not int or schema not in (1, 2):
        raise InputError(f"Unsupported run manifest schema version: {schema}")
    # Legacy manifests omitted the schema name. An explicit foreign name
    # must never be reinterpreted as a PyRPMD manifest during migration.
    if (schema == 2 or "schema" in old) and old.get("schema") != "pyrpmd.run":
        raise InputError("Unknown run manifest schema")
    old_digest = old["physics_fingerprint"]
    if schema == 1:
        # Authenticate the saved input before migrating an old identity.
        # A v0.1 run may have included execution-only block/backend options.
        stored_config = json.loads((path / "input" / "resolved.json").read_text())
        stored_system = _read_identity(stored_config, path)
        if fingerprint(stored_config, stored_system) != old_digest:
            raise InputError("Legacy saved input does not match its run manifest")
        old_digest = fingerprint(scientific_config(stored_config), stored_system)
    migrated_fes = False
    if old_digest != digest:
        stored_config = json.loads((path / "input" / "resolved.json").read_text())
        stored_system = _read_identity(stored_config, path)
        authenticated = fingerprint(scientific_config(stored_config), stored_system) == old_digest
        if authenticated and stored_config.get("task") in ("fes", "metadynamics", "opes"):
            normalized = normalize_fes_task(copy.deepcopy(stored_config), warn=False)
            migrated_fes = fingerprint(scientific_config(normalized), stored_system) == digest
        if not migrated_fes:
            raise InputError("Cannot resume with changed scientific settings or system")
    mutable_inputs = set()
    if allow_mutable_input or (
        config.get("task") == "rate" and "subspace_correction" in config.get("rate", {})
    ):
        stored_config = json.loads((path / "input" / "resolved.json").read_text())
        # Physics equality was established above. Allow editing only the .inp
        # wrapper to tune postprocessing, never a PES/model dependency.
        source = stored_config.get("_input_path")
        if source and Path(source).suffix.lower() in (".inp", ".toml"):
            mutable_inputs = {source, str(Path(source).resolve())}
    for file, sha in old.get("files", {}).items():
        if file in mutable_inputs:
            continue
        if hashes.get(file) != sha:
            raise InputError(f"Input/model file changed or is missing: {file}")

    # Before f9e85b4, explicit drive-letter inputs could be absent from files.
    # Today's content cannot establish the provenance of an existing trajectory.
    # Use the saved platform and saved references, not execution overrides or
    # the current host; a copied Windows run has the same evidence gap.
    if str(old.get("platform", "")).startswith("Windows"):
        stored_config = json.loads((path / "input" / "resolved.json").read_text())
        missing = sorted(windows_drive_files(stored_config, hashes)
                         - old.get("files", {}).keys())
        if missing:
            raise InputError(
                "Cannot resume this Windows run: its manifest has no recorded "
                "source/model hashes for: " + ", ".join(missing) + ". "
                "Older drive-letter path handling (before f9e85b4) could omit "
                "these inputs. Their original contents cannot be verified; "
                "hashing the current files cannot prove their historical source. "
                "Keep the old run for inspection and rerun the original input "
                "in a new, empty output directory (pyrpmd run INPUT --output NEW_RUN). "
                "Do not edit the manifest or copy current hashes into it."
            )
    return schema, migrated_fes


def _check_extension_provenance(directory):
    """Refuse unprovable Windows extensions before acquiring/writing a lock."""
    from ..engine.propagation import scientific_config

    path = Path(directory).resolve()
    if path.name == "checkpoints":
        path = path.parent
    manifest_path = path / "manifest.json"
    if not manifest_path.is_file():
        raise InputError(f"No run manifest in {path}")
    old = json.loads(manifest_path.read_text())
    if not str(old.get("platform", "")).startswith("Windows"):
        return
    config = json.loads((path / "input" / "resolved.json").read_text())
    system = _read_identity(config, path)
    with scoped_sys_path(config.get("_base_directory")):
        _validate_resume_identity(
            config, system, path, old, referenced_files(config),
            fingerprint(scientific_config(config), system),
        )


def _initialize_output(config, system, output, resume=False, initialized_from=None):
    from ..engine.propagation import scientific_config

    path = Path(output)
    if path.exists() and not path.is_dir():
        raise InputError(f"Output path is not a directory: {path}; choose a directory for the run")
    manifest_path = path / "manifest.json"
    hashes = referenced_files(config)
    digest = fingerprint(scientific_config(config), system)
    if resume:
        if not manifest_path.is_file():
            raise InputError(f"No run manifest in {path}")
        old = json.loads(manifest_path.read_text())
        schema, migrated_fes = _validate_resume_identity(
            config, system, path, old, hashes, digest,
        )
        if schema == 1 or migrated_fes:
            write_json(manifest_path, {
                **old,
                "schema": "pyrpmd.run",
                "schema_version": 2,
                "checkpoint_schema_version": 2,
                "legacy_physics_fingerprint": old["physics_fingerprint"],
                "physics_fingerprint": digest,
                "physics_identity": "execution-independent-v2",
                "migrated_by_version": __version__,
            })
            if migrated_fes:
                write_json(path / "input" / "resolved.json", config)
        return
    if path.exists() and any(path.iterdir()):
        raise InputError(
            f"Output directory is not empty: {path}; choose another directory or resume"
        )
    path.mkdir(parents=True, exist_ok=True)
    for child in ("input", "results", "checkpoints", "samples", "logs"):
        (path / child).mkdir(exist_ok=True)
    versions = {}
    for name in ("numpy", "scipy", "h5py", "mpi4py", "torch", "ase", "openmm", "lammps"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    from ..engine.dynamics import native_capabilities

    manifest = {
        "schema": "pyrpmd.run",
        "schema_version": 2,
        "checkpoint_schema_version": 2,
        "input_schema_version": config.get("schema_version", 1),
        "physics_identity": "execution-independent-v2",
        "software": "PyRPMD",
        "version": __version__,
        "git_commit": checkout_git_commit(),
        "task": config.get("task"),
        "python": sys.version,
        "platform": platform.platform(),
        "dependencies": versions,
        "files": hashes,
        "physics_fingerprint": digest,
        "native": native_capabilities(),
        "parallel": config.get("parallel", {}),
        "preset": config.get("preset", "pilot"),
        "hamiltonian_convention": (
            "one_proton_vibronic_golden_rule" if config["task"] == "pcet"
            else "sum_beads_beta_over_P"
        ),
        "units": {
            "length": "bohr",
            "momentum": "atomic",
            "energy": "hartree",
            "time": "atomic",
        },
    }
    for key in ("seed", "temperature_K", "beads", "dt_au"):
        if config.get(key) is not None:
            manifest[key] = config[key]
    cv_convention = geometry_convention_identity(config, system)
    if cv_convention is not None:
        manifest["cv_geometry_convention"] = cv_convention
    pes_convention = energy_convention_identity(config)
    if pes_convention is not None:
        manifest["potential_energy_convention"] = pes_convention
    if config.get("warm_start"):
        # Provenance only: the imported configuration itself is part of the
        # resolved input and therefore of this run's own physics fingerprint.
        manifest["initialized_from"] = {
            **config["warm_start"]["initialized_from"],
            **({"run": str(initialized_from)} if initialized_from is not None else {}),
        }
    if config["task"] == "pcet":
        manifest["model_schema"] = "pyrpmd.pcet-model"
        manifest["checkpoint_schema"] = "pyrpmd.pcet-case"
        manifest["checkpoint_schema_version"] = 1
        manifest["normalization"] = "local_first_order"
        manifest["units"].pop("momentum")
        manifest["units"]["rate"] = "s^-1"
        manifest["units"]["electrode_potential"] = "V"
    write_json(manifest_path, manifest)
    write_json(path / "input" / "resolved.json", config)
    identity_file = "model.json" if config["task"] == "pcet" else "system.json"
    write_json(path / "input" / identity_file, system.to_dict())
    if config.get("_input_path"):
        source = Path(config["_input_path"]).resolve()
        shutil.copy2(source, path / "input" / ("original" + source.suffix))




read_identity = _read_identity
validate_resume_identity = _validate_resume_identity
initialize_output = _initialize_output
check_extension_provenance = _check_extension_provenance

job_spec = _spec
