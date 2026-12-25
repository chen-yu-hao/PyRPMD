"""Canonical relative paths and published rate-generation artifact helpers."""

from __future__ import annotations

import json
from pathlib import Path

from .io import archive_path, archive_path_mapping, file_sha256

EXTENSION_FORMAT = "PyRPMD.rate.extensions.v1"
RECEIPT_FORMAT = "PyRPMD.rate.generation-receipt.v1"

__all__ = [
    "EXTENSION_FORMAT",
    "RECEIPT_FORMAT",
    "active_rate_directory",
    "archive_path",
    "archive_path_mapping",
    "generation_name",
    "read_generation",
]


def generation_name(production_steps):
    if type(production_steps) is not int or production_steps < 1:
        raise ValueError("Invalid rate generation production budget")
    return f"extensions/rate/production-{production_steps:012d}"


def read_generation(directory, pointer):
    """Validate the receipt and all published artifacts of one generation."""
    root = Path(directory).resolve()
    if not isinstance(pointer, dict) or pointer.get("format") != EXTENSION_FORMAT:
        raise ValueError("Unknown published rate extension format")
    target = pointer.get("production_steps")
    relative = generation_name(target)
    if pointer.get("generation") != relative:
        raise ValueError("Published rate extension has a conflicting generation path")
    path = root / relative
    resolved_path = path.resolve()
    if path.is_symlink() or not resolved_path.is_relative_to(root):
        raise ValueError("Rate generation must remain inside its run directory")
    receipt_path = path / "receipt.json"
    if receipt_path.is_symlink() or not receipt_path.resolve().is_relative_to(resolved_path):
        raise ValueError("Invalid rate generation receipt path")
    if file_sha256(receipt_path) != pointer.get("receipt_sha256"):
        raise ValueError("Rate generation receipt checksum differs")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if (not isinstance(receipt, dict) or receipt.get("format") != RECEIPT_FORMAT
            or receipt.get("production_steps") != target
            or receipt.get("generation") != relative
            or receipt.get("physics_fingerprint") != manifest.get("physics_fingerprint")):
        raise ValueError("Rate generation receipt does not match the original run")
    artifacts = archive_path_mapping(receipt.get("artifacts"))
    required = {"generation.json", "summary.json", "rate_pmf.json", "rate_pmf.npz",
                "umbrella/fes.npz", "umbrella/summary.json"}
    if not isinstance(artifacts, dict) or not required.issubset(artifacts):
        raise ValueError("Rate generation receipt lacks required scientific artifacts")
    for name, digest in artifacts.items():
        artifact_path = path / name
        if (not isinstance(name, str) or Path(name).is_absolute()
                or ".." in Path(name).parts
                or artifact_path.is_symlink()
                or not artifact_path.resolve().is_relative_to(resolved_path)):
            raise ValueError("Invalid rate generation artifact path")
        if file_sha256(artifact_path) != digest:
            raise ValueError(f"Rate generation artifact checksum differs: {name}")
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    if (not isinstance(summary, dict) or summary.get("task") != "rate"
            or summary.get("effective_production_steps") != target):
        raise ValueError("Rate generation summary has a conflicting production budget")
    if summary.get("kappa") is not None and "recrossing.npz" not in artifacts:
        raise ValueError("Rate generation receipt lacks required scientific artifacts")
    return path, summary, {**receipt, "artifacts": artifacts}


def active_rate_directory(directory, summary=None):
    """Return the committed artifact folder, retaining legacy root layouts."""
    root = Path(directory).resolve()
    if summary is None:
        summary_path = root / "results" / "summary.json"
        if not summary_path.is_file():
            return root
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if "rate_extension" not in summary:
        return root
    pointer = summary["rate_extension"]
    path, saved, _ = read_generation(root, pointer)
    for key, value in saved.items():
        if summary.get(key) != value:
            raise ValueError(f"Published rate summary differs from its generation: {key}")
    return path
