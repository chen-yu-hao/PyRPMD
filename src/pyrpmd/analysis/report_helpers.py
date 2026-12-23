"""Shared collection and formatting helpers for saved-result reporting."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ..core.checkpoint import load_checkpoint
from .fes_result import fes_method


def _source(run, path, **extra):
    path = Path(path).resolve()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    previous = run["_sources"].get(str(path))
    if previous is not None and previous["sha256"] != digest:
        raise RuntimeError(f"Source changed during analysis: {path}")
    run["_sources"][str(path)] = {
        "path": str(path), "sha256": digest, "size": path.stat().st_size, **extra,
    }


def _json(run, path):
    _source(run, path)
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _npz(run, path):
    _source(run, path)
    with load_checkpoint(path) as data:
        run["_sources"][str(Path(path).resolve())]["integrity"] = data.envelope["integrity"]
        return dict(data.items())


def _finding(run, code, message, level="warning"):
    run["findings"].append({"level": level, "code": code, "message": message})


def _skip(run, figure, reason):
    run["skipped"].append({"figure": figure, "reason": reason})


def _guard(run, figure, action):
    """Record optional-artifact failures and return whether collection succeeded."""
    try:
        action()
        return True
    except (OSError, ValueError, KeyError, TypeError, ImportError) as error:
        _skip(run, figure, str(error))
        _finding(run, "artifact_unavailable", f"{figure}: {error}")
        return False


def _line(run, suffix, title, xlabel, ylabel, series, caption, **extra):
    plot = {"id": f"{run['id']}-{suffix}", "kind": "line", "title": title,
            "xlabel": xlabel, "ylabel": ylabel, "series": series,
            "caption": caption, **extra}
    run["_plots"].append(plot)
    return plot


def _selected_cv_names(config, task, method=None):
    """Resolve the saved sampling selection in the producer's axis order."""
    section = method if method in ("umbrella", "metadynamics", "opes") else fes_method({**config, "task": task})
    selected = config.get("fes", {}).get(section, config.get(section, {})).get("cvs")
    if selected is None:
        selected = config.get("fes", {}).get("cvs")
    if selected is not None:
        return [selected] if isinstance(selected, str) else list(selected)
    specifications = config.get("cvs", [])
    if isinstance(specifications, dict):
        return list(specifications)
    return [spec.get("name", f"CV {index + 1}") for index, spec in enumerate(specifications)]


def _table(run, path):
    _source(run, path)
    values = np.genfromtxt(path, names=True, delimiter=",", encoding="utf-8", ndmin=1)
    if not values.dtype.names:
        raise ValueError("Expected a named CSV table")
    return {key: values[key] for key in values.dtype.names}
