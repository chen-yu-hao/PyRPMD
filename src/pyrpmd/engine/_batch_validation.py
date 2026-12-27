"""Shared batch/trajectory potential validation without circular imports."""

from __future__ import annotations

from ..potentials.base import batch_veto, metadata_flag
from ..potentials.contraction import DifferencePotential, SplitPotential


def validate_batch_potential(potential):
    """Require independent, history-independent physical PES frames.

    The built-in analytic providers and stateless C ABI providers have known
    frame semantics.  An arbitrary Python/ML provider must explicitly declare
    ``metadata['trajectory_batch_safe'] = True``.  That promises that changing
    frame order/count does not change any frame's result and that forces do not
    depend on earlier calls.  Explicit contradictory declarations always fail.
    RPC and other ring-coupled wrappers cannot flatten multiple rings.
    """
    metadata = getattr(potential, "metadata", {}) or {}
    if not isinstance(metadata, dict):
        raise ValueError("batched PES metadata must be a mapping")
    capabilities = metadata.get("capabilities", {}) or {}
    if not isinstance(capabilities, dict):
        raise ValueError("batched PES capabilities must be a mapping")
    if batch_veto(metadata):
        raise ValueError("cross-trajectory batching requires independent, stateless PES frames")

    # Recurse through adapters before accepting an outer declaration: a Python
    # wrapper must not hide a ring-coupled or explicitly stateful inner object.
    from ..potentials.python import PYTHON_EVALUATE, PythonPotential
    transparent, seen = potential, set()
    while (type(transparent) is PythonPotential
           and "evaluate" not in transparent.__dict__
           and PythonPotential.evaluate is PYTHON_EVALUATE):
        if id(transparent) in seen:
            raise ValueError("cyclic Python PES adapter cannot declare independent frames")
        seen.add(id(transparent))
        transparent = transparent.obj
        inner = getattr(transparent, "metadata", {}) or {}
        if not isinstance(inner, dict) or batch_veto(inner):
            raise ValueError("Python PES wraps a coupled/stateful provider")
    # An outer ASE adapter declaration must not hide a calculator's veto,
    # including a capability changed after construction.
    from ..potentials.optional import ASEPotential
    if isinstance(transparent, ASEPotential):
        transparent._check_trajectory_batch_contract()
    if (metadata_flag(metadata, "trajectory_batch_safe") is True
            or metadata_flag(metadata, "batch_independent") is True):
        return

    from ..potentials.builtin import HarmonicPotential
    if type(potential) is HarmonicPotential and (
        potential.k.ndim > 2 or potential.center.ndim > 2
    ):
        raise ValueError("batched harmonic parameters cannot depend on the frame axis")
    from ..potentials.cabi import CABI_EVALUATE, CABIPotential
    if (type(potential) is CABIPotential
            and "evaluate" not in potential.__dict__
            and CABIPotential.evaluate is CABI_EVALUATE
            and metadata_flag(capabilities, "stateful") is False):
        return
    if (type(potential) is PythonPotential
            and "evaluate" not in potential.__dict__
            and PythonPotential.evaluate is PYTHON_EVALUATE):
        # Unit conversion and force/gradient sign conversion are frame-local.
        validate_batch_potential(potential.obj)
        return
    raise ValueError(
        "custom PES must declare metadata['trajectory_batch_safe']=True "
        "before cross-trajectory batching"
    )




def _provider_tree(potential, providers, path=()):
    """Retain each ring contraction locally and batch only physical leaves."""
    if type(potential) in (SplitPotential, DifferencePotential):
        methods = ("evaluate", "evaluate_fast", "evaluate_slow", "_coordinates")
        if any(name in potential.__dict__ for name in methods):
            raise ValueError("custom split-potential methods cannot use trajectory batching")
        names = ("fast", "slow") if type(potential) is SplitPotential else ("target", "reference")
        return (potential, {name: _provider_tree(getattr(potential, name), providers, path + (name,))
                            for name in names})
    validate_batch_potential(potential)
    providers[path] = potential
    return path


def validate_trajectory_potential(potential):
    """Validate physical leaves, including explicit local RPC wrappers."""
    _provider_tree(potential, {})
