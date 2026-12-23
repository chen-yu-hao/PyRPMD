"""Subspace quantum correction orchestration."""


def __getattr__(name: str):
    if name in ("RateRun", "build_path", "load_rate_run", "path_model", "plane_model", "run_subspace_pipeline"):
        from . import pipeline
        return getattr(pipeline, name)
    if name == "subspace_corrections":
        from .execution import subspace_corrections
        return subspace_corrections
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
