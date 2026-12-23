"""Late-bound runner resolution avoiding pesgen -> app static imports."""

from __future__ import annotations

import importlib

_RUNNER = None


def register_job_runner(runner) -> None:
    global _RUNNER
    _RUNNER = runner


def resolve_job_runner(runner=None):
    if runner is not None:
        return runner
    if _RUNNER is not None:
        return _RUNNER
    return importlib.import_module("pyrpmd.app.runner").run
