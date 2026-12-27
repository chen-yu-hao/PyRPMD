"""Unit tests for WorkerPoolSession, ExecutionPlan fields, ContextVar isolation, and root_call."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from pyrpmd.core.errors import InputError, PyRPMDError
from pyrpmd.parallel import (
    ExecutionPlan,
    PathTaskExecutor,
    RootCallError,
    WorkerPoolSession,
    execution_context,
    execution_plan,
    open_worker_resources,
    root_call,
)
from pyrpmd.parallel import execution


def test_execution_plan_retains_reuse_and_batch_size():
    plan = execution_plan({"reuse_potentials": False, "trajectory_batch_size": 4})
    assert isinstance(plan, ExecutionPlan)
    assert plan.reuse_potentials is False
    assert plan.trajectory_batch_size == 4
    assert PathTaskExecutor is not None


def test_open_worker_resources_closes_cm_when_on_provider_raises(monkeypatch):
    events = []

    class FakeCM:
        def __enter__(self):
            events.append("enter")
            return SimpleNamespace(name="provider")

        def __exit__(self, exc_type, exc, tb):
            events.append(("exit", exc_type))
            return False

    monkeypatch.setattr("pyrpmd.parallel.worker_pool.task_potential", lambda *a, **kw: FakeCM())
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "5")

    def bad_static(_provider):
        raise ValueError("non-static potential")

    with pytest.raises(ValueError, match="non-static potential"):
        open_worker_resources(
            {"provider": "builtin"},
            None,
            on_provider=bad_static,
            register_atexit=False,
            register_finalize=False,
        )

    assert events == ["enter", ("exit", ValueError)]
    assert os.environ["OPENBLAS_NUM_THREADS"] == "5"


def test_worker_pool_session_serial_and_spawn():
    events = []
    with WorkerPoolSession(
        1,
        initializer=lambda tag: events.append(("init", tag)),
        initargs=("ok",),
        allow_serial=True,
        serial_cleanup=lambda: events.append(("cleanup", "ok")),
    ) as session:
        assert session.submit(lambda x: x + 1, 4).result() == 5
        assert list(session.map(lambda x: x * 2, [1, 2, 3])) == [2, 4, 6]
    assert events == [("init", "ok"), ("cleanup", "ok")]


def test_serial_cleanup_runs_once_after_partial_initialization():
    events = []

    def initialize():
        events.append("init")
        raise ValueError("partial initialization")

    session = WorkerPoolSession(1, allow_serial=True, initializer=initialize,
                                serial_cleanup=lambda: events.append("cleanup"))
    with pytest.raises(ValueError, match="partial initialization"):
        with session:
            pytest.fail("failed initialization must not enter the session")
    session.close()
    assert events == ["init", "cleanup"]


def test_root_call_preserves_structured_exception_and_message():
    def fail_input():
        raise InputError("bad temperature")

    with pytest.raises(InputError) as exc_info:
        root_call(fail_input)

    err = exc_info.value
    assert isinstance(err, InputError)
    assert isinstance(err, ValueError)
    assert isinstance(err, PyRPMDError)
    assert isinstance(err, RuntimeError)
    assert isinstance(err, RootCallError)
    assert "Root stage failed: InputError: bad temperature" in str(err)


def test_execution_context_var_resets_cleanly():
    plan = execution_plan()
    assert execution._CONTEXT_VAR.get() is None
    with execution_context(plan, 0) as ctx:
        assert execution._CONTEXT_VAR.get() is ctx
        assert execution._CONTEXT is ctx
    assert execution._CONTEXT_VAR.get() is None
    assert execution._CONTEXT is None
