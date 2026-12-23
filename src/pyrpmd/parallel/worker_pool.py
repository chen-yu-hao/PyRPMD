"""Shared process-pool and worker-resource session management."""

from __future__ import annotations

import atexit
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
import multiprocessing as mp
from multiprocessing.util import Finalize
from typing import Any, Callable

from .execution import blas_thread_limit, task_potential


@dataclass
class WorkerState:
    """Handle owning a worker's BLAS thread limit and leased potential."""

    provider: Any
    payload: dict[str, Any] = field(default_factory=dict)
    _stack: ExitStack = field(default_factory=ExitStack, repr=False)
    _finalize: Any = field(default=None, repr=False)
    closed: bool = False

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            atexit.unregister(self.close)
        except Exception:
            pass
        if self._finalize is not None:
            try:
                self._finalize.cancel()
            except Exception:
                pass
            self._finalize = None
        self._stack.close()

    def __enter__(self) -> WorkerState:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def close_worker_resources(state_holder: dict[str, Any] | None = None) -> None:
    """Close any active worker session stored in ``state_holder``."""
    if state_holder is None:
        return
    session = state_holder.pop("_worker_session", None)
    blas_cm = state_holder.pop("blas_cm", None)
    provider_cm = state_holder.pop("provider_cm", None)
    provider = state_holder.pop("provider", None)
    state_holder.clear()
    if isinstance(session, WorkerState):
        session.close()
        return
    try:
        if provider_cm is not None:
            provider_cm.__exit__(None, None, None)
        elif provider is not None and callable(getattr(provider, "close", None)):
            provider.close()
    finally:
        if blas_cm is not None:
            blas_cm.__exit__(None, None, None)


def open_worker_resources(
    potential_spec: Any,
    system: Any,
    *,
    reuse_potentials: bool = True,
    on_provider: Callable[[Any], Any] | None = None,
    state_factory: Callable[[Any], dict[str, Any]] | None = None,
    state_holder: dict[str, Any] | None = None,
    register_atexit: bool = True,
    register_finalize: bool = True,
) -> WorkerState:
    """Initialize worker BLAS limits and leased potential with leak-free cleanup.

    Guarantees ``cm.__exit__`` and BLAS thread-limit restoration if ``on_provider``
    (e.g., static potential verification) or ``state_factory`` raises any
    ``BaseException``.
    """
    if state_holder is not None:
        close_worker_resources(state_holder)

    stack = ExitStack()
    stack.enter_context(blas_thread_limit())
    cm = None
    try:
        cm = task_potential(potential_spec, system, reuse=reuse_potentials)
        provider = cm.__enter__()
    except BaseException:
        stack.close()
        raise

    try:
        if on_provider is not None:
            on_provider(provider)
        payload = dict(state_factory(provider)) if state_factory is not None else {}
    except BaseException as exc:
        try:
            cm.__exit__(type(exc), exc, exc.__traceback__)
        finally:
            stack.close()
        raise

    stack.callback(cm.__exit__, None, None, None)
    state = WorkerState(provider=provider, payload=payload, _stack=stack)
    if register_finalize:
        state._finalize = Finalize(None, state.close, exitpriority=10)
    if register_atexit:
        atexit.register(state.close)
    if state_holder is not None:
        state_holder["_worker_session"] = state
        state_holder["provider"] = provider
        state_holder.update(payload)
    return state


class WorkerPoolSession:
    """Context-managed process pool and worker-session coordinator."""

    def __init__(
        self,
        workers: int = 1,
        *,
        initializer: Callable[..., Any] | None = None,
        initargs: tuple[Any, ...] = (),
        mp_context: Any = None,
        allow_serial: bool = False,
        serial_cleanup: Callable[[], Any] | None = None,
    ) -> None:
        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
            raise ValueError("workers must be a positive integer")
        self.workers = workers
        self.initializer = initializer
        self.initargs = tuple(initargs)
        self.mp_context = mp_context
        self.allow_serial = bool(allow_serial)
        self.serial_cleanup = serial_cleanup
        self._stack: ExitStack | None = None
        self._pool: ProcessPoolExecutor | None = None

    @property
    def pool(self) -> ProcessPoolExecutor | None:
        return self._pool

    def __enter__(self) -> WorkerPoolSession:
        if self._stack is not None:
            raise RuntimeError("WorkerPoolSession is already open")
        stack = ExitStack()
        try:
            if self.allow_serial and self.workers == 1:
                if self.initializer is not None:
                    self.initializer(*self.initargs)
                if self.serial_cleanup is not None:
                    stack.callback(self.serial_cleanup)
            else:
                ctx = self.mp_context if self.mp_context is not None else mp.get_context("spawn")
                self._pool = ProcessPoolExecutor(
                    max_workers=self.workers,
                    mp_context=ctx,
                    initializer=self.initializer,
                    initargs=self.initargs,
                )
                stack.callback(self._pool.shutdown, wait=True, cancel_futures=True)
        except BaseException:
            stack.close()
            self._pool = None
            raise
        self._stack = stack
        return self

    def submit(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Future:
        if self._stack is None:
            raise RuntimeError("WorkerPoolSession is not open")
        if self._pool is not None:
            return self._pool.submit(fn, *args, **kwargs)
        future: Future = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except BaseException as exc:
            future.set_exception(exc)
        return future

    def map(self, fn: Callable[..., Any], *iterables: Any, **kwargs: Any):
        if self._stack is None:
            raise RuntimeError("WorkerPoolSession is not open")
        if self._pool is not None:
            return self._pool.map(fn, *iterables, **kwargs)
        return (fn(*args) for args in zip(*iterables, strict=False))

    def close(self) -> None:
        if self._stack is not None:
            try:
                self._stack.close()
            finally:
                self._stack = None
                self._pool = None

    def __exit__(self, *exc) -> None:
        self.close()

    @staticmethod
    def open_worker(
        potential_spec: Any,
        system: Any,
        *,
        reuse_potentials: bool = True,
        on_provider: Callable[[Any], Any] | None = None,
        state_factory: Callable[[Any], dict[str, Any]] | None = None,
        state_holder: dict[str, Any] | None = None,
        register_atexit: bool = True,
        register_finalize: bool = True,
    ) -> WorkerState:
        return open_worker_resources(
            potential_spec,
            system,
            reuse_potentials=reuse_potentials,
            on_provider=on_provider,
            state_factory=state_factory,
            state_holder=state_holder,
            register_atexit=register_atexit,
            register_finalize=register_finalize,
        )

    @staticmethod
    def close_worker(state_holder: dict[str, Any] | None = None) -> None:
        close_worker_resources(state_holder)


__all__ = [
    "WorkerPoolSession",
    "WorkerState",
    "close_worker_resources",
    "open_worker_resources",
]
