"""Independent tasks, persistent bead workers and hierarchical MPI execution.

The MPI path uses one trajectory/window group per B bead workers, with optional
R private LAMMPS ranks per bead worker. Every bead result belongs to its current
collective call; no stale/asynchronous forces are used. No world barrier is
inserted into an integration step.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial
import copy
import multiprocessing as mp
from multiprocessing.util import Finalize
import os
import pickle
import sys
import threading
from typing import Any, Callable

import numpy as np
from threadpoolctl import threadpool_limits

from ..core.errors import PyRPMDError


def _int(value, name, minimum=1):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or value < minimum
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


from ..core.execution_plan import ExecutionPlan, execution_plan


def _optional_world():
    # Merely importing mpi4py.MPI may call MPI_Init and abort in environments
    # without transport/socket access. A serial workflow must not initialize MPI
    # just because an optional wheel happens to be installed.
    mpi = sys.modules.get("mpi4py.MPI")
    if mpi is not None and mpi.Is_initialized() and not mpi.Is_finalized():
        return mpi.COMM_WORLD
    launched = any(
        key in os.environ
        for key in ("OMPI_COMM_WORLD_RANK", "PMI_RANK", "PMIX_RANK", "MPI_LOCALRANKID")
    )
    if not launched:
        return None
    try:
        from mpi4py import MPI
    except (ImportError, RuntimeError, OSError) as exc:
        raise RuntimeError(
            "An MPI launcher was detected but mpi4py/MPI is unavailable"
        ) from exc
    return MPI.COMM_WORLD


def is_root():
    """Do not initialize MPI for an ordinary serial/process invocation."""
    world = _optional_world()
    return world is None or world.Get_rank() == 0


def broadcast(value, root=0):
    """World broadcast for multi-stage workflows; identity without MPI."""
    world = _optional_world()
    if world is None or world.Get_size() == 1:
        return value

    # Object bcast pickles before entering MPI. Report failures before peers
    # wait for data, then send the already serialized buffer directly.
    sender = world.Get_rank() == root
    header = None
    if sender:
        try:
            packet = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
            header = (len(packet), None)
        except Exception as exc:
            header = (0, _result_error(exc))
    size, error = world.bcast(header, root=root)
    if error:
        raise RootCallError("MPI broadcast serialization failed: " + error)
    if not sender:
        packet = bytearray(size)
    world.Bcast(packet, root=root)
    # Match mpi4py's object broadcast: even root sees the reconstructed value.
    try:
        value = pickle.loads(packet)
    except Exception as exc:
        error = _result_error(exc)
    errors = world.allgather(error)
    if any(errors):
        raise RootCallError("MPI broadcast deserialization failed: " + next(e for e in errors if e))
    return value


class RootCallError(PyRPMDError, RuntimeError):
    """Structured exception preserving the original root exception type."""

    def __init__(
        self,
        message: str,
        *,
        root_exception_type: type[BaseException] = RuntimeError,
        root_exception_message: str = "",
    ):
        super().__init__(message)
        self.root_exception_type = root_exception_type
        self.root_exception_message = root_exception_message


_ROOT_ERROR_CLASSES: dict[type[BaseException], type[RootCallError]] = {}


def _root_error_class(exc_type: type[BaseException]) -> type[RootCallError]:
    cached = _ROOT_ERROR_CLASSES.get(exc_type)
    if cached is not None:
        return cached
    if exc_type is RuntimeError or exc_type is RootCallError or not isinstance(exc_type, type):
        return RootCallError
    for bases in ((exc_type, RootCallError), (RootCallError, exc_type)):
        try:
            cls = type(
                f"Root{exc_type.__name__}",
                bases,
                {"__str__": lambda self: self._formatted_message},
            )
            _ROOT_ERROR_CLASSES[exc_type] = cls
            return cls
        except TypeError:
            continue
    return RootCallError


def _make_root_error(error_payload) -> BaseException:
    if isinstance(error_payload, tuple) and len(error_payload) == 3:
        exc_type, summary, raw_message = error_payload
    else:
        exc_type, summary, raw_message = RuntimeError, str(error_payload), str(error_payload)
    formatted = f"Root stage failed: {summary}"
    if not isinstance(exc_type, type) or not issubclass(exc_type, BaseException):
        exc_type = RuntimeError
    cls = _root_error_class(exc_type)
    if cls is RootCallError:
        return RootCallError(
            formatted,
            root_exception_type=exc_type,
            root_exception_message=raw_message,
        )
    try:
        exc = cls(formatted)
    except Exception:
        try:
            exc = cls.__new__(cls)
        except Exception:
            return RootCallError(
                formatted,
                root_exception_type=exc_type,
                root_exception_message=raw_message,
            )
        BaseException.__init__(exc, formatted)
    exc._formatted_message = formatted
    exc.root_exception_type = exc_type
    exc.root_exception_message = raw_message
    return exc


def _serializable_exc_type(exc: BaseException) -> type[BaseException]:
    """Return a picklable exception class preserving the root exception hierarchy."""
    candidate = getattr(exc, "root_exception_type", type(exc))
    if not isinstance(candidate, type) or not issubclass(candidate, BaseException):
        candidate = type(exc)
    for cls in candidate.__mro__:
        if not issubclass(cls, BaseException):
            continue
        if (
            getattr(cls, "__module__", None) in (None, "<locals>")
            or "<locals>" in getattr(cls, "__qualname__", "")
        ):
            continue
        try:
            pickle.dumps(cls)
            return cls
        except Exception:
            continue
    return RuntimeError


def root_call(function, *args, **kwargs):
    """Run analysis/I/O on root and broadcast its value or its exception."""
    payload = None
    if is_root():
        try:
            payload = (function(*args, **kwargs), None)
        except Exception as exc:
            serializable_type = _serializable_exc_type(exc)
            message = _error_text(exc)
            payload = (None, (serializable_type, f"{type(exc).__name__}: {message}", message))
    value, error = broadcast(payload)
    if error is not None:
        raise _make_root_error(error)
    return value


def _error_text(exc):
    # A provider exception with a broken __str__ must still reach the collective.
    try:
        return str(exc)
    except Exception:
        return "<unprintable exception>"


def _result_error(exc):
    return f"{type(exc).__name__}: {_error_text(exc)}"


def _combine(results):
    from pyrpmd.potentials import PESResult, PotentialError

    virials = [r.virial for r in results]
    present = [v is not None for v in virials]
    if any(present) and not all(present):
        raise PotentialError("Bead PES chunks disagree on optional virial availability")

    return PESResult(
        np.concatenate([np.asarray(r.energy) for r in results]),
        np.concatenate([np.asarray(r.forces) for r in results]),
        np.concatenate([np.asarray(r.status, dtype=np.int32) for r in results]),
        tuple(m for r in results for m in r.messages),
        None if not any(present) else np.concatenate(virials),
    )


_BEAD_PROVIDER = None


@contextmanager
def _blas_thread_limit():
    """Limit loaded BLAS pools and newly imported libraries for one task scope.

    These controls are process-wide. They deliberately leave OpenMP dynamics
    threads alone, and restore both the environment and loaded pool settings
    when an in-process batch returns or raises.
    """
    variables = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
    previous = {name: os.environ.get(name) for name in variables}
    try:
        for name in variables:
            os.environ[name] = "1"
        with threadpool_limits(limits=1, user_api="blas"):
            yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _bead_init(spec, system):
    global _BEAD_PROVIDER
    from pyrpmd.potentials import make_potential

    # Keep one limiter for the worker's entire lifetime, rather than scanning
    # loaded libraries on every PES request. Finalize also runs for the normal
    # multiprocessing exit path, where ordinary atexit hooks are not assured.
    limits = ExitStack()
    try:
        limits.enter_context(_blas_thread_limit())
        _BEAD_PROVIDER = make_potential(spec, system)
        if callable(getattr(_BEAD_PROVIDER, "close", None)):
            limits.callback(_BEAD_PROVIDER.close)
        # A provider factory may have loaded another BLAS implementation.
        limits.enter_context(threadpool_limits(limits=1, user_api="blas"))
    except BaseException:
        limits.close()
        raise
    Finalize(None, limits.close, exitpriority=10)


def _bead_evaluate(x):
    return _BEAD_PROVIDER.evaluate(x)


def _bead_reuse_allowed():
    return _can_reuse_potential(_BEAD_PROVIDER)


class ProcessBeadPotential:
    """Persistent spawn workers isolate non-reentrant legacy Fortran libraries."""

    def __init__(self, spec, system, workers):
        self.workers = _int(workers, "bead_workers")
        self.metadata = {"provider": "process-bead", "workers": self.workers}
        self.pool = ProcessPoolExecutor(
            max_workers=self.workers,
            mp_context=mp.get_context("spawn"),
            initializer=_bead_init,
            initargs=(spec, system),
        )
        self.closed = False

    def evaluate(self, positions):
        if self.closed:
            raise RuntimeError("Potential is closed")
        x = np.asarray(positions, dtype=np.float64)
        if x.ndim != 3 or len(x) == 0 or x.shape[2] != 3:
            raise ValueError("PES positions must have shape [B,N,3] with B>0")
        parts = [
            np.ascontiguousarray(a)
            for a in np.array_split(x, min(self.workers, len(x)))
        ]
        return _combine(list(self.pool.map(_bead_evaluate, parts)))

    def close(self):
        if not self.closed:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.closed = True

    def _task_reuse_allowed(self):
        # Ask the actual initialized plugin, not a guessed capability from its
        # factory name. All workers use the same spec/System and initializer.
        return self.pool.submit(_bead_reuse_allowed).result()


class _MPIBeadPotential:
    def __init__(self, spec, system, context):
        self.comm = context.comm
        self.engine_comm = context.engine_comm
        self._owner_context = context
        self.identifier = context.next_id
        context.next_id += 1
        self.metadata = {"provider": "mpi-bead", "workers": context.plan.bead_workers}
        if self.engine_comm is not None:
            self.metadata["pes_ranks"] = self.engine_comm.Get_size()
            if isinstance(spec, dict) and "communicator" in spec.get("params", {}):
                raise ValueError("The MPI executor owns the LAMMPS communicator")
        # A provider-specific decoder may fail on one rank. Keep it outside
        # the service command broadcast so that rank still participates in cleanup.
        packet = pickle.dumps((spec, system), protocol=pickle.HIGHEST_PROTOCOL)
        self.comm.bcast(("create", self.identifier, packet), root=0)
        local_error = None
        self.local = None
        try:
            self.local = _load_mpi_potential(packet, self.engine_comm)
        except Exception as exc:
            local_error = _result_error(exc)
        errors = self.comm.gather(local_error, root=0)
        self.closed = False
        if any(errors):
            # Every rank has returned from creation. Release any contexts that
            # succeeded before reporting another rank's initialization error.
            try:
                self.close()
            except Exception as exc:
                errors.append(_result_error(exc))
            raise RuntimeError(
                "PES initialization failed: " + "; ".join(e for e in errors if e)
            )
        context.providers.append(self)

    def evaluate(self, positions):
        if self.closed:
            raise RuntimeError("Potential is closed")
        x = np.ascontiguousarray(positions, dtype=np.float64)
        if x.ndim != 3 or x.shape[-1] != 3 or len(x) < 1:
            raise ValueError("PES positions must have shape [B,N,3]")
        self.comm.bcast(("evaluate", self.identifier, x.shape), root=0)
        local = _scatter_mpi_coordinates(self.comm, x, x.shape, self.engine_comm)
        responses, error = _evaluate_mpi_response(self.local, local, self.comm, self.engine_comm)
        if error:
            raise RuntimeError("MPI bead PES failure: " + error)
        return _combine(responses)

    def _task_reuse_allowed(self):
        return _can_reuse_potential(self.local)

    def close(self):
        if not self.closed:
            self.comm.bcast(("close", self.identifier), root=0)
            error = None
            try:
                if hasattr(self.local, "close"):
                    self.local.close()
            except Exception as exc:
                error = _result_error(exc)
            errors = self.comm.gather(error, root=0)
            self.closed = True
            if self in self._owner_context.providers:
                self._owner_context.providers.remove(self)
            self._owner_context = None
            if any(errors):
                raise RuntimeError(
                    "PES close failed: " + "; ".join(e for e in errors if e)
                )


def _evaluate_response(provider, x):
    if len(x) == 0:
        return None, None
    try:
        return provider.evaluate(x), None
    except Exception as exc:
        return None, _result_error(exc)


def _load_mpi_potential(packet, engine_comm):
    """Report any failed decode before a collective provider constructor."""
    error = None
    try:
        spec, system = pickle.loads(packet)
    except Exception as exc:
        if engine_comm is None:
            raise
        error = _result_error(exc)
    if engine_comm is not None:
        # No member may enter a collective LAMMPS constructor if a peer
        # failed to decode its configuration.
        errors = engine_comm.allgather(error)
        if any(errors):
            raise RuntimeError(next(e for e in errors if e))
    return _make_mpi_potential(spec, system, engine_comm)


def _make_mpi_potential(spec, system, engine_comm):
    """Inject a private live communicator only after config distribution.

    Communicators never enter serialized inputs, cache keys or run identity.
    Each LAMMPS provider duplicates this borrowed communicator for its own
    lifetime; the executor owns the original until its service has finished.
    """
    from pyrpmd.potentials import make_potential

    if engine_comm is not None:
        if not isinstance(spec, dict) or spec.get("provider", spec.get("type")) != "lammps":
            raise ValueError("pes_ranks>1 requires the LAMMPS provider")
        spec = copy.deepcopy(spec)
        params = spec.setdefault("params", {})
        if "communicator" in params:
            raise ValueError("The MPI executor owns the LAMMPS communicator")
        params["communicator"] = engine_comm
    return make_potential(spec, system)


def _scatter_mpi_coordinates(comm, x, shape, engine_comm):
    """Split as np.array_split, sending each float64 chunk only to its engine leader."""
    from mpi4py import MPI

    ranks = 1 if engine_comm is None else engine_comm.Get_size()
    workers = comm.Get_size() // ranks
    width, extra = divmod(shape[0], workers)
    worker, member = divmod(comm.Get_rank(), ranks)
    local = np.empty((width + (worker < extra), *shape[1:]), dtype=np.float64)
    source = None
    if x is not None:
        counts = [0] * comm.Get_size()
        for i in range(workers):
            counts[i * ranks] = (width + (i < extra)) * shape[1] * 3
        source = [x, counts, MPI.DOUBLE]
    comm.Scatterv(source, [local, 0 if member else local.size, MPI.DOUBLE], root=0)
    if engine_comm is not None:
        engine_comm.Bcast(local, root=0)
    return local


def _gather_mpi_results(comm, result, error):
    """Gather serialized task or PES packets and decode only on their leader."""
    from mpi4py import MPI

    try:
        packet = pickle.dumps((result, error), protocol=pickle.HIGHEST_PROTOCOL)
    except Exception as exc:
        packet = pickle.dumps((None, "Result serialization failed: " + _result_error(exc)))
    # Use buffer collectives so a large packet is never pickled a second time.
    root = comm.Get_rank() == 0
    sizes = np.empty(comm.Get_size(), dtype=np.int64) if root else None
    comm.Gather(np.int64(len(packet)), sizes, root=0)
    if root:
        data = np.empty(sizes.sum(), dtype=np.uint8)
    comm.Gatherv([packet, MPI.BYTE], [data, sizes, MPI.BYTE] if root else None, root=0)
    if not root:
        return None, None
    values, errors, offset = [], [], 0
    for size in sizes:
        try:
            value, error = pickle.loads(memoryview(data)[offset:offset + size])
        except Exception as exc:
            return None, "Result deserialization failed: " + _result_error(exc)
        if error:
            errors.append(error)
        elif value is not None:
            values.append(value)
        offset += size
    return values, "; ".join(errors)


def _evaluate_mpi_response(provider, x, comm, engine_comm):
    result, error = _evaluate_response(provider, x)
    # All engine ranks evaluate collectively, but each bead result is returned
    # exactly once. Keep errors from every rank for collective failure handling.
    if engine_comm is not None and engine_comm.Get_rank() != 0:
        result = None
    return _gather_mpi_results(comm, result, error)


def _mpi_service(comm, engine_comm=None):
    providers = {}
    while True:
        command = comm.bcast(None, root=0)
        op = command[0]
        if op == "finish":
            break
        if op == "create":
            _, key, packet = command
            error = None
            try:
                providers[key] = _load_mpi_potential(packet, engine_comm)
            except Exception as exc:
                error = _result_error(exc)
            comm.gather(error, root=0)
        elif op == "evaluate":
            x = _scatter_mpi_coordinates(comm, None, command[2], engine_comm)
            _evaluate_mpi_response(providers.get(command[1]), x, comm, engine_comm)
        elif op == "close":
            provider = providers.pop(command[1], None)
            error = None
            try:
                if provider is not None and hasattr(provider, "close"):
                    provider.close()
            except Exception as exc:
                error = _result_error(exc)
            comm.gather(error, root=0)
        else:
            raise RuntimeError(f"Invalid internal MPI command {op!r}")
    for provider in providers.values():
        if hasattr(provider, "close"):
            provider.close()


@dataclass
class _Context:
    plan: ExecutionPlan
    slot: int
    comm: Any = None
    next_id: int = 0
    potentials: dict = field(default_factory=dict)
    releases: dict = field(default_factory=dict)
    borrowed: set = field(default_factory=set)
    cleanup: ExitStack = field(default_factory=ExitStack)
    providers: list = field(default_factory=list)
    engine_comm: Any = None


_CONTEXT_VAR: ContextVar[Any] = ContextVar("pyrpmd_parallel_context", default=None)
_THREAD_CONTEXT = threading.local()
_TASK_POTENTIAL_TRANSFORM = ContextVar("pyrpmd_task_potential_transform", default=None)


def _thread_context():
    stack = getattr(_THREAD_CONTEXT, "stack", None)
    return stack[-1] if stack else None


def __getattr__(name: str):
    if name == "_CONTEXT":
        return _current_context()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _current_context():
    ctx = _CONTEXT_VAR.get()
    if ctx is not None:
        return ctx
    ctx = _thread_context()
    if ctx is not None:
        return ctx
    return globals().get("_CONTEXT")


@contextmanager
def _task_potential_transform(transform):
    """Temporarily wrap borrowed providers in the calling execution context.

    The ordinary task lease retains ownership and closes the original provider.
    Transforms are not propagated to newly spawned workers or threads; callers
    requiring complete instrumentation must validate their execution route.
    """
    if not callable(transform):
        raise TypeError("task potential transform must be callable")
    token = _TASK_POTENTIAL_TRANSFORM.set(transform)
    try:
        yield
    finally:
        _TASK_POTENTIAL_TRANSFORM.reset(token)


@contextmanager
def _context(plan, slot, comm=None, engine_comm=None):
    ctx = _Context(plan, slot, comm, engine_comm=engine_comm)
    stack = getattr(_THREAD_CONTEXT, "stack", None)
    if stack is None:
        stack = []
        _THREAD_CONTEXT.stack = stack
    stack.append(ctx)
    token = _CONTEXT_VAR.set(ctx)
    try:
        with ctx.cleanup:
            yield ctx
    finally:
        errors = []
        try:
            # A task can fail before its own finally block or omit close().
            # Finish these collectives before the group service receives finish.
            for provider in tuple(ctx.providers):
                if not provider.closed:
                    try:
                        provider.close()
                    except Exception as exc:
                        errors.append(_result_error(exc))
        finally:
            _CONTEXT_VAR.reset(token)
            if stack and stack[-1] is ctx:
                stack.pop()
        if errors:
            raise RuntimeError("MPI PES cleanup failed: " + "; ".join(errors))


def _potential_cache_token(value):
    """Snapshot only ordinary configuration data; never hash mutable identity.

    Unsupported Python objects are deliberately not reused. In particular an
    already constructed provider remains an explicitly owned per-task object.
    Including the complete System prevents sharing across different cells,
    isotopes, geometries, charges or atom orderings.
    """
    from pathlib import Path
    from pyrpmd.core.system import System

    if type(value) is System:
        return ("System", _potential_cache_token(vars(value)))
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError("object arrays cannot identify a reusable potential")
        return ("array", value.dtype.str, value.shape, value.tobytes())
    if isinstance(value, np.generic):
        return _potential_cache_token(value.item())
    if value is None or type(value) in (bool, int, float, str, bytes):
        return (type(value).__name__, value)
    if isinstance(value, Path):
        return ("path", str(value))
    if type(value) in (list, tuple):
        return (type(value).__name__, tuple(_potential_cache_token(x) for x in value))
    if type(value) is dict and all(isinstance(k, str) for k in value):
        return ("dict", tuple((k, _potential_cache_token(value[k])) for k in sorted(value)))
    raise TypeError("potential reuse requires ordinary serializable configuration")


def _can_reuse_potential(provider):
    check = getattr(provider, "_task_reuse_allowed", None)
    if callable(check):
        return bool(check())
    from ..potentials.base import metadata_flag

    metadata = getattr(provider, "metadata", {}) or {}
    for source in (metadata, metadata.get("capabilities") or {}):
        if metadata_flag(source, "reuse_across_tasks", True) is not True:
            return False
        if any(metadata_flag(source, key, False) is not False
               for key in ("stateful", "history_dependent", "time_dependent")):
            return False
    return True


@contextmanager
def task_potential(spec, system, *, reuse=True):
    """Lease an actual provider for one task, reusing it within its worker.

    The worker closes cached providers once, after its entire task batch (also
    on exceptions), before an MPI group sends ``finish``. Without an explicit
    scoped transform, the returned object is not proxied, so native PES bindings
    and custom dispatch keep working.
    Outside ``run_tasks`` this is an ordinary create/close context manager.
    Stateful plugins can declare ``metadata['reuse_across_tasks']=False``;
    callers can opt out with ``reuse=False`` or ``parallel.reuse_potentials=False``.
    """
    if not isinstance(reuse, (bool, np.bool_)):
        raise ValueError("reuse_potentials must be a boolean")
    context = _current_context()
    key = None
    if reuse and context is not None and context.plan.reuse_potentials and isinstance(spec, dict):
        try:
            key = (_potential_cache_token(spec), _potential_cache_token(system))
        except TypeError:
            pass
    # Nested leases must not alias a non-reentrant provider.
    if key is not None and key in context.borrowed:
        key = None
    provider = context.potentials.get(key) if key is not None else None
    if provider is None:
        provider = make_task_potential(spec, system)
        try:
            reusable = key is not None and _can_reuse_potential(provider)
        except BaseException:
            if callable(getattr(provider, "close", None)):
                provider.close()
            raise
        if reusable:
            context.potentials[key] = provider
            release = ExitStack()
            if callable(getattr(provider, "close", None)):
                release.callback(provider.close)
            context.releases[key] = release
            context.cleanup.callback(release.close)
        else:
            key = None
    if key is not None:
        context.borrowed.add(key)
    try:
        transform = _TASK_POTENTIAL_TRANSFORM.get()
        yield provider if transform is None else transform(provider)
    except BaseException:
        # A caller may catch a task failure and continue its batch. Do not hand
        # a possibly damaged backend to that next task. Cleanup still owns it.
        if key is not None:
            context.potentials.pop(key, None)
            context.releases.pop(key).close()
        raise
    finally:
        if key is None:
            if callable(getattr(provider, "close", None)):
                provider.close()
        else:
            context.borrowed.remove(key)


def make_task_potential(spec, system):
    """Construct the appropriate PES inside a task dispatched by run_tasks."""
    from pyrpmd.potentials import make_potential
    from pyrpmd.potentials.registry import get_provider_spec

    context = _current_context()
    if context is None:
        return make_potential(spec, system)
    plan = context.plan
    spec = copy.deepcopy(spec)
    if plan.mode == "gpu":
        device = plan.devices[
            (context.slot // plan.trajectories_per_gpu) % len(plan.devices)
        ]
        if isinstance(spec, dict):
            spec["device"] = device
            kind = spec.get("provider", spec.get("type", "builtin"))
        else:
            kind = None
        provider_spec = get_provider_spec(kind) if isinstance(kind, str) else None
        if kind in ("cabi", "native"):
            # C ABI providers receive runtime options through the opaque params
            # mapping. The scheduler's placement must be authoritative for
            # JaxPIP/ONNX contexts created by GPU workers.
            params = dict(spec.get("params", {}))
            params["device"] = device
            spec["params"] = params
        if provider_spec is None or not provider_spec.supports_gpu:
            raise ValueError(
                "GPU execution requires a provider with an actual GPU implementation"
            )
    if context.comm is not None and context.comm.Get_size() > 1:
        return _MPIBeadPotential(spec, system, context)
    if plan.mode == "bead" and plan.bead_workers > 1:
        return ProcessBeadPotential(spec, system, plan.bead_workers)
    provider = make_potential(spec, system)
    if plan.mode == "gpu":
        metadata = getattr(provider, "metadata", {})
        declared = (
            metadata.get("execution_device", metadata.get("device", ""))
            if isinstance(metadata, dict)
            else ""
        )
        requested = spec["device"]
        if str(declared) != requested and not (
            declared == "cuda" and requested == "cuda:0"
        ):
            if hasattr(provider, "close"):
                provider.close()
            raise ValueError(
                f"GPU task requested {requested}, but provider declares {declared!r}"
            )
    return provider


def _execute_batch(payload):
    function, indexed_tasks, plan, slot = payload
    # NumPy is imported before spawn invokes this function, so environment
    # variables alone cannot limit its already initialized BLAS thread pool.
    with _blas_thread_limit(), _context(plan, slot):
        return [(index, function(task)) for index, task in indexed_tasks]


def _process_dynamic_init(plan):
    """Keep CPU worker context/BLAS limits alive across dynamically assigned tasks."""
    resources = ExitStack()
    try:
        resources.enter_context(_blas_thread_limit())
        # Local dynamic scheduling is CPU-only: no slot-dependent GPU mapping.
        resources.enter_context(_context(plan, 0))
    except BaseException:
        resources.close()
        raise
    # multiprocessing exits do not reliably run ordinary atexit handlers.
    Finalize(None, resources.close, exitpriority=10)


_TASK_TAG = 4101
_RESULT_TAG = 4102


def _dynamic_dispatch(control, leaders, count, mpi):
    """Refill the first available group; drain all in-flight work on failure.

    Only the coordinator calls this helper. A separate communicator keeps these
    point-to-point messages distinct from workflow and bead collectives.
    """
    next_index, active, results, errors = 0, {}, {}, []
    for leader in leaders:
        index = next_index if next_index < count else None
        control.send(index, dest=leader, tag=_TASK_TAG)
        if index is not None:
            active[leader] = index
            next_index += 1
    while active:
        status = mpi.Status()
        packet = control.recv(source=mpi.ANY_SOURCE, tag=_RESULT_TAG, status=status)
        leader = status.Get_source()
        expected = active.pop(leader)
        try:
            index, value, error = pickle.loads(packet)
            if index != expected:
                raise RuntimeError(f"group {leader} returned task {index}, expected {expected}")
        except Exception as exc:
            index, value, error = expected, None, _result_error(exc)
        if error is not None:
            errors.append(f"task {index}: {error}")
        else:
            results[index] = value
        # A failed task stops new work. Already-running groups still finish and
        # receive STOP, so no peer remains blocked in recv or in a bead service.
        index = next_index if not errors and next_index < count else None
        control.send(index, dest=leader, tag=_TASK_TAG)
        if index is not None:
            active[leader] = index
            next_index += 1
    return [results[i] for i in sorted(results)], errors


def _close_uncached_mpi_potentials(context):
    """End a task's owned MPI providers without closing worker-cache leases."""
    cached = {id(provider) for provider in context.potentials.values()}
    errors = []
    for provider in tuple(context.providers):
        if not provider.closed and id(provider) not in cached:
            try:
                provider.close()
            except Exception as exc:
                errors.append(_result_error(exc))
    if errors:
        raise RuntimeError("MPI PES cleanup failed: " + "; ".join(errors))


def _dynamic_worker(function, tasks, plan, slot, group, control, engine_comm=None):
    # A worker owns its cache for the whole queue, just as a static slot does.
    # The bead service stays alive until _mpi_run sends its final finish command.
    with _context(plan, slot, group, engine_comm) as context:
        while True:
            index = control.recv(source=0, tag=_TASK_TAG)
            if index is None:
                return
            try:
                value = function(tasks[index])
            except Exception as exc:
                value, error = None, _result_error(exc)
            else:
                error = None
            try:
                # make_task_potential still gives the task ownership. Omitted
                # close() calls must not accumulate across the longer context.
                _close_uncached_mpi_potentials(context)
            except Exception as exc:
                error = "; ".join(e for e in (error, _result_error(exc)) if e)
                value = None
            try:
                packet = pickle.dumps((index, value, error), protocol=pickle.HIGHEST_PROTOCOL)
            except Exception as exc:
                # Serialize before send: an unpicklable task result must become
                # a collective error, rather than strand the coordinator in recv.
                error = "Task result serialization failed: " + _result_error(exc)
            if error is not None:
                # Release cached engines before reporting failure and waiting
                # for STOP. No failed task may leave a reusable damaged model.
                try:
                    context.cleanup.close()
                except Exception as exc:
                    error += "; Cached PES cleanup failed: " + _result_error(exc)
                finally:
                    context.potentials.clear()
                    context.releases.clear()
                packet = pickle.dumps((index, None, error), protocol=pickle.HIGHEST_PROTOCOL)
            control.send(packet, dest=0, tag=_RESULT_TAG)


def _mpi_inputs(world, tasks, config):
    """Agree on the collective schedule before any rank enters a split."""
    try:
        plan = execution_plan(config)
        tasks = list(tasks)
        layout = (plan.mode, plan.scheduling, plan.coordinator_ranks, plan.trajectory_groups,
                  plan.bead_workers, plan.pes_ranks, plan.trajectory_batch_size, plan.reuse_potentials)
        request = (layout, len(tasks), None)
    except Exception as exc:
        request = (None, None, _result_error(exc))
    requests = world.allgather(request)
    for rank, (_, _, error) in enumerate(requests):
        if error:
            raise ValueError(f"MPI task setup failed on rank {rank}: {error}")
    if len({layout for layout, _, _ in requests}) != 1:
        raise ValueError("Every MPI rank must supply the same execution topology")
    if len({count for _, count, _ in requests}) != 1:
        raise ValueError("Every MPI rank must supply the same task count")
    return tasks, plan


def _mpi_static_results(world, results, count, error):
    chunks, error = _gather_mpi_results(world, None if error else results, error)
    error = world.bcast(error, root=0)
    if error:
        raise RuntimeError("MPI task failed: " + error)
    if chunks is None:
        return None
    ordered = [None] * count
    for chunk in chunks:
        for index, value in chunk:
            ordered[index] = value
    return ordered


def _mpi_run(function, tasks, config):
    try:
        from mpi4py import MPI
    except (ImportError, RuntimeError, OSError) as exc:
        raise RuntimeError(
            "MPI backend requires the optional mpi4py package and an MPI runtime"
        ) from exc
    world = MPI.COMM_WORLD
    tasks, plan = _mpi_inputs(world, tasks, config)
    group_size = plan.bead_workers * plan.pes_ranks
    expected = plan.coordinator_ranks + plan.trajectory_groups * group_size
    if world.Get_size() != expected:
        topology = "coordinator_ranks+G*B" + ("*R" if plan.pes_ranks > 1 else "")
        raise ValueError(
            f"MPI world has {world.Get_size()} ranks; expected "
            f"{topology}={expected}"
        )
    rank = world.Get_rank()
    worker_rank = rank - plan.coordinator_ranks
    group_id = worker_rank // group_size if worker_rank >= 0 else MPI.UNDEFINED
    device_slot = group_id
    if plan.mode == "gpu":
        # CUDA device IDs are local to each node / CUDA_VISIBLE_DEVICES. Global
        # rank arithmetic is wrong when the launcher scatters ranks over nodes.
        local = world.Split_type(MPI.COMM_TYPE_SHARED, key=rank)
        mapping = (plan.devices, plan.trajectories_per_gpu) if worker_rank >= 0 else None
        placements = local.allgather(mapping)
        device_slot = sum(p is not None for p in placements[:local.Get_rank()])
        workers = [p for p in placements if p is not None]
        local_error = None
        expected_local = len(workers[0][0]) * workers[0][1] if workers else 0
        if len(set(workers)) > 1:
            local_error = f"MPI GPU node {MPI.Get_processor_name()} has inconsistent worker device mappings"
        elif len(workers) != expected_local:
            local_error = (
                f"MPI GPU node {MPI.Get_processor_name()} has {len(workers)} worker ranks; "
                f"expected len(devices)*trajectories_per_gpu={expected_local}"
            )
        local.Free()
        placement_errors = world.allgather(local_error)
        if any(placement_errors):
            raise ValueError("; ".join(sorted(set(e for e in placement_errors if e))))
    if not tasks:
        return [] if rank == 0 else None
    group = world.Split(group_id, rank)
    engine_comm = None
    if worker_rank >= 0 and plan.pes_ranks > 1:
        engine_comm = group.Split(group.Get_rank() // plan.pes_ranks, rank)
    control = world.Dup() if plan.scheduling == "dynamic" else None
    results, error = [], None
    if worker_rank < 0:
        leaders = [plan.coordinator_ranks + i * group_size
                   for i in range(plan.trajectory_groups)]
        results, errors = _dynamic_dispatch(control, leaders, len(tasks), MPI)
        if errors:
            error = "; ".join(errors)
    elif group.Get_rank() == 0:
        try:
            if control is not None:
                _dynamic_worker(function, tasks, plan, device_slot, group, control, engine_comm)
            else:
                with _context(plan, device_slot, group, engine_comm):
                    for index in range(group_id, len(tasks), plan.trajectory_groups):
                        results.append((index, function(tasks[index])))
        except Exception as exc:
            error = _result_error(exc)
        finally:
            group.bcast(("finish",), root=0)
    else:
        try:
            _mpi_service(group, engine_comm)
        except Exception as exc:
            error = _result_error(exc)
    if control is not None:
        control.Free()
    if worker_rank >= 0:
        if engine_comm is not None:
            engine_comm.Free()
        group.Free()
    if plan.scheduling == "static":
        return _mpi_static_results(world, results, len(tasks), error)
    all_errors = world.allgather(error)
    if any(all_errors):
        raise RuntimeError("MPI task failed: " + "; ".join(e for e in all_errors if e))
    return results if rank == 0 else None


def run_tasks(function, tasks, parallel_config=None):
    """Run importable ``function(task)``; MPI returns data on rank zero only.

    Static process slots own task batches, keeping GPU placement fixed. Local
    dynamic CPU scheduling refills a bounded first-free-worker process queue.
    MPI dynamic scheduling uses one coordinator and refills complete trajectory
    groups; each group's bead ranks remain attached to that group.
    """
    if parallel_config is not None and not isinstance(parallel_config, dict):
        parallel_config = dict(parallel_config)
    if parallel_config and parallel_config.get("backend") == "mpi":
        return _mpi_run(function, tasks, parallel_config)
    return _local_map(function, tasks, execution_plan(parallel_config))


def _local_map(function, tasks, plan, pool=None):
    tasks = list(tasks)
    world = _optional_world()
    if world is not None and world.Get_size() > 1:
        raise ValueError(
            "A multi-rank MPI launch requires parallel.backend='mpi'; local backends would duplicate tasks"
        )
    if not tasks:
        return []
    count = min(plan.trajectory_workers, len(tasks))
    if plan.scheduling == "dynamic" and count > 1:
        from .process_queue import ordered_process_map

        return ordered_process_map(
            function, tasks, max_workers=count,
            initializer=_process_dynamic_init, initargs=(plan,), pool=pool,
        )
    batches = [
        [(i, tasks[i]) for i in range(slot, len(tasks), count)] for slot in range(count)
    ]
    if count == 1:
        values = _execute_batch((function, batches[0], plan, 0))
    else:
        slots = list(range(count))
        if plan.mode == "gpu" and count < plan.trajectory_workers:
            # Fill distinct devices before using a second process on any card.
            # Preserve the existing full-occupancy and MPI node-local slot layouts.
            slots = [(slot % len(plan.devices)) * plan.trajectories_per_gpu
                     + slot // len(plan.devices) for slot in slots]
        payloads = [(function, batch, plan, slots[slot]) for slot, batch in enumerate(batches)]
        manager = nullcontext(pool) if pool is not None else ProcessPoolExecutor(
            max_workers=count, mp_context=mp.get_context("spawn")
        )
        with manager as workers:
            ordered = [None] * len(tasks)
            for batch in workers.map(_execute_batch, payloads):
                for index, value in batch:
                    ordered[index] = value
        return ordered
    return [value for _, value in values]


@dataclass(frozen=True)
class _PhaseExecutor:
    dispatch: Callable

    def map(self, function, tasks):
        # Stage results feed both subsequent tasks and statistical summaries.
        # Consume an external iterator once and preserve MPI non-root None.
        results = self.dispatch(function, tasks)
        return results if results is None or isinstance(results, list) else list(results)


@contextmanager
def stage_executor(parallel, executor=None):
    """Reuse spawn processes across consecutive CPU stages of one workflow."""
    if executor is not None:
        yield executor if isinstance(executor, _PhaseExecutor) else _PhaseExecutor(executor.map)
        return
    if parallel.get("backend") == "mpi":
        yield None
        return
    plan = execution_plan(parallel)
    if plan.mode != "serial" or plan.trajectory_workers == 1:
        yield None
        return
    dynamic = plan.scheduling == "dynamic"
    try:
        pool = ProcessPoolExecutor(
            max_workers=plan.trajectory_workers, mp_context=mp.get_context("spawn"),
            initializer=_process_dynamic_init if dynamic else None,
            initargs=(plan,) if dynamic else (),
        )
    except (ValueError, OverflowError):
        # A configured ceiling can exceed the platform pool limit even
        # when each actual stage fits. Size pools per stage in that case.
        yield None
        return
    with pool:
        yield _PhaseExecutor(partial(_local_map, plan=plan, pool=pool))


class TaskExecutor:
    def __init__(self, config=None):
        self.config = dict(config or {})

    def map(self, function, tasks):
        return run_tasks(function, tasks, self.config)


# Public aliases for internal/subpackage consumers.
blas_thread_limit = _blas_thread_limit
execution_context = _context
optional_world = _optional_world
process_dynamic_init = _process_dynamic_init

potential_cache_token = _potential_cache_token
can_reuse_potential = _can_reuse_potential
task_potential_transform = _task_potential_transform
