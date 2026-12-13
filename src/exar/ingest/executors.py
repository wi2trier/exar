"""An executor that runs crash-prone native code, such as parsers and media decoders, in worker processes.

`ProcessPool` runs picklable callables in worker processes, so a native crash or a hang takes down a worker, never the caller.
Unlike the pool of the standard library, a crashing worker fails only its own task and is replaced,
a task running longer than the timeout of the pool is killed with its worker,
and cancelling a running task kills its worker too.
Workers stay warm with their loaded models, or are recycled after `max_tasks` tasks,
where `max_tasks=1` runs every task in a fresh process, so one malformed input cannot corrupt the next.
Each worker gets a temporary directory of its own as `TMPDIR`, removed once the worker is gone,
so what a killed task and its converters leave behind never outlives them.
The workers isolate crashes and hangs, not exploits: they run with the privileges of the caller,
which unpickles their replies, so input that takes over a worker takes over the caller too.
It is a `concurrent.futures.Executor`, so it plugs into `loop.run_in_executor` and the executor parameters of cbrkit.
"""

import fcntl
import os
import pickle
import shutil
import signal
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import BrokenExecutor, Executor, Future, InvalidStateError
from contextlib import suppress
from dataclasses import dataclass, field
from functools import cache, partial
from multiprocessing import get_context
from multiprocessing.connection import wait
from multiprocessing.process import BaseProcess
from pathlib import Path
from queue import Empty, SimpleQueue
from typing import Any, override

if sys.platform == "win32":
    from multiprocessing.connection import PipeConnection as Connection
else:
    from multiprocessing.connection import Connection

__all__ = [
    "WORKER_ERRORS",
    "WORKER_TMP_PREFIX",
    "LazyPool",
    "ProcessPool",
    "WorkerCrashed",
    "limit_threads",
    "limit_worker",
    "preload_workers",
    "release_device_memory",
]

_THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "RAYON_NUM_THREADS",
)
# The platform default, forkserver on Linux, which imports the caller's main module
# once instead of in every worker, and never forks the threaded caller itself.
_CONTEXT = get_context()

WORKER_TMP_PREFIX = "exar-worker-"
"""What starts the name of the temporary directory of a worker, which a crash of the caller leaves behind.

The name is this prefix, the pid of the caller that created it, a dash, and a random suffix.
The caller holds a lock on the directory while its worker lives, so a sweep can tell the directories of live callers from those of dead ones,
also when callers in other containers share the temporary directory and their pids mean nothing here.
"""

_SWEEP_GRACE = 60.0
"""Seconds before which a directory is left alone, since its caller locks it a moment after creating it."""


def _lock(path: str) -> int:
    """Locks the directory for as long as the returned descriptor stays open, which the end of the process ends too."""
    descriptor = os.open(path, os.O_RDONLY)
    fcntl.flock(descriptor, fcntl.LOCK_EX)

    return descriptor


@cache
def _sweep() -> None:
    """Removes the temporary directories of workers whose caller is gone, once per process."""
    for path in Path(tempfile.gettempdir()).glob(f"{WORKER_TMP_PREFIX}*"):
        try:
            descriptor = os.open(path, os.O_RDONLY)
        except OSError:
            continue

        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)

            if time.time() - os.fstat(descriptor).st_mtime > _SWEEP_GRACE:
                shutil.rmtree(path, ignore_errors=True)
        except BlockingIOError:
            pass
        finally:
            os.close(descriptor)


_READY = b"ready"
"""What a worker sends once its initializer ran, before it takes its first task."""

type _Task = tuple[Future[Any], Callable[[], Any]]
# The value of a task, or the exception it raised.
type _Outcome = tuple[Any, BaseException | None]


class WorkerCrashed(Exception):
    """A worker process exited without returning the result of its task."""


WORKER_ERRORS = (BrokenExecutor, MemoryError, TimeoutError, WorkerCrashed)


def limit_threads(threads: int) -> None:
    """Caps the native thread pools of this process.

    Native libraries such as torch, BLAS, and tokenizers use every core by default,
    so several processes would oversubscribe them.
    The environment variables reach the libraries loaded afterwards, and an imported torch is capped directly.
    """
    os.environ.update(dict.fromkeys(_THREAD_VARIABLES, str(threads)))

    if (torch := sys.modules.get("torch")) is not None:
        torch.set_num_threads(threads)


def limit_worker(
    threads: int, max_image_pixels: int | None = None, max_memory: int | None = None
) -> None:
    """Caps the native thread pools, the image size, and the memory of this process, an initializer of `ProcessPool`.

    Args:
        threads: Threads of each native thread pool, see `limit_threads`.
        max_image_pixels: Pixels of an image Pillow decodes, such as one embedded in an Office document,
            the decompression bomb limit of Pillow if None.
        max_memory: Bytes of address space, enforced as `RLIMIT_AS`, past which an allocation fails,
            unlimited if None and on macOS and Windows, which do not enforce it.
    """
    limit_threads(threads)

    if max_image_pixels is not None:
        import PIL.Image

        PIL.Image.MAX_IMAGE_PIXELS = max_image_pixels

    if max_memory is not None and sys.platform not in ("darwin", "win32"):
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (max_memory, max_memory))


def preload_workers() -> None:
    """Imports the media decoders once in the forkserver that starts every worker, so each worker starts with them imported.

    Speeds up the fresh worker of every task of a pool with `max_tasks=1`, such as one decoding untrusted media.
    Every pool of the process shares the forkserver, which reads the list only when it starts,
    so call this before any pool starts a worker.
    A decoder that is not installed is skipped.
    A no-op where workers do not start from a forkserver, such as on macOS.
    """
    if _CONTEXT.get_start_method() == "forkserver":
        _CONTEXT.set_forkserver_preload(["__main__", "exar.ingest.media", "pypdfium2"])


def release_device_memory() -> None:
    """Returns the blocks the CUDA allocator of torch caches, so an idle worker holds only its models on the GPU, a finalizer of `ProcessPool`."""
    torch = sys.modules.get("torch")

    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def _resolve(future: Future[Any], outcome: _Outcome) -> None:
    """Sets the outcome of a future unless it was cancelled meanwhile."""
    value, error = outcome

    with suppress(InvalidStateError):
        if error is None:
            future.set_result(value)
        else:
            future.set_exception(error)


def _serve(
    connection: Connection,
    initializer: Callable[[], object] | None,
    finalizer: Callable[[], object] | None,
    tmpdir: str,
) -> None:
    """Runs the tasks the pool sends until it closes the connection, the main loop of a worker."""
    # A process group of its own, which the pool kills with the worker.
    os.setpgid(0, 0)
    # For the processes it starts, and for this one, whose default may be cached already.
    os.environ["TMPDIR"] = tmpdir
    tempfile.tempdir = tmpdir

    if initializer is not None:
        initializer()

    connection.send_bytes(_READY)

    while True:
        try:
            data = connection.recv_bytes()
        except EOFError:
            return

        try:
            outcome: _Outcome = (pickle.loads(data)(), None)
        except Exception as error:  # noqa: BLE001
            outcome = (None, error)

        if finalizer is not None:
            finalizer()

        try:
            connection.send(outcome)
        except Exception as error:  # noqa: BLE001
            # The result or exception of the task did not pickle.
            connection.send((None, error))


@dataclass(slots=True)
class _Worker:
    process: BaseProcess
    connection: Connection
    tmpdir: str
    lock: int | None
    tasks: int = 0
    _reaped: bool = field(default=False, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def signal(self) -> None:
        """Kills the worker with the processes it started, such as pandoc, which share its process group.

        Only before the worker is reaped, since its id names no group of it afterwards,
        and may name an unrelated one once the system reuses it.
        """
        with self._lock:
            if self._reaped or (pid := self.process.pid) is None:
                return

            # macOS refuses with EPERM once only the exited worker is left.
            with suppress(ProcessLookupError, PermissionError):
                os.killpg(pid, signal.SIGKILL)

            self.process.kill()

    def kill(self) -> None:
        """Kills the worker and its group, then reaps it and removes its temporary directory."""
        self.signal()

        with self._lock:
            self.process.join()
            self._reaped = True
            lock, self.lock = self.lock, None

        shutil.rmtree(self.tmpdir, ignore_errors=True)

        if lock is not None:
            os.close(lock)

    def stop(self) -> None:
        """Lets an idle worker exit by closing its connection, killing it if it does not.

        The exit is awaited on its sentinel, which leaves it unreaped, so a group it leaves behind is still killed.
        """
        self.connection.close()
        _ = wait([self.process.sentinel], 1)
        self.kill()

    def run(self, task: _Task, timeout: float | None) -> _Outcome:
        """Runs a task, killing the worker on a timeout, a crash, or the cancellation of its future."""
        future, call = task
        self.tasks += 1
        future.add_done_callback(lambda done: done.cancelled() and self.signal())

        try:
            self.connection.send(call)

            if not self.connection.poll(timeout):
                self.kill()

                return None, TimeoutError(f"The task ran longer than {timeout}s")

            return self.connection.recv()
        except EOFError, OSError:
            self.kill()

            return None, WorkerCrashed(
                f"The worker exited with code {self.process.exitcode}"
            )
        except Exception as error:  # noqa: BLE001
            # The call or its result did not pickle, which leaves the worker intact.
            return None, error


@dataclass(slots=True, eq=False)
class ProcessPool(Executor):
    """A pool of worker processes that survives crashes and hangs of its tasks.

    A normal exception of a task is raised as is, a crash as `WorkerCrashed`, and a timeout as `TimeoutError`.
    A crashed, timed out, or cancelled task takes its worker down, which the next task replaces.
    Futures stay pending while their task runs, so that `cancel` also stops a running task by killing its worker.
    The callable must be importable by its qualified name, its arguments and result picklable.
    Workers are daemonic, so they never outlive the caller, but cannot start processes of `multiprocessing` themselves.

    Args:
        max_workers: Processes that run at once.
        timeout: Seconds a task may run before its worker is killed, unlimited if None.
        max_tasks: Tasks a worker runs before it is replaced, unlimited if None, 1 for a fresh process per task.
        initializer: Runs in every worker before its first task, such as `limit_worker`.
        finalizer: Runs in every worker after each of its tasks, such as `release_device_memory`.

    Examples:
        >>> with ProcessPool(1) as pool:
        ...     pool.submit(pow, 2, 10).result()
        1024
    """

    max_workers: int
    timeout: float | None = None
    max_tasks: int | None = None
    initializer: Callable[[], object] | None = None
    finalizer: Callable[[], object] | None = None
    _queue: SimpleQueue[_Task | None] = field(
        default_factory=SimpleQueue, init=False, repr=False
    )
    _threads: list[threading.Thread] = field(
        default_factory=list, init=False, repr=False
    )
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )
    _closed: bool = field(default=False, init=False, repr=False)

    @override
    def submit[**P, R](
        self, fn: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs
    ) -> Future[R]:
        """Schedules a call on the next free worker."""
        future: Future[R] = Future()

        with self._lock:
            if self._closed:
                raise RuntimeError("cannot schedule new futures after shutdown")

            self._queue.put((future, partial(fn, *args, **kwargs)))

            if len(self._threads) < self.max_workers:
                thread = threading.Thread(target=self._supervise, daemon=True)
                thread.start()
                self._threads.append(thread)

        return future

    @override
    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        """Stops accepting tasks and stops the workers once the queued tasks are done.

        Args:
            wait: Whether to block until the queued tasks are done and the workers stopped.
            cancel_futures: Whether to cancel the queued tasks that did not start.
        """
        with self._lock:
            self._closed = True

            while cancel_futures:
                try:
                    task = self._queue.get_nowait()
                except Empty:
                    break

                if task is not None:
                    task[0].cancel()

            for _ in self._threads:
                self._queue.put(None)

        if wait:
            for thread in self._threads:
                thread.join()

    def _start(self) -> _Worker:
        """A new worker whose initializer ran, within the timeout of a task.

        Raises:
            TimeoutError: If the initializer outlives the timeout, after the worker is killed.
            WorkerCrashed: If the worker exits before it is ready.
        """
        _sweep()
        tmpdir = tempfile.mkdtemp(prefix=f"{WORKER_TMP_PREFIX}{os.getpid()}-")
        lock = _lock(tmpdir)
        connection, child = _CONTEXT.Pipe()
        process = _CONTEXT.Process(
            target=_serve,
            args=(child, self.initializer, self.finalizer, tmpdir),
            daemon=True,
        )

        try:
            process.start()
        except BaseException:
            shutil.rmtree(tmpdir, ignore_errors=True)
            os.close(lock)

            raise

        child.close()
        worker = _Worker(process, connection, tmpdir, lock)

        try:
            ready = connection.poll(self.timeout)

            if ready:
                _ = connection.recv_bytes()

        # Its connection closed, mostly by an initializer that raised.
        except EOFError, OSError:
            worker.kill()

            raise WorkerCrashed(
                f"The worker exited with code {process.exitcode} before it was ready"
            ) from None

        except BaseException:
            worker.kill()

            raise

        if not ready:
            worker.kill()

            raise TimeoutError(f"The worker did not start within {self.timeout}s")

        return worker

    def _supervise(self) -> None:
        """Feeds the queued tasks to one worker, replacing it when it went down or is used up."""
        worker: _Worker | None = None

        try:
            while (task := self._queue.get()) is not None:
                future = task[0]

                if future.cancelled():
                    continue

                if worker is None:
                    try:
                        worker = self._start()
                    except Exception as error:  # noqa: BLE001
                        _resolve(future, (None, error))

                        continue

                _resolve(future, worker.run(task, self.timeout))

                if (
                    worker.process.exitcode is not None
                    or future.cancelled()
                    or worker.tasks == self.max_tasks
                ):
                    worker.stop()
                    worker = None
        finally:
            if worker is not None:
                worker.stop()


@dataclass(slots=True, eq=False)
class LazyPool(Executor):
    """An executor that starts its pool with the first task and again for the first task after a shutdown.

    A host builds its components once with it as their executor,
    while each lifespan of its server shuts down the pool that the tasks of the lifespan started.
    It starts no process before the first task and stops none that no task started.

    Args:
        start: Starts the pool, such as `lambda: ProcessPool(4, timeout=600)`.

    Examples:
        >>> pool = LazyPool(lambda: ProcessPool(1))
        >>> pool.submit(pow, 2, 10).result()
        1024
        >>> pool.shutdown()
        >>> pool.submit(pow, 2, 5).result()
        32
        >>> pool.shutdown()
    """

    start: Callable[[], Executor]
    _pool: Executor | None = field(default=None, init=False, repr=False)
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )

    @override
    def submit[**P, R](
        self, fn: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs
    ) -> Future[R]:
        """Schedules a call on the pool of the current lifespan, starting it if there is none."""
        with self._lock:
            if self._pool is None:
                self._pool = self.start()

            return self._pool.submit(fn, *args, **kwargs)

    @override
    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        """Shuts down the pool of the current lifespan, which does nothing if no task started one."""
        with self._lock:
            pool, self._pool = self._pool, None

        if pool is not None:
            pool.shutdown(wait, cancel_futures=cancel_futures)
