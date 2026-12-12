"""Helpers of agentic applications on anyio: names and effects, bounded concurrency, and durable writes.

`get_name` names functions and objects, and `declare` and `effect_of` write and read what an agent or tool declares it changes.
`to_thread` runs a pure synchronous function in a worker thread, `run_in_executor` in an executor, such as a process pool,
and `run_sync` awaits a coroutine from synchronous code.
`gather` runs a coroutine function on many items with bounded concurrency,
`task_group` is a task group that raises the error of a task as itself,
`shielded` finishes a critical section, such as a commit, through the cancellation of its caller.
`atomic_write` writes a file durably and atomically,
or `stage_write`, `durable_rename`, and `sync_directory` for a caller that renames many files itself,
and `is_partial` recognizes the file an interrupted write left behind.
`frozendict` is an immutable mapping, hashable if its values are,
and `canonical_json` serializes a value with sorted keys for digests and signatures.
"""

import asyncio
import uuid
from collections.abc import Callable
from concurrent.futures import Executor
from functools import partial
from typing import TypeIs, get_args

from ._shared.aio import gather, run_sync, shielded, task_group, to_thread
from ._shared.canonical import canonical_json
from ._shared.files import (
    atomic_write,
    durable_rename,
    is_partial,
    stage_write,
    sync_directory,
)
from ._shared.frozendict import frozendict
from ._shared.host import get_name
from .typing import Effect

__all__ = [
    "atomic_write",
    "canonical_json",
    "declare",
    "durable_rename",
    "effect_of",
    "frozendict",
    "gather",
    "get_name",
    "is_partial",
    "new_id",
    "run_in_executor",
    "run_sync",
    "shielded",
    "stage_write",
    "sync_directory",
    "task_group",
    "to_thread",
]


def _is_effect(value: object, /) -> TypeIs[Effect]:
    return value in get_args(Effect.__value__)


def declare[F: Callable[..., object]](func: F, effect: Effect, /) -> F:
    """Declares what calling a function changes, as the attribute `effect_of` reads, and returns the function.

    Examples:
        >>> def save(text: str) -> str:
        ...     return text
        >>> effect_of(declare(save, "write"))
        'write'
    """
    vars(func)["effect"] = effect

    return func


def effect_of(obj: object, /) -> Effect:
    """What calling a tool or agent changes, its `effect` attribute, as `exar.tools.effect` declares it on a function.

    Anything that declares none may change the environment, so policies fail closed with `"execute"`.

    Raises:
        ValueError: If it declares an unknown effect.

    Examples:
        >>> class Save:
        ...     effect = "write"
        >>> effect_of(Save), effect_of(len)
        ('write', 'execute')
    """
    declared = getattr(obj, "effect", "execute")

    if not _is_effect(declared):
        raise ValueError(f"Invalid effect {declared!r} of {obj!r}")

    return declared


async def run_in_executor[**P, R](
    executor: Executor | None,
    func: Callable[P, R],
    /,
    *args: P.args,
    **kwargs: P.kwargs,
) -> R:
    """Runs a synchronous function in an executor, which may pickle the call, or with `to_thread` if None.

    Needs the asyncio backend of anyio, which the cancellation of the future relies on.
    Only the worker thread reaches the running event loop with `run_sync`, the workers of an executor run it on a loop of their own.

    Examples:
        >>> import anyio
        >>> anyio.run(run_in_executor, None, sum, [1, 2])
        3
    """
    call = partial(func, *args, **kwargs)

    if executor is None:
        return await to_thread(call)

    # cancelling the awaiting task cancels the future, which an executor that has not started it then skips
    return await asyncio.wrap_future(executor.submit(call))


def new_id() -> str:
    """A random identifier.

    Examples:
        >>> len(new_id())
        32
    """
    return uuid.uuid4().hex
