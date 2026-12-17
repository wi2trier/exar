"""The memory that wraps another memory, checking its writes with a policy and running a hook before them."""

from collections.abc import (
    Awaitable,
    Callable,
    Collection,
    Iterable,
    Mapping,
    Sequence,
)
from dataclasses import dataclass
from typing import Annotated, Any

from ..policy import AnyPolicy
from ..schema import Family, Open, PythonOnly, serializable
from ..typing import Edit, Hit, Memory, WritableMemory
from ._common import authorize_changes
from ._files import Mounted
from ._in_memory import InMemory

__all__ = ["MEMORIES", "AnyMemory", "Gated"]


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Gated[K, V]:
    """Wraps a memory to check its writes with a policy and to run a hook before them, searching and reading stay unchecked.

    Each change is an action of kind `"tool"` named `name` with effect `"write"` and its key as target,
    and the approver of the run answers the changes the policy asks about (`exar.agents.approval`).
    The hook runs once the policy and the approver allowed every change,
    so it only sees writes that go through, such as to materialize what they depend on.
    A policy that denies every write makes the memory read-only, `Effect(write="deny")`.

    Args:
        memory: The wrapped memory, one of `MEMORIES` in a spec or any `WritableMemory` of Python code.
        policy: Decides on every change, none if the memory only hooks.
        name: Name of the memory in the actions, for policies by name.
        before: Awaited with the changes before they are written, it may raise to stop them.

    Examples:
        >>> import asyncio
        >>> from exar.typing import Add
        >>> from exar.memory import InMemory
        >>> from exar.policy import Effect
        >>> memory = Gated(memory=InMemory[int, str](key_type=int), policy=Effect(write="deny"))
        >>> asyncio.run(memory.write([Add(value="x", reason="note")]))
        Traceback (most recent call last):
        ...
        exar.errors.Refused: The policy denied tool 'memory'
        >>> seen: list[int] = []
        >>> async def record(changes: Sequence[Edit[int, str]]) -> None:
        ...     seen.append(len(changes))
        >>> hooked = Gated(memory=InMemory[int, str](key_type=int), before=record)
        >>> _ = asyncio.run(hooked.write([Add(value="x", reason="note")]))
        >>> seen
        [1]
    """

    memory: Annotated[WritableMemory[K, V], Open(Family("memory"))]
    policy: AnyPolicy | None = None
    name: str = "memory"
    before: PythonOnly[Callable[[Sequence[Edit[K, V]]], Awaitable[None]] | None] = None

    @property
    def key_type(self) -> type[K]:
        """The type of the keys of the wrapped memory."""
        return self.memory.key_type

    async def search(self, *queries: str, limit: int = 10) -> Sequence[Hit[K, V]]:
        """Searches the wrapped memory."""
        return await self.memory.search(*queries, limit=limit)

    async def read(self, keys: Collection[K], /) -> Mapping[K, V]:
        """Reads from the wrapped memory."""
        return await self.memory.read(keys)

    async def write(
        self,
        changes: Iterable[Edit[K, V]],
        /,
        *,
        expected: Mapping[K, V] | None = None,
    ) -> Sequence[Edit[K, V]]:
        """Writes the changes once the policy allows or the approver of the run grants each of them, and the hook ran.

        Raises:
            exar.errors.Refused: If a change is refused, then nothing is written.
        """
        changes = tuple(changes)

        if self.policy is not None:
            await authorize_changes(changes, self.policy, self.name)

        if self.before is not None:
            await self.before(changes)

        return await self.memory.write(changes, expected=expected)


MEMORIES = Family("memory", (InMemory, Mounted, Gated))
"""The memories of a spec, which a `Gated` memory wraps."""

type AnyMemory = Annotated[Memory[Any, Any], Open(MEMORIES)]
"""One of `MEMORIES` or any other `Memory` of Python code, which serialized forms and JSON Schemas only know as one of `MEMORIES`."""
