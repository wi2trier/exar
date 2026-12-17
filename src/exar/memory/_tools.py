"""Tools that expose memories to language models, see `exar.tools.files.file_tools` for files."""

from collections.abc import Mapping, Sequence
from typing import Annotated

from pydantic import Field

from .._shared.models import Runtime
from .._tooling import as_tool, retry_refused
from ..typing import Add, Edit, Hit, Memory, Remove, Tool, Update, WritableMemory

__all__ = ["memory_tools"]


type _Change[K, V] = Annotated[
    Add[K, V] | Update[K, V] | Remove[K], Field(discriminator="op")
]
"""A change of a write, which names its `op`."""


def memory_tools[K, V](memory: Memory[K, V], /, name: str = "memory") -> list[Tool]:
    """Tools to search and read a memory and, for writable memories, write it, named `<name>_search`, `<name>_read`, and `<name>_write`.

    Refused and conflicting writes raise `exar.errors.Retry`, so the model can correct itself.
    The keys of the tools are typed by the `key_type` of the memory, so their schemas are those of its keys and the arguments are parsed into them.

    Examples:
        >>> from exar.memory import InMemory
        >>> [tool.__name__ for tool in memory_tools(InMemory[str, str](key_type=str), "notes")]
        ['notes_search', 'notes_read', 'notes_write']
    """

    keyed = Runtime(memory.key_type)

    async def search(queries: list[str], limit: int = 10) -> Sequence[Hit[K, V]]:
        """Searches the memory, the most relevant entries first.

        Args:
            queries: What to look for, several phrasings or aspects whose rankings are fused into one.
            limit: Most entries to return.
        """
        with retry_refused():
            return await memory.search(*queries, limit=limit)

    async def read(keys: list[Annotated[K, keyed]]) -> Mapping[K, V]:
        """Reads entries of the memory by key, leaving out missing ones.

        Args:
            keys: Keys of the entries.
        """
        with retry_refused():
            return await memory.read(keys)

    tools: list[Tool] = [
        as_tool(search, name=f"{name}_search", effect="read"),
        as_tool(read, name=f"{name}_read", effect="read"),
    ]

    if not isinstance(memory, WritableMemory):
        return tools

    writer = memory

    async def write(
        changes: list[_Change[Annotated[K, keyed], V]],
    ) -> Sequence[Edit[K, V]]:
        """Adds, updates, and removes entries of the memory, each with the reason for the change.

        Args:
            changes: The changes, each stating its `op`, applied together or not at all.
        """
        with retry_refused():
            return await writer.write(changes)

    return [*tools, as_tool(write, name=f"{name}_write", effect="write")]
