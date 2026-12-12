"""Entries kept in process."""

from collections.abc import Callable, Collection, Mapping, Sequence
from copy import replace
from dataclasses import InitVar, dataclass, field
from functools import partial
from threading import Lock
from typing import Annotated
from uuid import UUID

from pydantic import PlainSerializer, PlainValidator, WithJsonSchema

from .._shared.keys import new_keys
from ..errors import Conflict
from ..schema import Derived, PythonOnly, serializable
from ..typing import Add, Edit, Hit, Measure, Remove
from ._common import search_entries, word_coverage

__all__ = ["InMemory"]


_KEY_TYPES: Mapping[str, type[int | str | UUID]] = {
    key_type.__name__: key_type for key_type in (int, str, UUID)
}


def _key_type(value: str | type[int | str | UUID], /) -> type[int | str | UUID]:
    """The key type of its name, so specs name the type of the keys."""
    return _KEY_TYPES[value] if isinstance(value, str) else value


type _KeyType[K] = Annotated[
    type[K],
    PlainValidator(_key_type),
    PlainSerializer(lambda key_type: key_type.__name__),
    WithJsonSchema({"enum": list(_KEY_TYPES)}),
]


@serializable
@dataclass(slots=True, eq=False, kw_only=True)
class InMemory[K, V]:
    """Entries kept in process, searched by the similarity of their text to the queries.

    It is its own state, so it is no frozen value to `dataclasses.replace`.
    Every write replaces the snapshot that searches and reads see,
    and its lock guards it against writers on other threads.

    Args:
        key_type: The type of the keys, `int`, `str`, or `UUID`, which tools parse the keys of requests into.
        entries: The initial entries, which serialized forms leave out.
        text: Renders an entry for the measure, `str` by default.
        measure: Similarity of the text of an entry to a query, the share of the words of the query by default.
        new_keys: The distinct keys of a number of new entries outside the keys taken so far,
            by default the integers after the largest key for `int`, new UUIDv7 for `UUID` and their strings for `str`.

    Examples:
        >>> import asyncio
        >>> memory = InMemory[int, str](key_type=int, entries={0: "retrieve"})
        >>> applied = asyncio.run(memory.write([Add(value="retain", reason="new")]))
        >>> applied[0].key, [hit.key for hit in asyncio.run(memory.search("retain"))]
        (1, [1, 0])
    """

    key_type: _KeyType[K]
    entries: InitVar[Mapping[K, V] | None] = None
    text: PythonOnly[Callable[[V], str]] = str
    measure: PythonOnly[Measure] = word_coverage
    new_keys: PythonOnly[Callable[[Collection[K], int], list[K]] | None] = None
    _entries: Derived[Mapping[K, V]] = field(init=False, repr=False)
    _lock: Derived[Lock] = field(default_factory=Lock, init=False, repr=False)

    def __post_init__(self, entries: Mapping[K, V] | None) -> None:
        self._entries = dict(entries or {})

    async def search(self, *queries: str, limit: int = 10) -> list[Hit[K, V]]:
        """Finds the entries whose text is most similar to the queries."""
        return await search_entries(
            self._entries, queries, self.text, self.measure, limit
        )

    async def read(self, keys: Collection[K], /) -> dict[K, V]:
        """Reads the entries of the keys, leaving out missing ones."""
        entries = self._entries

        return {key: entries[key] for key in keys if key in entries}

    async def keys(self, /) -> list[K]:
        """Keys of all entries."""
        return list(self._entries)

    async def write(
        self,
        changes: Sequence[Edit[K, V]],
        /,
        *,
        expected: Mapping[K, V] | None = None,
    ) -> list[Edit[K, V]]:
        """Applies changes as one mutation, new entries without a key get one of `new_keys`.

        Raises:
            ValueError: If the changes change an entry twice.
            exar.errors.Conflict: If an addition exists already or the expected entries changed, then nothing is written.
        """
        keys = [change.key for change in changes if change.key is not None]

        if len(set(keys)) != len(keys):
            raise ValueError("The changes change an entry twice")

        with self._lock:
            current = self._entries

            if any(
                key not in current or current[key] != value
                for key, value in (expected or {}).items()
            ):
                raise Conflict("The entries changed since the changes were planned")

            if added := [
                change.key
                for change in changes
                if isinstance(change, Add) and change.key in current
            ]:
                raise Conflict(f"{added[0]!r} exists already")

            count = sum(change.key is None for change in changes)
            allocate = self.new_keys or partial(new_keys, self.key_type)
            fresh = iter(allocate({*current, *keys}, count) if count else ())
            entries = dict(current)
            applied: list[Edit[K, V]] = []

            for change in changes:
                if isinstance(change, Remove):
                    _ = entries.pop(change.key, None)
                    applied.append(change)
                    continue

                key = next(fresh) if change.key is None else change.key
                entries[key] = change.value
                applied.append(
                    replace(change, key=key) if isinstance(change, Add) else change
                )

            self._entries = entries

        return applied
