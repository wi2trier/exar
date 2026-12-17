"""Memories over cbrkit storages."""

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from cbrkit.cycle import run
from cbrkit.indexable import Search
from cbrkit.model import apply
from cbrkit.typing import (
    CbrFunc,
    ConversionFunc,
    Index,
    Storage,
)

from ..typing import Edit, Hit
from .convert import from_changes, to_changes, translated

__all__ = ["IndexMemory", "StorageMemory", "WritableIndexMemory"]


@dataclass(slots=True, frozen=True, kw_only=True)
class _Stored[K, V]:
    """Read operations shared by memories over a cbrkit index."""

    storage: Index[K, V]

    @property
    def key_type(self) -> type[K]:
        """The type of the keys of the storage."""
        return self.storage.key_type

    async def cases(self, /) -> Mapping[K, V]:
        """The current cases."""
        return await self.storage.get_index()

    async def read(self, keys: Collection[K], /) -> Mapping[K, V]:
        """Reads the cases of the keys, leaving out missing ones."""
        return await self.storage.get_cases(keys)

    async def keys(self, /) -> list[K]:
        """Keys of the current cases."""
        return list(await self.storage.get_keys())


@dataclass(slots=True, frozen=True, kw_only=True)
class _Writes[K, V](_Stored[K, V]):
    """The write operations of a memory over a mutable case base."""

    storage: Storage[K, V]

    async def write(
        self,
        changes: Sequence[Edit[K, V]],
        /,
        *,
        expected: Mapping[K, V] | None = None,
    ) -> list[Edit[K, V]]:
        """Applies changes as one mutation of the storage, which allocates the keys of additions without one.

        Only the expected cases have to be unchanged, so cases stored since under other keys do not conflict.

        Raises:
            ValueError: If the changes change a case twice.
            exar.errors.Conflict: If an expected case changed,
                or a key that the changes write without expecting it holds a case.
        """
        with translated():
            applied = await apply(
                self.storage, to_changes(changes), expected, partial=True
            )

        return from_changes(applied.items)


@dataclass(slots=True, frozen=True, kw_only=True)
class StorageMemory[K, V](_Writes[K, V]):
    """A cbrkit storage whose current cases cbrkit retrievers score, such as a case base on disk.

    Searching and reading load the current cases of the storage,
    so storages that search themselves are an `IndexMemory` instead.

    Args:
        storage: The cases, such as `cbrkit.io.FileStorage` or a storage of `cbrkit.indexable`.
        retriever: Builds the steps of a search for its limit, such as a `cbrkit.retrieve.Retriever`.
            The rankings of several queries are fused before the limit applies, see `cbrkit.model.Result.hits`,
            so steps that keep more cases than the limit deepen the fusion.
        conversion: Turns the text of a search into a query case, such as `lambda text: {"task": text}`.

    Examples:
        >>> import asyncio
        >>> from cbrkit.indexable import InMemory
        >>> from cbrkit.retrieve import Retriever
        >>> from cbrkit.sim.strings import Levenshtein
        >>> memory = StorageMemory[int, str](
        ...     storage=InMemory({0: "retrieve", 1: "retain"}, key_type=int),
        ...     retriever=lambda limit: [Retriever(measure=Levenshtein(), limit=limit)],
        ...     conversion=str,
        ... )
        >>> [hit.key for hit in asyncio.run(memory.search("retained", limit=1))]
        [1]
    """

    retriever: Callable[[int], Sequence[CbrFunc[K, V, float]]]
    conversion: ConversionFunc[str, V]

    async def search(self, *queries: str, limit: int = 10) -> list[Hit[K, V]]:
        """Retrieves the cases most similar to the query cases of the texts."""
        with translated():
            result = await run(
                await self.cases(),
                {i: self.conversion(query) for i, query in enumerate(queries)},
                *self.retriever(limit),
            )

        return [
            Hit(key=hit.key, value=hit.value, score=float(hit.score))
            for hit in result.hits(limit)
        ]


class _SearchIndex[K, V](Index[K, V], Protocol):
    def retriever(
        self, *, search: Search | None = None, limit: int | None = None
    ) -> CbrFunc[K, str]: ...


class _SearchStorage[K, V](_SearchIndex[K, V], Storage[K, V], Protocol):
    pass


@dataclass(slots=True, frozen=True, kw_only=True)
class IndexMemory[K, V](_Stored[K, V]):
    """Search and read one scoped index, optionally reranking before fusion.

    The index binds its own retriever so the search and key lookup always
    use the same grant.
    """

    storage: _SearchIndex[K, V]
    search_type: Search | None = None
    reranker: CbrFunc[K, str] | None = None
    candidates: int = 1

    async def search(self, *queries: str, limit: int = 10) -> list[Hit[K, V]]:
        """Search the index and read the cases still visible when loading hits."""
        with translated():
            retrieve = self.storage.retriever(
                search=self.search_type,
                limit=limit * self.candidates if self.reranker else limit,
            )
            result = await run(
                None,
                dict(enumerate(queries)),
                retrieve,
                *([self.reranker] if self.reranker else []),
            )

        hits = result.hits(limit)
        values = await self.read([hit.key for hit in hits])

        return [
            Hit(key=hit.key, value=values[hit.key], score=float(hit.score))
            for hit in hits
            if hit.key in values
        ]


@dataclass(slots=True, frozen=True, kw_only=True)
class WritableIndexMemory[K, V](IndexMemory[K, V], _Writes[K, V]):
    """An index memory with a grant to change the indexed cases."""

    storage: _SearchStorage[K, V]
