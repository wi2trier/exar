"""Memories over cbrkit storages."""

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass

from cbrkit.cycle import run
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


@dataclass(slots=True, frozen=True, kw_only=True)
class IndexMemory[K, V](_Stored[K, V]):
    """A cbrkit index that searches its own text, such as a vector database of typed rows, read-only.

    A search runs the steps of the retriever without a casebase and reads its hits from the storage,
    leaving out hits it can't read, so searches and reads see the same values.

    Args:
        storage: The cases that reads see, such as `Pgvector.reader(scope=...)` of `cbrkit.indexable`.
        retriever: Builds the steps of a search for its limit, such as a retriever of more candidates than the limit
            and a reranker of `cbrkit.retrieve.rerank`.
            The queries of a search run as one batch, whose rankings are fused before the limit applies,
            so the candidates the steps keep are the depth of the fusion.
            Its first step runs without the cases, so it must search its own index,
            such as `reader.retriever(...)`, a `cbrkit.retrieve.Fuse` of such retrievers, or a function that returns its own hits.
            Build it from the same reader, such as `reader.retriever(limit=...)`,
            so it searches no rows that reads leave out and exposes no writes.

    Examples:
        >>> import asyncio
        >>> from cbrkit.indexable import InMemory
        >>> from cbrkit.retrieve import Retriever
        >>> from cbrkit.sim.strings import Levenshtein
        >>> from cbrkit.typing import Batch
        >>> texts = {0: "retrieve", 1: "retain"}
        >>> async def index(batches):
        ...     return await Retriever(measure=Levenshtein())([Batch(texts, batch.query) for batch in batches])
        >>> storage = InMemory({0: "RETRIEVE", 1: "RETAIN"}, key_type=int)
        >>> memory = IndexMemory[int, str](storage=storage, retriever=lambda limit: [index])
        >>> [hit.value for hit in asyncio.run(memory.search("retained", limit=1))]
        ['RETAIN']
    """

    retriever: Callable[[int], Sequence[CbrFunc[K, str, float]]]

    async def search(self, *queries: str, limit: int = 10) -> list[Hit[K, V]]:
        """Searches the index with the texts and reads the hits at once."""
        with translated():
            result = await run(None, dict(enumerate(queries)), *self.retriever(limit))

        hits = result.hits(limit)
        values = await self.read([hit.key for hit in hits])

        return [
            Hit(key=hit.key, value=values[hit.key], score=float(hit.score))
            for hit in hits
            if hit.key in values
        ]


@dataclass(slots=True, frozen=True, kw_only=True)
class WritableIndexMemory[K, V](IndexMemory[K, V], _Writes[K, V]):
    """An index memory with a grant to change the indexed cases, such as over `Pgvector.writer(scope=...)`."""

    storage: Storage[K, V]
