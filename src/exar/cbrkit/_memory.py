"""Memories over cbrkit storages."""

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Self

from cbrkit.cycle import run
from cbrkit.model import apply
from cbrkit.typing import (
    CbrFunc,
    ConversionFunc,
    Storage,
)

from ..typing import Edit, Hit
from .convert import from_changes, to_changes, translated

__all__ = ["IndexMemory", "StorageMemory"]


@dataclass(slots=True, frozen=True, kw_only=True)
class _Stored[K, V]:
    """Reads, keys, and writes of a cbrkit storage, which its memories share."""

    storage: Storage[K, V]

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
class StorageMemory[K, V](_Stored[K, V]):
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
    """A cbrkit storage that searches its own text index, such as a pgvector table of typed rows.

    A search queries the index with the text itself and reads its hits as `read` returns them,
    leaving out hits it can't read, so searches and reads see the same values.
    `IndexMemory.of` builds it from a storage, the retrieval to run, and an optional reranker.

    Args:
        storage: The cases that writes change, such as a `cbrkit.indexable.Pgvector` scoped to a tenant.
        retriever: Builds the steps of a search for its limit, run without a casebase,
            such as `PgvectorRetriever(storage=..., where=..., limit=...)` of more candidates than the limit
            and a reranker of `cbrkit.retrieve.rerank`.
            The queries of a search run as one batch, whose rankings are fused before the limit applies,
            so the candidates the steps keep are the depth of the fusion.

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

    @classmethod
    def of(
        cls,
        storage: Storage[K, V],
        search: Callable[[int], CbrFunc[K, str, float]],
        /,
        *,
        reranker: CbrFunc[K, str, float] | None = None,
        candidates: int = 1,
    ) -> Self:
        """The memory that searches a storage, optionally reranked, and reads the cases of its hits from the storage.

        Args:
            storage: The cases, whose scope the database evaluates per search and read, so both see fresh data.
            search: Builds the retrieval of a search over the storage for its limit,
                such as `lambda limit: PgvectorRetriever(storage=storage, search=..., limit=limit)`.
            reranker: Rescores the candidates of a search, none if None.
                It is a phase, so it keeps what it is configured to, such as `Rerank(model=..., limit=3)` of `cbrkit.retrieve.rerank`.
            candidates: How many times the limit of a search the reranker rescores.
        """

        def steps(limit: int, /) -> list[CbrFunc[K, str, float]]:
            return [
                search(limit * candidates if reranker else limit),
                *([reranker] if reranker else []),
            ]

        return cls(storage=storage, retriever=steps)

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
