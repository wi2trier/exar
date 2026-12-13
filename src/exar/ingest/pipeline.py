"""Ingesting a parsed document into an index of chunks, together with its digest and the fingerprint of its chunker.

The store records the digest of the indexed text and the fingerprint of the chunker, see `exar.ingest.host.fingerprint`,
with the chunks in one write, so a document whose stamp names other text or a chunker configured otherwise,
or that has none, is the one mark of an index that needs work.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from ..memory import digest
from ..typing import Chunk, Chunker

__all__ = ["ChunkStore", "Ingested", "index_document"]


@dataclass(slots=True, frozen=True, kw_only=True)
class Ingested:
    """The chunks a document was indexed as, the digest of its text, and the fingerprint of its chunker."""

    chunks: Sequence[Chunk]
    digest: str
    chunker: str


class ChunkStore[K](Protocol):
    """Where the chunks of documents are indexed, such as the chunk table of a database."""

    async def replace(self, key: K, ingested: Ingested, /) -> bool:
        """Replaces the chunks of a document with those of `ingested`, stamped with its digest and chunker fingerprint in the same write.

        Returns whether they landed, false when the store declined them, such as for a document whose text changed meanwhile.
        """
        ...


async def index_document[K](
    key: K,
    text: str,
    chunk: Chunker,
    store: ChunkStore[K],
    /,
    *,
    fingerprint: str,
) -> Ingested | None:
    """Chunks a document and stores its chunks with the digest of its text and the fingerprint of the chunker.

    Args:
        key: The document.
        text: Its content, such as the Markdown of a parsed document.
        chunk: Splits the content, such as a language model,
            or a synchronous chunker of `exar.ingest.chunkers`, which runs with `exar.ingest.host.Offloaded` in a worker thread or an executor.
        store: Indexes the chunks.
        fingerprint: What `chunk` was configured as, such as `exar.ingest.host.fingerprint` of the chunker it runs.

    Returns:
        The chunks, the digest of the text, and the fingerprint of the chunker, None if the store declined them.
    """
    result = Ingested(
        chunks=await chunk(text), digest=digest(text), chunker=fingerprint
    )

    return result if await store.replace(key, result) else None
