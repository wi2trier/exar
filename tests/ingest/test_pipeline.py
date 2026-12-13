import pytest

from exar.ingest.chunkers import Whole
from exar.ingest.host import Offloaded
from exar.ingest.pipeline import Ingested, index_document
from exar.memory import digest

whole = Offloaded(Whole())


class Store:
    def __init__(self) -> None:
        self.stored: dict[str, Ingested] = {}

    async def replace(self, key: str, ingested: Ingested, /) -> bool:
        self.stored[key] = ingested

        return True


async def test_index_document_stores_the_chunks_with_their_stamp() -> None:
    store = Store()
    result = await index_document("doc", "one two", whole, store, fingerprint="whole")

    assert result is not None
    assert (result.digest, result.chunker) == (digest("one two"), "whole")
    assert store.stored == {"doc": result}
    assert len(result.chunks) == 1


async def test_a_failing_store_propagates() -> None:
    class Broken(Store):
        async def replace(self, key: str, ingested: Ingested, /) -> bool:
            raise OSError("down")

    with pytest.raises(OSError):
        await index_document("doc", "text", whole, Broken(), fingerprint="whole")
