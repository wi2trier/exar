from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

import pytest
from pydantic import ValidationError

from exar.memory import Gated
from exar.policy import Effect
from exar.spec import Spec
from exar.tools.files import Grep
from exar.tools.files.engines import GrepMatch, GrepQuery
from exar.tools.web import HostClient, WebSearch
from exar.tools.web.backends import SearchPage
from exar.tools.web.models import WebQuery
from exar.tools.web.session import HostSession
from exar.typing import Edit, Hit


class StubEngine:
    async def count(
        self, query: GrepQuery, root: Path, files: Sequence[str]
    ) -> dict[str, int]:
        return {}

    async def search(
        self, query: GrepQuery, root: Path, files: Sequence[str]
    ) -> list[GrepMatch]:
        return []


class StubMemory:
    key_type = str

    async def search(self, *queries: str, limit: int = 10) -> Sequence[Hit[str, str]]:
        return []

    async def read(self, keys: Collection[str], /) -> Mapping[str, str]:
        return {}

    async def write(
        self,
        changes: Sequence[Edit[str, str]],
        /,
        *,
        expected: Mapping[str, str] | None = None,
    ) -> Sequence[Edit[str, str]]:
        return changes


class StubBackend:
    endpoint = "https://search.example/"

    def params(self, search: WebQuery, max_results: int) -> dict[str, str | None]:
        return {"q": search.query}

    def parse(self, content: bytes) -> SearchPage:
        return SearchPage(hits=())


def test_python_code_opens_the_kinds() -> None:
    engine, memory, backend = StubEngine(), StubMemory(), StubBackend()
    grep = Grep(mounts=[], engine=engine)
    gated = Gated(memory=memory, policy=Effect())
    search = WebSearch(
        client=HostClient("c"), session=HostSession("s"), backend=backend
    )

    assert (
        grep.engine is engine and gated.memory is memory and search.backend is backend
    )

    defs = Spec.model_json_schema()["$defs"]

    for name, kind in (
        ("AnyGrepEngine", "GrepEngine"),
        ("AnySearchBackend", "SearchBackend"),
        ("AnyMemory", "Memory"),
    ):
        assert defs[name]["oneOf"] == [{"$ref": f"#/$defs/{kind}"}]


def test_spec_rejects_unknown_kinds() -> None:
    with pytest.raises(ValidationError, match="bogus"):
        Spec.model_validate(
            {"tools": [{"kind": "grep", "mounts": [], "engine": {"kind": "bogus"}}]}
        )
