from dataclasses import replace

import httpx2
import pytest
from pydantic import TypeAdapter
from pydantic_ai import Tool

from exar.errors import Retry
from exar.helpers import effect_of, get_name
from exar.tools import BatchData, ItemFailure
from exar.tools.extract import Extract
from exar.tools.web import HostClient, WebFetch, WebSearch
from exar.tools.web.backends import Openserp, Searxng
from exar.tools.web.models import WebPage, WebQuery, WebRead
from exar.tools.web.session import HostSession, KnownUrls, WebSession
from exar.typing import ToolResult


def bind(handler: httpx2.MockTransport) -> tuple[HostClient, HostSession, WebSession]:
    client = httpx2.AsyncClient(transport=handler)
    session = WebSession()

    return (
        HostClient("web", func=lambda: client),
        HostSession("web", func=lambda: session),
        session,
    )


async def test_search_then_fetch() -> None:
    def respond(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/search":
            hits = [
                {"url": "https://a.example/", "title": " A ", "content": "x"},
                {"url": "javascript:alert(1)", "title": "Unsafe"},
            ]

            return httpx2.Response(200, json={"results": hits})

        return httpx2.Response(
            200,
            text="<p>Hello</p>\nsee https://b.example/more.",
            headers={"content-type": "text/html"},
        )

    client, session, state = bind(httpx2.MockTransport(respond))
    search = WebSearch(client=client, session=session, backend=Searxng(url="http://s"))
    fetch = WebFetch(
        client=client,
        session=session,
        html=lambda body, url: Extract(
            title="Title",
            text="Hello",
            published="2026-01-02",
            links=("https://b.example/more", "https://a.example/next"),
        ),
    )

    assert (get_name(search.tool()), effect_of(search.tool())) == (
        "web_search",
        "read",
    )

    with pytest.raises(Retry, match="has not appeared"):
        await fetch.run([WebRead(url="https://a.example/")])

    found = await search.run([WebQuery(query="a")])

    assert found.text == "==> a <==\n[1] A (https://a.example/)\n    x"

    with pytest.raises(Retry, match="more than 10 bytes"):
        await replace(search, max_response_bytes=10).run([WebQuery(query="a")])
    assert "https://a.example/" in state.known

    page = await fetch.run([WebRead(url="https://a.example/")])

    assert (
        page.text
        == "==> https://a.example/ <==\nTitle (https://a.example/), published 2026-01-02\n1: Hello"
    )
    assert "https://a.example/next" in state.known
    assert "https://b.example/more" not in state.known


def ok_page(result: ToolResult[BatchData[WebPage]]) -> WebPage:
    page = result.data[0]

    assert not isinstance(page, ItemFailure)

    return page


async def test_fetch_clipping_hints_are_per_page() -> None:
    def respond(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, text=request.url.path)

    client, session, state = bind(httpx2.MockTransport(respond))
    urls = ("https://a.example/long-page", "https://a.example/short")
    state.known.add(*urls)
    fetch = WebFetch(client=client, session=session, max_line_chars=8, concurrency=1)
    output = await fetch.run([WebRead(url=url) for url in urls])

    assert output.text.count("lines clipped at 8 chars") == 1


async def test_fetch_failures_and_paging() -> None:
    def respond(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/gone":
            return httpx2.Response(404)

        return httpx2.Response(
            200, text="one\ntwo\nthree", headers={"content-type": "text/plain"}
        )

    client, session, state = bind(httpx2.MockTransport(respond))
    fetch = WebFetch(client=client, session=session, max_chars=26)
    state.known.add("https://a.example/", "https://a.example/gone")

    result = await fetch.run(
        [WebRead(url="https://a.example/"), WebRead(url="https://a.example/gone")]
    )
    page, gone = result.data

    assert not isinstance(page, ItemFailure)
    assert page.content == "one\ntwo"
    assert gone == ItemFailure(item="https://a.example/gone", reason="HTTP 404.")
    assert "call again with offset=3" in str(result.text)

    state.known.add("b.example/page")
    schemeless = await fetch.run([WebRead(url="b.example/page")])

    assert ok_page(schemeless).url == "https://b.example/page"


async def test_fetch_fails_the_page_whose_extraction_raises() -> None:
    def respond(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200, text="<p>x</p>", headers={"content-type": "text/html"}
        )

    def broken(body: bytes, url: str) -> Extract:
        if url.endswith("/bad"):
            raise ValueError("broken")

        return Extract(title="", text="fine", links=())

    client, session, state = bind(httpx2.MockTransport(respond))
    fetch = WebFetch(client=client, session=session, html=broken)
    state.known.add("https://a.example/ok", "https://a.example/bad")

    good, bad = (
        await fetch.run(
            [WebRead(url="https://a.example/ok"), WebRead(url="https://a.example/bad")]
        )
    ).data

    assert not isinstance(good, ItemFailure)
    assert good.content == "fine"
    assert isinstance(bad, ItemFailure)


def test_backends_are_serialized_by_kind() -> None:
    client, session, _ = bind(httpx2.MockTransport(lambda _: httpx2.Response(200)))
    tool = WebSearch(
        client=client, session=session, backend=Openserp(url="http://s/base")
    )
    adapter = TypeAdapter(WebSearch)
    data = adapter.dump_python(tool, mode="json")

    assert data["backend"] == {"kind": "openserp", "url": "http://s/base"}
    assert adapter.validate_python(data).backend == tool.backend
    assert tool.backend.endpoint == "http://s/base/mega/search"


async def test_default_extractor_reads_main_content() -> None:
    pytest.importorskip("trafilatura")
    page = (
        "<html><head><title>T</title></head><body><article><p>"
        + "Words of the article. " * 20
        + '<a href="/next">more</a></p></article></body></html>'
    )
    client, session, state = bind(
        httpx2.MockTransport(
            lambda _: httpx2.Response(
                200, text=page, headers={"content-type": "text/html"}
            )
        )
    )
    state.known.add("https://a.example/")

    result = await WebFetch(client=client, session=session).run(
        [WebRead(url="https://a.example/")]
    )
    fetched = result.data[0]

    assert not isinstance(fetched, ItemFailure)
    assert "Words of the article." in fetched.content
    assert "https://a.example/next" in fetched.links


def test_notes_extend_the_description() -> None:
    client, session, _ = bind(httpx2.MockTransport(lambda _: httpx2.Response(200)))
    description = Tool(
        WebFetch(client=client, session=session, notes="Behind a proxy.").tool()
    ).description

    assert description is not None
    assert description.endswith("\n\nBehind a proxy.")


def test_a_page_redirected_to_another_host_adds_no_links() -> None:
    known = KnownUrls()
    page = WebPage(
        requested_url="https://a.org/go",
        url="https://b.org/",
        title="",
        start_line=1,
        end_line=1,
        total_lines=1,
        content="",
        truncated=False,
        links=("https://b.org/leak",),
    )
    known.add_results(
        [page, replace(page, requested_url="https://b.org/", url="https://b.org/x")]
    )

    assert "https://b.org/" in known
    assert "https://b.org/leak" in known

    known = KnownUrls()
    known.add_results([page])

    assert "https://b.org/" in known
    assert "https://b.org/leak" not in known
