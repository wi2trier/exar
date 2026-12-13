"""`WebSearch`, which searches the web through a metasearch service."""

import logging
from dataclasses import dataclass
from typing import ClassVar

from pydantic import ValidationError

from ..._lazy import EXTRAS
from ..._shared.aio import gather
from ..._tooling import ToolConfig
from ...errors import Retry
from ...schema import serializable
from ...text import hint_suffix, plural
from ...typing import Effect, ToolResult
from .._host import HostClient
from ..batch import BatchData, BatchShare, serve_batch
from ..files.grep import BLOCK_SEP
from .backends import AnySearchBackend
from .models import (
    WebMaxResultsArg,
    WebQuery,
    WebSearchesArg,
    WebSearchHit,
    WebSearchResults,
)
from .session import HostSession

__all__ = ["WebSearch"]


logger = logging.getLogger(__name__)


def _label(search: WebQuery) -> str:
    """The query with the filters that tell it apart from another search."""
    category = search.category if search.category != "general" else None
    filters = ", ".join(
        value for value in (category, search.language, search.time_range) if value
    )

    return f"{search.query} [{filters}]" if filters else search.query


def _search_output(
    results: WebSearchResults, *, repeated: int
) -> ToolResult[WebSearchResults]:
    """Renders one search's pages as numbered blocks.

    `repeated` counts the pages left out as already listed by an earlier search,
    which is said so an empty block is not read as an empty search.
    """
    blocks: list[str] = []

    for i, hit in enumerate(results.hits, 1):
        block = f"[{i}] {hit.title} ({hit.href})"

        if hit.published:
            block += f"\n    published {hit.published}"

        if hit.body:
            block += f"\n    {hit.body}"

        blocks.append(block)

    note = f"{repeated} {plural(repeated, 'page')} already listed above"

    if not blocks:
        formatted = f"(only {note})" if repeated else "(no results)"
    else:
        formatted = BLOCK_SEP.join(blocks) + hint_suffix([note] if repeated else [])

    return ToolResult(data=results, text=formatted)


_FAILED = (
    "web search failed, the language code may be unknown or the "
    "search service unavailable; check the arguments and try again."
)


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class WebSearch(ToolConfig[ToolResult[BatchData[WebSearchResults]]]):
    """Searches the web through a metasearch service, a tool of effect `"read"`.

    The backend sends each query to several search engines and merges their rankings, so no API key is needed here.
    Its API is an endpoint of the operator, reached with the client of the host,
    and the model only ever chooses the query, never a host the service connects to.
    The results link anywhere, and the URL policy of the fetching client decides which of them `WebFetch` may open.

    Args:
        client: The client that reaches the service, bound by the host.
        session: The session that learns the URLs of the results, bound by the host.
        backend: The service and how to talk to it, one of `SEARCH_BACKENDS` in the spec or any `SearchBackend` of Python code.
        timeout_seconds: Bound of each search as a whole.
        max_response_bytes: Bytes of the answer of the service to a search that are read, a larger answer is refused.
    """

    effect: ClassVar[Effect] = "read"
    extra: ClassVar[str | None] = "web"

    name: str = "web_search"
    client: HostClient
    session: HostSession
    backend: AnySearchBackend
    timeout_seconds: float = 20.0
    max_response_bytes: int = 1_000_000

    async def run(
        self,
        searches: WebSearchesArg,
        max_results: WebMaxResultsArg = 5,
    ) -> ToolResult[BatchData[WebSearchResults]]:
        """Search the web for up-to-date information.

        Every search runs through several search engines at once, so it
        finds news, documentation, papers, forums, and any other public
        page.  Pick the category, language, and time range that fit the
        question, e.g. the `news` category and a recent time range for
        current events.

        Returns each search's results with ``title``, ``href``, ``body``,
        and ``published`` fields, a page already found by an earlier search
        of the call left out of the later ones. ``body`` is only a short
        snippet of the page.
        """
        with EXTRAS.hint("WebSearch", "web"):
            from ..transport import request

        unique = list(dict.fromkeys(searches))

        async def search_one(search: WebQuery) -> tuple[WebSearchHit, ...]:
            backend = self.backend
            params = backend.params(search, max_results)
            response = await request(
                self.client(),
                "GET",
                backend.endpoint,
                timeout_seconds=self.timeout_seconds,
                max_bytes=self.max_response_bytes,
                params={
                    key: value for key, value in params.items() if value is not None
                },
            )

            if response.is_error:
                logger.warning(
                    "Web search failed for query %r: HTTP %s",
                    search.query,
                    response.status,
                )
                raise Retry(_FAILED)

            if response.truncated:
                raise Retry(
                    f"the search service answered with more than {self.max_response_bytes} bytes, "
                    "ask for fewer results."
                )

            try:
                page = backend.parse(response.body)
            except ValidationError as exc:
                logger.warning("Web search failed for query %r: %s", search.query, exc)
                raise Retry(_FAILED) from exc

            if not page.hits and page.failed:
                raise Retry(
                    f"no search engine answered ({', '.join(page.failed)}); try again "
                    "later or rephrase the query."
                )

            return page.hits[:max_results]

        async def hits(search: WebQuery) -> tuple[WebSearchHit, ...] | Retry:
            try:
                return await search_one(search)
            except Retry as exc:
                return exc

        # Fetched together, then rendered in request order, so which search
        # a page is listed under does not depend on which answered first.
        fetched = await gather(hits, unique, limit=self.concurrency)
        found = dict(zip(unique, fetched, strict=True))
        seen: set[str] = set()

        async def render(
            search: WebQuery, _share: BatchShare
        ) -> ToolResult[WebSearchResults]:
            outcome = found[search]

            if isinstance(outcome, Retry):
                raise outcome

            fresh = tuple(hit for hit in outcome if hit.href not in seen)
            seen.update(hit.href for hit in fresh)
            results = WebSearchResults(query=search.query, hits=fresh)

            return _search_output(results, repeated=len(outcome) - len(fresh))

        output = await serve_batch(unique, render, key=_label)
        self.session().known.add_results(output.data)

        return output
