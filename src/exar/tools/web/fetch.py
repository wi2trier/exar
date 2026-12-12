"""`WebFetch`, which fetches pages as readable text numbered by line."""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar

import anyio.to_thread

from ..._lazy import EXTRAS
from ..._tooling import ToolConfig
from ...errors import Retry
from ...schema import PythonOnly, serializable
from ...text import LineClip, fit_window, hint_suffix
from ...typing import Effect, ToolResult
from .._host import HostClient
from ..batch import BatchData, BatchShare, serve_batch
from ..common import FullLinesArg, line_clip
from ..extract import HtmlExtractor
from .models import WebPage, WebRead, WebReadsArg
from .session import HostSession, Page, url_key

__all__ = ["WebFetch"]

logger = logging.getLogger(__name__)


def _bytes(size: int) -> str:
    return f"{size} bytes"


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class WebFetch(ToolConfig[ToolResult[BatchData[WebPage]]]):
    """Fetches web pages and returns their readable content, a tool of effect `"read"`.

    Only a URL in the known URLs of the session is fetched, and every page a fetched page links to on its own host joins it.
    The session also holds the pages of the run, so reading on from an offset neither downloads nor extracts a page again.
    A call keeps at most `concurrency` requests in flight.

    Args:
        client: The client that fetches, bound by the host.
            Its request hook should validate the URL and every redirect hop, which HTTPX configures at the client with the hop limit.
            `exar.tools.transport.public_client` reaches public addresses alone, without which a fetched page can link to internal hosts.
        session: The session of the run, bound by the host.
        timeout_seconds: Bound of each page download as a whole.
        max_response_bytes: Raw bytes downloaded per page.
        max_chars: Characters of the window of lines shown, which a call fetching several pages splits between them.
        max_line_chars: Characters per line before it is clipped, which keeps a data URI or a minified line from flooding the context.
        user_agent: What to send as the User-Agent, that of the client if None.
        fast: Whether the default extractor skips the backup extractors that `trafilatura` compares its own result with.
        notes: What to add to the description after it, such as which proxy the client connects through.
        html: Reduces HTML to its main content, `trafilatura` with `fast` if None.
        size: Writes the byte count of the download cap in a hint.
    """

    effect: ClassVar[Effect] = "read"
    extra: ClassVar[str | None] = "web"

    name: str = "web_fetch"
    client: HostClient
    session: HostSession
    timeout_seconds: float = 20.0
    max_response_bytes: int = 5_000_000
    max_chars: int = 40_000
    max_line_chars: int = 2000
    user_agent: str | None = None
    fast: bool = False
    html: PythonOnly[HtmlExtractor | None] = None
    size: PythonOnly[Callable[[int], str]] = _bytes

    def _window(
        self, read: WebRead, fetched: Page, clip: LineClip, max_chars: int
    ) -> ToolResult[WebPage]:
        """The window of a fetched page that a read asks for."""
        window = fit_window(fetched.lines, read.offset, max_chars, clip)
        page = WebPage(
            requested_url=read.url,
            url=fetched.url,
            title=fetched.title,
            start_line=window.start,
            end_line=window.end,
            total_lines=window.total,
            content=window.content,
            truncated=fetched.truncated,
            published=fetched.published,
            links=fetched.links,
        )

        if not window.total:
            return ToolResult(data=page, text="(no readable text on this page)")

        if past_end := window.past_end("page"):
            return ToolResult(data=page, text=past_end)

        header = f"{page.title} ({page.url})" if page.title else page.url

        if page.published:
            header += f", published {page.published}"

        hints = clip.hints() + window.hints()

        if page.truncated:
            cap = self.size(self.max_response_bytes)
            hints.append(f"page cut at the {cap} download cap")

        return ToolResult(
            data=page, text=f"{header}\n{window.rendered}{hint_suffix(hints)}"
        )

    async def run(
        self, pages: WebReadsArg, full_lines: FullLinesArg = False
    ) -> ToolResult[BatchData[WebPage]]:
        """Fetch one or more web pages as readable text.

        Only a URL the user wrote, a search result, or a link of a fetched
        page to the host of that page can be fetched, not a link to another host.
        HTML is reduced to its main content as markdown, without navigation,
        ads, or comments.  Plain-text and JSON responses pass through
        unchanged.  Each content line is numbered
        so it can be cited like a document line, and a long page is shown
        from ``offset`` as far as the budget shared by the pages allows, with
        the offset to read on from.  Redirects are followed
        by the client, whose request hook checks every hop against the URL
        host policy.  Each page is shown
        under the URL it was asked for, and a URL redirecting to a page
        already fetched is not shown twice.
        """
        with EXTRAS.hint("WebFetch", "web"):
            from ..transport import request
            from ._fetch import check, extract_page

        session = self.session()

        async def download(url: str) -> Page:
            response = await request(
                self.client(),
                "GET",
                url,
                timeout_seconds=self.timeout_seconds,
                max_bytes=self.max_response_bytes,
                headers=None
                if self.user_agent is None
                else {"User-Agent": self.user_agent},
                check=check,
            )

            # Parsing a multi-megabyte page is CPU-bound, so it must not stall the
            # event loop every other request of the server shares.
            try:
                return await anyio.to_thread.run_sync(
                    extract_page, response, self.html, self.fast
                )
            except Exception as error:
                logger.exception("Extracting the text of %r failed", url)

                raise Retry("the text of the page could not be extracted.") from error

        async def one(read: WebRead, share: BatchShare) -> ToolResult[WebPage]:
            if (url := url_key(read.url)) is None or url not in session.known.urls:
                raise Retry(
                    "this URL has not appeared in the conversation; fetch only URLs "
                    "the user gave, search results, or links of fetched pages to their own host."
                )

            page = await session.pages.get(url, lambda: download(url))
            clip = line_clip(self.max_line_chars, full_lines)

            return self._window(read, page, clip, share.of(self.max_chars))

        output = await serve_batch(
            pages,
            one,
            key=lambda read: read.key,
            concurrency=self.concurrency,
            identity=lambda page: (page.url, page.start_line),
        )
        session.known.add_results(output.data)

        return output
