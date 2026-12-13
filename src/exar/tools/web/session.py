"""What the web tools bind to the host, its HTTP client and what a run has seen of the web."""

from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import anyio

from ..._lazy import EXTRAS
from .._host import HostFactory
from ..batch import ItemFailure
from .models import WebPage, WebSearchResults

__all__ = [
    "FetchedPages",
    "HostSession",
    "KnownUrls",
    "Page",
    "WebResult",
    "WebSession",
    "spelled_urls",
    "url_key",
]

type WebResult = WebSearchResults | WebPage | ItemFailure
"""One entry of a `WebSearch` or `WebFetch` batch, as `KnownUrls.add_results` learns from it.

A host replaying the results of earlier turns validates them as `exar.tools.BatchData[WebResult]`.
"""

_PUNCTUATION = "<>[]{}\"'`*.,;:!?"
"""What may enclose or follow a URL in free text."""


def url_key(url: str) -> str | None:
    """Normalizes a URL so two spellings of one page compare equal.

    A left out scheme means `https`, while a given one is kept, so a page known over `https` is never fetched over `http`.
    The fragment is ignored, the host is lowercased and non-ASCII characters are percent-encoded.
    `None` stands for a text that is no URL.

    Examples:
        >>> url_key("Example.org/a#b")
        'https://example.org/a'
        >>> url_key("http://example.org/a")
        'http://example.org/a'
    """
    with EXTRAS.hint("The web tools", "web"):
        import httpx2

    try:
        parsed = httpx2.URL(url)

        if not parsed.host:
            parsed = httpx2.URL(f"https://{url}")
    except httpx2.InvalidURL:
        return None

    return str(parsed.copy_with(fragment=None))


def _host(url: str) -> str | None:
    """The host of a URL as `url_key` normalizes it, `None` for a text that is no URL.

    Examples:
        >>> _host("Example.org/a"), _host("http://[::1]:8080/")
        ('example.org', '::1')
    """
    return None if (key := url_key(url)) is None else urlsplit(key).hostname


def spelled_urls(text: str, marker: str) -> tuple[str, ...]:
    """The words of a text holding the marker that may be URLs.

    Each word counts without the punctuation around it, once also without parentheses and once keeping them, as some URLs end with one.
    """
    return tuple(
        {
            variant
            for word in text.split()
            if marker in word
            for variant in (word.strip(_PUNCTUATION), word.strip(_PUNCTUATION + "()"))
        }
    )


@dataclass(slots=True)
class KnownUrls:
    """The URLs a run has seen from sources the model cannot write, which `WebFetch` may open.

    What the user wrote and what a search found are known, and a fetched page adds itself and its links to its own host,
    since a link elsewhere would let an instruction planted on the page pick a URL that carries data to another host.
    The host of a page still sees which of its own links the model follows,
    so where the client may reach any host, a page that the user or a search led to can learn what the model chooses among them.

    Examples:
        >>> known = KnownUrls()
        >>> known.add_text("Summarize de.wikipedia.org/wiki/Müller, please.")
        >>> "https://de.wikipedia.org/wiki/M%C3%BCller#intro" in known
        True
        >>> "https://de.wikipedia.org/wiki/M%C3%BCller?leak=1" in known
        False
        >>> "https://de.wikipedia.org/wiki/M" in known
        False
    """

    urls: set[str] = field(default_factory=set)

    def add(self, *urls: str) -> None:
        """Knows urls, skipping a text that is no URL."""
        self.urls.update(key for url in urls if (key := url_key(url)))

    def add_text(self, text: str) -> None:
        """Knows every URL a free text such as a user prompt names, even without a scheme."""
        self.add(*spelled_urls(text, "."))

    def add_results(self, results: Iterable[WebResult]) -> None:
        """Knows the hits of searches, and the URL of fetched pages with their links to their own host.

        A page that a redirect moved to another host adds no links, since an open redirect would otherwise let any host offer them.
        """
        for result in results:
            match result:
                case WebSearchResults():
                    self.add(*(hit.href for hit in result.hits))
                case WebPage(requested_url=requested, url=url, links=links):
                    host = _host(url)
                    same = host == _host(requested)
                    self.add(
                        url, *(link for link in links if same and _host(link) == host)
                    )
                case ItemFailure():
                    pass

    def __contains__(self, url: str) -> bool:
        return url_key(url) in self.urls


@dataclass(slots=True, frozen=True, kw_only=True)
class Page:
    """A fetched page's readable text, which every window of it is cut from."""

    url: str
    title: str
    lines: tuple[str, ...]
    published: str | None
    links: tuple[str, ...]
    truncated: bool


@dataclass(slots=True)
class FetchedPages:
    """The pages a run fetched, so reading on from an offset downloads none again.

    The reads of one page in a batch wait for a single download,
    and a failed or cancelled one is not kept, so the next read tries again.
    At most `max_pages` are kept, the least recently read going first.
    """

    max_pages: int = 8
    _pages: OrderedDict[str, Page] = field(default_factory=OrderedDict, init=False)
    _pending: dict[str, anyio.Event] = field(default_factory=dict, init=False)

    async def get(self, url: str, fetch: Callable[[], Awaitable[Page]]) -> Page:
        """The page at the URL, fetched with `fetch` unless it already was."""
        key = url_key(url) or url

        while (pending := self._pending.get(key)) is not None:
            await pending.wait()

        if (page := self._pages.get(key)) is not None:
            self._pages.move_to_end(key)

            return page

        self._pending[key] = done = anyio.Event()

        try:
            page = self._pages[key] = await fetch()
        finally:
            del self._pending[key]
            done.set()

        if len(self._pages) > self.max_pages:
            _ = self._pages.popitem(last=False)

        return page


@dataclass(slots=True, frozen=True)
class WebSession:
    """What a run has seen of the web, shared by its web tools, its subagents, and its programs."""

    known: KnownUrls = field(default_factory=KnownUrls)
    pages: FetchedPages = field(default_factory=FetchedPages)


@dataclass(slots=True, frozen=True)
class HostSession(HostFactory[WebSession]):
    """The session of the host, serialized by its name only.

    The bound function must return the same session throughout a run,
    so the URLs a search found are known to the fetch that follows.
    """
