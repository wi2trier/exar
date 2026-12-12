"""The downloads of `WebFetch` over HTTPX, which is imported only when the tool is built or called."""

from functools import partial

from ...errors import Retry
from .._host import ClientResponse
from ..extract import Extract, HtmlExtractor
from ..transport import Response, media_type
from .session import Page, spelled_urls

__all__ = ["check", "extract_page"]


def _is_html(mime: str) -> bool:
    return mime in ("text/html", "application/xhtml+xml")


def _is_textual(mime: str) -> bool:
    return (
        mime.startswith("text/")
        or mime in ("application/json", "application/xml")
        or mime.endswith(("+json", "+xml"))
    )


def extract_page(response: Response, html: HtmlExtractor | None, fast: bool) -> Page:
    """Read the text and links from a downloaded page."""
    if _is_html(media_type(response.headers)):
        if html is None:
            from .._html import extract_html

            html = partial(extract_html, fast=fast)

        extract = html(response.body, response.url)
    else:
        text = response.text.strip()
        extract = Extract(title="", text=text, links=spelled_urls(text, "://"))

    return Page(
        url=response.url,
        title=extract.title,
        lines=tuple(extract.text.splitlines()),
        published=extract.published,
        links=extract.links,
        truncated=response.truncated,
    )


def check(response: ClientResponse, /) -> None:
    """Refuses an error status or a content type that is no text before the body is downloaded."""
    if not response.is_success:
        raise Retry(f"HTTP {response.status_code}.")

    mime = media_type(response.headers)

    if not _is_textual(mime):
        raise Retry(f"unsupported content type '{mime}'.")
