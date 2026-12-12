"""The requests of `OpenApi` over HTTPX, which is imported only when the tools are built or called."""

from collections.abc import Sequence
from typing import NamedTuple
from urllib.parse import quote

from pydantic import JsonValue
from pydantic_core import from_json, to_json

from ..errors import Retry
from ._openapi import OpenApiParameter
from .transport import Response, media_type

__all__ = ["Request", "build", "decode"]

_HEAD_HEADERS = (
    "content-type",
    "content-length",
    "content-language",
    "content-disposition",
    "last-modified",
    "etag",
    "cache-control",
    "expires",
    "accept-ranges",
    "allow",
)
"""The headers a `HEAD` returns, which describe the resource, never cookies, credentials, or the servers in between."""


def _text(value: JsonValue) -> str:
    return value if isinstance(value, str) else to_json(value).decode()


class Request(NamedTuple):
    """What `build` makes of the arguments of an operation."""

    path: str
    query: dict[str, str | list[str]]
    headers: dict[str, str]


def _segment(parameter: OpenApiParameter, value: JsonValue) -> str:
    """The value of a path parameter as one encoded segment, which may not climb to another path."""
    segment = quote(_text(value), safe="")

    if segment in ("", ".", ".."):
        raise Retry(
            f"argument {parameter.name} must name a path segment, not {segment!r}."
        )

    return segment


def build(
    path: str,
    parameters: Sequence[OpenApiParameter],
    arguments: dict[str, JsonValue],
) -> Request:
    """The request of the arguments, which `checked_spec` has found to fit the parameters.

    A path parameter is required whatever the document says, as OpenAPI demands, and is a single segment.
    """
    given = [
        (parameter, value)
        for parameter in parameters
        if (value := arguments.get(parameter.name)) is not None
    ]

    for parameter, value in given:
        if parameter.location == "path":
            path = path.replace(f"{{{parameter.name}}}", _segment(parameter, value))

    query = {
        parameter.name: [_text(item) for item in value]
        if isinstance(value, list)
        else _text(value)
        for parameter, value in given
        if parameter.location == "query"
    }
    headers = {
        parameter.name: _text(value)
        for parameter, value in given
        if parameter.location == "header"
    }

    if cookies := [
        f"{parameter.name}={quote(_text(value), safe='')}"
        for parameter, value in given
        if parameter.location == "cookie"
    ]:
        headers["Cookie"] = "; ".join(cookies)

    return Request(path, query, headers)


def decode(method: str, response: Response) -> JsonValue:
    """The response as JSON, text, or the headers of a `HEAD` that describe the resource, which fails with `Retry` on an error status.

    The body was streamed, so it is parsed from the bytes read, and a JSON body that does not parse is returned as text.
    """
    text = response.text

    if response.is_error:
        raise Retry(f"HTTP {response.status}: {text}")

    if method == "HEAD":
        return {
            name: value
            for name in _HEAD_HEADERS
            if (value := response.headers.get(name)) is not None
        }

    if response.truncated:
        return f"{text}\n\n(response cut at {len(response.body)} bytes)"

    if not (media_type(response.headers).endswith("json") and text):
        return text

    try:
        return from_json(text)
    except ValueError:
        return text
