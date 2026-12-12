"""Functions of the host that serialized forms reference by name, which validation binds.

`HostFactory` is one that returns what the host owns, such as its HTTP client (`HostClient`) or database engine (`HostEngine`),
which the tools check when they run, so this module imports neither HTTPX nor SQLAlchemy.
"""

from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import Protocol

from pydantic import JsonValue

from .._shared.host import HostFunction

__all__ = [
    "Client",
    "ClientResponse",
    "Engine",
    "HostClient",
    "HostEngine",
    "HostFactory",
]


@dataclass(slots=True, frozen=True)
class HostFactory[T](HostFunction[Callable[[], T]]):
    """A function of the host that returns what the host owns, which a tool uses and never closes."""

    def __call__(self) -> T:
        """What the bound function returns.

        Raises:
            exar.errors.Unbound: If no function is bound to the name.
        """
        return self.bound()()


class ClientResponse(Protocol):
    """What the tools read of a response before its body, which `httpx2.Response` satisfies."""

    @property
    def url(self) -> object:
        """Where the response came from, after the redirects of the client."""

        ...

    @property
    def status_code(self) -> int:
        """The HTTP status code."""

        ...

    @property
    def is_success(self) -> bool:
        """Whether the status is a success."""

        ...

    @property
    def headers(self) -> Mapping[str, str]:
        """The headers, looked up case-insensitively."""

        ...

    @property
    def encoding(self) -> str | None:
        """The text encoding of the body, by its headers or a guess."""

        ...

    def aiter_bytes(self) -> AsyncIterator[bytes]:
        """The body, decompressed, in pieces."""

        ...


class Client(Protocol):
    """What the tools use of the host's HTTP client without importing HTTPX, which `httpx2.AsyncClient` satisfies."""

    @property
    def headers(self) -> Mapping[str, str]:
        """The headers sent with every request, looked up case-insensitively, which the tools never replace."""

        ...

    def stream(
        self,
        method: str,
        url: str,
        *,
        params: Mapping[str, str | list[str]] | None = None,
        headers: Mapping[str, str] | None = None,
        json: JsonValue = None,
    ) -> AbstractAsyncContextManager[ClientResponse]:
        """Sends a request whose body is read from the response."""

        ...


@dataclass(slots=True, frozen=True)
class HostClient(HostFactory[Client]):
    """The HTTP client of the host, serialized by its name only.

    The URL policy, proxies, and redirect limit of a fetch are the client's, since HTTPX configures them there.
    """


class Engine(Protocol):
    """The part of a `sqlalchemy.Engine` that needs no SQLAlchemy import, for the host's database engine.

    The tools use the whole of `sqlalchemy.Engine`, so they raise `TypeError` for anything else when they run.
    """

    def dispose(self) -> None:
        """Closes the pooled connections."""


@dataclass(slots=True, frozen=True)
class HostEngine(HostFactory[Engine]):
    """The SQLAlchemy engine of the host, serialized by its name only."""
