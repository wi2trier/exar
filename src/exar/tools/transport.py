"""What the tools that send requests share over HTTPX, which is imported only when they are built or called."""

import ipaddress
import socket
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import override

import anyio
import httpcore2
import httpx2

# The public alias is a stub when anyio is missing, which a type checker cannot subclass, so the real class is imported.
from httpcore2._backends.anyio import AnyIOBackend
from pydantic import JsonValue

from ..errors import Retry
from ._host import Client, ClientResponse

__all__ = [
    "Response",
    "media_type",
    "public_client",
    "read_capped",
    "request",
]


@dataclass(slots=True, frozen=True, kw_only=True)
class Response:
    """A response whose body was read up to a number of bytes.

    Args:
        url: Where the response came from, after the redirects of the client.
        status: The HTTP status code.
        headers: The response headers, looked up case-insensitively.
        encoding: The text encoding of the body, by its headers or HTTPX's guess.
        body: The bytes read.
        truncated: Whether the body went on past the bytes read.
    """

    url: str
    status: int
    headers: Mapping[str, str]
    encoding: str | None
    body: bytes
    truncated: bool

    @property
    def is_error(self) -> bool:
        """Whether the status is a client or server error."""
        return self.status >= 400

    @property
    def text(self) -> str:
        """The body decoded by its encoding, UTF-8 if unknown, with undecodable bytes replaced."""
        return self.body.decode(self.encoding or "utf-8", errors="replace")


_TRAILING_IPV4 = (
    ipaddress.IPv6Network("::/96"),
    ipaddress.IPv6Network("64:ff9b::/96"),
)
"""IPv4-compatible and well-known NAT64 addresses, which embed an IPv4 address in their last 32 bits."""

_LOCAL_NAT64 = ipaddress.IPv6Network("64:ff9b:1::/48")
"""Local NAT64 addresses, whose IPv4 address sits where the prefix length of the network puts it."""


def _embedded(ip: ipaddress.IPv6Address) -> ipaddress.IPv4Address | None:
    """The IPv4 address an IPv6 address reaches, of an IPv4-mapped, IPv4-compatible, NAT64, or 6to4 one."""
    if any(ip in network for network in _TRAILING_IPV4):
        return ipaddress.IPv4Address(ip.packed[-4:])

    return ip.ipv4_mapped or ip.sixtofour


def _is_public(address: str) -> bool:
    """Whether *address* is globally routable, an IPv6 address that embeds an IPv4 address judged by that one.

    A Teredo or local NAT64 address is never public, since where it leads is not its own.

    Examples:
        >>> [_is_public(a) for a in ("93.184.215.14", "127.0.0.1", "169.254.169.254", "::ffff:10.0.0.1", "fe80::1%eth0")]
        [True, False, False, False, False]
        >>> [_is_public(a) for a in ("::127.0.0.1", "64:ff9b::a9fe:a9fe", "64:ff9b::5db8:d70e", "2002:7f00:1::", "2001::1")]
        [False, False, True, False, False]
    """
    ip = ipaddress.ip_address(address)

    if isinstance(ip, ipaddress.IPv6Address):
        if ip.teredo is not None or ip in _LOCAL_NAT64:
            return False

        ip = _embedded(ip) or ip

    return ip.is_global and not ip.is_multicast


class _PublicBackend(AnyIOBackend):
    """Connects to public addresses alone, checked on the address connected to, so neither a redirect nor DNS rebinding evades it."""

    @override
    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[httpcore2.SOCKET_OPTION] | None = None,
    ) -> httpcore2.AsyncNetworkStream:
        try:
            with anyio.fail_after(timeout):
                infos = await anyio.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except TimeoutError as error:
            raise httpcore2.ConnectTimeout(f"resolving {host} timed out") from error
        except OSError as error:
            raise httpcore2.ConnectError(f"cannot resolve {host}: {error}") from error

        failure: httpcore2.ConnectError | httpcore2.ConnectTimeout = (
            httpcore2.ConnectError(f"{host} resolves to no public address")
        )

        for info in infos:
            address = str(info[4][0])

            if not _is_public(address):
                continue

            try:
                return await super().connect_tcp(
                    address, port, timeout, local_address, socket_options
                )
            except (httpcore2.ConnectError, httpcore2.ConnectTimeout) as error:
                failure = error

        raise failure

    @override
    async def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,
        socket_options: Iterable[httpcore2.SOCKET_OPTION] | None = None,
    ) -> httpcore2.AsyncNetworkStream:
        raise httpcore2.ConnectError("unix sockets are not public")


class _PublicTransport(httpx2.AsyncHTTPTransport):
    """Sends through a connection pool whose backend connects to public addresses alone, which HTTPX takes no backend for."""

    def __init__(self) -> None:
        super().__init__()
        self._pool = httpcore2.AsyncConnectionPool(
            ssl_context=httpx2.create_ssl_context(),
            network_backend=_PublicBackend(),
        )


def public_client(
    *, max_redirects: int = 5, headers: Mapping[str, str] | None = None
) -> httpx2.AsyncClient:
    """A client that reaches public addresses alone, for tools such as `WebFetch` whose URLs come from untrusted pages.

    Every connection, that of each redirect hop included, is refused unless the host resolves to a globally routable address,
    which is the one connected to.
    The certificate bundle of the environment (`SSL_CERT_FILE`, `SSL_CERT_DIR`) is trusted, proxy variables are ignored,
    since a proxy would connect on the client's behalf unchecked.

    Args:
        max_redirects: Redirect hops followed.
        headers: Headers sent with every request and redirect hop to any host, so they must hold no secret.
    """
    return httpx2.AsyncClient(
        transport=_PublicTransport(),
        trust_env=False,
        follow_redirects=True,
        max_redirects=max_redirects,
        headers=headers,
    )


async def read_capped(response: ClientResponse, max_bytes: int) -> tuple[bytes, bool]:
    """Streams the response body up to a number of bytes.

    HTTPX decompresses in pieces of at most a mebibyte, so a compression bomb overshoots the cap by no more than one piece.
    """
    buffer = bytearray()

    async for chunk in response.aiter_bytes():
        buffer += chunk

        if len(buffer) > max_bytes:
            del buffer[max_bytes:]

            return bytes(buffer), True

    return bytes(buffer), False


def media_type(headers: Mapping[str, str], /) -> str:
    """The bare lowercase media type of the Content-Type header, empty without one.

    Examples:
        >>> media_type(httpx2.Headers({"Content-Type": "Text/HTML; charset=utf-8"}))
        'text/html'
    """
    return headers.get("content-type", "").partition(";")[0].strip().lower()


async def request(
    client: Client,
    method: str,
    url: str,
    *,
    timeout_seconds: float,
    max_bytes: int,
    params: Mapping[str, str | list[str]] | None = None,
    headers: Mapping[str, str] | None = None,
    json: JsonValue = None,
    check: Callable[[ClientResponse], None] | None = None,
) -> Response:
    """Sends a request through the client and reads the response body up to `max_bytes`.

    `check` sees the response before its body is read, so it can refuse one, such as by its content type, without downloading it.

    Args:
        client: The client of the host.
        method: The HTTP method.
        url: Where to send it.
        timeout_seconds: Bound of the request as a whole, the body included.
        max_bytes: Bytes of the body that are read.
        params: The query parameters.
        headers: The headers besides those of the client.
        json: The JSON body, none if None.
        check: Raises `Retry` for a response not worth reading, none if None.

    Raises:
        Retry: If the request timed out or failed, such as by the URL policy of the client.
    """
    try:
        with anyio.fail_after(timeout_seconds):
            async with client.stream(
                method, url, params=params, headers=headers, json=json
            ) as response:
                if check is not None:
                    check(response)

                body, truncated = await read_capped(response, max_bytes)
    except (TimeoutError, httpx2.TimeoutException) as error:
        raise Retry("request timed out.") from error
    except httpx2.RequestError as error:
        # The client refuses a URL its policy denies by raising one too.
        raise Retry(str(error) or "request failed.") from error

    return Response(
        url=str(response.url),
        status=response.status_code,
        headers=response.headers,
        encoding=response.encoding,
        body=body,
        truncated=truncated,
    )
