import socket
from collections.abc import AsyncIterator
from pathlib import Path

import anyio
import httpcore2
import httpx2
import pytest
from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel
from pydantic_core import from_json

from exar.errors import Retry
from exar.pydantic_ai import toolset
from exar.pydantic_ai.tools import EFFECT, ToolOptions
from exar.tools.http import OpenApi, OpenApiDocument
from exar.tools.transport import public_client
from exar.tools.web import HostClient

DOCUMENT = {
    "paths": {
        "/pets/{id}": {
            "parameters": [
                {
                    "name": "id",
                    "in": "path",
                    "required": True,
                    "schema": {"type": "integer"},
                }
            ],
            "get": {
                "operationId": "getPet",
                "summary": "Get a pet",
                "parameters": [
                    {"name": "verbose", "in": "query", "schema": {"type": "boolean"}},
                    {"name": "X-Version", "in": "header", "schema": {"type": "string"}},
                    {"name": "session", "in": "cookie", "schema": {"type": "string"}},
                    {
                        "name": "Authorization",
                        "in": "header",
                        "schema": {"type": "string"},
                    },
                ],
            },
            "delete": {"operationId": "deletePet"},
        },
        "/pets": {
            "post": {
                "operationId": "addPet",
                "requestBody": {
                    "required": True,
                    "content": {
                        "application/json": {
                            "schema": {"$ref": "#/components/schemas/Pet"}
                        }
                    },
                },
            }
        },
    },
    "components": {
        "schemas": {
            "Pet": {"type": "object", "properties": {"name": {"type": "string"}}}
        }
    },
}


class Streamed(httpx2.AsyncByteStream):
    """A body that is only read by streaming it, as one from the network is."""

    def __init__(self, body: bytes) -> None:
        self.body = body

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self.body


def api(
    *operations: str,
    max_response_bytes: int = 1000,
    headers: dict[str, str] | None = None,
    offered_headers: tuple[str, ...] = (),
    offered_cookies: tuple[str, ...] = (),
) -> tuple[OpenApi, list[httpx2.Request]]:
    seen: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)

        if request.method == "DELETE":
            return httpx2.Response(404, text="gone")

        return httpx2.Response(
            200,
            headers={"content-type": "application/json"},
            stream=Streamed(b'{"ok": true}'),
        )

    client = httpx2.AsyncClient(
        transport=httpx2.MockTransport(respond), headers=headers
    )

    return OpenApi(
        client=HostClient("api", func=lambda: client),
        base_url="https://api.example/v1/",
        document=OpenApiDocument.model_validate(DOCUMENT),
        operations=operations,
        headers=offered_headers,
        cookies=offered_cookies,
        max_response_bytes=max_response_bytes,
    ), seen


async def test_operations_become_tools() -> None:
    openapi, seen = api("getPet", "addPet", "deletePet")
    tools = {tool.name: tool for tool in openapi.tools()}

    assert {name: tool.effect for name, tool in tools.items()} == {
        "getPet": "read",
        "addPet": "write",
        "deletePet": "write",
    }
    assert tools["getPet"].schema["required"] == ["id"]
    assert tools["addPet"].schema["properties"] == {
        "body": {"type": "object", "properties": {"name": {"type": "string"}}}
    }

    assert await tools["getPet"](id=7, verbose=True) == {"ok": True}
    assert str(seen[0].url) == "https://api.example/v1/pets/7?verbose=true"

    assert await tools["addPet"](body={"name": "a"}) == {"ok": True}
    assert from_json(seen[1].content) == {"name": "a"}

    with pytest.raises(Retry, match="missing required arguments id"):
        await tools["getPet"]()

    with pytest.raises(Retry, match="unknown arguments x"):
        await tools["getPet"](id=1, x=2)

    with pytest.raises(Retry, match="HTTP 404: gone"):
        await tools["deletePet"](id=1)


async def test_sends_headers_and_keeps_path_segments() -> None:
    openapi, seen = api("getPet", offered_headers=("x-version",))
    [tool] = openapi.tools()

    assert tool.schema["required"] == ["id"]
    assert tool.schema["properties"] == {
        "id": {"type": "integer", "description": ""},
        "verbose": {"type": "boolean", "description": ""},
        "X-Version": {"type": "string", "description": ""},
    }
    assert await tool(id="a/b", **{"X-Version": "2"}) == {"ok": True}
    assert seen[0].url.raw_path == b"/v1/pets/a%2Fb"
    assert seen[0].headers["X-Version"] == "2"

    for climb in ("..", "."):
        with pytest.raises(Retry, match="path segment"):
            await tool(id=climb)


async def test_headers_and_cookies_are_offered_only_when_named() -> None:
    [none] = api("getPet")[0].tools()
    [named] = api("getPet", offered_cookies=("session",))[0].tools()

    assert none.schema["properties"] == {
        "id": {"type": "integer", "description": ""},
        "verbose": {"type": "boolean", "description": ""},
    }
    assert named.schema["properties"] == {
        "id": {"type": "integer", "description": ""},
        "verbose": {"type": "boolean", "description": ""},
        "session": {"type": "string", "description": ""},
    }


async def test_host_headers_win_over_arguments() -> None:
    openapi, seen = api(
        "getPet", headers={"x-version": "host"}, offered_headers=("X-Version",)
    )
    [tool] = openapi.tools()

    assert await tool(id=1, **{"X-Version": "model"}) == {"ok": True}
    assert seen[0].headers.get_list("X-Version") == ["host"]


async def test_cuts_response_and_refuses_unknown_operation() -> None:
    openapi, _ = api("getPet", max_response_bytes=5)

    assert await openapi.tools()[0](id=1) == '{"ok"\n\n(response cut at 5 bytes)'

    with pytest.raises(ValueError, match="nope"):
        api("nope")[0].tools()


async def test_toolset_carries_effects() -> None:
    get_pet, add_pet = api("getPet", "addPet")[0].tools()
    served = toolset([ToolOptions(get_pet, metadata={EFFECT: "execute"}), add_pet])
    agent = Agent(TestModel(call_tools=["getPet"]), toolsets=[served])
    result = await agent.run("go")

    assert {
        name: tool.metadata[EFFECT]
        for name, tool in served.tools.items()
        if tool.metadata
    } == {"getPet": "read", "addPet": "write"}
    assert "ok" in result.output


async def test_public_client_refuses_private_addresses() -> None:
    async with public_client() as client:
        with pytest.raises(httpx2.NetworkError, match="no public address"):
            await client.get("http://127.0.0.1:9/")


async def test_public_client_tries_every_public_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tried: list[str] = []

    async def getaddrinfo(
        host: str, port: int, **_: object
    ) -> list[
        tuple[socket.AddressFamily, socket.SocketKind, int, str, tuple[str, int]]
    ]:
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 0, "", (address, port))
            for address in ("10.0.0.1", "93.184.215.14", "93.184.215.15")
        ]

    async def connect_tcp(
        self: httpcore2.AnyIOBackend, host: str, *args: object
    ) -> httpcore2.AsyncNetworkStream:
        tried.append(host)

        if host.endswith(".14"):
            raise httpcore2.ConnectError("refused")

        raise httpcore2.ConnectTimeout("slow")

    monkeypatch.setattr(anyio, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(httpcore2.AnyIOBackend, "connect_tcp", connect_tcp)

    async with public_client() as client:
        with pytest.raises(httpx2.TimeoutException):
            await client.get("http://example.org/")

    assert tried == ["93.184.215.14", "93.184.215.15"]


def test_public_client_trusts_the_certificate_bundle_of_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "missing.pem"))

    with pytest.raises(FileNotFoundError):
        public_client()


def test_head_returns_only_headers_that_describe_the_resource() -> None:
    from exar.tools._http import decode
    from exar.tools.transport import Response

    headers = {"content-type": "text/plain", "set-cookie": "s=1", "server": "x"}
    response = Response(
        url="https://api.example/",
        status=200,
        headers=headers,
        encoding=None,
        body=b"",
        truncated=False,
    )

    assert decode("HEAD", response) == {"content-type": "text/plain"}
