"""Serves exar tools over MCP with FastMCP, such as exar's memory tools, the operations of an API, or cbrkit's operations.

MCP serves tools to clients in other processes, such as Claude Code, Claude Desktop, or IDEs.
Agents in the same process call the functions directly through their framework instead.
The other side, connecting to MCP servers of others, is `exar.pydantic_ai.mcp_client`.

The tools are `exar.typing.ToolSpec`s (`exar.tools.to_spec` makes one of any tool) in a fixed list,
or built for each request from the access token of the caller.
`gated` applies a policy to them, hiding the tools it denies and asking the person at the client about the calls it asks about.
Since the MCP revision of 2026-07-28 removed requests initiated by servers (SEP-2577),
the call asks over the round trip of SEP-2322 that the client drives (`Confirmations`).
It answers with an elicitation of a yes, the client collects the answer and retries the same call with it,
and the retry runs only if it carries the request state the server issued:
an HMAC under a key of the server over the caller, the tool, the arguments, the description shown,
a nonce, and an expiry.
A client cannot forge it, a client whose arguments or description drifted between the two legs is asked again,
and an answer counts once, for its caller, until it expires, so a replayed answer is asked again
rather than running the call twice.
The gate is for the person at the client, not a defense against a hostile client answering its own elicitation,
and a client that ignores the request never reaches the tool, so it fails closed.

Examples:
    >>> from exar.policy import Effect
    >>> from exar.tools import to_spec
    >>> async def add(a: int, b: int) -> int:
    ...     return a + b
    >>> confirmations = Confirmations(key=b"shared by the replicas")
    >>> mcp = server([to_spec(add)], name="calculator", policy=Effect(), confirmations=confirmations)
"""

import base64
import hashlib
import hmac
import secrets
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from copy import replace
from dataclasses import dataclass, field
from typing import Annotated, Any, Protocol, override

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.server.auth import AccessToken, AuthProvider, StaticTokenVerifier
from fastmcp.server.dependencies import get_access_token, get_context
from fastmcp.server.elicitation import handle_elicit_accept, parse_elicit_response_type
from fastmcp.server.providers import Provider
from fastmcp.tools import Tool as FastMCPTool
from fastmcp.tools import ToolResult
from fastmcp.tools.base import InputRequiredToolResult
from fastmcp.utilities.versions import VersionSpec, version_sort_key
from mcp.types import (
    ElicitRequest,
    ElicitRequestFormParams,
    ElicitResult,
    InputRequiredResult,
)
from pydantic import Field, ValidationError
from pydantic.json_schema import SkipJsonSchema
from pydantic_core import to_jsonable_python

from ._mcp_content import annotations, hinted_effect, tool_content
from ._shared.canonical import canonical_json
from ._tooling import as_result, tool_action, translate_retry
from .text import as_text, truncate_middle
from .typing import Policy, ToolSpec

__all__ = [
    "Carry",
    "Confirmations",
    "Describe",
    "InMemoryNonces",
    "Nonces",
    "ToolFactory",
    "annotations",
    "confirmed",
    "describe_call",
    "gated",
    "hinted_effect",
    "server",
    "tool_content",
]


class ToolFactory(Protocol):
    """Builds the tools of a request from the access token of the caller, `None` without authentication."""

    def __call__(
        self, token: AccessToken | None, /
    ) -> Awaitable[Iterable[ToolSpec]]: ...


_RESPONSE_KEY = "confirmation"

_CONFIRMATION = parse_elicit_response_type(
    bool, response_title="Allow", response_description="Approve this call."
)


class Describe(Protocol):
    """Describes a call for the person who approves it, such as the changes it would make."""

    async def __call__(
        self,
        name: str,
        arguments: Mapping[str, object],
        metadata: Mapping[str, object] | None,
        /,
    ) -> str:
        """The question, from the tool, its arguments, and what the tool asked for approval with, if it asked itself."""
        ...


class Carry(Protocol):
    """Turns what a tool asked for approval with into what the confirmed retry hands the tool."""

    def __call__(
        self, metadata: Mapping[str, object] | None, /
    ) -> Mapping[str, object] | None: ...


async def describe_call(
    name: str, arguments: Mapping[str, object], metadata: Mapping[str, object] | None, /
) -> str:
    """Asks about a call by its tool and arguments, the default `Describe`.

    Examples:
        >>> import asyncio
        >>> asyncio.run(describe_call("send", {"to": "ada"}, None))
        'Allow send with {"to":"ada"}?'
    """
    return f"Allow {name} with {as_text(dict(arguments))}?"


def _same(metadata: Mapping[str, object] | None, /) -> Mapping[str, object] | None:
    """What the tool asked with, the default `Carry`."""
    return metadata


def _allowed(answer: ElicitResult, /) -> bool:
    if answer.action != "accept":
        return False

    try:
        return handle_elicit_accept(_CONFIRMATION, answer.content).data is True
    except (ValidationError, ValueError) as error:
        raise ToolError("The confirmation response was malformed.") from error


def _principal() -> tuple[str, str] | None:
    """Who calls, the subject and client of the access token, `None` without authentication."""
    token = get_access_token()

    if token is None:
        return None

    return str(token.claims.get("sub", "")), token.client_id


class Nonces(Protocol):
    """Spends the nonce of each answered confirmation once, see `Confirmations`."""

    async def spend(self, nonce: str, expiry: int, /) -> bool:
        """Marks a nonce spent until its expiry, a Unix time in seconds.

        Returns:
            Whether the nonce was unspent, atomically, so of two concurrent spends one wins.
        """
        ...


@dataclass(slots=True, eq=False)
class InMemoryNonces:
    """The spent nonces of one process, forgotten as they expire, for a server of a single process.

    Examples:
        >>> import asyncio
        >>> nonces = InMemoryNonces()
        >>> expiry = int(time.time()) + 60
        >>> asyncio.run(nonces.spend("n", expiry)), asyncio.run(nonces.spend("n", expiry))
        (True, False)
    """

    _spent: dict[str, int] = field(default_factory=dict[str, int], init=False)

    async def spend(self, nonce: str, expiry: int, /) -> bool:
        """Marks a nonce spent until its expiry, see `Nonces`."""
        now = time.time()
        self._spent = {key: until for key, until in self._spent.items() if until > now}

        if nonce in self._spent:
            return False

        self._spent[nonce] = expiry

        return True


@dataclass(slots=True, frozen=True, kw_only=True)
class Confirmations:
    """Asks the client to approve calls over the round trip of SEP-2322, each answer bound to its call and used once.

    The request state is an HMAC under `key` over the caller, the tool, the arguments, the description,
    a nonce, and an expiry, so a client can neither forge it nor carry an answer over to another call,
    caller, or description, and an answer expires after `ttl` seconds.
    An answer counts once, as `nonces` spends its nonce, so repeating it asks again rather than running the call twice.
    The state holds across the replicas and restarts of a server that share the key,
    and the spent nonces as far as they share the store of `nonces`, such as a database.

    Args:
        key: The key of the HMAC, shared by the replicas of a server that serve one client.
        ttl: Seconds an answer counts for.
        nonces: The spent nonces, those of this process by default.
        describe: Describes a call the person is asked about.
        carry: Turns what a tool asked for approval itself with, see `exar.pydantic_ai.serve.mcp_tools`,
            into what the confirmed retry hands the tool, which is the same by default.
    """

    key: bytes = field(repr=False)
    ttl: float = 600
    nonces: Nonces = field(default_factory=InMemoryNonces)
    describe: Describe = describe_call
    carry: Carry = _same

    def _mac(
        self,
        name: str,
        arguments: Mapping[str, object],
        description: str,
        nonce: str,
        expiry: int,
    ) -> str:
        message = canonical_json(
            (_principal(), name, dict(arguments), description, nonce, expiry)
        )

        return hmac.new(self.key, message, hashlib.sha256).hexdigest()

    def _issue(
        self, name: str, arguments: Mapping[str, object], description: str
    ) -> str:
        nonce = base64.urlsafe_b64encode(secrets.token_bytes(16)).decode()
        expiry = int(time.time() + self.ttl)
        mac = self._mac(name, arguments, description, nonce, expiry)

        return f"{nonce}.{expiry}.{mac}"

    def _verified(
        self,
        state: str | None,
        name: str,
        arguments: Mapping[str, object],
        description: str,
    ) -> tuple[str, int] | None:
        """The nonce and expiry of a state issued for the call that has not expired, `None` otherwise."""
        match (state or "").split("."):
            case [nonce, expiry, mac] if expiry.isascii() and expiry.isdigit():
                expected = self._mac(name, arguments, description, nonce, int(expiry))

                if int(expiry) > time.time() and hmac.compare_digest(mac, expected):
                    return nonce, int(expiry)

                return None
            case _:
                return None

    async def __call__(
        self, name: str, arguments: Mapping[str, object], description: str, /
    ) -> InputRequiredResult | None:
        """Asks the client to approve a call of the current request.

        A tool returns the request to ask, FastMCP passes it to the client,
        and the client retries the same call with the answer, which this function then reads and spends.

        Args:
            name: Name of the tool.
            arguments: Arguments of the call.
            description: What the person approves, such as the changes the call would make.

        Returns:
            The request to return from the tool, or `None` once the person approved the call.

        Raises:
            fastmcp.exceptions.ToolError: If the person refused, or the answer is malformed.
        """
        ctx = get_context()
        answer = (ctx.input_responses or {}).get(_RESPONSE_KEY)

        if (
            isinstance(answer, ElicitResult)
            and (
                verified := self._verified(
                    ctx.request_state, name, arguments, description
                )
            )
            is not None
            and await self.nonces.spend(*verified)
        ):
            if _allowed(answer):
                return None

            raise ToolError("The call was denied by the user.")

        return InputRequiredResult(
            input_requests={
                _RESPONSE_KEY: ElicitRequest(
                    params=ElicitRequestFormParams(
                        message=description, requested_schema=_CONFIRMATION.schema
                    )
                )
            },
            request_state=self._issue(name, arguments, description),
        )


def _bound(text: str, max_chars: int | None, /) -> str:
    return text if max_chars is None else truncate_middle(text, max_chars)


class _Served(FastMCPTool):
    """An exar tool served over MCP: the text and files of its result as content and its data as the structured content."""

    call: Annotated[
        SkipJsonSchema[Callable[..., Awaitable[object]]], Field(exclude=True)
    ]
    max_chars: Annotated[SkipJsonSchema[int | None], Field(exclude=True)] = None
    structured: Annotated[SkipJsonSchema[bool], Field(exclude=True)] = True

    @override
    async def run(self, arguments: dict[str, Any]) -> ToolResult:
        result = await self.call(**arguments)

        if isinstance(result, InputRequiredResult):
            return InputRequiredToolResult(result)

        returned = as_result(result)
        returned = replace(returned, text=_bound(returned.text, self.max_chars))
        data = (
            to_jsonable_python(returned.data, fallback=str) if self.structured else None
        )

        return ToolResult(
            content=tool_content(returned),
            structured_content=data
            if data is None or isinstance(data, dict)
            else {"result": data},
        )


async def confirmed[T](
    confirmations: Confirmations,
    name: str,
    arguments: Mapping[str, object],
    question: str,
    run: Callable[[], Awaitable[T]],
    /,
) -> T | InputRequiredResult:
    """Runs a call once the person at the client approved it, else answers with the request that asks for the approval.

    The one path of every approval over MCP, for the calls a policy asks about (`gated`)
    and for those a tool asks for itself, such as `exar.pydantic_ai.serve.mcp_tools`.
    """
    if (ask := await confirmations(name, arguments, question)) is not None:
        return ask

    return await run()


def gated(
    tools: Iterable[ToolSpec],
    policy: Policy,
    confirmations: Confirmations | None = None,
    /,
) -> list[ToolSpec]:
    """Applies a policy to tools by their effects: those it denies are left out, and a call it asks about asks the person at the client.

    Without `confirmations` the tools the policy asks about are left out too, so it fails closed.

    Args:
        tools: The tools.
        policy: Decides on the `exar.tools.tool_action` of each tool.
        confirmations: Asks the person at the client to approve each call the policy asks about, and describes it.
    """
    allowed: list[ToolSpec] = []

    for tool in tools:
        decision = policy(tool_action(tool.name, tool.effect))

        if decision == "allow" or (decision == "ask" and confirmations is not None):
            allowed.append(_checked(tool, policy, confirmations))

    return allowed


def _checked(
    tool: ToolSpec, policy: Policy, confirmations: Confirmations | None, /
) -> ToolSpec:
    async def call(**arguments: object) -> object:
        decision = policy(tool_action(tool.name, tool.effect, arguments))

        if decision == "allow":
            return await tool(**arguments)

        if decision != "ask" or confirmations is None:
            raise ToolError("The policy denied the call")

        question = await confirmations.describe(tool.name, arguments, None)

        return await confirmed(
            confirmations,
            tool.name,
            arguments,
            question,
            lambda: tool(**arguments),
        )

    return replace(tool, call=call)


def _served(tool: ToolSpec, max_chars: int | None, structured: bool, /) -> FastMCPTool:
    return _Served(
        name=tool.name,
        description=tool.description,
        parameters=dict(tool.schema),
        annotations=annotations(tool.effect),
        call=translate_retry(
            tool.call, lambda message: ToolError(_bound(message, max_chars))
        ),
        max_chars=max_chars,
        structured=structured,
    )


class _PerRequest(Provider):
    """Serves the tools a factory builds for each request."""

    def __init__(
        self,
        tools: ToolFactory,
        serve: Callable[[Iterable[ToolSpec]], list[FastMCPTool]],
        /,
    ) -> None:
        super().__init__()
        self.tools = tools
        self.serve = serve

    @override
    async def _list_tools(self) -> Sequence[FastMCPTool]:
        return self.serve(await self.tools(get_access_token()))

    @override
    async def _get_tool(
        self, name: str, version: VersionSpec | None = None
    ) -> FastMCPTool | None:
        matching = [
            tool
            for tool in await self._list_tools()
            if tool.name == name and (not version or version.matches(tool.version))
        ]

        return max(matching, key=version_sort_key, default=None)


def server(
    tools: Iterable[ToolSpec] | ToolFactory,
    /,
    *,
    name: str,
    policy: Policy,
    confirmations: Confirmations | None = None,
    max_chars: int | None = None,
    structured: bool = True,
    auth: AuthProvider | None = None,
    public: bool = False,
    instructions: str | None = None,
) -> FastMCP:
    """Serves tools as an MCP server, each with its description, schema, and effect as the annotations.

    The tools are `exar.typing.ToolSpec`s, which `gated` holds to the policy,
    and `exar.errors.Retry`, such as for invalid arguments, becomes a tool error the model can react to,
    while other errors reach the client without their details, which may hold those of the server.
    A result is answered with its text and files as the content (`tool_content`) and its data as the structured content,
    bounded and left out as the arguments say.

    Args:
        tools: `ToolSpec`s or a factory that builds `ToolSpec`s for each request from the access token of the caller.
        name: Name of the server.
        policy: Hides the tools it denies, and asks the person at the client to approve each call it asks about.
        confirmations: Asks the person at the client and describes the call, without it the tools the policy asks about are not served,
            so the server fails closed.
        max_chars: The most characters of text a result or a tool error sends a client, cut in the middle, unbounded without it.
            It bounds the text only, not the files.
        structured: Whether a result sends its data as the structured content, which clients may read in place of the text.
        auth: Authenticates the callers, whose access token the factory receives.
        public: Allow HTTP without an authentication provider. Stdio works without one.
        instructions: How to use the server, for the model of the client.

    Examples:
        >>> from exar.policy import Effect
        >>> from exar.tools import effect, to_spec
        >>> @effect("execute")
        ... async def send_mail(to: str) -> str:
        ...     return f"Sent to {to}."
        >>> confirmations = Confirmations(key=b"shared by the replicas")
        >>> mcp = server([to_spec(send_mail)], name="mail", policy=Effect(execute="ask"), confirmations=confirmations)
        >>> async def per_caller(token: AccessToken | None) -> list[ToolSpec]:
        ...     return [] if token is None else [to_spec(send_mail)]
        >>> mcp = server(per_caller, name="mail", policy=Effect())
    """

    def serve(built: Iterable[ToolSpec], /) -> list[FastMCPTool]:
        return [
            _served(tool, max_chars, structured)
            for tool in gated(built, policy, confirmations)
        ]

    if auth is None and not public:
        # Stdio needs no credentials. HTTP accepts none until the host configures auth.
        auth = StaticTokenVerifier(tokens={})

    if isinstance(tools, Iterable):
        return FastMCP(
            name, instructions, auth=auth, tools=serve(tools), mask_error_details=True
        )

    return FastMCP(
        name,
        instructions,
        auth=auth,
        providers=[_PerRequest(tools, serve)],
        mask_error_details=True,
    )
