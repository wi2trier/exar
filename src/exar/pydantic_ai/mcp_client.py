"""Connects to external MCP servers once for the whole process and offers their tools to pydantic-ai runs.

`McpClient` holds one `MCPToolset` entered while `supervised` runs, reconnecting with a growing backoff
after a failure.
A run never connects itself: the toolset of `McpClient.agent_toolset` offers the tools the server listed
when it last connected, with its instructions then, and only a notice before it ever connected.
A call while the connection is down fails at once with that notice, and one the connection fails returns a failed result,
so an outage changes neither the tools nor the instructions of a run, which keeps its cached prefix, and fails no turn.

It needs the `mcp` extra besides the `pydantic-ai` extra, so `exar.pydantic_ai` does not import it.
Every tool declares the effect the host derives its offering and approval from (`exar.pydantic_ai.tools.EFFECT`):
the one `effects` names for it, else what the hints of a `trusted` server say (`exar.mcp.hinted_effect`),
or `execute` when it is not trusted.
The server's tool list is asked for again every `refresh_seconds`, since not every server announces a change.

Examples:
    >>> from fastmcp import FastMCP
    >>> client = McpClient(name="notes", toolset=MCPToolset(FastMCP("notes")), allowed=frozenset({"search"}))
    >>> client.tools is None
    True
"""

import logging
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from typing import Any, Literal, NoReturn, Self, override

import anyio
from mcp import MCPError
from mcp import types as mcp_types
from mcp.types import CONNECTION_CLOSED
from pydantic_ai import ModelRetry, RunContext, ToolReturn
from pydantic_ai.exceptions import ToolFailed
from pydantic_ai.messages import InstructionPart
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, ToolsetTool, WrapperToolset

from .._lazy import EXTRAS
from .._mcp_content import hinted_effect
from .._shared.aio import task_group
from ..text import truncate_line
from ..typing import Effect
from .tools import EFFECT, as_return

try:
    from pydantic_ai.mcp import MCPToolset
except ImportError:
    # Pydantic AI wraps a missing FastMCP client in a plain ImportError.
    EXTRAS.require(__name__, "mcp")
    raise

__all__ = ["McpClient"]

type _Instructions = str | InstructionPart | Sequence[str | InstructionPart] | None

logger = logging.getLogger(__name__)

_MIN_BACKOFF_SECONDS = 1.0
_MAX_BACKOFF_SECONDS = 60.0
_STABLE_SECONDS = _MAX_BACKOFF_SECONDS
"""How long a connection stays up before a loss of it starts the backoff over."""
_MAX_ERROR_CHARS = 200


def _lost_connection(exc: Exception) -> Exception | None:
    """The failure of the connection behind *exc*, `None` for a failed call.

    pydantic-ai reports a call the server refused to the model already, but
    as a retry for a closed connection as well, which no retry can fix.
    """
    if not isinstance(exc, ModelRetry | ToolFailed):
        return exc

    cause = exc.__cause__

    if isinstance(cause, MCPError) and cause.error.code == CONNECTION_CLOSED:
        return cause

    return None


@dataclass(slots=True, eq=False, kw_only=True)
class McpClient[D]:
    """One server, its connection, and what it offers while connected.

    Args:
        name: Name of the server, which prefixes its tools in a run.
        toolset: The connection to the server.
        allowed: The tools offered by their names on the server, or `"*"` for all of them, which only a `trusted` server may have.
        effects: The effects of tools by their names on the server, overriding the hints of the server.
        trusted: Whether the hints and instructions of the server count.
        refresh_seconds: Seconds between asking the server for its tools again.
        caller: What a call connects through instead, one connection each, for a server told who calls.
        unavailable: Words the notice of a server without tools for a run.

    Attributes:
        tools: The offered tools as the server last listed them by name, `None` before it ever connected.
        error: Why the server last failed, `None` while it is connected.
        definitions: The definitions of the offered tools as a run last got them, each declaring its effect.
        instructions: The instructions of the server as a trusted run last got them.
    """

    name: str
    toolset: MCPToolset[D]
    allowed: frozenset[str] | Literal["*"]
    effects: Mapping[str, Effect] = field(default_factory=dict)
    trusted: bool = False
    refresh_seconds: float = 300.0
    caller: MCPToolset[D] | None = None
    unavailable: Callable[[RunContext[D]], str] | None = None
    tools: Mapping[str, mcp_types.Tool] | None = field(default=None, init=False)
    error: str | None = field(default=None, init=False)
    definitions: Mapping[str, ToolDefinition] = field(
        default_factory=dict, init=False, repr=False
    )
    instructions: _Instructions = field(default=None, init=False, repr=False)
    _lost: anyio.Event = field(default_factory=anyio.Event, init=False, repr=False)

    def __post_init__(self) -> None:
        """Checks that the tools are named unless the server is trusted.

        Raises:
            ValueError: If an untrusted server allows all its tools.
        """
        if self.allowed == "*" and not self.trusted:
            raise ValueError(
                f"MCP server {self.name} is not trusted, so it needs the names of its allowed tools"
            )

    @property
    def connected(self) -> bool:
        """Whether the server is reachable with the tools it listed."""
        return self.tools is not None and self.error is None

    def notice(self, ctx: RunContext[D]) -> str:
        """Why the server offers nothing right now, in the words of `unavailable`."""
        if self.unavailable is not None:
            return self.unavailable(ctx)

        return f"The tools of the MCP server {self.name} are unavailable right now."

    def agent_toolset(self) -> AbstractToolset[D]:
        """The server's tools as a run offers them, prefixed by its name."""
        return _McpToolset(self.toolset, self).prefixed(self.name)

    def effect_of(self, tool: mcp_types.Tool, /) -> Effect:
        """The effect of a tool of the server, see the module."""
        if (declared := self.effects.get(tool.name)) is not None:
            return declared

        # Hints are the server's claims, which count only for a trusted one.
        hints = (
            None
            if tool.annotations is None
            else tool.annotations.model_dump(by_alias=True)
        )

        return hinted_effect(hints) if self.trusted else "execute"

    def _offers(self, name: str) -> bool:
        return self.allowed == "*" or name in self.allowed

    def offer(self, tools: Sequence[mcp_types.Tool]) -> None:
        """Offer what the server listed, naming the configured tools it lacks."""
        listed = {tool.name for tool in tools}
        named = {*(() if self.allowed == "*" else self.allowed), *self.effects}

        if missing := sorted(named - listed):
            logger.warning(
                "MCP server %s lists none of the configured tools %s",
                self.name,
                ", ".join(missing),
            )

        self.tools = {tool.name: tool for tool in tools if self._offers(tool.name)}
        self.error = None
        logger.info("MCP server %s connected with %d tools", self.name, len(self.tools))

    def refresh_definitions(self, listed: Mapping[str, ToolDefinition], /) -> None:
        """Keep the definitions of the offered tools among those a run listed, each declaring its effect."""
        offered = self.tools or {}
        self.definitions = {
            name: replace(
                definition,
                metadata={
                    **(definition.metadata or {}),
                    EFFECT: self.effect_of(offered[name]),
                },
            )
            for name, definition in listed.items()
            if name in offered
        }

    def lose(self, exc: Exception) -> None:
        """Fail calls after *exc*, still offering the tools, and have the connection rebuilt."""
        error = truncate_line(f"{type(exc).__name__}: {exc}", _MAX_ERROR_CHARS)

        if error != self.error:
            logger.warning("MCP server %s is unreachable: %s", self.name, error)

        self.error = error
        self._lost.set()

    async def _until_stale(self) -> None:
        """Wait until the connection is lost or the server lists other tools.

        A change is taken up by connecting again, which lists the tools afresh.
        """
        offered = await self.toolset.list_tools()

        while True:
            with anyio.move_on_after(self.refresh_seconds):
                await self._lost.wait()

                return

            if await self.toolset.client.list_tools() != offered:
                logger.info("MCP server %s changed its tools", self.name)

                return

    async def supervise(self) -> NoReturn:
        """Hold the connection open, reconnecting with a growing backoff once lost.

        The backoff starts over only after a connection stayed up for `_STABLE_SECONDS`,
        so a server that accepts and then drops every connection backs off too.
        """
        delay = _MIN_BACKOFF_SECONDS

        while True:
            self._lost = anyio.Event()
            connected: float | None = None

            try:
                async with self.toolset:
                    self.offer(await self.toolset.list_tools())
                    connected = anyio.current_time()
                    await self._until_stale()
            except Exception as exc:  # noqa: BLE001
                self.lose(exc)

            if (
                connected is not None
                and anyio.current_time() - connected >= _STABLE_SECONDS
            ):
                delay = _MIN_BACKOFF_SECONDS

            await anyio.sleep(delay)
            delay = min(2 * delay, _MAX_BACKOFF_SECONDS)

    @asynccontextmanager
    async def supervised(self) -> AsyncGenerator[None]:
        """Supervise the connection in the background, never waiting for it to be up."""
        async with task_group() as group:
            group.start_soon(self.supervise)

            try:
                yield
            finally:
                group.cancel_scope.cancel()


@dataclass
class _McpToolset[D](WrapperToolset[D]):
    """A server's tools in a run, each declaring its effect.

    The connection is the client's own, so entering this toolset enters
    nothing, and a run never waits on a server that is down.
    """

    client: McpClient[D]

    @override
    async def __aenter__(self) -> Self:
        return self

    @override
    async def __aexit__(self, *args: object) -> bool | None:
        return None

    @override
    async def get_instructions(self, ctx: RunContext[D]) -> _Instructions:
        """The instructions of a trusted server as it last sent them, or why a server never offered tools to a run.

        A trusted server's instructions are operator text, appended as a
        change when a later connection brings others, while an untrusted
        server's never reach the model.
        """
        client = self.client

        if client.tools is None or not (client.connected or client.definitions):
            return client.notice(ctx)

        if not client.trusted:
            return None

        if client.connected:
            client.instructions = await self.wrapped.get_instructions(ctx)

        return client.instructions

    @override
    async def get_tools(self, ctx: RunContext[D]) -> dict[str, ToolsetTool[D]]:
        """The offered tools as the server last listed them, each declaring its effect."""
        client = self.client
        offered = client.tools

        if offered is None:
            return {}

        if client.connected:
            try:
                listed = await self.wrapped.get_tools(ctx)
            except Exception as exc:  # noqa: BLE001
                client.lose(exc)
            else:
                client.refresh_definitions(
                    {name: tool.tool_def for name, tool in listed.items()}
                )

        return {
            name: replace(
                client.toolset.tool_for_tool_def(definition, ctx=ctx), toolset=self
            )
            for name, definition in client.definitions.items()
        }

    @override
    async def call_tool(
        self,
        name: str,
        tool_args: dict[str, Any],
        ctx: RunContext[D],
        tool: ToolsetTool[D],
    ) -> ToolReturn[Any]:
        """Call the tool, a failed connection failing the call rather than the run, and its result a `ToolReturn`.

        A server with a `caller` is called on a connection of the call's own.
        While the connection is down, the call fails at once.
        """
        if not self.client.connected:
            raise ToolFailed(self.client.notice(ctx))

        try:
            if (caller := self.client.caller) is None:
                return as_return(
                    await self.wrapped.call_tool(name, tool_args, ctx, tool)
                )

            connection = await caller.for_run(ctx)

            async with connection:
                return as_return(await connection.call_tool(name, tool_args, ctx, tool))

        except Exception as exc:
            if (lost := _lost_connection(exc)) is None:
                raise

            self.client.lose(lost)
            raise ToolFailed(
                f"The MCP server {self.client.name} could not be reached, the call did not complete."
            ) from exc
