"""Serves a pydantic-ai toolset over MCP, the tools of an agent called the way a run calls them.

`mcp_tools` builds the tools of each MCP request from the toolset and the run context of its caller, and `exar.mcp.server` serves them.
The toolset is one for all callers or built for the deps of each request, so no state is shared between callers.
A call goes through `call_tool`, so the `prepare` hook, the schema, the validator, the gate, and the timeout of each tool apply as in a run.
A call the gate asks about asks the person at the client over the round trip of `exar.mcp.Confirmations`, which describes it,
and the retry they confirm runs the call approved.
It needs the `mcp` extra besides the `pydantic-ai` extra, so `exar.pydantic_ai` does not import it.

Examples:
    >>> from exar.mcp import Confirmations, server
    >>> from exar.policy import allow_all
    >>> from exar.pydantic_ai.tools import run_context, toolset
    >>> from exar.tools import effect
    >>> from exar.typing import RunConfig
    >>> @effect("read")
    ... async def add(a: int, b: int) -> int:
    ...     return a + b
    >>> async def caller(token):
    ...     return run_context(None)
    >>> factory = mcp_tools(
    ...     toolset([add]), caller, confirmations=Confirmations(key=b"shared"), config=lambda _: RunConfig(policy=allow_all)
    ... )
    >>> mcp = server(factory, name="calculator", policy=allow_all)
"""

from collections.abc import Awaitable, Callable, Mapping

from fastmcp.server.auth import AccessToken
from pydantic import ValidationError
from pydantic_ai import ApprovalRequired, ModelRetry, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.toolsets import AbstractToolset

from exar.errors import Refused, Retry
from exar.mcp import Confirmations, ToolFactory, confirmed
from exar.typing import RunConfig, ToolResult, ToolSpec

from .tools import EffectGate, call_tool, offered_tools, tool_effect

__all__ = ["mcp_tools"]


def mcp_tools[D](
    toolset: AbstractToolset[D] | Callable[[RunContext[D]], AbstractToolset[D]],
    context: Callable[[AccessToken | None], Awaitable[RunContext[D]]],
    /,
    *,
    confirmations: Confirmations,
    config: Callable[[D], RunConfig],
    capability: AbstractCapability[D] | None = None,
) -> ToolFactory:
    """The tools of a toolset for each MCP request, for `exar.mcp.server`.

    The tools of a request are those the toolset and the capability offer to the context of its caller,
    in the order of the toolset, each announced with its effect.
    The policy of the config of the caller decides on the tools, both when they are listed and when they are called,
    so a host never serves tools without one.

    Args:
        toolset: The toolset, or a factory that builds it for the context of each request, so callers share no state.
        context: Resolves the run context of the caller from its access token, `None` without authentication,
            see `exar.pydantic_ai.tools.run_context`, whose deps and usage limits every call stands in for.
        confirmations: Asks the person at the client about a call the gate asks about.
            It describes the call from the metadata the gate asked with, and the retry they confirm carries what `Confirmations.carry` makes of it.
        config: The exar run each call runs in, see `call_tool`, by the deps of the caller, and whose policy the default gate applies.
        capability: The hooks that gate and repair the calls, an `exar.pydantic_ai.tools.EffectGate` of the policy of the config by default,
            which may also withhold tools, such as by their metadata, neither listed nor callable.
            A gate that decides by the policy of the current run (`EffectGate()`) fails when the tools are listed, as no run is going on then.
    """
    served = capability or EffectGate[D](lambda ctx: config(ctx.deps).policy)

    def tool_call(
        tools: AbstractToolset[D], name: str, ctx: RunContext[D]
    ) -> Callable[..., Awaitable[object]]:
        async def call(**arguments: object) -> object:
            async def attempt(
                *, approved: bool = False, metadata: Mapping[str, object] | None = None
            ) -> ToolResult:
                try:
                    return await call_tool(
                        tools,
                        name,
                        arguments,
                        ctx,
                        capability=served,
                        approved=approved,
                        metadata=metadata,
                        config=config(ctx.deps),
                    )
                except ModelRetry as error:
                    raise Retry(error.message) from error
                except (Refused, ValidationError) as error:
                    raise Retry(str(error)) from error

            try:
                return await attempt()
            except ApprovalRequired as required:
                question = await confirmations.describe(
                    name, arguments, required.metadata
                )
                carried = confirmations.carry(required.metadata)

                return await confirmed(
                    confirmations,
                    name,
                    arguments,
                    question,
                    lambda: attempt(approved=True, metadata=carried),
                )

        return call

    async def tools(token: AccessToken | None) -> list[ToolSpec]:
        ctx = await context(token)
        built = toolset if isinstance(toolset, AbstractToolset) else toolset(ctx)

        return [
            ToolSpec(
                name=tool_def.name,
                description=tool_def.description or "",
                schema=tool_def.parameters_json_schema,
                effect=tool_effect(tool_def.metadata),
                call=tool_call(built, tool_def.name, ctx),
            )
            for tool_def in await offered_tools(built, ctx, served)
        ]

    return tools
