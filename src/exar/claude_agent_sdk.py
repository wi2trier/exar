"""Claude Agent SDK sessions as exar agents, with exar tools and policies that every tool call passes.

`ClaudeAgent` runs a task as a Claude Code session of options it builds itself, with text or structured output,
`tools` serves exar tools as an in-process MCP server, which `ClaudeAgent` does for its `servers` with their effects,
and `policy_hook` maps the policy of the run to a `PreToolUse` hook of the SDK that every tool call passes,
asking the approver of the run (`exar.agents.approval`) about the calls the policy asks about.
The SDK emits no OpenTelemetry spans of its own here, so `ClaudeAgent` records each session as one `chat` span
with the usage and cost the SDK reports, and counts them toward the usage and the limits of the run (`exar.agents.spend`).
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal, cast

from claude_agent_sdk import (
    AgentDefinition,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    HookMatcher,
    McpSdkServerConfig,
    ResultMessage,
    SandboxSettings,
    SdkMcpTool,
    create_sdk_mcp_server,
)
from claude_agent_sdk.types import (
    HookCallback,
    HookContext,
    HookInput,
    HookJSONOutput,
    McpHttpServerConfig,
    McpSSEServerConfig,
    McpStdioServerConfig,
)
from pydantic import TypeAdapter

from ._mcp_content import annotations, tool_content
from ._tooling import as_result, tool_action
from .agents import approval, policy_decision, spend
from .errors import AgentError, Refused
from .helpers import effect_of, get_name
from .otel import handler
from .policy import authorize
from .schema import derive
from .tools import to_spec
from .typing import Effect, Tool, Usage

__all__ = [
    "ClaudeAgent",
    "HttpServer",
    "McpServer",
    "Sandbox",
    "SseServer",
    "StdioServer",
    "Subagent",
    "policy_hook",
    "tools",
]


def _tool(tool: Tool, /) -> SdkMcpTool[Any]:
    served = to_spec(tool)

    # The SDK answers an exception, such as `exar.errors.Retry`, with an error result the model can react to.
    async def handler(args: dict[str, Any], /) -> dict[str, Any]:
        result = as_result(await served(**args))
        content = [
            block.model_dump(mode="json", by_alias=True, exclude_none=True)
            for block in tool_content(result)
        ]

        return {"content": content}

    return SdkMcpTool(
        name=served.name,
        description=served.description,
        input_schema=dict(served.schema),
        handler=handler,
        annotations=annotations(served.effect),
    )


def tools(funcs: Iterable[Tool], /, *, name: str) -> McpSdkServerConfig:
    """Serves exar tools as an in-process MCP server for `ClaudeAgentOptions.mcp_servers`, each as its `exar.tools.to_spec`.

    The annotations come from the effect, a result is answered with its text and images (`exar.mcp.tool_content`),
    and `exar.errors.Retry`, such as for invalid arguments, with an error result the model can react to.
    Claude calls the tools as `mcp__<name>__<function name>`.

    Args:
        funcs: The tools.
        name: Name of the server, the key in `mcp_servers`.
    """
    return create_sdk_mcp_server(name, tools=[_tool(func) for func in funcs])


def policy_hook(effects: Mapping[str, Effect] | None = None, /) -> HookCallback:
    """Maps the decisions of the policy of the current run to a `PreToolUse` hook of the SDK.

    Claude Code runs the hook before every tool call of the session and its subagents, also those of the read-only built-in tools,
    which it never passes to the permission callback (`can_use_tool`), and the decision of the hook replaces the permission prompt.
    A decision to ask goes to the approver of the run with the arguments as details,
    a refusal becomes a reason for the model, see `exar.policy.authorize`.

    Args:
        effects: Effects by tool name as Claude reports it,
            calls of unlisted tools are assumed to change the environment.
    """
    known = effects or {}

    async def decide_call(
        input: HookInput, tool_use_id: str | None, context: HookContext, /
    ) -> HookJSONOutput:
        if input["hook_event_name"] != "PreToolUse":
            return {}

        name = input["tool_name"]
        action = tool_action(name, known.get(name, "execute"), input["tool_input"])

        try:
            await authorize(policy_decision(action), action, approval)
        except Refused as error:
            return _verdict("deny", str(error))

        return _verdict("allow", "The policy allowed the call")

    return decide_call


def _verdict(decision: Literal["allow", "deny"], reason: str, /) -> HookJSONOutput:
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": decision,
            "permissionDecisionReason": reason,
        }
    }


@dataclass(slots=True, frozen=True, kw_only=True)
class StdioServer:
    """An external MCP server that Claude Code starts as a subprocess.

    Args:
        command: The executable.
        args: Its arguments.
        env: Variables it gets besides the environment of the session.
    """

    command: str
    args: Sequence[str] = ()
    env: Mapping[str, str] = field(default_factory=dict)

    def config(self) -> McpStdioServerConfig:
        """The SDK configuration of the server."""
        return {
            "type": "stdio",
            "command": self.command,
            "args": list(self.args),
            "env": dict(self.env),
        }


@dataclass(slots=True, frozen=True, kw_only=True)
class HttpServer:
    """An external MCP server that Claude Code reaches over streamable HTTP.

    Args:
        url: Its URL.
        headers: Headers of every request, such as for authentication.
    """

    url: str
    headers: Mapping[str, str] = field(default_factory=dict)

    def config(self) -> McpHttpServerConfig:
        """The SDK configuration of the server."""
        return {"type": "http", "url": self.url, "headers": dict(self.headers)}


@dataclass(slots=True, frozen=True, kw_only=True)
class SseServer:
    """An external MCP server that Claude Code reaches over server-sent events.

    Args:
        url: Its URL.
        headers: Headers of every request, such as for authentication.
    """

    url: str
    headers: Mapping[str, str] = field(default_factory=dict)

    def config(self) -> McpSSEServerConfig:
        """The SDK configuration of the server."""
        return {"type": "sse", "url": self.url, "headers": dict(self.headers)}


type McpServer = StdioServer | HttpServer | SseServer


@dataclass(slots=True, frozen=True, kw_only=True)
class Sandbox:
    """Isolates the Bash commands of a session, which then still pass the policy of the run.

    Every command is sandboxed, the sandbox must start, and what is not allowed is denied:
    hosts beyond `allowed_domains`, reads beyond `read` and the working directory, and writes beyond `write` and the working directory.
    The SDK settings that approve commands or loosen the sandbox, such as `autoAllowBashIfSandboxed`,
    excluded commands, unsandboxed retries, weaker isolation, unix sockets, credentials, or a custom ripgrep, are not available.

    Args:
        allowed_domains: Hosts the commands may reach, none by default.
        read: Paths the commands may read besides the working directory, such as the system paths the commands run from.
        write: Paths the commands may write besides the working directory.
    """

    allowed_domains: Sequence[str] = ()
    read: Sequence[str] = ()
    write: Sequence[str] = ()

    def settings(self, cwd: Path, /) -> SandboxSettings:
        """The SDK settings of the sandbox for a session in *cwd*."""
        return {
            "enabled": True,
            "failIfUnavailable": True,
            "autoAllowBashIfSandboxed": False,
            "allowUnsandboxedCommands": False,
            "network": {
                "allowedDomains": list(self.allowed_domains),
                "strictAllowlist": True,
            },
            "filesystem": {
                "denyRead": ["/"],
                "allowRead": [str(cwd), *self.read],
                "allowWrite": list(self.write),
            },
        }


@dataclass(slots=True, frozen=True, kw_only=True)
class Subagent:
    """A subagent the session may delegate to, which runs under the policy of the run like the session.

    The SDK fields that approve tool calls or load more, such as the permission mode, skills, memory,
    or MCP servers, are not available.

    Args:
        description: When the session should delegate to it.
        prompt: System prompt of the subagent.
        tools: Built-in tools available to the subagent, none for an empty sequence.
        model: Model alias or ID of the subagent, the one of the session by default.
        max_turns: Maximum number of turns of the subagent.
    """

    description: str
    prompt: str
    tools: Sequence[str]
    model: str | None = None
    max_turns: int | None = None

    def definition(self) -> AgentDefinition:
        """The SDK definition of the subagent."""
        return AgentDefinition(
            description=self.description,
            prompt=self.prompt,
            tools=list(self.tools),
            model=self.model,
            maxTurns=self.max_turns,
        )


@dataclass(slots=True, frozen=True, kw_only=True)
class ClaudeAgent[O = str]:
    """Runs a prompt as a Claude Code session, whose result is the output.

    The agent builds the options of the SDK itself, so every tool call of the session reaches the policy of the run:
    the permission mode is `default`, no tool is allowed beforehand, and no settings, skills, plugins,
    or extra CLI arguments are loaded, which could approve calls before the hook.
    The only hook is `policy_hook`, which Claude Code runs for every tool call, also of the subagents and the read-only built-in tools,
    and which applies the policy by the effects the exar tools of `servers` declare and those of `effects`.
    A hook that fails blocks the call.
    The output is the text of the result by default, and any other `output` asks the session
    for structured output of its JSON Schema (`ClaudeAgentOptions.output_format`) and validates it.
    The session is recorded as one `chat` span with the usage and cost the SDK reports for all its model calls.

    The SDK hands the whole environment of the process to the `claude` CLI and its commands, and options can only add variables,
    so a host runs the sessions in a process whose environment holds nothing but what they may see.

    Args:
        name: Name of the agent in traces.
        output: Validates the output, the text of the result by default.
        model: Model of the session, the default of Claude Code by default.
        system_prompt: System prompt of the session.
        cwd: Working directory of the session, the one of the process by default.
        max_turns: Maximum number of turns of the session.
        hook_timeout: Seconds allowed for a policy decision, including human approval.
            Set this longer than the approver's wait, which defaults to 600 seconds in A2A.
        tools: Names of the built-in tools of Claude Code that are available, none for an empty sequence.
        sandbox: Isolates the Bash commands of the session.
        subagents: Subagents of the session by name.
        servers: exar tools by the name of the in-process MCP server that serves them (`tools`).
        mcp_servers: External MCP servers by name, only these and `servers` are loaded.
            Their tools are assumed to change the environment unless `effects` declares them.
        effects: Effects by tool name as Claude reports it for the policy, for the other tools, such as those of Claude Code,
            calls of tools without an effect are assumed to change the environment.
        effect: What a session may change, which policies check when a workflow invokes it.
    """

    name: str
    output: TypeAdapter[O] | None = None
    model: str | None = None
    system_prompt: str | None = None
    cwd: Path | None = None
    max_turns: int | None = None
    hook_timeout: float = 660
    tools: Sequence[str]
    sandbox: Sandbox | None = None
    subagents: Mapping[str, Subagent] = field(default_factory=dict)
    servers: Mapping[str, Sequence[Tool]] = field(default_factory=dict)
    mcp_servers: Mapping[str, McpServer] = field(default_factory=dict)
    effects: Mapping[str, Effect] = field(default_factory=dict)
    effect: Effect = "execute"

    _options: ClaudeAgentOptions = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Derives the options of the sessions once.

        Raises:
            ValueError: If a server of `servers` and one of `mcp_servers` have the same name.
        """
        if overlap := self.servers.keys() & self.mcp_servers.keys():
            raise ValueError(f"MCP servers served twice: {sorted(overlap)}")

        effects: dict[str, Effect] = {
            f"mcp__{server}__{get_name(tool)}": effect_of(tool)
            for server, funcs in self.servers.items()
            for tool in funcs
        }
        served = {
            server: tools(funcs, name=server) for server, funcs in self.servers.items()
        }

        derive(
            self,
            _options=ClaudeAgentOptions(
                tools=list(self.tools),
                system_prompt=self.system_prompt,
                mcp_servers={
                    **{
                        name: server.config()
                        for name, server in self.mcp_servers.items()
                    },
                    **served,
                },
                strict_mcp_config=True,
                permission_mode="default",
                max_turns=self.max_turns,
                model=self.model,
                cwd=self.cwd,
                hooks={
                    "PreToolUse": [
                        HookMatcher(
                            hooks=[policy_hook({**effects, **self.effects})],
                            timeout=self.hook_timeout,
                            on_failure="block",
                        )
                    ]
                },
                agents={
                    name: subagent.definition()
                    for name, subagent in self.subagents.items()
                }
                or None,
                setting_sources=[],
                sandbox=None
                if self.sandbox is None
                else self.sandbox.settings((self.cwd or Path.cwd()).resolve()),
                output_format=None
                if self.output is None
                else {"type": "json_schema", "schema": self.output.json_schema()},
            ),
        )

    def session_options(self) -> ClaudeAgentOptions:
        """The options of a session, with the policy hook of the effects of every tool."""
        return self._options

    async def __call__(self, task: str, /) -> O:
        result: ResultMessage | None = None
        options = self.session_options()

        with handler().inference("anthropic", request_model=options.model) as chat:
            async with ClaudeSDKClient(options) as client:
                await client.query(task)

                async for message in client.receive_response():
                    if isinstance(message, ResultMessage):
                        result = message

            if result is not None:
                tokens = result.usage or {}
                cached = _count(tokens, "cache_read_input_tokens")
                written = _count(tokens, "cache_creation_input_tokens")
                cost = result.total_cost_usd
                usage = Usage(
                    input_tokens=_count(tokens, "input_tokens") + cached + written,
                    output_tokens=_count(tokens, "output_tokens"),
                    cache_read_input_tokens=cached,
                    cache_write_input_tokens=written,
                    requests=1,
                    cost=None if cost is None else Decimal(str(cost)),
                )
                chat.input_tokens = usage.input_tokens
                chat.output_tokens = usage.output_tokens
                chat.cache_read_input_tokens = cached
                chat.cache_write_input_tokens = written

                if cost is not None:
                    chat.attributes["operation.cost"] = cost

                spend(usage)

        if result is None:
            raise AgentError("Claude ended without a result")

        if result.is_error:
            raise AgentError(
                f"Claude ended with {result.subtype}: {result.errors or result.result}"
            )

        if self.output is None:
            return cast(O, result.result or "")

        return self.output.validate_python(result.structured_output)


def _count(usage: Mapping[str, Any], key: str, /) -> int:
    value = usage.get(key, 0)

    return int(value) if isinstance(value, int | float) else 0
