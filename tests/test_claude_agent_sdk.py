from pathlib import Path
from typing import Any

import pytest
from claude_agent_sdk import HookContext, HookInput
from claude_agent_sdk.types import HookJSONOutput
from mcp import Client
from mcp.types import ImageContent, TextContent
from pydantic import TypeAdapter, ValidationError

from exar import policy
from exar.agents import run
from exar.claude_agent_sdk import (
    ClaudeAgent,
    McpServer,
    Sandbox,
    Subagent,
    policy_hook,
    tools,
)
from exar.errors import Retry
from exar.tools import effect
from exar.typing import Action, Effect, File, RunConfig, ToolResult


async def search(query: str, limit: int = 10) -> str:
    """Searches the notes."""
    if not query:
        raise Retry("Pass a non-empty query.")

    return f"{limit} hits for {query}"


@effect("write")
async def save(text: str) -> str:
    """Saves a note."""
    return text


@effect("read")
async def look(name: str) -> object:
    """Looks at a file."""
    return ToolResult(
        data={"name": name},
        text="seen",
        files=(File(name="a", media_type="image/png", data=b"png"),),
    )


CONTEXT = HookContext(signal=None)


def pre_tool_use(name: str, tool_input: dict[str, Any] | None = None, /) -> HookInput:
    return {
        "hook_event_name": "PreToolUse",
        "session_id": "s",
        "transcript_path": "",
        "cwd": ".",
        "tool_name": name,
        "tool_input": tool_input or {},
        "tool_use_id": "u",
        "agent_id": "sub",
        "agent_type": "helper",
    }


def verdict(output: HookJSONOutput, /) -> str:
    specific = output.get("hookSpecificOutput")
    assert specific is not None and specific["hookEventName"] == "PreToolUse"

    return specific.get("permissionDecision", "")


def text(content: object) -> str:
    assert isinstance(content, TextContent)

    return content.text


async def test_tools_serve_schema_and_retry() -> None:
    async with Client(tools([search, save, look], name="notes")["instance"]) as client:
        listed = {tool.name: tool for tool in (await client.list_tools()).tools}
        result = await client.call_tool("search", {"query": "cbr", "limit": 3})
        retry = await client.call_tool("search", {"query": ""})
        seen = await client.call_tool("look", {"name": "a"})

    assert listed["search"].description == "Searches the notes."
    assert listed["search"].input_schema["required"] == ["query"]
    assert listed["save"].annotations is not None
    assert listed["save"].annotations.destructive_hint is True
    assert text(result.content[0]) == "3 hits for cbr"
    assert retry.is_error
    assert text(retry.content[0]) == "Pass a non-empty query."
    assert [type(block) for block in seen.content] == [TextContent, ImageContent]


async def test_claude_agent_serves_its_tools_with_their_effects() -> None:
    agent = ClaudeAgent(name="claude", tools=[], servers={"notes": [search, save]})
    options = agent.session_options()

    assert isinstance(options.mcp_servers, dict) and set(options.mcp_servers) == {
        "notes"
    }
    assert options.can_use_tool is None
    assert options.output_format is None

    assert ClaudeAgent(
        name="claude", tools=[], output=TypeAdapter(list[int])
    ).session_options().output_format == {
        "type": "json_schema",
        "schema": {"type": "array", "items": {"type": "integer"}},
    }

    assert options.hooks is not None
    decide = options.hooks["PreToolUse"][0].hooks[0]

    async def decisions(task: object, /) -> list[str]:
        return [
            verdict(await decide(pre_tool_use(f"mcp__notes__{name}"), None, CONTEXT))
            for name in ("search", "save")
        ]

    trace = await run(
        decisions, None, RunConfig(policy=policy.Effect(write="deny", execute="allow"))
    )

    assert trace.output == ["allow", "deny"]


def test_claude_agent_options_never_approve_before_the_policy() -> None:
    agent = ClaudeAgent(
        name="claude",
        model="sonnet",
        tools=["Bash", "Read"],
        cwd=Path("/work"),
        sandbox=Sandbox(allowed_domains=["example.com"], read=["/usr"]),
        subagents={
            "helper": Subagent(description="Helps", prompt="Help", tools=["Read"])
        },
        mcp_servers={"git": {"command": "git-mcp"}},
    )
    options = agent.session_options()

    assert options.permission_mode == "default"
    assert options.setting_sources == []
    assert options.strict_mcp_config
    assert not options.allowed_tools
    assert options.settings is None
    assert not options.extra_args
    assert options.skills is None
    assert options.hooks is not None
    assert [len(matcher.hooks) for matcher in options.hooks["PreToolUse"]] == [1]
    assert options.hooks["PreToolUse"][0].on_failure == "block"
    assert options.hooks["PreToolUse"][0].timeout == 660
    assert options.tools == ["Bash", "Read"]
    assert options.sandbox is not None
    assert options.sandbox.get("autoAllowBashIfSandboxed") is False
    assert options.sandbox.get("allowUnsandboxedCommands") is False
    assert options.sandbox.get("network", {}).get("allowedDomains") == ["example.com"]
    assert options.sandbox.get("filesystem", {}) == {
        "denyRead": ["/"],
        "allowRead": ["/work", "/usr"],
        "allowWrite": [],
    }
    assert options.agents is not None
    assert options.agents["helper"].permissionMode is None
    assert options.agents["helper"].skills is None
    assert options.agents["helper"].memory is None
    assert options.agents["helper"].mcpServers is None
    assert isinstance(options.mcp_servers, dict) and set(options.mcp_servers) == {"git"}

    with pytest.raises(ValueError, match="served twice"):
        ClaudeAgent(
            name="claude",
            tools=[],
            servers={"git": [search]},
            mcp_servers={"git": {"command": "git-mcp"}},
        )


def test_external_servers_use_validated_sdk_configurations() -> None:
    servers: dict[str, McpServer] = {
        "git": {"type": "stdio", "command": "git-mcp", "args": ["-v"], "env": {}},
        "a": {"type": "http", "url": "https://a.example", "headers": {"x": "1"}},
        "b": {"type": "sse", "url": "https://b.example"},
    }
    options = ClaudeAgent(
        name="claude", tools=[], mcp_servers=servers
    ).session_options()

    assert options.mcp_servers == servers
    assert options.mcp_servers is not servers


@pytest.mark.parametrize(
    "server",
    [
        {"type": "sdk", "name": "local", "instance": None},
        {"type": "http", "url": "https://a.example", "command": "other"},
        {"type": "stdio", "command": "git-mcp", "args": [1]},
        {"type": "sse"},
    ],
)
def test_invalid_external_server_is_rejected(server: McpServer) -> None:
    with pytest.raises(ValidationError):
        ClaudeAgent(name="claude", tools=[], mcp_servers={"test": server})


async def test_policy_hook_maps_the_policy_of_the_run() -> None:
    asked: list[Action] = []

    async def approve(action: Action, /) -> bool:
        asked.append(action)

        return action.name == "save"

    effects: dict[str, Effect] = {"Read": "read", "save": "write", "drop": "write"}
    decide = policy_hook(effects)

    async def decisions(task: object, /) -> list[str]:
        return [
            verdict(await decide(pre_tool_use(name, {"table": "notes"}), None, CONTEXT))
            for name in ("Read", "save", "Bash", "drop")
        ]

    trace = await run(
        decisions,
        None,
        RunConfig(policy=policy.Effect(write="ask", execute="deny"), approve=approve),
    )

    assert trace.output == ["allow", "allow", "deny", "deny"]
    assert [(a.name, a.details) for a in asked] == [
        ("save", {"table": "notes"}),
        ("drop", {"table": "notes"}),
    ]
