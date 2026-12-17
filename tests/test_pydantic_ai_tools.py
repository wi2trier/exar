import inspect
from collections.abc import Mapping
from dataclasses import dataclass

import pytest
from fastmcp import Client
from fastmcp.client.elicitation import ElicitRequestParams
from fastmcp.exceptions import ToolError
from fastmcp.server.auth import AccessToken
from pydantic import ValidationError
from pydantic_ai import (
    ApprovalRequired,
    BinaryContent,
    ModelRetry,
    RunContext,
    ToolReturn,
)
from pydantic_ai.capabilities import CombinedCapability, PrepareTools
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import FunctionToolset

from exar.errors import Refused, Retry
from exar.mcp import Confirmations, server
from exar.policy import Effect, allow_all
from exar.pydantic_ai import toolset
from exar.pydantic_ai.serve import mcp_tools
from exar.pydantic_ai.tools import (
    EFFECT,
    EffectGate,
    ToolOptions,
    as_return,
    call_tool,
    from_return,
    run_context,
)
from exar.tools import ToolConfig, effect
from exar.typing import Action, Decision, File, RunConfig, ToolResult


@effect("read")
async def look(name: str) -> ToolResult[dict[str, str]]:
    """Looks at a file."""
    return ToolResult(
        data={"name": name},
        text="seen",
        files=(File(name=name, media_type="image/png", data=b"\x89PNG"),),
    )


@effect("write")
async def save(text: str) -> str:
    """Saves a note."""
    return text


async def refuse_empty(ctx: RunContext[None], text: str) -> None:
    if not text:
        raise Retry("Pass some text.")


def test_results_convert_between_exar_and_pydantic_ai() -> None:
    rich = ToolResult(
        data={"a": 1},
        text="one",
        files=(File(name="a", media_type="image/png", data=b"png"),),
    )
    returned = as_return(rich)

    assert returned.metadata == {"a": 1}
    assert returned.return_value == [
        "one",
        BinaryContent(b"png", media_type="image/png", identifier="a"),
    ]
    assert from_return(returned) == rich
    assert as_return("x") == ToolReturn("x")
    assert from_return(ToolReturn("x")).data == "x"


async def test_toolset_takes_the_options_of_tools() -> None:
    def hide(ctx: RunContext[None], tool_def: ToolDefinition) -> ToolDefinition | None:
        return None

    tools = toolset(
        [
            look,
            ToolOptions(
                save,
                args_validator=refuse_empty,
                prepare=hide,
                metadata={"gateway": True},
                timeout=5,
                max_retries=2,
            ),
        ],
        metadata={"host": "x"},
        tool_metadata=lambda name: {"source": name},
        timeout=30,
    )
    made = tools.tools["save"]

    assert made.metadata == {
        "host": "x",
        "gateway": True,
        "source": "save",
        EFFECT: "write",
    }
    assert tools.tools["look"].metadata == {
        "host": "x",
        "source": "look",
        EFFECT: "read",
    }
    assert (made.timeout, made.max_retries, made.prepare) == (5, 2, hide)
    assert tools.timeout == 30
    assert tools.tools["look"].function_schema.return_schema is not None

    with pytest.raises(ModelRetry, match="Pass some text"):
        assert made.args_validator is not None
        outcome = made.args_validator(run_context(None), "")
        assert inspect.isawaitable(outcome)
        await outcome


def test_toolset_takes_a_configured_tool() -> None:
    @dataclass(slots=True, frozen=True, kw_only=True)
    class Echo(ToolConfig[str]):
        async def run(self, text: str) -> str:
            """Echoes."""
            return text

    tools = toolset([Echo(name="say", description="Repeats it.").tool()])

    assert tools.tools["say"].description == "Repeats it."


async def test_call_tool_gates_validates_and_returns_a_result() -> None:
    tools = toolset([look, save])
    config = RunConfig(policy=Effect(write="ask", read="allow"))

    with pytest.raises(RuntimeError, match="outside a run"):
        await call_tool(
            tools,
            "save",
            {"text": "hi"},
            run_context(None),
            capability=EffectGate[None](lambda _: allow_all),
        )

    seen = await call_tool(
        tools, "look", {"name": "a"}, run_context(None), config=config
    )

    assert (seen.text, seen.data, [file.name for file in seen.files]) == (
        "seen",
        {"name": "a"},
        ["a"],
    )

    with pytest.raises(ApprovalRequired):
        await call_tool(tools, "save", {"text": "hi"}, run_context(None), config=config)

    saved = await call_tool(
        tools, "save", {"text": "hi"}, run_context(None), config=config, approved=True
    )

    assert saved.text == "hi"

    with pytest.raises(ValidationError):
        await call_tool(tools, "look", {"name": 1}, run_context(None), config=config)

    with pytest.raises(KeyError):
        await call_tool(
            tools,
            "save",
            {"text": "hi"},
            run_context(None),
            config=RunConfig(policy=Effect(write="deny")),
        )


async def test_call_tool_refuses_what_the_gate_denies_by_its_arguments() -> None:
    def policy(action: Action) -> Decision:
        details = action.details

        return (
            "deny"
            if isinstance(details, Mapping) and details.get("text") == "bad"
            else "allow"
        )

    decisions: list[Decision] = []

    async def attempt(text: str) -> ToolResult:
        return await call_tool(
            toolset([save]),
            "save",
            {"text": text},
            run_context(None),
            config=RunConfig(policy=policy),
            on_decision=lambda ctx, action, decision: decisions.append(decision),
        )

    assert (await attempt("ok")).text == "ok"

    with pytest.raises(Refused, match="denied"):
        await attempt("bad")

    assert decisions == ["allow", "deny"]


async def test_call_tool_runs_in_the_exar_run_of_its_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "SPAN_ONLY"
    )
    seen = await call_tool(
        toolset([look]),
        "look",
        {"name": "a"},
        run_context(None),
        config=RunConfig(policy=allow_all),
    )

    assert seen.text == "seen" and seen.files[0].data == b"\x89PNG"

    with pytest.raises(KeyError):
        await call_tool(
            toolset([save]),
            "save",
            {"text": "no"},
            run_context(None),
            config=RunConfig(policy=Effect(write="deny")),
            capability=EffectGate[None](lambda _: allow_all),
            approved=True,
        )


async def test_toolset_is_served_over_mcp_with_confirmations() -> None:
    callers: list[AccessToken | None] = []
    asked: list[str] = []

    async def deps(token: AccessToken | None) -> RunContext[None]:
        callers.append(token)

        return run_context(None)

    async def answer(
        message: str, _type: object, _params: ElicitRequestParams, _ctx: object
    ) -> bool:
        asked.append(message)

        return True

    decisions: list[tuple[str, Decision, bool]] = []

    def observe(ctx: RunContext[None], action: Action, decision: Decision) -> None:
        decisions.append((action.name, decision, ctx.tool_call_approved))

    mcp = server(
        mcp_tools(
            toolset([look, save]),
            deps,
            confirmations=Confirmations(key=b"test"),
            config=lambda _: RunConfig(policy=Effect(write="ask", execute="deny")),
            on_decision=observe,
        ),
        name="notes",
        policy=allow_all,
    )

    async with Client(mcp, elicitation_handler=answer) as client:
        names = {tool.name for tool in await client.list_tools()}
        seen = await client.call_tool("look", {"name": "a"})
        saved = await client.call_tool("save", {"text": "hi"})

    assert names == {"look", "save"}
    assert decisions == [
        ("look", "allow", False),
        ("save", "ask", False),
        # The client resubmits the call with its answer before the approved retry.
        ("save", "ask", False),
        ("save", "ask", True),
    ]
    assert seen.structured_content == {"name": "a"}
    assert saved.structured_content == {"result": "hi"}
    assert asked == ['Allow save with {"text":"hi"}?']
    assert callers


async def test_toolset_is_served_over_mcp_by_the_policy_of_its_config() -> None:
    async def deps(token: AccessToken | None) -> RunContext[None]:
        return run_context(None)

    mcp = server(
        mcp_tools(
            toolset([look, save]),
            deps,
            confirmations=Confirmations(key=b"test"),
            config=lambda _: RunConfig(policy=Effect(write="deny")),
            capability=EffectGate(lambda _: allow_all),
        ),
        name="notes",
        policy=allow_all,
    )

    async with Client(mcp) as client:
        names = {tool.name for tool in await client.list_tools()}
        seen = await client.call_tool("look", {"name": "a"})

    assert names == {"look"}
    assert seen.structured_content == {"name": "a"}


async def test_toolset_factory_and_hidden_tools_are_served_per_caller() -> None:
    async def deps(token: AccessToken | None) -> RunContext[str]:
        return run_context("ada")

    def built(ctx: RunContext[str]) -> FunctionToolset[str]:
        return toolset([look, ToolOptions(save, metadata={"internal": True})])

    mcp = server(
        mcp_tools(
            built,
            deps,
            confirmations=Confirmations(key=b"test"),
            config=lambda _: RunConfig(policy=allow_all),
            capability=CombinedCapability(
                [
                    EffectGate[str](lambda _: allow_all),
                    PrepareTools[str](
                        lambda _, tool_defs: [
                            tool_def
                            for tool_def in tool_defs
                            if not (tool_def.metadata or {}).get("internal")
                        ]
                    ),
                ]
            ),
        ),
        name="notes",
        policy=allow_all,
    )

    async with Client(mcp) as client:
        names = {tool.name for tool in await client.list_tools()}

        with pytest.raises(ToolError):
            await client.call_tool("save", {"text": "hi"})

    assert names == {"look"}
