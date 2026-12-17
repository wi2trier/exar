"""exar tools as a pydantic-ai toolset with their effects as tool metadata, a gate that applies a policy to them,
the declared effects of tools built elsewhere, and calling a tool of a toolset the way a run does."""

import functools
import inspect
from collections.abc import Awaitable, Callable, Iterable, Mapping
from copy import replace
from dataclasses import dataclass, field
from types import GenericAlias
from typing import get_args, get_origin, override

from pydantic import TypeAdapter
from pydantic_ai import (
    ApprovalRequired,
    BinaryContent,
    FunctionToolset,
    ModelRetry,
    RunContext,
    ToolCallPart,
    ToolDenied,
    ToolReturn,
)
from pydantic_ai import Tool as PydanticAITool
from pydantic_ai.capabilities import (
    AbstractCapability,
    CapabilityOrdering,
    CombinedCapability,
    ValidatedToolArgs,
)
from pydantic_ai.exceptions import SkipToolExecution
from pydantic_ai.models.test import TestModel
from pydantic_ai.tool_manager import ToolManager
from pydantic_ai.tools import ArgsValidatorFunc, ToolDefinition, ToolPrepareFunc
from pydantic_ai.toolsets import AbstractToolset
from pydantic_ai.usage import RunUsage, UsageLimits

from exar._shared.docstrings import with_signature
from exar._tooling import as_result, tool_action, translate_retry
from exar.agents import policy_decision, session
from exar.errors import Refused
from exar.helpers import effect_of, get_name
from exar.text import as_text
from exar.typing import (
    Action,
    Decision,
    Effect,
    File,
    JsonEntry,
    Policy,
    RunConfig,
    Tool,
    ToolResult,
    ToolSpec,
)

__all__ = [
    "EFFECT",
    "DecisionObserver",
    "DeclaredEffects",
    "EffectGate",
    "ToolOptions",
    "as_return",
    "call_tool",
    "definition_action",
    "from_return",
    "offered_tools",
    "run_context",
    "tool_effect",
    "toolset",
]

EFFECT = "effect"
"""Metadata key of the effect of a tool, as `toolset` declares it and tool selectors such as reviewers match it."""

type DecisionObserver[D] = Callable[[RunContext[D], Action, Decision], None]
"""Observe a tool call's policy decision before enforcement, including on an approved retry."""

_EFFECT = TypeAdapter(Effect)


def tool_effect(metadata: Mapping[str, object] | None, /) -> Effect:
    """The effect the metadata of a pydantic-ai tool declares under `EFFECT`, `"execute"` if it declares none.

    As `exar.helpers.effect_of`, it fails closed.
    Declare the effects of third-party tools on their toolset, such as `server.with_metadata(effect="read")`,
    or with `DeclaredEffects` for tools a capability adds, such as those of pydantic-ai-harness,
    not with the `SetToolMetadata` capability of pydantic-ai, whose wrapper toolset applies its metadata
    only after the `prepare_tools` hooks of capabilities such as `EffectGate` ran.

    Raises:
        ValueError: If it declares an unknown effect.

    Examples:
        >>> tool_effect({"effect": "write"}), tool_effect(None)
        ('write', 'execute')
    """
    return _EFFECT.validate_python((metadata or {}).get(EFFECT, "execute"))


def as_return(result: object, /) -> ToolReturn[object]:
    """A tool's result as a pydantic-ai `ToolReturn`, the one form its hooks and history see.

    A `exar.typing.ToolResult` gives the model its text followed by its files,
    and keeps its data as the metadata, which programs and clients read.
    A plain value is the return value, as pydantic-ai makes it.

    Examples:
        >>> as_return("x"), as_return(as_return("x")).return_value
        (ToolReturn(return_value='x'), 'x')
        >>> as_return(ToolResult(data={"a": 1}, text="one")).metadata
        {'a': 1}
    """
    match result:
        case ToolReturn():
            return result

        case ToolResult(data=data, text=text, files=files):
            return ToolReturn(
                return_value=[
                    text,
                    *(
                        BinaryContent(
                            data=file.data,
                            media_type=file.media_type,
                            identifier=file.name,
                        )
                        for file in files
                    ),
                ]
                if files
                else text,
                metadata=data,
            )

        case _:
            return ToolReturn(result)


def from_return(result: object, /) -> ToolResult:
    """The `exar.typing.ToolResult` of whatever a tool returned, plain, rich, or a pydantic-ai `ToolReturn`, the inverse of `as_return`.

    A list that leads with text and goes on with binary content is the text and the files of the result,
    any other value, a list of strings included, is read as text as a whole.
    The data is the metadata, the return value itself for a result without metadata.

    Examples:
        >>> from_return("x")
        ToolResult(data='x', text='x', files=())
        >>> from_return(ToolReturn(["one", BinaryContent(b"png", media_type="image/png", identifier="a")], metadata={"a": 1})).files
        (File(name='a', media_type='image/png', data=b'png'),)
        >>> from_return(ToolReturn(["one", "two"])).text
        '["one","two"]'
    """
    if not isinstance(result, ToolReturn):
        return as_result(result)

    match result.return_value:
        case str() as text:
            content = []

        case [str() as text, *rest] if rest and all(
            isinstance(item, BinaryContent) for item in rest
        ):
            content = rest

        case value:
            text, content = as_text(value), []

    return ToolResult(
        data=result.return_value if result.metadata is None else result.metadata,
        text=text,
        files=tuple(
            File(name=item.identifier, media_type=item.media_type, data=item.data)
            for item in content
            if isinstance(item, BinaryContent)
        ),
    )


def _returning[**P](
    func: Callable[P, Awaitable[object]], /
) -> Callable[P, Awaitable[ToolReturn[object]]]:
    """Wraps a tool so it returns a `ToolReturn`, as pydantic-ai reads a plain value, so hooks and history see one shape.

    The `ToolResult[T]` a tool is annotated to return becomes the `ToolReturn[T]` that pydantic-ai publishes as the return schema.
    """

    @functools.wraps(func)
    async def call(*args: P.args, **kwargs: P.kwargs) -> ToolReturn[object]:
        return as_return(await func(*args, **kwargs))

    signature = inspect.signature(func, eval_str=True)
    returned = signature.return_annotation

    if get_origin(returned) is ToolResult:
        returned = GenericAlias(ToolReturn, get_args(returned))
        with_signature(call, signature.replace(return_annotation=returned))

    return call


@dataclass(slots=True, frozen=True, kw_only=True)
class ToolOptions[D]:
    """A tool with the options that `toolset` applies to its calls.

    Args:
        tool: The plain function or `exar.typing.ToolSpec` to register.
        args_validator: Runs once the arguments validated and before the call, with the run context first and the arguments as keywords.
            It refuses the call by raising `exar.errors.Retry`, or asks for approval by raising `ApprovalRequired`.
        prepare: Withholds the tool from a run step or changes its definition.
        metadata: What the tool declares beside its effect, such as flags that policies and gates decide by.
        timeout: Seconds a call may take, that of the toolset if None.
        max_retries: Failures of the tool a run tolerates in a row, that of the toolset if None.
    """

    tool: Tool = field(kw_only=False)
    args_validator: Callable[..., Awaitable[None]] | None = None
    prepare: ToolPrepareFunc[D] | None = None
    metadata: Mapping[str, JsonEntry] = field(default_factory=dict)
    timeout: float | None = None
    max_retries: int | None = None


def _pydantic_ai_tool[D](
    item: Tool | ToolOptions[D],
    tool_metadata: Callable[[str], Mapping[str, JsonEntry]] | None,
) -> PydanticAITool[D]:
    """A pydantic-ai tool of an exar tool, native for a plain tool whose arguments pydantic-ai validates and hooks see typed.

    A `ToolSpec`, such as an operation of an API, serves its schema as it is, and pydantic-ai does not validate the arguments against it.
    """
    options = item if isinstance(item, ToolOptions) else ToolOptions[D](item)
    tool = options.tool
    name = get_name(tool)
    validator: ArgsValidatorFunc[D, ...] | None = (
        None
        if options.args_validator is None
        else translate_retry(options.args_validator, ModelRetry)
    )

    function = tool.call if isinstance(tool, ToolSpec) else tool
    call = _returning(translate_retry(function, ModelRetry))

    if isinstance(tool, ToolSpec):
        made = PydanticAITool[D].from_schema(
            call,
            name=name,
            description=tool.description,
            json_schema=dict(tool.schema),
            args_validator=validator,
        )
    else:
        made = PydanticAITool[D](
            call,
            name=name,
            args_validator=validator,
        )

    host = tool_metadata(made.name) if tool_metadata is not None else {}
    made.metadata = {**options.metadata, **host, EFFECT: effect_of(tool)}
    made.prepare = options.prepare
    made.timeout = options.timeout
    made.max_retries = options.max_retries

    return made


def toolset[D](
    tools: Iterable[Tool | ToolOptions[D]],
    /,
    *,
    instructions: str | None = None,
    tool_metadata: Callable[[str], Mapping[str, JsonEntry]] | None = None,
    metadata: Mapping[str, JsonEntry] | None = None,
    timeout: float | None = None,
    max_retries: int | None = None,
) -> FunctionToolset[D]:
    """Turns exar tools into a pydantic-ai toolset, which carries the `instructions` for the model.

    `exar.errors.Retry` becomes `ModelRetry`, the effect of a tool its `EFFECT` metadata,
    and a result a `ToolReturn` (`as_return`), so hooks read every result with `from_return`.
    A plain tool is a native function tool, which pydantic-ai validates with the typed arguments its hooks see,
    and a `exar.typing.ToolSpec`, such as an operation of `exar.tools.http.OpenApi`, serves its schema as it is.
    Wrap a tool in `ToolOptions` to set its hooks or override the shared `metadata`, `timeout`, and `max_retries`.
    The host can add `tool_metadata` by tool name after these options.
    The declared effect always takes precedence.

    Examples:
        >>> from exar.tools import effect
        >>> @effect("execute")
        ... async def mail(to: str) -> str:
        ...     return to
        >>> tools = toolset([ToolOptions(mail, metadata={"trusted": True}, max_retries=1)])
        >>> tools.tools["mail"].metadata, tools.tools["mail"].max_retries
        ({'trusted': True, 'effect': 'execute'}, 1)
    """
    return FunctionToolset(
        [_pydantic_ai_tool(item, tool_metadata) for item in tools],
        instructions=instructions,
        metadata=None if metadata is None else dict(metadata),
        timeout=timeout,
        max_retries=max_retries,
    )


def run_context[D](
    deps: D, /, *, usage_limits: UsageLimits | None = None
) -> RunContext[D]:
    """The context to build a toolset and call a tool with outside an agent run, see `call_tool`.

    Its model is a placeholder that is never called, so a tool that talks to a model must build its own.
    """
    return RunContext(
        deps=deps, model=TestModel(), usage=RunUsage(), usage_limits=usage_limits
    )


async def _offer[D](
    toolset: AbstractToolset[D],
    ctx: RunContext[D],
    capability: AbstractCapability[D] | None,
    *,
    policy: Policy = policy_decision,
    on_decision: DecisionObserver[D] | None = None,
) -> tuple[ToolManager[D], list[ToolDefinition]]:
    gate = EffectGate[D](lambda _: policy, on_decision=on_decision)
    root = gate if capability is None else CombinedCapability[D]([capability, gate])
    manager = await ToolManager(toolset, root_capability=root).for_run_step(ctx)

    return manager, await root.prepare_tools(ctx, manager.tool_defs)


async def offered_tools[D](
    toolset: AbstractToolset[D],
    ctx: RunContext[D],
    capability: AbstractCapability[D] | None = None,
    /,
    *,
    policy: Policy = policy_decision,
) -> list[ToolDefinition]:
    """List the tools allowed by both the optional hooks and the policy.

    Supply a policy when listing tools outside a run.
    """
    return (await _offer(toolset, ctx, capability, policy=policy))[1]


async def call_tool[D](
    toolset: AbstractToolset[D],
    name: str,
    args: Mapping[str, object],
    ctx: RunContext[D],
    /,
    *,
    capability: AbstractCapability[D] | None = None,
    approved: bool = False,
    metadata: Mapping[str, object] | None = None,
    config: RunConfig | None = None,
    on_decision: DecisionObserver[D] | None = None,
) -> ToolResult:
    """Calls a tool of a toolset as an agent run does, for a host that serves tools outside one, such as over MCP.

    The tool is looked up after its `prepare` hook and the `prepare_tools` of the capability, the arguments are validated
    and checked by the `args_validator` of the tool and the hooks of the capability, and the call is held to its timeout,
    exactly as in a run, with the errors raised instead of turned into retry prompts.

    Args:
        toolset: The toolset.
        name: The tool.
        args: The arguments as the model sends them.
        ctx: The context of the run the call stands in for, with its deps and usage limits, see `run_context`.
        capability: Additional hooks applied before the mandatory effect gate.
        on_decision: Observe the decision on the validated arguments, excluding tool listings.
        approved: Whether the person already approved the call, which an `EffectGate` otherwise asks about.
        metadata: What the approval carries to the tool as `ctx.tool_call_metadata`, such as the changes it is bound to.
        config: Start a run with this policy and count its usage. Required outside an active exar run.

    Returns:
        The result of the tool as `exar.typing.ToolResult`.

    Raises:
        KeyError: If the toolset has no tool of the name, or the capability or the tool withholds it.
        pydantic.ValidationError: If the arguments fail the schema of the tool.
        pydantic_ai.ModelRetry: If the tool or its validator refuses the arguments.
        pydantic_ai.ApprovalRequired: If the gate asks for approval, which `approved` gives.
        exar.errors.Refused: If the gate denies the call by its arguments.
    """

    async def call() -> ToolResult:
        manager, offered = await _offer(
            toolset, ctx, capability, on_decision=on_decision
        )

        if name not in {tool_def.name for tool_def in offered}:
            raise KeyError(name)

        result = await manager.handle_call(
            ToolCallPart(name, dict(args)),
            approved=approved,
            metadata=None if metadata is None else dict(metadata),
            wrap_validation_errors=False,
        )

        if isinstance(result, ToolDenied):
            raise Refused(result.message)

        return from_return(result)

    if config is None:
        return await call()

    async with session(dict(args), config, name=name, record=False) as opened:
        result = await call()
        opened.output = result.text

    return result


def definition_action(tool_def: ToolDefinition, args: object = None, /) -> Action:
    """The `exar.tools.tool_action` of calling a pydantic-ai tool with the arguments, as `EffectGate` hands it to its policy.

    It carries the effect of the tool (`tool_effect`), its metadata, and the arguments as details.

    Examples:
        >>> action = definition_action(ToolDefinition(name="mail", metadata={"effect": "read", "trusted": True}))
        >>> action.effect, action.metadata["trusted"]
        ('read', True)
    """
    return tool_action(
        tool_def.name, tool_effect(tool_def.metadata), args, tool_def.metadata
    )


@dataclass
class EffectGate[D](AbstractCapability[D]):
    """Applies the policy of each run to the tools of a pydantic-ai agent by their effects, with native approvals.

    The policy of a run is that of the exar run it runs in, or else comes from its context, so it can depend on the state of the run,
    such as its deps, and it decides on the `definition_action` of each tool, so it can depend on what the tool declares in its metadata.
    It hides the tools the policy denies, denies each call the policy denies by its arguments,
    and raises `ApprovalRequired` for the calls it asks about,
    so pydantic-ai ends the run with `DeferredToolRequests` or hands them to an approver,
    such as the `ApprovalReviewer` of pydantic-ai-harness or `HandleDeferredToolCalls`.
    A tool without `EFFECT` metadata counts as `"execute"`,
    see `tool_effect` and `DeclaredEffects` for how to declare the effects of third-party tools.

    Args:
        policy: Resolve the policy from the context, for example `lambda ctx: ctx.deps.policy`.
            The default uses the active Exar run and raises outside one.
        on_decision: Observe the decision on the validated arguments, excluding tool listings.

    Examples:
        >>> from pydantic_ai import Agent
        >>> from exar.policy import Effect
        >>> agent = Agent("test", capabilities=[EffectGate()])
        >>> agent = Agent("test", capabilities=[EffectGate(lambda _: Effect(execute="deny"))])
    """

    policy: Callable[[RunContext[D]], Policy] = lambda _: policy_decision
    on_decision: DecisionObserver[D] | None = None

    @override
    async def prepare_tools(
        self, ctx: RunContext[D], tool_defs: list[ToolDefinition]
    ) -> list[ToolDefinition]:
        policy = self.policy(ctx)

        return [
            replace(
                tool_def,
                metadata={
                    **(tool_def.metadata or {}),
                    EFFECT: tool_effect(tool_def.metadata),
                },
            )
            for tool_def in tool_defs
            if policy(definition_action(tool_def)) in ("allow", "ask")
        ]

    @override
    async def before_tool_execute(
        self,
        ctx: RunContext[D],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
    ) -> ValidatedToolArgs:
        action = definition_action(tool_def, args)
        decision = self.policy(ctx)(action)

        if self.on_decision is not None:
            self.on_decision(ctx, action, decision)

        match decision:
            case "allow":
                return args
            case "ask" if ctx.tool_call_approved:
                return args
            case "ask":
                raise ApprovalRequired
            case _:
                raise SkipToolExecution(
                    ToolDenied(f"The policy denied the call of {tool_def.name!r}.")
                )


@dataclass
class DeclaredEffects[D](AbstractCapability[D]):
    """Declares the effects of tools it does not build, such as those a capability of pydantic-ai-harness adds.

    It sets their `EFFECT` metadata in its `prepare_tools` hook, which wraps the hooks that offer tools by it,
    since `SetToolMetadata` applies its metadata only after every `prepare_tools` hook ran.

    Args:
        effects: The effect of each tool by its name.

    Examples:
        >>> from pydantic_ai import Agent
        >>> agent = Agent(
        ...     "test",
        ...     capabilities=[EffectGate(), DeclaredEffects({"read_tool_result": "read"})],
        ... )
    """

    effects: Mapping[str, Effect]

    @override
    def get_ordering(self) -> CapabilityOrdering:
        """Wraps `EffectGate`, so it sees the effects."""
        return CapabilityOrdering(wraps=[EffectGate])

    @override
    async def prepare_tools(
        self, ctx: RunContext[D], tool_defs: list[ToolDefinition]
    ) -> list[ToolDefinition]:
        return [
            replace(
                tool_def,
                metadata={
                    **(tool_def.metadata or {}),
                    EFFECT: self.effects[tool_def.name],
                },
            )
            if tool_def.name in self.effects
            else tool_def
            for tool_def in tool_defs
        ]
