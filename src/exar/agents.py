"""Running agents on tasks and recording every nested invocation into a trace.

An agent is any coroutine function or object with an async call that is called with a task and returns its output, see `exar.typing.Agent`,
and a `Workflow` is an agent that invokes other agents, recorded as an `invoke_workflow` span.
`run` and its synchronous twin `run_sync` run a root agent under an `exar.typing.RunConfig`, a policy, an approver of the host, limits, and a redaction,
and return the `exar.typing.Trace` of the run, captured from OpenTelemetry, see `exar.otel`.
`session` is the run of an agent that the host drives, such as a streamed run of an agent framework,
whose output the host sets.
Agents invoke other agents with `call`, or with `invocation` for the trace of the invocation,
which check the invocation against the policy and the limits of the run
and open an `invoke_agent` or `invoke_workflow` span below the current one.
Only a trace that is read records its spans in memory: `run`, `session`, and `invocation` with `record` record them
once per trace at the outermost invocation that wants them, and the trace of a nested invocation is its part of them,
while `call` and a `session` without `record` only emit them to the tracer provider.
The spans of agent frameworks, such as the model calls and tool executions of pydantic-ai,
nest below the span of their invocation, since OpenTelemetry propagates its context.
The run itself travels in a context variable as well, so workflows compose plain agent objects.

The spans are opened by the GenAI telemetry handler of OpenTelemetry (`exar.otel.handler`),
an `invoke_agent` span with `gen_ai.agent.name` or an `invoke_workflow` span with `gen_ai.workflow.name`,
the task and the output as text in `gen_ai.input.messages` and `gen_ai.output.messages`
if the content capturing mode asks for it, and an error as the status and `error.type`.
An invocation consumed what the model calls below it consumed, nested invocations included,
which framework adapters count as each call returns (`spend`), such as `exar.pydantic_ai.agent.CountUsage`,
independently of the spans, so sampling and content settings change nothing about it.
exar sets it as `exar.usage.*` on the span of the invocation (`exar.otel.usage_attributes`) and checks `exar.typing.RunConfig.max_cost` against it.
`policy_decision`, `approval`, and `depth` answer the policy questions of framework adapters with the policy and the approver of the run,
and `spent` tells what the model calls below the running invocation consumed so far.
Outside a run there is no policy, so an agent invoked there runs, but nothing below it is decided on.

Examples:
    >>> from exar.policy import allow_all
    >>> from exar.typing import RunConfig
    >>> async def double(x: int) -> int:
    ...     return 2 * x
    >>> trace = run_sync(double, 21, RunConfig(policy=allow_all))
    >>> from exar.otel import agent_name, operation
    >>> trace.output, agent_name(trace.root), operation(trace.root)
    (42, 'double', 'invoke_agent')
"""

from abc import ABC
from collections import defaultdict, deque
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import ExitStack, asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, ClassVar

from opentelemetry.util.genai.types import InputMessage, OutputMessage, Text
from pydantic import (
    FieldSerializationInfo,
    JsonValue,
    SerializerFunctionWrapHandler,
    ValidationInfo,
    ValidatorFunctionWrapHandler,
    field_serializer,
    field_validator,
)
from pydantic_core import to_jsonable_python

from ._shared import aio
from .errors import Refused
from .helpers import effect_of, get_name
from .otel import NAME, SCOPE, Capture, capture, handler, tree, usage_attributes
from .policy import authorize
from .schema import Derived
from .text import as_text
from .typing import (
    Action,
    Agent,
    Decision,
    Effect,
    Failed,
    Operation,
    Redact,
    RunConfig,
    Span,
    Trace,
    Usage,
)

__all__ = [
    "Invocation",
    "Workflow",
    "approval",
    "call",
    "depth",
    "invocation",
    "policy_decision",
    "run",
    "run_sync",
    "session",
    "spend",
    "spent",
]


type _Alias = tuple[Any, str | None]
type _Names = str | list[_Alias] | dict[str, _Alias]


@dataclass(slots=True, frozen=True, kw_only=True)
class Workflow[I, O](Agent[I, O], ABC):
    """An agent that invokes other agents with `call`, recorded as an `invoke_workflow` span by its class variable `operation`.

    Any agent that declares that operation is recorded as a workflow.
    Its effect is what it changes itself while each agent it invokes is checked on its own:
    `"read"` for a workflow that only invokes agents, `"write"` for one that changes something itself, such as `exar.experience.CbrCycle`.

    Args:
        name: Its name in a spec, which `exar.spec.Spec` derives from its key and serialized forms of other workflows refer to it by,
            the name of its class otherwise, see `exar.helpers.get_name`.
    """

    operation: ClassVar[Operation] = "invoke_workflow"
    effect: ClassVar[Effect] = "read"
    name: Derived[str | None] = None
    _aliases: Derived[dict[str, tuple[Any, _Names]]] = field(
        default_factory=dict, repr=False, compare=False
    )

    @field_validator("*", mode="wrap")
    @classmethod
    def _bind(
        cls, value: Any, handler: ValidatorFunctionWrapHandler, info: ValidationInfo
    ) -> Any:
        result = handler(value)
        aliases = info.data.get("_aliases")

        if not aliases or info.field_name not in aliases:
            return result

        if isinstance(value, Mapping):
            aliases[info.field_name] = (
                result,
                {
                    key: (result[key], name)
                    for key, name in value.items()
                    if isinstance(name, str)
                },
            )
        elif isinstance(value, Sequence) and not isinstance(value, str):
            names = [
                (agent, raw if isinstance(raw, str) else None)
                for agent, raw in zip(result, value, strict=True)
            ]
            aliases[info.field_name] = (result, names)

        return result

    @field_serializer("*", mode="wrap")
    def _serialize(
        self,
        value: Any,
        handler: SerializerFunctionWrapHandler,
        info: FieldSerializationInfo,
    ) -> Any:
        binding = self._aliases.get(info.field_name)

        if binding is None or binding[0] is not value:
            return handler(value)

        alias = binding[1]

        if isinstance(alias, dict) and isinstance(value, Mapping):
            return handler(
                {
                    key: pair[1]
                    if (pair := alias.get(key)) and pair[0] is agent
                    else agent
                    for key, agent in value.items()
                }
            )

        if isinstance(alias, list) and isinstance(value, Sequence):
            # One agent can occur under several registry names.
            names: dict[int, deque[str]] = defaultdict(deque)

            for agent, name in alias:
                names[id(agent)].append(name if name is not None else get_name(agent))

            items = [
                keys.popleft() if (keys := names.get(id(agent))) else agent
                for agent in value
            ]

            return handler(tuple(items) if isinstance(value, tuple) else items)

        return handler(alias)


def _no_policy(action: Action, /) -> Decision:
    """The policy outside a run, which has none to decide with."""
    raise RuntimeError(
        f"No policy decides on {action.kind} {action.name!r} outside a run, see `run` and `session`"
    )


@dataclass(slots=True, kw_only=True)
class _Run:
    """A run: its config and what the model calls of all its invocations consumed."""

    config: RunConfig
    spent: Usage = field(default_factory=Usage)


@dataclass(slots=True, kw_only=True)
class _Frame:
    """An agent invocation while it runs, with what the model calls below it consumed so far.

    `recorded` holds the spans of its trace if it or an invocation enclosing it records them.
    """

    run: _Run
    depth: int
    parent: _Frame | None = None
    recorded: Capture | None = None
    usage: Usage = field(default_factory=Usage)


_FRAME: ContextVar[_Frame | None] = ContextVar("exar_frame", default=None)


def depth() -> int:
    """The nesting depth of the running agent invocation, 0 for the root agent and outside a run."""
    frame = _FRAME.get()

    return 0 if frame is None else frame.depth


def spent() -> Usage:
    """What the model calls below the running agent invocation consumed so far, nothing outside a run.

    Examples:
        >>> spent()
        Usage(input_tokens=0, output_tokens=0, cache_read_input_tokens=0, cache_write_input_tokens=0, reasoning_output_tokens=0, requests=0, cost=None)
    """
    frame = _FRAME.get()

    return Usage() if frame is None else frame.usage


def spend(usage: Usage, /) -> None:
    """Counts the usage of a model call toward the running invocation, every invocation enclosing it, and the run.

    Framework adapters call it once for each model call, as `exar.pydantic_ai.agent.CountUsage` does,
    and an agent that calls models on its own should too.
    Outside a run it counts nothing.

    Examples:
        >>> from exar.policy import allow_all
        >>> from exar.typing import RunConfig
        >>> async def chat(task: str) -> str:
        ...     spend(Usage(input_tokens=3, requests=1))
        ...     return task
        >>> from exar.otel import usage
        >>> usage(run_sync(chat, "Hi", RunConfig(policy=allow_all)).root).input_tokens
        3
    """
    frame = _FRAME.get()

    while frame is not None:
        frame.usage += usage

        # The invocation that starts a run counts for the run, a run nested in another one included.
        if frame.parent is None or frame.parent.run is not frame.run:
            frame.run.spent += usage

        frame = frame.parent


def policy_decision(action: Action, /) -> Decision:
    """The decision of the policy of the current run.

    Raises:
        RuntimeError: Outside a run, which has no policy.

    Examples:
        >>> policy_decision(Action(kind="tool", name="rm", effect="execute"))
        Traceback (most recent call last):
        RuntimeError: No policy decides on tool 'rm' outside a run, see `run` and `session`
    """
    frame = _FRAME.get()

    return (_no_policy if frame is None else frame.run.config.policy)(action)


async def approval(action: Action, /) -> bool:
    """Asks the approver of the current run, False if it has none."""
    frame = _FRAME.get()

    if frame is None or frame.run.config.approve is None:
        return False

    return await frame.run.config.approve(action)


async def _check(run: _Run, action: Action) -> None:
    config = run.config

    if action.depth > config.max_depth:
        raise Refused(
            f"Invoking {action.name!r} exceeds the maximum depth of {config.max_depth}"
        )

    maximum, cost = config.max_cost, run.spent.cost

    if maximum is not None and cost is not None and cost >= maximum:
        raise Refused(f"The cost of {cost} reached the maximum of {maximum}")

    await authorize(config.policy(action), action, config.approve)


@dataclass(slots=True, frozen=True, kw_only=True)
class _Ended:
    """What an invocation leaves behind when it ends, which its trace is built from on demand."""

    span_id: int
    trace_id: str
    recorded: Capture | None
    redact: Redact | None
    fallback: Span

    def root(self) -> Span:
        # A span that a sampler dropped or nothing recorded is the root alone, with its usage.
        spans = () if self.recorded is None else self.recorded.spans

        return tree(spans, self.span_id, self.redact) or self.fallback


@dataclass(slots=True, kw_only=True)
class Invocation[I, O]:
    """An agent invocation while it runs, which the host completes by setting its `output`.

    Args:
        task: The task.
    """

    task: I
    output: O = field(init=False, repr=False)
    error: Failed | None = field(default=None, init=False)
    _ended: _Ended | None = field(default=None, init=False, repr=False)

    def _end(self) -> _Ended:
        if self._ended is None:
            raise RuntimeError("The invocation has not ended")

        return self._ended

    @property
    def trace(self) -> Trace[I, O]:
        """The trace of the invocation once it ended, built from the recorded spans.

        Raises:
            RuntimeError: If the invocation has not ended.
            AttributeError: If its output was never set.
        """
        ended = self._end()

        return Trace(
            task=self.task, output=self.output, root=ended.root(), id=ended.trace_id
        )

    @property
    def failed(self) -> Trace[I, Failed] | None:
        """The trace of the invocation once it ended with an error, whose output is `Failed` and whose spans record the error.

        It is `None` for an invocation that did not fail, and for one that was refused before it opened.

        Raises:
            RuntimeError: If the invocation opened and has not ended.
        """
        if self.error is None or self._ended is None:
            return None

        ended = self._ended

        return Trace(
            task=self.task, output=self.error, root=ended.root(), id=ended.trace_id
        )


@asynccontextmanager
async def _open[I, O](
    invocation: Invocation[I, O],
    frame: _Frame,
    name: str,
    operation: Operation,
    *,
    record: bool,
) -> AsyncGenerator[Invocation[I, O]]:
    """Opens the span of an invocation in a frame and ends it with the usage of what ran below it."""
    telemetry = handler()
    started = datetime.now(UTC)
    token = _FRAME.set(frame)

    try:
        with (
            ExitStack() as stack,
            telemetry.workflow(name)
            if operation == "invoke_workflow"
            else telemetry.invoke_local_agent(agent_name=name) as genai,
        ):
            if record and frame.recorded is None:
                frame.recorded = stack.enter_context(capture(genai.span))

            if genai.should_capture_content:
                genai.input_messages = [
                    InputMessage(role="user", parts=[Text(as_text(invocation.task))])
                ]

            try:
                yield invocation

                if genai.should_capture_content:
                    genai.output_messages = [
                        OutputMessage(
                            role="assistant", parts=[Text(as_text(invocation.output))]
                        )
                    ]
            except BaseException as error:
                invocation.error = Failed.of(error)

                raise
            finally:
                attributes: dict[str, JsonValue] = {
                    "gen_ai.operation.name": operation,
                    NAME[operation]: name,
                    **usage_attributes(frame.usage),
                }
                genai.attributes.update(usage_attributes(frame.usage))
                context = genai.span.get_span_context()
                invocation._ended = _Ended(
                    span_id=context.span_id,
                    trace_id=f"{context.trace_id:032x}",
                    recorded=frame.recorded,
                    redact=frame.run.config.redact,
                    fallback=Span(
                        name=f"{operation} {name}",
                        scope=SCOPE,
                        span_id=f"{context.span_id:016x}",
                        start=started,
                        end=datetime.now(UTC),
                        attributes=attributes,
                    ),
                )
    finally:
        _FRAME.reset(token)


def _operation(agent: object, /) -> Operation:
    """The operation an agent declares, such as a `Workflow`, `invoke_agent` otherwise."""
    declared = getattr(agent, "operation", None)

    return "invoke_workflow" if declared == "invoke_workflow" else "invoke_agent"


@asynccontextmanager
async def invocation[I, O](
    agent: Agent[I, O], task: I, /, *, name: str | None = None, record: bool = False
) -> AsyncGenerator[Invocation[I, O]]:
    """Opens the invocation of an agent below the current one, in which the caller runs the agent and sets the output.

    Below the root of a run, the invocation is checked against the limits and the policy of the run,
    as an action with the effect of the agent (`exar.helpers.effect_of`) and its task as JSON as details.
    The agent is recorded as a workflow if it declares so, as a `Workflow` does.
    Outside a run, the agent is the root of an invocation without a policy, below which nothing is decided on.
    If the block raises, the invocation is recorded as failed, see `Invocation.failed`.
    Most callers want `call` instead.

    Args:
        agent: The agent, which names the invocation and which the policy decides on.
        task: The task.
        name: Name of the invocation, the name of the agent by default.
        record: Whether its trace holds the spans below it, recorded in memory unless an enclosing invocation records them.

    Raises:
        exar.errors.Refused: If a limit, the policy, or the approver refuses the invocation.
        RuntimeError: If it is below an invocation outside a run, which has no policy.
    """
    opened = Invocation[I, O](task=task)
    parent = _FRAME.get()
    invoked = name or get_name(agent)

    if parent is None:
        frame = _Frame(run=_Run(config=RunConfig(policy=_no_policy)), depth=0)
    else:
        frame = _Frame(
            run=parent.run,
            depth=parent.depth + 1,
            parent=parent,
            recorded=parent.recorded,
        )

        await _check(
            frame.run,
            Action(
                kind="agent",
                name=invoked,
                effect=effect_of(agent),
                depth=frame.depth,
                details=to_jsonable_python(task, fallback=str),
            ),
        )

    async with _open(opened, frame, invoked, _operation(agent), record=record):
        yield opened


async def call[I, O](agent: Agent[I, O], task: I, /, *, name: str | None = None) -> O:
    """Invokes an agent below the current one and returns its output, see `invocation`, recording no spans in memory.

    Examples:
        >>> from exar.policy import allow_all
        >>> from exar.typing import RunConfig
        >>> async def increment(y: int) -> int:
        ...     return y + 1
        >>> async def twice(x: int) -> int:
        ...     return await call(increment, await call(increment, x))
        >>> trace = run_sync(twice, 1, RunConfig(policy=allow_all))
        >>> from exar.otel import agents
        >>> trace.output, agents(trace.root)
        (3, ('twice', 'increment'))
    """
    async with invocation(agent, task, name=name) as opened:
        opened.output = await agent(task)

    return opened.output


@asynccontextmanager
async def session[I, O](
    task: I,
    config: RunConfig,
    /,
    *,
    name: str,
    operation: Operation = "invoke_agent",
    record: bool = True,
) -> AsyncGenerator[Invocation[I, O]]:
    """Runs an agent that the host drives, such as a streamed run of an agent framework, and traces it.

    The block is the root invocation of a run under a config, like `run`:
    agents invoked with `call` inside it are checked and recorded below it,
    and the spans of agent frameworks nest below it.
    The host sets the output of the invocation, and its trace is complete once the block ends,
    with the usage of the model calls below it, see the module.
    Without `record`, the run only emits its spans to the tracer provider, and its trace is the root alone with its usage.
    If the block raises, the invocation is recorded as failed with what its model calls consumed until then.

    Args:
        task: The task.
        config: The policy, approver, limits, and redaction of the run.
        name: Name of the root invocation.
        operation: Whether the host runs an agent or a workflow.
        record: Whether the trace holds the spans below the root, which it records in memory while the block runs.

    Examples:
        >>> import asyncio
        >>> from exar.policy import allow_all
        >>> from exar.typing import RunConfig
        >>> async def stream(prompt: str) -> Trace[str, str]:
        ...     async with session(prompt, RunConfig(policy=allow_all), name="chat") as turn:
        ...         turn.output = "".join(chunk for chunk in ("Hel", "lo"))
        ...     return turn.trace
        >>> trace = asyncio.run(stream("Hi"))
        >>> trace.output, trace.root.name
        ('Hello', 'invoke_agent chat')
    """
    parent = _FRAME.get()
    frame = _Frame(
        run=_Run(config=config),
        depth=0,
        parent=parent,
        recorded=None if parent is None else parent.recorded,
    )

    async with _open(
        Invocation[I, O](task=task), frame, name, operation, record=record
    ) as invocation:
        yield invocation


async def run[I, O](
    agent: Agent[I, O],
    task: I,
    config: RunConfig,
    /,
    *,
    name: str | None = None,
) -> Trace[I, O]:
    """Runs an agent on a task and returns the trace of the run, see `session`.

    Args:
        agent: The root agent.
        task: The task.
        config: The policy, approver, limits, and redaction of the run.
        name: Name of the root invocation, the name of the agent by default.

    Raises:
        exar.errors.Refused: If a limit, the policy, or the approver refuses an invocation the agent depends on.
    """
    async with session(
        task, config, name=name or get_name(agent), operation=_operation(agent)
    ) as opened:
        opened.output = await agent(task)

    return opened.trace


def run_sync[I, O](
    agent: Agent[I, O],
    task: I,
    config: RunConfig,
    /,
    *,
    name: str | None = None,
) -> Trace[I, O]:
    """Runs an agent on a task from synchronous code, see `run`.

    Raises:
        RuntimeError: If an event loop runs in the current thread, use `run` there.
    """
    return aio.run_sync(run(agent, task, config, name=name))
