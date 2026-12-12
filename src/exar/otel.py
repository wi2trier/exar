"""OpenTelemetry capture of runs: the spans of a run, recorded in memory into `exar.typing.Span` records,
and the GenAI conventions that read their payload, such as `usage` and `input_messages`.

exar never replaces the tracer provider of the host, such as the one of Logfire.
`provider` is the global provider if it accepts span processors, as the SDK's and Logfire's do,
with the processor of exar added once, so the spans of a run reach the exporters of the host as well.
Without such a provider, it is a dedicated SDK provider of exar that is never registered globally,
so a host may still configure its own provider later, and exar picks it up for the following runs.
Spans that a head sampler of the provider drops are never recorded, so they are missing from the captured trace too,
and with them the steps of the trajectories of `exar.experience`.
exar relies on the spans on purpose, as the GenAI conventions are the same across agent frameworks,
so sampling belongs in the collector instead, such as its tail sampling, after exar recorded the spans.
A provider is only recognized by accepting span processors (`add_span_processor`),
so a wrapper that does not, such as one that only proxies the tracer, gets the dedicated provider of exar.
exar records spans in memory only for the traces a caller reads, see `exar.agents`.

Message content follows the upstream settings only: pydantic-ai records it unless its `InstrumentationSettings`
say `include_content=False`, such as `exar.pydantic_ai.instrumentation(include_content=False)`, and exar records the tasks and outputs of its own spans as messages
as the `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` environment variable
of `opentelemetry.util.genai` asks for.
A `Redact` function, such as one passed to `exar.agents.run`, rewrites every span record before it joins a trace,
exar ships no detector of personal data.

Agent frameworks emit their spans into `provider`, such as pydantic-ai through `exar.pydantic_ai.instrumentation`,
and exar opens the spans of the agents and workflows it invokes with the GenAI telemetry handler of `handler`,
which also records the duration metrics of the GenAI conventions into the global meter provider.
`capture` records every span that ends in the trace of a span while the block runs,
and `tree` turns the recorded spans below a span into its `exar.typing.Span` record.

Usage is not read from the spans while a run runs, framework adapters count it as each model call returns,
see `exar.agents.spend`, so neither sampling nor the content settings change what a run spent.
"""

import threading
import weakref
from collections import defaultdict
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, fields
from datetime import UTC, datetime
from decimal import Decimal
from types import MappingProxyType
from typing import Literal, Protocol, override, runtime_checkable

from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
from opentelemetry.trace import StatusCode
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.types import (
    InputMessage,
    MessagePart,
    OutputMessage,
    SystemInstructionPart,
)
from pydantic import ConfigDict, TypeAdapter
from pydantic_core import from_json, to_json

from .typing import JsonEntry, Redact, Span, Usage

__all__ = [
    "NAME",
    "SCOPE",
    "Capture",
    "Node",
    "agent_name",
    "agents",
    "attribute",
    "capture",
    "error_type",
    "first_text",
    "handler",
    "input_messages",
    "invoked",
    "operation",
    "output_messages",
    "parse_parts",
    "provider",
    "system_instructions",
    "tool_call_arguments",
    "tool_name",
    "tree",
    "usage",
    "usage_attributes",
    "workflow_name",
]

SCOPE = "exar"
"""Name of the instrumentation scope of the spans that exar opens."""


@runtime_checkable
class _Processing(Protocol):
    def add_span_processor(self, span_processor: SpanProcessor, /) -> None: ...


@dataclass(slots=True, eq=False)
class Capture:
    """The spans recorded for a trace while a `capture` block runs."""

    trace_id: int
    spans: list[ReadableSpan] = field(default_factory=list[ReadableSpan])


class _Recorder(SpanProcessor):
    """Hands every ended span to the captures of its trace."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._captures: defaultdict[int, list[Capture]] = defaultdict(list)

    def watch(self, capture: Capture) -> None:
        with self._lock:
            self._captures[capture.trace_id].append(capture)

    def forget(self, capture: Capture) -> None:
        with self._lock:
            captures = self._captures[capture.trace_id]
            captures.remove(capture)

            if not captures:
                del self._captures[capture.trace_id]

    @override
    def on_end(self, span: ReadableSpan) -> None:
        if span.context is None:
            return

        with self._lock:
            for capture in self._captures.get(span.context.trace_id, ()):
                capture.spans.append(span)


_RECORDER = _Recorder()
_OWN = TracerProvider()
_ATTACHED: weakref.WeakSet[_Processing] = weakref.WeakSet()
_ATTACH = threading.Lock()


def provider() -> trace.TracerProvider:
    """The tracer provider that exar records runs from, see the module.

    Examples:
        >>> provider() is provider()
        True
    """
    current = trace.get_tracer_provider()

    if not isinstance(current, _Processing):
        current = _OWN

    with _ATTACH:
        if current not in _ATTACHED:
            current.add_span_processor(_RECORDER)
            _ATTACHED.add(current)

    return current


def handler() -> TelemetryHandler:
    """The GenAI telemetry handler of exar over `provider`, with the content capturing mode of the environment."""
    return TelemetryHandler(
        tracer_provider=provider(), instrumentation_scope_name=SCOPE
    )


@contextmanager
def capture(span: trace.Span, /) -> Generator[Capture]:
    """Records the spans that end in the trace of a span while the block runs.

    Examples:
        >>> with handler().workflow("work") as invocation:
        ...     with capture(invocation.span) as recorded:
        ...         with handler().workflow("step"):
        ...             pass
        >>> [span.name for span in recorded.spans]
        ['invoke_workflow step']
    """
    recorded = Capture(trace_id=span.get_span_context().trace_id)
    _RECORDER.watch(recorded)

    try:
        yield recorded
    finally:
        _RECORDER.forget(recorded)


_STATUS: Mapping[StatusCode, Literal["unset", "ok", "error"]] = MappingProxyType(
    {
        StatusCode.UNSET: "unset",
        StatusCode.OK: "ok",
        StatusCode.ERROR: "error",
    }
)


def _time(nanoseconds: int | None) -> datetime:
    return datetime.fromtimestamp((nanoseconds or 0) / 1e9, UTC)


def _value(value: object) -> JsonEntry:
    if isinstance(value, str | bool | int | float):
        return value

    if isinstance(value, Sequence):
        return [_value(item) for item in value]

    return str(value)


def tree(
    spans: Sequence[ReadableSpan], span_id: int, /, redact: Redact | None = None
) -> Span | None:
    """The record of a span with every span below it, None if the span was not recorded.

    Args:
        spans: The recorded spans.
        span_id: The id of the span.
        redact: Rewrites every span record, its children first.
    """
    by_id = {span.context.span_id: span for span in spans if span.context is not None}
    children: defaultdict[int, list[ReadableSpan]] = defaultdict(list)

    for span in by_id.values():
        if span.parent is not None:
            children[span.parent.span_id].append(span)

    def record(span: ReadableSpan, span_id: int) -> Span:
        recorded = Span(
            name=span.name,
            scope=span.instrumentation_scope.name if span.instrumentation_scope else "",
            span_id=f"{span_id:016x}",
            parent_id=None if span.parent is None else f"{span.parent.span_id:016x}",
            start=_time(span.start_time),
            end=_time(span.end_time),
            status=_STATUS[span.status.status_code],
            error=span.status.description,
            attributes={
                key: _value(value) for key, value in (span.attributes or {}).items()
            },
            children=tuple(
                record(child, child.context.span_id)
                for child in sorted(
                    children[span_id], key=lambda child: child.start_time or 0
                )
                if child.context is not None
            ),
        )

        return recorded if redact is None else redact(recorded)

    root = by_id.get(span_id)

    return None if root is None else record(root, span_id)


NAME: Mapping[str, str] = MappingProxyType(
    {
        "invoke_agent": "gen_ai.agent.name",
        "invoke_workflow": "gen_ai.workflow.name",
    }
)
"""The attribute naming what a span of an `exar.typing.Operation` invokes, by the GenAI conventions."""

MODEL_CALLS = frozenset({"chat", "text_completion", "generate_content", "embeddings"})
"""The `gen_ai.operation.name` of the model calls of the GenAI conventions, the spans whose usage counts.

Agent, workflow, tool, and retrieval spans carry no usage of their own,
and an invocation consumes what the model calls below it consumed.
"""

_BYTES = ConfigDict(val_json_bytes="base64", ser_json_bytes="base64")
_PARTS = TypeAdapter(list[MessagePart], config=_BYTES)
_INPUT = TypeAdapter(list[InputMessage], config=_BYTES)
_OUTPUT = TypeAdapter(list[OutputMessage], config=_BYTES)
_SYSTEM = TypeAdapter(list[SystemInstructionPart], config=_BYTES)


def usage_attributes(usage: Usage, /) -> dict[str, int | float]:
    """The usage as the attributes `exar.usage.*` of an invocation span, nothing without model calls.

    They mirror `gen_ai.usage.*` in a namespace of their own,
    since backends that add up `gen_ai.usage.*` over the spans of a trace would count them twice.
    The counts leave out zeros, and the cost is left out only while unknown, see `usage`.

    Examples:
        >>> usage_attributes(Usage(input_tokens=3, cache_write_input_tokens=1, requests=1, cost=Decimal("0.5")))
        {'exar.usage.input_tokens': 3, 'exar.usage.cache_write.input_tokens': 1, 'exar.usage.requests': 1, 'exar.usage.cost': 0.5}
    """
    if not usage.requests:
        return {}

    values: dict[str, int | float] = {
        f"exar.usage.{key}": count
        for name, key in _COUNTED.items()
        if (count := getattr(usage, name))
    }

    if usage.cost is not None:
        values["exar.usage.cost"] = float(usage.cost)

    return values


def _counted(attributes: Mapping[str, object], /) -> Usage | None:
    """The usage an invocation span counted (`usage_attributes`), `None` if it counted no model call.

    Examples:
        >>> _counted({"exar.usage.input_tokens": 3, "exar.usage.requests": 1})
        Usage(input_tokens=3, output_tokens=0, cache_read_input_tokens=0, cache_write_input_tokens=0, reasoning_output_tokens=0, requests=1, cost=None)
        >>> _counted({"gen_ai.usage.input_tokens": 3}) is None
        True
    """
    if "exar.usage.requests" not in attributes:
        return None

    return Usage(
        **{
            name: _int(attributes.get(f"exar.usage.{key}"))
            for name, key in _COUNTED.items()
        },
        cost=_decimal(attributes.get("exar.usage.cost")),
    )


def _called(attributes: Mapping[str, object], /) -> Usage:
    """The usage of a span by its attributes, nothing unless it is a model call.

    The cost is the attribute `operation.cost`, as pydantic-ai and Logfire write it.
    Without it, the cost is unknown.

    Examples:
        >>> _called({"gen_ai.operation.name": "chat", "gen_ai.usage.input_tokens": 3, "operation.cost": 0.5})
        Usage(input_tokens=3, output_tokens=0, cache_read_input_tokens=0, cache_write_input_tokens=0, reasoning_output_tokens=0, requests=1, cost=Decimal('0.5'))
        >>> _called({"gen_ai.operation.name": "invoke_agent", "gen_ai.usage.input_tokens": 3}).input_tokens
        0
    """
    if attributes.get("gen_ai.operation.name") not in MODEL_CALLS:
        return Usage()

    def count(key: str) -> int:
        return next(
            (
                n
                for name in (key, _ALIASES.get(key, key))
                if (n := _int(attributes.get(f"gen_ai.usage.{name}")))
            ),
            0,
        )

    return Usage(
        **{name: count(key) for name, key in _COUNTED.items() if name != "requests"},
        requests=1,
        cost=_decimal(attributes.get("operation.cost")),
    )


_COUNTED = MappingProxyType(
    {
        field.name: field.metadata["attribute"]
        for field in fields(Usage)
        if "attribute" in field.metadata
    }
)
"""The fields of a `Usage` that count, by the suffix of their attributes `exar.usage.*` and `gen_ai.usage.*`."""

_ALIASES = MappingProxyType({"cache_write.input_tokens": "cache_creation.input_tokens"})
"""Other names that model providers write an attribute of `gen_ai.usage.*` under, as pydantic-ai does."""


def _number(value: object) -> int | float | None:
    """The value if it is a number, `None` otherwise, booleans included."""
    return (
        value
        if isinstance(value, int | float) and not isinstance(value, bool)
        else None
    )


def _int(value: object) -> int:
    return int(number) if (number := _number(value)) is not None else 0


def _decimal(value: object) -> Decimal | None:
    """A cost attribute as a decimal, by its shortest representation so a float like 0.1 stays 0.1."""
    return Decimal(str(number)) if (number := _number(value)) is not None else None


def _conform(messages: JsonEntry) -> JsonEntry:
    """Conforms the message parts of pydantic-ai to the GenAI conventions.

    pydantic-ai names reasoning parts `thinking` and the response of tool call responses `result`.
    """
    if not isinstance(messages, list):
        return messages

    for message in messages:
        parts = message.get("parts") if isinstance(message, dict) else None

        for part in parts if isinstance(parts, list) else ():
            if not isinstance(part, dict):
                continue

            if part.get("type") == "thinking":
                part["type"] = "reasoning"

            if part.get("type") == "tool_call_response" and "response" not in part:
                part["response"] = part.pop("result", None)

    return messages


class Node(Protocol):
    """A span or a node of a pydantic-evals span tree, which the functions of exar read the attributes and children of."""

    @property
    def attributes(self) -> Mapping[str, object]: ...

    @property
    def children(self) -> Sequence[Node]: ...


def first_text(node: Node, key: str, /) -> tuple[Node, str] | None:
    """The first node, the given one or below it depth first, that holds a string under an attribute, and the string.

    Examples:
        >>> from datetime import datetime
        >>> now = datetime.now()
        >>> leaf = Span(name="b", span_id="2", start=now, end=now, attributes={"key": "x"})
        >>> root = Span(name="a", span_id="1", start=now, end=now, children=(leaf,))
        >>> first_text(root, "key") == (leaf, "x"), first_text(root, "other")
        (True, None)
    """
    if isinstance(value := node.attributes.get(key), str):
        return node, value

    for child in node.children:
        if (found := first_text(child, key)) is not None:
            return found

    return None


def _text(span: Span, key: str) -> str | None:
    value = span.attributes.get(key)

    return value if isinstance(value, str) else None


def attribute(span: Span, key: str, /) -> JsonEntry:
    """An attribute of a span, with JSON strings parsed, None if missing."""
    value = span.attributes.get(key)

    if not isinstance(value, str):
        return value

    try:
        return from_json(value)
    except ValueError:
        return value


def operation(span: Span, /) -> str | None:
    """`gen_ai.operation.name`, such as `chat`, `execute_tool`, or `invoke_agent`."""
    return _text(span, "gen_ai.operation.name")


def agent_name(span: Span, /) -> str | None:
    """`gen_ai.agent.name`."""
    return _text(span, "gen_ai.agent.name")


def workflow_name(span: Span, /) -> str | None:
    """`gen_ai.workflow.name`."""
    return _text(span, "gen_ai.workflow.name")


def error_type(span: Span, /) -> str | None:
    """`error.type`, such as the type of the exception that failed the span."""
    return _text(span, "error.type")


def invoked(span: Span, /) -> str | None:
    """The name of the agent or workflow an `invoke_agent` or `invoke_workflow` span invokes, see `NAME`."""
    key = NAME.get(operation(span) or "")

    return None if key is None else _text(span, key)


def tool_name(span: Span, /) -> str | None:
    """`gen_ai.tool.name`."""
    return _text(span, "gen_ai.tool.name")


def tool_call_arguments(span: Span, /) -> JsonEntry:
    """`gen_ai.tool.call.arguments`, parsed."""
    return attribute(span, "gen_ai.tool.call.arguments")


def parse_parts(data: bytes | str, /) -> list[MessagePart]:
    """The message parts of a JSON array as the spans record them, with binary data as base64."""
    return _PARTS.validate_json(data)


def input_messages(span: Span, /) -> list[InputMessage]:
    """`gen_ai.input.messages`, empty if missing."""
    return _INPUT.validate_json(
        to_json(_conform(attribute(span, "gen_ai.input.messages")) or [])
    )


def output_messages(span: Span, /) -> list[OutputMessage]:
    """`gen_ai.output.messages`, empty if missing."""
    return _OUTPUT.validate_json(
        to_json(_conform(attribute(span, "gen_ai.output.messages")) or [])
    )


def system_instructions(span: Span, /) -> list[SystemInstructionPart]:
    """`gen_ai.system_instructions`, empty if missing."""
    return _SYSTEM.validate_json(
        to_json(attribute(span, "gen_ai.system_instructions") or [])
    )


def usage(span: Span, /) -> Usage:
    """What the model calls of a span and every span below it consumed, see `_called`.

    It is the usage an invocation counted (`_counted`), else that of a model call itself
    and of every span below it.
    """
    if (counted := _counted(span.attributes)) is not None:
        return counted

    return sum((usage(child) for child in span.children), _called(span.attributes))


def agents(span: Span, /) -> tuple[str, ...]:
    """Names of the agents and workflows invoked at or below a span, in order of their first invocation."""
    return tuple(
        dict.fromkeys(
            name for child in span.walk() if (name := invoked(child)) is not None
        )
    )
