from collections.abc import Sequence
from contextlib import AbstractContextManager
from dataclasses import replace
from decimal import Decimal

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import TypeAdapter

from exar import agents, otel
from exar.agents import call, run
from exar.errors import Refused
from exar.policy import allow_all
from exar.typing import RunConfig, Span, Usage
from exar.workflows import Chain


async def length(task: str) -> int:
    return len(task)


async def test_capture_composes_with_the_host_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exported = InMemorySpanExporter()
    host = TracerProvider()
    host.add_span_processor(SimpleSpanProcessor(exported))
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: host)

    with trace.get_tracer("host").start_as_current_span("request"):
        recorded = await run(Chain(agents=[length]), "abc", RunConfig(policy=allow_all))

    assert otel.provider() is host
    assert [span.name for span in recorded.walk()] == [
        "invoke_workflow Chain",
        "invoke_agent length",
    ]
    assert {span.name for span in exported.get_finished_spans()} == {
        "request",
        "invoke_workflow Chain",
        "invoke_agent length",
    }


# pydantic-ai also records the messages and the output of a run on its agent span.
CONTENT = (
    "gen_ai.input.messages",
    "gen_ai.output.messages",
    "gen_ai.system_instructions",
    "pydantic_ai.all_messages",
    "final_result",
)


def redact(span: Span) -> Span:
    return replace(
        span,
        attributes={k: v for k, v in span.attributes.items() if k not in CONTENT},
    )


async def test_redact_drops_content() -> None:
    from pydantic_ai import Agent
    from pydantic_ai.models.test import TestModel

    from exar.eval.datasets import chat_messages
    from exar.pydantic_ai import PydanticAiAgent, instrumentation

    Agent.instrument_all(instrumentation())
    agent = Agent(TestModel(custom_output_text="secret"), instructions="Be terse.")
    recorded = await run(
        PydanticAiAgent(run=agent.run, name="agent"),
        "my secret",
        RunConfig(policy=allow_all, redact=redact),
    )
    [chat] = [span for span in recorded.walk() if otel.operation(span) == "chat"]

    assert recorded.output == "secret"
    assert (
        otel.input_messages(chat),
        otel.output_messages(chat),
        otel.system_instructions(chat),
    ) == ([], [], [])
    assert chat_messages(recorded) == []
    assert b"secret" not in TypeAdapter(Span).dump_json(recorded.root)


async def test_max_cost_counts_model_calls_as_they_return() -> None:
    cost: list[Decimal | None] = [Decimal(1)]

    async def spend(task: int) -> int:
        agents.spend(Usage(requests=1, cost=cost[0]))

        return task

    async def twice(task: int) -> int:
        return await call(spend, await call(spend, task))

    trace = await run(twice, 1, RunConfig(policy=allow_all, max_cost=Decimal("2.0")))

    assert otel.usage(trace.root).cost == 2

    with pytest.raises(Refused, match="The cost of 1 reached the maximum of 1.0"):
        await run(twice, 1, RunConfig(policy=allow_all, max_cost=Decimal("1.0")))

    # A model without a price, such as a self-hosted one, counts toward no cost limit.
    cost[0] = None
    unpriced = await run(twice, 1, RunConfig(policy=allow_all, max_cost=Decimal("1.0")))

    assert (otel.usage(unpriced.root).requests, otel.usage(unpriced.root).cost) == (
        2,
        None,
    )


async def test_a_trace_is_built_only_once_it_is_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: list[int] = []

    def tree(
        spans: Sequence[ReadableSpan],
        span_id: int,
        /,
        redact: otel.Redact | None = None,
    ) -> Span | None:
        built.append(1)

        return otel.tree(spans, span_id, redact)

    def capture(span: trace.Span, /) -> AbstractContextManager[otel.Capture]:
        captured.append(1)

        return otel.capture(span)

    monkeypatch.setattr(agents, "tree", tree)
    monkeypatch.setattr(agents, "capture", capture)

    async def double(x: int) -> int:
        return 2 * x

    captured: list[int] = []

    assert await call(double, 2) == 4
    assert built == [] and captured == []

    result = await run(double, 2, RunConfig(policy=allow_all))

    assert result.output == 4 and otel.agent_name(result.root) == "double"
    assert built == [1] and captured == [1]
