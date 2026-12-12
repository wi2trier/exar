"""Assessments of exar traces by pydantic-evals evaluators, and conversions between traces and span trees.

`evaluate` runs pydantic-evals evaluators on a trace, with the gold data of a `pydantic_evals.Case`,
through the public `pydantic_evals.online.run_evaluators` for evaluating stored runs.
The evaluators see the spans of the trace as `ctx.span_tree`, see `span_tree`,
so span-based evaluators such as `HasMatchingSpan` work on traces of every framework.
The `exar.typing.Assessment` keeps the trace with the evaluation results, which experience and learning curves summarize as a verdict.

Examples:
    >>> import asyncio
    >>> from pydantic_evals.evaluators import Contains, HasMatchingSpan
    >>> from exar.agents import run_sync
    >>> from exar.typing import RunConfig
    >>> from exar.policy import allow_all
    >>> async def capital(question: str) -> str:
    ...     return "Paris"
    >>> trace = run_sync(capital, "Capital of France?", RunConfig(policy=allow_all))
    >>> evaluators = [Contains(value="Paris"), HasMatchingSpan(query={"name_contains": "invoke_agent"})]
    >>> assessment = asyncio.run(evaluate(trace, evaluators))
    >>> assessment.verdict
    Verdict(score=1.0, passed=True, reason='')
"""

import statistics
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import ClassVar, override

from pydantic_evals import Case
from pydantic_evals.evaluators import (
    EvaluationResult,
    Evaluator,
    EvaluatorContext,
    EvaluatorFailure,
)
from pydantic_evals.online import run_evaluators
from pydantic_evals.otel import SpanNode, SpanTree

from ..otel import usage
from ..typing import Agent, Assessment, Effect, Evaluation, Span, Trace, Verdict

__all__ = [
    "Evaluate",
    "assess",
    "context",
    "evaluate",
    "span_tree",
    "verdict_of",
]


def _nodes(span: Span, trace_id: int) -> list[SpanNode]:
    node = SpanNode(
        name=span.name,
        trace_id=trace_id,
        span_id=int(span.span_id, 16),
        parent_span_id=None if span.parent_id is None else int(span.parent_id, 16),
        start_timestamp=span.start,
        end_timestamp=span.end,
        attributes=dict(span.attributes),
        status=span.status,
    )

    return [node, *(n for child in span.children for n in _nodes(child, trace_id))]


def span_tree(trace: Trace[object, object], /) -> SpanTree:
    """The spans of a trace as a pydantic-evals span tree.

    Examples:
        >>> from exar.agents import run_sync
        >>> from exar.typing import RunConfig
        >>> from exar.policy import allow_all
        >>> async def length(text: str) -> int:
        ...     return len(text)
        >>> tree = span_tree(run_sync(length, "abc", RunConfig(policy=allow_all)))
        >>> [node.name for node in tree]
        ['invoke_agent length']
    """
    tree = SpanTree()
    tree.add_spans(_nodes(trace.root, int(trace.id, 16)))

    return tree


def context[I, O, M](
    trace: Trace[I, O], /, case: Case[I, O, M] | None = None
) -> EvaluatorContext[I, O, M]:
    """The context of pydantic-evals evaluators for a trace, with the gold data of a case."""
    return EvaluatorContext[I, O, M](
        name=None if case is None else case.name,
        inputs=trace.task,
        metadata=None if case is None else case.metadata,
        expected_output=None if case is None else case.expected_output,
        output=trace.output,
        duration=(trace.root.end - trace.root.start).total_seconds(),
        _span_tree=span_tree(trace),
        attributes={},
        metrics={}
        if (cost := usage(trace.root).cost) is None
        else {"cost": float(cost)},
    )


def verdict_of(
    results: Sequence[EvaluationResult],
    failures: Sequence[EvaluatorFailure] = (),
    threshold: float = 0.5,
) -> Verdict:
    """The summary of the results of evaluators.

    The score is the mean of the scores, or else the share of passed assertions, 1 without either.
    It passes if no evaluator failed and every assertion holds,
    or without assertions if the score reaches the `threshold`,
    and the reason lists the reasons of the results and the failures.

    Examples:
        >>> verdict_of([EvaluationResult(name="exact", value=True, reason=None, source=None)])
        Verdict(score=1.0, passed=True, reason='')
    """
    scores = [
        float(result.value)
        for result in results
        if isinstance(result.value, int | float) and not isinstance(result.value, bool)
    ]
    assertions = [result.value for result in results if isinstance(result.value, bool)]
    values = scores or [float(value) for value in assertions]
    reasons = [
        *(f"{r.name}: {r.reason}" for r in results if r.reason),
        *(f"{f.name} failed: {f.error_message}" for f in failures),
    ]

    score = statistics.fmean(values) if values else 1.0
    holds = all(assertions) if assertions else score >= threshold

    return Verdict(
        score=score, passed=holds and not failures, reason="\n".join(reasons)
    )


async def evaluate[I, O, M](
    trace: Trace[I, O],
    evaluators: Sequence[Evaluator[I, O, M]] = (),
    /,
    *,
    case: Case[I, O, M] | None = None,
    threshold: float = 0.5,
) -> Assessment[I, O]:
    """Assesses a trace with pydantic-evals evaluators and those of a case, into an `exar.typing.Assessment`.

    Args:
        trace: The run.
        evaluators: The evaluators, such as those of a dataset.
        case: The case of the task, whose name, metadata, expected output, and evaluators apply.
        threshold: The least mean score that passes when no evaluator asserts.
    """
    results, failures = await run_evaluators(
        [*evaluators, *(() if case is None else case.evaluators)], context(trace, case)
    )

    return Assessment(
        trace=trace,
        verdict=verdict_of(results, failures, threshold),
        evaluations=tuple(
            Evaluation(name=result.name, value=result.value, reason=result.reason)
            for result in results
        ),
    )


async def assess[I, O, M](
    case: Case[I, O, M],
    run: Callable[[I], Awaitable[Trace[I, O]]],
    evaluators: Sequence[Evaluator[I, O, M]],
    threshold: float,
) -> Assessment[I, O]:
    """Solves the inputs of a case of a dataset and assesses the run with the evaluators of the dataset and the case."""
    return await evaluate(
        await run(case.inputs), evaluators, case=case, threshold=threshold
    )


@dataclass(slots=True, frozen=True, kw_only=True)
class Evaluate[I, O, M](Agent[Trace[I, O], Assessment[I, O]]):
    """An agent that assesses the trace of a run with pydantic-evals evaluators, see `evaluate`.

    It is the revise agent of an `exar.experience.CbrCycle`, which retains the assessed run.

    Args:
        evaluators: The evaluators.
        threshold: The least mean score that passes when no evaluator asserts.

    Examples:
        >>> from pydantic_evals.evaluators import Contains
        >>> from exar.agents import run_sync
        >>> from exar.typing import RunConfig
        >>> from exar.policy import allow_all
        >>> config = RunConfig(policy=allow_all)
        >>> async def capital(question: str) -> str:
        ...     return "Paris"
        >>> trace = run_sync(capital, "Capital of France?", config)
        >>> run_sync(Evaluate(evaluators=[Contains(value="Paris")]), trace, config).output.verdict.passed
        True
    """

    effect: ClassVar[Effect] = "read"
    evaluators: Sequence[Evaluator[I, O, M]]
    threshold: float = 0.5

    @override
    async def __call__(self, trace: Trace[I, O], /) -> Assessment[I, O]:
        return await evaluate(trace, self.evaluators, threshold=self.threshold)
