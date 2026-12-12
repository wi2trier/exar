"""The agent that runs a BPMN process as a pydantic-graph graph."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, override

from cbrkit.model.graph import BpmnGraph, bpmn_document, render_bpmn
from opentelemetry import trace
from pydantic_graph import Graph

from ..agents import Workflow
from ..otel import Node, first_text
from ..schema import Derived, derive
from ..typing import Agent, Trace
from ._graph import Deps, State
from ._validate import check

__all__ = ["PROCESS", "PROCESS_ID", "BpmnProcess", "recorded"]

PROCESS = "exar.bpmn.process"
"""Span attribute of the process of a run as BPMN XML, on the span of the invocation of a `BpmnProcess`."""
PROCESS_ID = "exar.bpmn.process_id"
"""Span attribute of the id of the process of a run, next to `PROCESS`, for runs of documents with several processes."""


def recorded(run: Trace[object, object] | Node, /) -> str | None:
    """Return the BPMN XML of the first process recorded by a run."""
    root = run.root if isinstance(run, Trace) else run
    found = first_text(root, PROCESS)

    return None if found is None else found[1]


@dataclass(slots=True, frozen=True, kw_only=True)
class BpmnProcess[S](Workflow[S, S]):
    """An agent that runs a BPMN process over a typed state, see the module for the supported elements.

    The task is the initial state, a frozen pydantic model or dataclass `state`, and the output the final state.
    Every task invokes the agent named by its `agent` attribute or else its name with the current state,
    through `exar.agents.call`, and its result updates the state by one rule:
    an `S` replaces the state, a mapping updates the fields it names,
    and any other value updates the field that `outputs` names for the task, which fails without one.
    Updates are validated against `S`, so unknown fields and invalid values raise.
    Parallel branches share the state, each update applies to the state at the time it finishes,
    so branches should update the fields they own with mappings rather than replace the state.

    Conditions of sequence flows are expressions of simpleeval over the state as it left the source of the flow,
    with the fields of the state as names, the default functions of simpleeval and `functions`,
    and attribute access to the fields of nested models and dataclasses and to safe attributes of builtins,
    in Python or without a language.
    Exclusive gateways take the first flow whose condition holds,
    parallel gateways take all outgoing flows.
    Joining gateways are pydantic-graph joins that wait for every token of the closest fork they follow,
    so a process has to be structured, with every join dominated by a fork that it is part of every cycle with.

    The executable subset has one plain start event per process and subprocess,
    plain, terminate, and error end events, ordinary agent tasks, timer intermediate catch events,
    embedded subprocesses, and exclusive and parallel gateways.
    Subprocesses run over the same state, timers sleep for their `timeDuration`,
    a terminate end event ends its process or subprocess and cancels its other branches,
    and an error end event ends the run with an `exar.errors.AgentError` of its error reference.
    Other executable BPMN constructs are rejected.
    Loops of the flow are bounded by the limits of the run, see `exar.typing.RunConfig`.

    The process is validated and compiled into a pydantic-graph graph once, when it is created,
    including the names of its conditions against the fields of the state.
    A run records the process as BPMN XML under `PROCESS` on the span of its invocation,
    so it has to be invoked through `exar.agents.call` or `exar.agents.run`,
    and every executed task and event, and every decision of a gateway, is a span below it
    that names the id of its node under `NODE` and the ids of the sequence flows it took under `FLOWS`.
    pydantic-graph instruments the graph and its nodes for Logfire as well.

    Args:
        graph: The process, as constructed by `cbrkit.model.graph.from_bpmn`.
        state: The type of the state, a pydantic model or dataclass.
        process: The id of the process of the document to run, which may be left out if it has only one.
        agents: The agents the tasks invoke by name.
        functions: The functions of conditions besides the default ones of simpleeval.
        outputs: The fields of the state that plain results update, by the id of the task.

    Returns:
        The final state.

    Raises:
        exar.errors.ProcessError: On creation if the graph was not read from BPMN or the process has problems, see `validate`,
            such as unsupported elements or constructs, unknown agents, unknown names in conditions,
            unreachable elements, loops without an activity, a join that no fork dominates,
            or `outputs` of unknown tasks or fields,
            on a run if no outgoing flow of an activity or gateway applies, a task without `outputs` returns a plain value,
            or an update does not fit the state.
        exar.errors.AgentError: On a run if an error end event is reached.
        TypeError: On a run if the task is no `state`.
    """

    graph: BpmnGraph
    state: type[S]
    process: str | None = None
    agents: Mapping[str, Agent[S, Any]] = field(default_factory=dict)
    functions: Mapping[str, Callable[..., object]] = field(default_factory=dict)
    outputs: Mapping[str, str] = field(default_factory=dict)
    _bpmn: Derived[str] = field(init=False, repr=False, compare=False)
    _flow: Derived[Graph[State[S], Deps[S], None, None]] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        derive(
            self,
            _bpmn=render_bpmn(bpmn_document(self.graph)),
            _flow=check(
                self.graph,
                self.agents,
                self.functions,
                self.state,
                self.process,
                self.outputs,
            ),
        )

    def render(self) -> str:
        """The graph that runs the process as a Mermaid state diagram."""
        return self._flow.render()

    @override
    async def __call__(self, task: S, /) -> S:
        span = trace.get_current_span()

        if span.is_recording():
            span.set_attribute(PROCESS, self._bpmn)

            if self.process is not None:
                span.set_attribute(PROCESS_ID, self.process)

        if not isinstance(task, self.state):
            raise TypeError(
                f"The task is a {type(task).__name__}, not the state type {self.state.__name__}"
            )

        state = State.of(task, self.state)

        await self._flow.run(state=state, deps=Deps[S](agents=self.agents))

        return state.value
