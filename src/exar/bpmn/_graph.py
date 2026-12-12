"""The compilation of a BPMN process into a pydantic-graph graph."""

from collections.abc import (
    Awaitable,
    Callable,
    Mapping,
    Sequence,
)
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import anyio
from cbrkit.model.graph import BpmnEdge, BpmnNode, bpmn, bpmn_text
from opentelemetry.trace import Span
from pydantic import TypeAdapter
from pydantic_graph import (
    Graph,
    GraphBuilder,
    Join,
    Step,
    StepContext,
    reduce_null,
)
from pydantic_graph.node_types import DestinationNode, SourceNode
from pydantic_graph.paths import EdgePathBuilder, PathBuilder

from .._shared.family import adapter
from ..agents import call
from ..errors import AgentError
from ..otel import SCOPE, provider
from ..typing import Agent
from ._conditions import fields
from ._elements import (
    Index,
    agent_of,
    calls_agent,
    embeds,
    fails,
    kind_of,
    seconds_of,
    terminates,
    waits,
)

__all__ = ["FLOWS", "NODE", "Deps", "State", "compile_process"]

NODE = "exar.bpmn.node"
"""Span attribute of the id of a BPMN node, on the span of its execution or decision."""
FLOWS = "exar.bpmn.flows"
"""Span attribute of the ids of the sequence flows a node took, on the span of its decision."""


@dataclass(slots=True, kw_only=True)
class State[S]:
    """The state of a run, the graph state of pydantic-graph, which the results of its steps update.

    Args:
        value: The current state.
        adapter: Validates the updated states.
        fields: The fields of the state.
    """

    value: S
    adapter: TypeAdapter[S]
    fields: tuple[str, ...]

    @classmethod
    def of(cls, value: S, kind: type[S], /) -> State[S]:
        """The state of a run that starts with a value of a type.

        Raises:
            TypeError: If the type is neither a pydantic model nor a dataclass.
        """
        if (names := fields(kind)) is None:
            raise TypeError(
                f"The state type {kind.__name__} is neither a pydantic model nor a dataclass"
            )

        return cls(value=value, adapter=adapter(kind), fields=names)

    def update(self, key: str, result: object, output: str | None) -> None:
        """Updates the state by the result of a node, see `exar.bpmn.BpmnProcess`.

        Args:
            key: The id of the node.
            result: Replaces the state if it is one, updates the fields it names if it is a mapping,
                and else the field `output`.
            output: The field that a plain result updates, None if the node has none.
        """
        if isinstance(result, type(self.value)):
            self.value = result

            return

        if isinstance(result, Mapping):
            changes: Mapping[str, object] = result
        elif output is None:
            raise ValueError(
                f"{key!r} returned a plain {type(result).__name__}, but `outputs` names no field for it"
            )
        else:
            changes = {output: result}

        if unknown := [name for name in changes if name not in self.fields]:
            raise ValueError(
                f"{key!r} updates unknown fields of the state: {', '.join(map(str, unknown))}"
            )

        current = {name: getattr(self.value, name) for name in self.fields}
        self.value = self.adapter.validate_python({**current, **changes})


@dataclass(slots=True, frozen=True, kw_only=True)
class Deps[S]:
    """The agents that the process tasks invoke."""

    agents: Mapping[str, Agent[S, object]]


type _Context[S] = StepContext[State[S], Deps[S], object]
# The handled type of pydantic-graph nodes is contravariant, so only `Any` fits every node.
type _Destination[S] = DestinationNode[State[S], Deps[S], Any]
type _Source[S] = SourceNode[State[S], Deps[S], Any]
type _Step[S] = Step[State[S], Deps[S], object, None]
type _Action[S] = Callable[[_Context[S]], Awaitable[None]]


def _current[S](ctx: _Context[S]) -> S:
    """The current state, the input of every node after a step."""
    return ctx.state.value


def _span(node: BpmnNode, /) -> AbstractContextManager[Span]:
    """The span of a node that runs or decides, which records its id."""
    return (
        provider()
        .get_tracer(SCOPE)
        .start_as_current_span(f"bpmn {node.key}", attributes={NODE: node.key})
    )


def _exhaustive(
    key: str, holds: Callable[[object], bool], /
) -> Callable[[object], bool]:
    """The last condition of a decision, which raises if it fails as well, since no flow applies."""

    def check(state: object) -> bool:
        if not holds(state):
            raise ValueError(f"No outgoing sequence flow of {key!r} applies")

        return True

    return check


def _taking[S](node: BpmnNode, flow: BpmnEdge, ctx: _Context[S]) -> S:
    """Record the exclusive gateway's chosen flow."""
    with _span(node) as span:
        span.set_attribute(FLOWS, [flow.key])

    return _current(ctx)


@dataclass(slots=True, kw_only=True)
class _Compiler[S]:
    """Builds the graph of a process or embedded subprocess.

    Tasks, timers, error end events, and subprocesses become steps,
    parallel gateways fork or join tokens, and exclusive gateways decide over the state.
    Steps and joins are connected to what follows them only after the nodes before them,
    so the decision of a gateway is complete before a loop leads back to it.

    Raises:
        ValueError: If a token loops without reaching a step or join, no end event can be reached,
            or pydantic-graph rejects the graph, such as a join that no fork dominates.
    """

    index: Index
    conditions: Mapping[str, Callable[[object], bool]]
    outputs: Mapping[str, str]
    parent: str | None = None
    builder: GraphBuilder[State[S], Deps[S], None, None] = field(init=False)
    entries: dict[str, Sequence[_Destination[S]]] = field(default_factory=dict)
    end: Join[State[S], Deps[S], object, None] | None = None
    ended: bool = False
    pending: list[Callable[[], None]] = field(default_factory=list)
    visited: set[str] = field(default_factory=set)
    routing: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.builder = GraphBuilder(
            name=self.parent or "process", state_type=State[S], deps_type=Deps[S]
        )

    def build(self) -> Graph[State[S], Deps[S], None, None]:
        (start,) = self.index.starts[self.parent]
        self.connect(self.builder.start_node, self.entry(start))

        while self.pending:
            self.pending.pop()()

        if not self.ended:
            raise ValueError(
                "The process reaches no end event"
                if self.parent is None
                else f"The subprocess {self.parent!r} reaches no end event"
            )

        return self.builder.build()

    def edge(self, source: _Source[S]) -> EdgePathBuilder[State[S], Deps[S], Any]:
        # `GraphBuilder.edge_from` types its sources by an alias of the class that ty does not specialize yet,
        # so the builder it returns is made directly.
        return EdgePathBuilder(
            sources=[source], path_builder=PathBuilder(working_items=[])
        )

    def connect(
        self, source: _Source[S], destinations: Sequence[_Destination[S]]
    ) -> None:
        self.builder.add(self.edge(source).transform(_current).to(*destinations))

    def ends(self) -> _Destination[S]:
        """The join of the tokens that reach plain end events, after which the run ends."""
        self.ended = True

        if self.end is None:
            self.end = self.builder.join(reduce_null, initial=None)
            self.builder.add(self.edge(self.end).to(self.builder.end_node))

        return self.end

    def entry(self, node: BpmnNode) -> Sequence[_Destination[S]]:
        """The nodes a token that reaches a BPMN node goes to."""
        if (entry := self.entries.get(node.key)) is not None:
            return entry

        self.visited.add(node.key)
        kind = kind_of(node.value)

        if (
            issubclass(kind, bpmn.TParallelGateway)
            and len(self.index.incoming[node.key]) > 1
        ):
            join = self.builder.join(
                reduce_null,
                initial=None,
                node_id=node.key,
                preferred_parent_fork="closest",
            )
            self.entries[node.key] = [join]
            self.pending.append(lambda: self.connect(join, self.route(node)))
        elif (step := self.step(node)) is not None:
            self.entries[node.key] = [step]
            self.pending.append(lambda: self.connect(step, self.route(node)))
        elif terminates(node):
            self.ended = True
            self.entries[node.key] = [self.builder.end_node]
        elif issubclass(kind, bpmn.TEndEvent):
            self.entries[node.key] = [self.ends()]
        elif node.key in self.routing:
            raise ValueError(
                f"A token loops through {node.key!r} without reaching an activity"
            )
        else:
            self.routing.add(node.key)
            self.entries[node.key] = self.route(node)
            self.routing.discard(node.key)

        return self.entries[node.key]

    def route(self, node: BpmnNode) -> Sequence[_Destination[S]]:
        """The nodes a token that leaves a BPMN node by its outgoing flows goes to.

        Parallel gateways take all flows, exclusive gateways take the first whose condition holds.
        An exclusive gateway takes its default flow if no condition holds.
        """
        flows = self.index.outgoing[node.key]

        if not flows:
            return [self.ends()]

        if not issubclass(kind_of(node.value), bpmn.TExclusiveGateway):
            return [entry for flow in flows for entry in self.entry(flow.target)]

        default = node.value.get("default")

        decision = self.builder.decision(node_id=node.key)

        ordered = sorted(flows, key=lambda flow: flow.key == default)

        for flow in ordered:
            holds = self.conditions.get(flow.key)

            if holds is not None and flow is ordered[-1]:
                holds = _exhaustive(node.key, holds)

            decision = decision.branch(
                self.builder.match(object, matches=holds)
                .transform(partial(_taking, node, flow))
                .to(*self.entry(flow.target))
            )

        return [decision]

    def step(self, node: BpmnNode) -> _Step[S] | None:
        """The step of a node that does something, None for routing nodes."""
        if (action := self.action(node)) is None:
            return None

        async def perform(ctx: _Context[S]) -> None:
            with _span(node):
                await action(ctx)

        return self.builder.step(perform, node_id=node.key)

    def action(self, node: BpmnNode) -> _Action[S] | None:
        """What a node does, None for routing nodes."""
        if calls_agent(node):
            name = agent_of(node) or node.key
            output = self.outputs.get(node.key)

            async def action(ctx: _Context[S]) -> None:
                result = await call(ctx.deps.agents[name], ctx.state.value, name=name)
                ctx.state.update(node.key, result, output)

        elif embeds(node):
            graph = _Compiler[S](
                index=self.index,
                conditions=self.conditions,
                outputs=self.outputs,
                parent=node.key,
                visited=self.visited,
            ).build()

            async def action(ctx: _Context[S]) -> None:
                await graph.run(state=ctx.state, deps=ctx.deps)

        elif waits(node):
            seconds = seconds_of(node)

            async def action(ctx: _Context[S]) -> None:
                await anyio.sleep(seconds)

        elif fails(node):
            error = (
                bpmn_text(node.value, "errorRef")
                or bpmn_text(node.value, "name")
                or node.key
            )

            async def action(ctx: _Context[S]) -> None:
                raise AgentError(error)

        else:
            return None

        return action


def compile_process[S](
    index: Index,
    conditions: Mapping[str, Callable[[object], bool]],
    outputs: Mapping[str, str],
    /,
) -> Graph[State[S], Deps[S], None, None]:
    """The graph of the process of an index, whose runs end when no token is left or a terminate end event is reached.

    The results of tasks update the state, plain ones the field `outputs` names by node id.
    Subprocesses run their graphs over the same state, and error end events raise an `AgentError`.

    Raises:
        ValueError: If the process or a subprocess is degenerate, see `_Compiler`,
            or a flow node cannot be reached from a start event.
    """
    compiler = _Compiler[S](
        index=index,
        conditions=conditions,
        outputs=outputs,
    )
    flow = compiler.build()

    if unreachable := [
        key
        for key, node in index.nodes.items()
        if issubclass(kind_of(node.value), bpmn.TFlowNode)
        and key not in compiler.visited
    ]:
        raise ValueError(f"Unreachable elements: {', '.join(map(repr, unreachable))}")

    return flow
