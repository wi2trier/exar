"""Validation and compilation of the executable BPMN subset."""

from collections.abc import Callable, Collection, Mapping
from types import MappingProxyType

from cbrkit.model.graph import BpmnGraph, BpmnNode, bpmn, bpmn_events, bpmn_text
from pydantic_graph import Graph

from ..errors import ProcessError
from ._conditions import condition, fields
from ._elements import (
    Index,
    Kind,
    agent_of,
    calls_agent,
    embeds,
    kind_of,
    seconds_of,
    waits,
)
from ._graph import Deps, State, compile_process

_EVENTS: Mapping[Kind, tuple[tuple[str, ...], ...]] = MappingProxyType(
    {
        bpmn.TStartEvent: ((),),
        bpmn.TEndEvent: ((), ("terminate",), ("error",)),
        bpmn.TIntermediateCatchEvent: (("timer",),),
    }
)
"""The supported event definitions of every event class, empty for plain events."""
_METADATA = (bpmn.TDataObjectReference, bpmn.TDataStoreReference, bpmn.TParticipant)


def validate(
    graph: BpmnGraph,
    agents: Collection[str] | None,
    functions: Mapping[str, Callable[..., object]],
    /,
    *,
    state: type | None = None,
    process: str | None = None,
    outputs: Mapping[str, str] = MappingProxyType({}),
) -> list[str]:
    """Return the problems that keep a process from running.

    Its elements, agents, timers, and conditions are checked first,
    and only a process without such problems is compiled to find structural ones,
    such as elements no start event reaches, loops without an activity, or joins that no fork dominates.
    Constructs that exar does not run are problems rather than ignored:
    messages, boundary events, inclusive and event-based gateways, loop and multi-instance activities,
    compensation activities, event subprocesses, call activities of other processes,
    and conditions in another language than Python.

    Args:
        graph: The process.
        agents: Names of the available agents, None to skip this check.
        functions: The functions of the conditions besides the default ones of simpleeval.
        state: The type of the state, a pydantic model or dataclass,
            which the names of conditions and `outputs` are checked against, None to skip these checks.
        process: The id of the process of the document to check, see `exar.bpmn.BpmnProcess`.
        outputs: The fields that plain results update by node id, see `exar.bpmn.BpmnProcess`.

    Returns:
        A description of every problem, empty if there is none.

    Examples:
        >>> from cbrkit.model.graph import from_bpmn, parse_bpmn
        >>> graph = from_bpmn(parse_bpmn('''
        ...     <definitions xmlns="http://www.omg.org/spec/BPMN/20100524/MODEL">
        ...       <process id="p">
        ...         <startEvent id="s"/>
        ...         <task id="t" name="writer"/>
        ...         <complexGateway id="g"/>
        ...         <endEvent id="e"/>
        ...         <sequenceFlow id="f1" sourceRef="s" targetRef="t"/>
        ...         <sequenceFlow id="f2" sourceRef="t" targetRef="e">
        ...           <conditionExpression>x &gt;</conditionExpression>
        ...         </sequenceFlow>
        ...       </process>
        ...     </definitions>
        ... '''))
        >>> for problem in validate(graph, ["reviewer"], {}):
        ...     print(problem)
        Task 't' calls the unknown agent 'writer'
        Unsupported element complexGateway 'g'
        Condition of 'f2' requires an exclusive gateway
        Condition of 'f2': Invalid condition 'x >'
    """
    try:
        _ = check(graph, agents, functions, state, process, outputs)
    except ProcessError as error:
        return error.problems

    return []


def check[S](
    graph: BpmnGraph,
    agents: Collection[str] | None,
    functions: Mapping[str, Callable[..., object]],
    state: type[S] | None,
    process: str | None,
    outputs: Mapping[str, str],
    /,
) -> Graph[State[S], Deps[S], None, None]:
    """Return the graph of a process without problems, see `validate`.

    Raises:
        exar.errors.ProcessError: If the process has problems.
    """
    try:
        index = Index.build(graph, process)
    except ValueError as error:
        raise ProcessError([str(error)]) from error

    names = None if state is None else fields(state)
    conditions, condition_problems = _conditions(index, functions, names)

    if problems := [
        *_scopes(index),
        *_outputs(index, state, names, outputs),
        *_nodes(index, agents),
        *_flows(graph, index),
        *condition_problems,
    ]:
        raise ProcessError(problems)

    try:
        return compile_process(index, conditions, outputs)
    except ValueError as error:
        raise ProcessError([str(error)]) from error


def _scopes(index: Index) -> list[str]:
    """The problems of the start events of the process and its subprocesses."""
    problems: list[str] = []

    if len(index.starts.get(None, ())) != 1:
        problems.append("The process must have exactly one top-level start event")

    problems.extend(
        f"The subprocess {key!r} must have exactly one start event"
        for key, node in index.nodes.items()
        if embeds(node) and len(index.starts.get(key, ())) != 1
    )

    return problems


def _outputs(
    index: Index,
    state: type | None,
    names: tuple[str, ...] | None,
    outputs: Mapping[str, str],
) -> list[str]:
    """The problems of the state type and of the fields that the results of tasks update."""
    problems: list[str] = []

    if state is not None and names is None:
        problems.append(
            f"The state type {state.__name__} is neither a pydantic model nor a dataclass"
        )

    for key, name in outputs.items():
        if names is not None and name not in names:
            problems.append(
                f"Outputs name the field {name!r} of {key!r}, which the state lacks"
            )

        if key not in index.nodes or not calls_agent(index.nodes[key]):
            problems.append(f"Outputs name {key!r}, which is no task")

    return problems


def _nodes(index: Index, agents: Collection[str] | None) -> list[str]:
    """The problems of the elements of the process and its subprocesses."""
    problems: list[str] = []

    for key, node in index.nodes.items():
        if issubclass(kind_of(node.value), _METADATA):
            continue

        if not _supported(node):
            problems.append(f"Unsupported element {node.value['type']} {key!r}")

            continue

        problems.extend(
            [
                *_activity(key, node),
                *_ports(index, key, node),
                *_gateway(index, key, node),
                *_task(key, node, agents),
                *_event(index, key, node),
            ]
        )

    return problems


def _supported(node: BpmnNode, /) -> bool:
    """Whether the process runs an element, where subprocesses must be embedded ones."""
    if embeds(node):
        return node.value.get("triggeredByEvent") != "true"

    return calls_agent(node) or issubclass(
        kind_of(node.value),
        (*_EVENTS, bpmn.TExclusiveGateway, bpmn.TParallelGateway),
    )


def _activity(key: str, node: BpmnNode, /) -> list[str]:
    if (
        node.value.get("loop") is not None
        or node.value.get("isForCompensation") == "true"
    ):
        return [f"Unsupported activity characteristics of {key!r}"]

    return []


def _ports(index: Index, key: str, node: BpmnNode, /) -> list[str]:
    """The problems of the sequence flows that enter and leave an element."""
    kind = kind_of(node.value)
    start = issubclass(kind, bpmn.TStartEvent)
    end = issubclass(kind, bpmn.TEndEvent)
    incoming, outgoing = index.incoming[key], index.outgoing[key]
    problems: list[str] = []

    if start == bool(incoming):
        problems.append(f"Invalid incoming sequence flows of {key!r}")

    if end == bool(outgoing):
        problems.append(f"Invalid outgoing sequence flows of {key!r}")

    if not (end or issubclass(kind, bpmn.TGateway)) and len(outgoing) > 1:
        problems.append(f"Element {key!r} cannot split sequence flows")

    return problems


def _gateway(index: Index, key: str, node: BpmnNode, /) -> list[str]:
    """The problems of the default flow and the conditions of the flows of a gateway."""
    kind = kind_of(node.value)

    if not issubclass(kind, bpmn.TGateway):
        return []

    outgoing = index.outgoing[key]
    default = node.value.get("default")
    exclusive = issubclass(kind, bpmn.TExclusiveGateway)
    problems: list[str] = []

    if default is not None and (
        not exclusive or default not in {edge.key for edge in outgoing}
    ):
        problems.append(f"Invalid default sequence flow of {key!r}")

    if exclusive and len(outgoing) > 1:
        problems.extend(
            f"Sequence flow {edge.key!r} needs a condition or must be the default"
            for edge in outgoing
            if edge.key != default and bpmn_text(edge.value, "condition") is None
        )

    return problems


def _task(key: str, node: BpmnNode, agents: Collection[str] | None, /) -> list[str]:
    """The problems of the agent that a task calls."""
    if not calls_agent(node):
        return []

    if (agent := agent_of(node)) is None:
        return [f"Task {key!r} names no agent"]

    if agents is not None and agent not in agents:
        return [f"Task {key!r} calls the unknown agent {agent!r}"]

    return []


def _event(index: Index, key: str, node: BpmnNode, /) -> list[str]:
    """The problems of the event definitions and the timer of an event."""
    kind = kind_of(node.value)
    permitted = next(
        (events for base, events in _EVENTS.items() if issubclass(kind, base)), None
    )

    if permitted is None:
        return []

    if key in index.referencing or bpmn_events(node.value) not in permitted:
        return [f"Unsupported event definition of {key!r}"]

    if waits(node):
        try:
            _ = seconds_of(node)
        except ValueError:
            return [f"Timer {key!r} needs an ISO 8601 timeDuration"]

    return []


def _scope(node: BpmnNode, /) -> tuple[str | None, str | None]:
    return bpmn_text(node.value, "process"), bpmn_text(node.value, "parent")


def _flows(graph: BpmnGraph, index: Index, /) -> list[str]:
    """The problems of the flows between the elements of the process.

    Data associations are no flows of tokens and left alone.
    """
    problems: list[str] = []

    for key, edge in graph.edges.items():
        kind = kind_of(edge.value)
        ends = (edge.source, edge.target)

        if issubclass(kind, bpmn.TMessageFlow):
            problems.append(f"Unsupported message flow {key!r}")
        elif not issubclass(kind, bpmn.TSequenceFlow) or not any(
            end.key in index.nodes for end in ends
        ):
            continue
        elif _scope(edge.source) != _scope(edge.target):
            problems.append(
                f"Sequence flow {key!r} crosses process or subprocess boundaries"
            )
        elif not all(issubclass(kind_of(end.value), bpmn.TFlowNode) for end in ends):
            problems.append(f"Sequence flow {key!r} must connect flow nodes")

    return problems


def _conditions(
    index: Index,
    functions: Mapping[str, Callable[..., object]],
    names: tuple[str, ...] | None,
    /,
) -> tuple[dict[str, Callable[[object], bool]], list[str]]:
    """The conditions of the sequence flows by their ids and the problems of them."""
    conditions: dict[str, Callable[[object], bool]] = {}
    problems: list[str] = []

    for edges in index.outgoing.values():
        for edge in edges:
            if (text := bpmn_text(edge.value, "condition")) is None:
                continue

            key = edge.key
            language = bpmn_text(edge.value, "language")

            if not issubclass(kind_of(edge.source.value), bpmn.TExclusiveGateway):
                problems.append(f"Condition of {key!r} requires an exclusive gateway")

            if edge.source.value.get("default") == key:
                problems.append(f"Default flow {key!r} cannot have a condition")

            if language and language.lower() != "python":
                problems.append(
                    f"Condition of {key!r} is written in {language!r}, not Python"
                )

            try:
                conditions[key] = condition(text, functions, names)
            except ValueError as error:
                problems.append(f"Condition of {key!r}: {error}")

    return conditions, problems
