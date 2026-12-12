"""The supported BPMN elements, the agents that tasks call, and the index of a process graph."""

from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from datetime import timedelta
from functools import lru_cache
from xml.etree import ElementTree

from cbrkit.model.graph import (
    BpmnEdge,
    BpmnGraph,
    BpmnNode,
    BpmnValue,
    bpmn,
    bpmn_class,
    bpmn_document,
    bpmn_events,
    bpmn_text,
    from_bpmn,
    parse_bpmn,
)
from pydantic import TypeAdapter

__all__ = [
    "agent_of",
    "called_agents",
    "parse_process",
    "substitute_agents",
]


@lru_cache(maxsize=4096)
def parse_process(source: str | bytes, /) -> BpmnGraph:
    """The graph of a process from BPMN 2.0 XML, such as the content of a `.bpmn` file.

    The graphs of the latest 4096 sources are cached, so reading a process again, such as by an `exar.workflows.Bpmn` workflow that lists its agents and then binds them, parses it once.

    Raises:
        ValueError: If the source is no XML.
    """
    try:
        return from_bpmn(parse_bpmn(source))
    except ElementTree.ParseError as error:
        raise ValueError(f"The process is no valid XML: {error}") from error


type Kind = type[bpmn.TBaseElement]


def kind_of(value: BpmnValue, /) -> Kind:
    """The generated class of the element a node or edge value records."""
    return bpmn_class(bpmn_text(value, "type"))


def terminates(node: BpmnNode, /) -> bool:
    """Whether a node is a terminate end event, which ends its process or subprocess."""
    return issubclass(kind_of(node.value), bpmn.TEndEvent) and bpmn_events(
        node.value
    ) == ("terminate",)


def fails(node: BpmnNode, /) -> bool:
    """Whether a node is an error end event, which ends the run with an error."""
    return issubclass(kind_of(node.value), bpmn.TEndEvent) and bpmn_events(
        node.value
    ) == ("error",)


def waits(node: BpmnNode, /) -> bool:
    """Whether a node is a timer intermediate catch event."""
    return issubclass(
        kind_of(node.value), bpmn.TIntermediateCatchEvent
    ) and bpmn_events(node.value) == ("timer",)


def embeds(node: BpmnNode, /) -> bool:
    """Whether a node is an embedded subprocess, which leaves out transactions and ad hoc subprocesses."""
    return issubclass(kind_of(node.value), bpmn.SubProcess)


def calls_agent(node: BpmnNode, /) -> bool:
    """Whether a node is an ordinary task that invokes an agent."""
    kind = kind_of(node.value)

    return issubclass(kind, bpmn.TTask) and not issubclass(
        kind, bpmn.TSendTask | bpmn.TReceiveTask | bpmn.TScriptTask
    )


def agent_of(node: BpmnNode, /) -> str | None:
    """The agent a task calls, its `agent` attribute or else its name."""
    return bpmn_text(node.value, "agent") or bpmn_text(node.value, "name")


def agents_of(graph: BpmnGraph, /) -> Mapping[str, str]:
    """The agents that tasks call, see `agent_of`, by the ids of their tasks."""
    return {
        key: agent
        for key, node in graph.nodes.items()
        if calls_agent(node) and (agent := agent_of(node)) is not None
    }


def called_agents(graph: BpmnGraph, /, process: str | None = None) -> frozenset[str]:
    """Names of the agents the ordinary tasks of a document call, see `agent_of`.

    Args:
        graph: The document.
        process: The id of the only process to read, None for every process of the document.

    Examples:
        >>> from cbrkit.model.graph import from_bpmn, parse_bpmn
        >>> graph = from_bpmn(parse_bpmn('''
        ...     <definitions xmlns="http://www.omg.org/spec/BPMN/20100524/MODEL">
        ...       <process id="p"><task id="t" name="Write" agent="writer"/><task id="r" name="reviewer"/><sendTask id="s" name="Customer"/></process>
        ...     </definitions>
        ... '''))
        >>> sorted(called_agents(graph)), sorted(called_agents(substitute_agents(graph, {"writer": "author"})))
        (['reviewer', 'writer'], ['author', 'reviewer'])
    """
    return frozenset(
        agent
        for key, agent in agents_of(graph).items()
        if process is None or graph.nodes[key].value.get("process") == process
    )


def substitute_agents(graph: BpmnGraph, agents: Mapping[str, str], /) -> BpmnGraph:
    """The process with its tasks calling other agents, by the names of the agents they replace.

    The tasks get the new agent as their `agent` attribute, see `agent_of`,
    and everything else of the BPMN document of the process stays as it is.

    Raises:
        ValueError: If the process was not read from BPMN, see `cbrkit.model.graph.bpmn_document`.
    """
    renamed = {
        key: agents[agent] for key, agent in agents_of(graph).items() if agent in agents
    }

    def substitute[T](element: T) -> T:
        if isinstance(element, bpmn.TProcess | bpmn.TSubProcess):
            element = replace(
                element, flow_element=tuple(map(substitute, element.flow_element))
            )

        if isinstance(element, bpmn.TFlowNode) and element.id in renamed:
            return replace(
                element,
                other_attributes={
                    **element.other_attributes,
                    "agent": renamed[element.id],
                },
            )

        return element

    document = bpmn_document(graph)

    return from_bpmn(replace(document, choice=tuple(map(substitute, document.choice))))


_DURATION = TypeAdapter(timedelta)


def seconds_of(node: BpmnNode, /) -> float:
    """The ISO 8601 `timeDuration` of a timer event in seconds.

    Raises:
        ValueError: If the timer has none or it is no duration.
    """
    return _DURATION.validate_python(node.value.get("timeDuration")).total_seconds()


def _walk(elements: Iterable[bpmn.TFlowElement], /) -> Iterator[bpmn.TFlowElement]:
    """The flow elements of a process or subprocess and of the subprocesses in it."""
    for element in elements:
        yield element

        if isinstance(element, bpmn.TSubProcess):
            yield from _walk(element.flow_element)


def _scope(node: BpmnNode, /) -> tuple[str | None, str | None]:
    return bpmn_text(node.value, "process"), bpmn_text(node.value, "parent")


type _Adjacency = dict[str, list[BpmnEdge]]


def _flows(
    graph: BpmnGraph, nodes: Collection[str], /
) -> tuple[_Adjacency, _Adjacency, list[str]]:
    """Index the selected sequence flows and report problems in document order."""
    outgoing: _Adjacency = {key: [] for key in nodes}
    incoming: _Adjacency = {key: [] for key in nodes}
    problems: list[str] = []

    for key, edge in graph.edges.items():
        kind = kind_of(edge.value)

        if not issubclass(kind, bpmn.TSequenceFlow):
            if issubclass(kind, bpmn.TMessageFlow):
                problems.append(f"Unsupported message flow {key!r}")

            continue

        source, target = edge.source, edge.target
        leaving, entering = outgoing.get(source.key), incoming.get(target.key)

        # Ports and conditions still need invalid flows within the selected process.
        if leaving is not None and entering is not None:
            leaving.append(edge)
            entering.append(edge)
        elif leaving is None and entering is None:
            continue

        if _scope(source) != _scope(target):
            problems.append(
                f"Sequence flow {key!r} crosses process or subprocess boundaries"
            )
        elif not all(
            issubclass(kind_of(end.value), bpmn.TFlowNode) for end in (source, target)
        ):
            problems.append(f"Sequence flow {key!r} must connect flow nodes")

    return outgoing, incoming, problems


@dataclass(slots=True, frozen=True, kw_only=True)
class Index:
    """The selected process and its sequence flows and start events.

    Args:
        nodes: The nodes of the selected process by ID, those of its subprocesses included.
        outgoing: The sequence flows that leave a node.
        incoming: The sequence flows that enter a node.
        flow_problems: Problems of the flows in document order.
        starts: The start events by the subprocess they start, None for the process itself.
        referencing: The ids of the events that refer to event definitions of the document.
    """

    nodes: Mapping[str, BpmnNode]
    outgoing: Mapping[str, list[BpmnEdge]]
    incoming: Mapping[str, list[BpmnEdge]]
    flow_problems: list[str]
    starts: Mapping[str | None, list[BpmnNode]]
    referencing: frozenset[str]

    @classmethod
    def build(cls, graph: BpmnGraph, process: str | None = None) -> Index:
        """The index of one process of a document, the only one without a `process`.

        Raises:
            ValueError: If the graph was not read from BPMN, see `cbrkit.model.graph.bpmn_document`,
                or the document does not identify a unique process.
        """
        processes = [
            item
            for item in bpmn_document(graph).choice
            if isinstance(item, bpmn.TProcess)
        ]

        if len({item.id for item in processes}) != len(processes):
            raise ValueError("The document has duplicate process IDs")

        if process is not None:
            processes = [item for item in processes if item.id == process]

            if not processes:
                raise ValueError(f"The document has no process {process!r}")

        if len(processes) != 1:
            raise ValueError(
                "Name the process to run unless the document has exactly one"
            )

        (chosen,) = processes

        own = {
            key: node
            for key, node in graph.nodes.items()
            if "process" in node.value and node.value["process"] == chosen.id
        }
        outgoing, incoming, flow_problems = _flows(graph, own)
        starts: dict[str | None, list[BpmnNode]] = {}

        for node in own.values():
            if issubclass(kind_of(node.value), bpmn.TStartEvent):
                starts.setdefault(bpmn_text(node.value, "parent"), []).append(node)

        return cls(
            nodes=own,
            outgoing=outgoing,
            incoming=incoming,
            flow_problems=flow_problems,
            starts=starts,
            referencing=frozenset(
                element.id
                for element in _walk(chosen.flow_element)
                if isinstance(element, bpmn.TCatchEvent | bpmn.TThrowEvent)
                and element.event_definition_ref
                and element.id is not None
            ),
        )
