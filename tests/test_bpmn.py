from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import anyio
import pydantic_graph.graph_builder
import pytest
from cbrkit.model.graph import BpmnGraph, from_bpmn, parse_bpmn
from opentelemetry import trace
from pydantic import BaseModel, ConfigDict
from simpleeval import InvalidExpression

from exar import otel
from exar.agents import run
from exar.bpmn import (
    FLOWS,
    NODE,
    BpmnProcess,
    called_agents,
    parse_process,
    validate,
)
from exar.bpmn._conditions import condition
from exar.errors import AgentError, ProcessError
from exar.experience import Trajectory
from exar.otel import provider
from exar.policy import allow_all
from exar.typing import Agent, RunConfig

DATA = Path(__file__).parent / "data"


class State(BaseModel):
    """The state of every test process."""

    model_config = ConfigDict(frozen=True)

    task: str = ""
    score: float = 0.0
    published: bool = False
    verdict: str | None = None
    web: int = 0
    papers: int = 0
    summary: int = 0
    done: bool = False
    revisions: int = 0
    needs_revision: bool = False


type Handler = Agent[State, object]


@dataclass(slots=True, frozen=True, kw_only=True)
class FakeContext:
    """Records the invoked agents."""

    agents: Mapping[str, Handler] = field(default_factory=dict)
    calls: list[str] = field(default_factory=list)

    def agent(self, name: str) -> Agent[State, object]:
        async def invoke(state: State, /) -> object:
            self.calls.append(name)

            return await self.agents[name](state)

        return invoke


def returns(value: object, delay: float = 0) -> Handler:
    async def handler(state: State) -> object:
        await anyio.sleep(delay)

        return value

    return handler


async def done(state: State) -> object:
    return {"done": True}


def load(name: str) -> BpmnGraph:
    return from_bpmn(parse_bpmn((DATA / f"{name}.bpmn").read_bytes()))


async def run_graph(
    name: str,
    ctx: FakeContext,
    state: State | None = None,
    *,
    functions: Mapping[str, Callable[..., object]] | None = None,
    outputs: Mapping[str, str] | None = None,
) -> State:
    graph = load(name)
    process = BpmnProcess(
        graph=graph,
        state=State,
        agents={agent: ctx.agent(agent) for agent in ctx.agents},
        functions=functions or {},
        outputs=outputs or {},
    )

    return await process(state or State())


@pytest.mark.parametrize(
    ("score", "calls", "verdict"),
    [(0.9, ["scorer", "publisher"], None), (0.2, ["scorer", "rejecter"], "no")],
)
async def test_exclusive(score: float, calls: list[str], verdict: str | None) -> None:
    ctx = FakeContext(
        agents={
            "scorer": returns({"score": score}),
            "publisher": returns({"published": True}),
            "rejecter": returns("no"),
        }
    )
    state = await run_graph(
        "exclusive", ctx, State(task="Review the paper"), outputs={"reject": "verdict"}
    )

    assert ctx.calls == calls
    assert state.task == "Review the paper"
    assert state.verdict == verdict


async def test_parallel() -> None:
    async def combine(state: State) -> object:
        return state.web + state.papers

    ctx = FakeContext(
        agents={
            "web": returns({"web": 1}, delay=0.02),
            "papers": returns({"papers": 2}),
            "combine": combine,
        }
    )
    state = await run_graph("parallel", ctx, outputs={"combine": "summary"})

    assert state.summary == 3
    assert ctx.calls.count("combine") == 1


async def test_loop() -> None:
    async def draft(state: State) -> object:
        revisions = state.revisions + 1

        return {"revisions": revisions, "needs_revision": revisions < 3}

    ctx = FakeContext(agents={"drafter": draft})
    state = await run_graph("loop", ctx)

    assert state.revisions == 3


async def test_exclusive_without_applicable_flow() -> None:
    graph = inline("""
        <startEvent id="s"/><exclusiveGateway id="g"/><endEvent id="e1"/><endEvent id="e2"/>
        <sequenceFlow id="f1" sourceRef="s" targetRef="g"/>
        <sequenceFlow id="f2" sourceRef="g" targetRef="e1">
          <conditionExpression>score &gt; 1</conditionExpression>
        </sequenceFlow>
        <sequenceFlow id="f3" sourceRef="g" targetRef="e2">
          <conditionExpression>score &gt; 2</conditionExpression>
        </sequenceFlow>
    """)

    with pytest.raises(ValueError, match="No outgoing sequence flow of 'g' applies"):
        await BpmnProcess(graph=graph, state=State)(State())

    with pytest.raises(ValueError, match="no valid XML"):
        parse_process("<definitions")


def test_validate() -> None:
    assert validate(load("exclusive"), ["scorer", "publisher", "rejecter"], {}) == []
    assert called_agents(load("messages")) == {"confirm"}
    assert any(
        "Unsupported element" in problem
        for problem in validate(load("messages"), ["confirm"], {})
    )


def test_selected_process_reports_flows_between_node_and_condition_problems() -> None:
    graph = parse_process("""
        <definitions xmlns="http://www.omg.org/spec/BPMN/20100524/MODEL">
          <process id="p">
            <startEvent id="s"/><subProcess id="sub"><startEvent id="inner"/></subProcess>
            <endEvent id="e"/><dataObjectReference id="data"/>
            <sequenceFlow id="start" sourceRef="s" targetRef="sub"/>
            <sequenceFlow id="nested" sourceRef="inner" targetRef="e">
              <conditionExpression>True</conditionExpression>
            </sequenceFlow>
            <sequenceFlow id="leave" sourceRef="sub" targetRef="other"/>
            <sequenceFlow id="enter" sourceRef="other" targetRef="s"/>
            <sequenceFlow id="invalid" sourceRef="data" targetRef="data"/>
          </process>
          <process id="q"><task id="other"/></process>
          <collaboration id="c">
            <participant id="recipient"/>
            <messageFlow id="message" sourceRef="other" targetRef="recipient"/>
          </collaboration>
        </definitions>
    """)

    assert validate(graph, None, {}, process="p") == [
        "Invalid outgoing sequence flows of 'sub'",
        "Sequence flow 'nested' crosses process or subprocess boundaries",
        "Sequence flow 'leave' crosses process or subprocess boundaries",
        "Sequence flow 'enter' crosses process or subprocess boundaries",
        "Sequence flow 'invalid' must connect flow nodes",
        "Unsupported message flow 'message'",
        "Condition of 'nested' requires an exclusive gateway",
    ]


@pytest.mark.parametrize(
    ("outputs", "problem"),
    [({}, "outputs` names no field"), ({"combine": "total"}, "state lacks")],
)
async def test_outputs(outputs: dict[str, str], problem: str) -> None:
    ctx = FakeContext(
        agents={"web": returns({}), "papers": returns({}), "combine": returns(3)}
    )

    with pytest.raises(ValueError, match=problem):
        await run_graph("parallel", ctx, outputs=outputs)


def flow(key: str, source: str, target: str, condition: str = "") -> str:
    expression = (
        f"<conditionExpression>{condition}</conditionExpression>" if condition else ""
    )

    return f'<sequenceFlow id="{key}" sourceRef="{source}" targetRef="{target}">{expression}</sequenceFlow>'


@pytest.mark.parametrize(
    ("elements", "problem"),
    [
        (
            '<startEvent id="s"/><exclusiveGateway id="a" default="out"/><exclusiveGateway id="b"/><endEvent id="e"/>'
            + flow("f1", "s", "a")
            + flow("loop", "a", "b", "done")
            + flow("out", "a", "e")
            + flow("back", "b", "a"),
            "A token loops through 'a' without reaching an activity",
        ),
        (
            '<startEvent id="s"/><task id="t" name="done"/><task id="u" name="done"/><endEvent id="e"/>'
            + flow("f1", "s", "t")
            + flow("f2", "t", "e")
            + flow("f3", "u", "e"),
            "Invalid incoming sequence flows of 'u'",
        ),
        (
            '<startEvent id="s"/><parallelGateway id="j"/><task id="t" name="done"/>'
            '<exclusiveGateway id="x" default="out"/><endEvent id="e"/>'
            + flow("f1", "s", "j")
            + flow("f2", "j", "t")
            + flow("f3", "t", "x")
            + flow("back", "x", "j", "done")
            + flow("out", "x", "e"),
            "missing a dominating fork",
        ),
        (
            '<startEvent id="s"/><task id="t" name="done"/><task id="u" name="done"/>'
            + flow("f1", "s", "t")
            + flow("f2", "t", "u")
            + flow("f3", "u", "t"),
            "The process reaches no end event",
        ),
        (
            '<startEvent id="s"/><subProcess id="sub"><task id="t" name="done"/></subProcess><endEvent id="e"/>'
            + flow("f1", "s", "sub")
            + flow("f2", "sub", "e"),
            "The subprocess 'sub' must have exactly one start event",
        ),
        (
            '<task id="t" name="done"/><endEvent id="e"/>' + flow("f1", "t", "e"),
            "The process must have exactly one top-level start event",
        ),
    ],
    ids=[
        "loop without activity",
        "unreachable",
        "join without fork",
        "no end",
        "subprocess without start",
        "no start",
    ],
)
async def test_degenerate(elements: str, problem: str) -> None:
    graph = from_bpmn(
        parse_bpmn(
            f'<definitions xmlns="http://www.omg.org/spec/BPMN/20100524/MODEL"><process id="p">{elements}</process></definitions>'
        )
    )
    agents = {"done": done}

    assert any(problem in reported for reported in validate(graph, agents, {}))

    with pytest.raises(ProcessError, match="Invalid process"):
        BpmnProcess(graph=graph, state=State, agents=agents)


def process_of(elements: str, condition: str = "", language: str = "") -> BpmnGraph:
    """A process that runs `elements` between its start and end, over a flow with a condition."""
    attribute = f' language="{language}"' if language else ""
    expression = (
        f"<conditionExpression{attribute}>{condition}</conditionExpression>"
        if condition
        else ""
    )

    return from_bpmn(
        parse_bpmn(
            f"""<definitions xmlns="http://www.omg.org/spec/BPMN/20100524/MODEL"><process id="p">
            <startEvent id="s"/>{elements}<endEvent id="e"/>
            <sequenceFlow id="f1" sourceRef="s" targetRef="t">{expression}</sequenceFlow>
            <sequenceFlow id="f2" sourceRef="t" targetRef="e"/></process></definitions>"""
        )
    )


@pytest.mark.parametrize(
    ("elements", "condition", "language", "problem"),
    [
        (
            '<task id="t" name="done"><multiInstanceLoopCharacteristics/></task>',
            "",
            "",
            "Unsupported activity characteristics of 't'",
        ),
        (
            '<task id="t" name="done"><standardLoopCharacteristics/></task>',
            "",
            "",
            "Unsupported activity characteristics of 't'",
        ),
        (
            '<intermediateCatchEvent id="t"><messageEventDefinition/><timerEventDefinition><timeDuration>PT1S</timeDuration></timerEventDefinition></intermediateCatchEvent>',
            "",
            "",
            "Unsupported event definition of 't'",
        ),
        (
            '<intermediateCatchEvent id="t"><timerEventDefinition/></intermediateCatchEvent>',
            "",
            "",
            "Timer 't' needs an ISO 8601 timeDuration",
        ),
        (
            '<adHocSubProcess id="t"/>',
            "",
            "",
            "Unsupported element adHocSubProcess 't'",
        ),
        (
            '<task id="t" name="done" isForCompensation="true"/>',
            "",
            "",
            "Unsupported activity characteristics of 't'",
        ),
        (
            '<subProcess id="t" triggeredByEvent="true"/>',
            "",
            "",
            "Unsupported element subProcess 't'",
        ),
        (
            '<callActivity id="t" name="done" calledElement="other"/>',
            "",
            "",
            "Unsupported element callActivity 't'",
        ),
        (
            '<task id="t" name="done"/>',
            "score > 1",
            "xpath",
            "Condition of 'f1' is written in 'xpath', not Python",
        ),
        (
            '<task id="t" name="done"/>',
            "score > limit",
            "",
            "Condition of 'f1': Condition 'score > limit' uses the unknown name 'limit'",
        ),
    ],
    ids=[
        "multi-instance",
        "loop",
        "several definitions",
        "timer without duration",
        "ad hoc subprocess",
        "compensation",
        "event subprocess",
        "call activity",
        "language",
        "unknown name",
    ],
)
async def test_unsupported(
    elements: str, condition: str, language: str, problem: str
) -> None:
    graph = process_of(elements, condition, language)

    assert problem in validate(graph, ["done"], {}, state=State)

    with pytest.raises(ProcessError, match="Invalid process"):
        BpmnProcess(graph=graph, state=State, agents={"done": done})


@pytest.mark.parametrize(
    "element",
    [
        '<inclusiveGateway id="t"/>',
        '<eventBasedGateway id="t"/>',
        '<sendTask id="t"/>',
        '<receiveTask id="t"/>',
        '<scriptTask id="t"/>',
        '<intermediateThrowEvent id="t"/>',
    ],
)
def test_unsupported_execution(element: str) -> None:
    assert any(
        "Unsupported element" in problem
        for problem in validate(process_of(element), None, {})
    )


@pytest.mark.parametrize(
    "definition",
    ["<messageEventDefinition/>", "<eventDefinitionRef>event</eventDefinitionRef>"],
)
def test_unsupported_end_event(definition: str) -> None:
    graph = inline(f"""
        <startEvent id="s"/><endEvent id="e">{definition}</endEvent>
        <sequenceFlow id="f" sourceRef="s" targetRef="e"/>
    """)

    assert "Unsupported event definition of 'e'" in validate(graph, None, {})


def inline(body: str) -> BpmnGraph:
    return from_bpmn(
        parse_bpmn(
            f'<definitions xmlns="http://www.omg.org/spec/BPMN/20100524/MODEL"><process id="p">{body}</process></definitions>'
        )
    )


GATE = inline("""
    <startEvent id="start"/><exclusiveGateway id="check" default="skip"/>
    <task id="publish" name="publisher"/><endEvent id="end"/>
    <sequenceFlow id="f1" sourceRef="start" targetRef="check"/>
    <sequenceFlow id="long" sourceRef="check" targetRef="publish">
      <conditionExpression>words(task) &gt; 2</conditionExpression>
    </sequenceFlow>
    <sequenceFlow id="skip" sourceRef="check" targetRef="end"/>
    <sequenceFlow id="f2" sourceRef="publish" targetRef="end"/>
""")


@pytest.mark.parametrize(
    ("task", "published"), [("a long task", True), ("short", False)]
)
async def test_functions(task: str, published: bool) -> None:
    process = BpmnProcess(
        graph=GATE,
        state=State,
        agents={"publisher": returns({"published": True})},
        functions={"words": lambda text: len(text.split())},
    )

    assert "state check <<choice>>" in process.render()
    assert (await process(State(task=task))).published == published


async def test_terminate_end_event_cancels_other_branches() -> None:
    graph = inline("""
        <startEvent id="s"/><parallelGateway id="fork"/><task id="slow" name="slow"/>
        <endEvent id="stop"><terminateEventDefinition/></endEvent><endEvent id="e"/>
        <sequenceFlow id="f1" sourceRef="s" targetRef="fork"/>
        <sequenceFlow id="f2" sourceRef="fork" targetRef="slow"/>
        <sequenceFlow id="f3" sourceRef="fork" targetRef="stop"/>
        <sequenceFlow id="f4" sourceRef="slow" targetRef="e"/>
    """)
    process = BpmnProcess(
        graph=graph, state=State, agents={"slow": returns({"web": 1}, delay=0.05)}
    )

    assert (await process(State())).web == 0


async def test_error_end_event_ends_the_run_with_its_error() -> None:
    graph = inline("""
        <startEvent id="s"/><task id="t" name="done"/>
        <endEvent id="e"><errorEventDefinition errorRef="refused"/></endEvent>
        <sequenceFlow id="f1" sourceRef="s" targetRef="t"/>
        <sequenceFlow id="f2" sourceRef="t" targetRef="e"/>
    """)
    process = BpmnProcess(graph=graph, state=State, agents={"done": done})

    with pytest.raises(AgentError, match="refused"):
        await process(State())


async def test_timer_waits_for_its_duration(monkeypatch: pytest.MonkeyPatch) -> None:
    slept: list[float] = []

    async def sleep(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr(anyio, "sleep", sleep)
    graph = inline("""
        <startEvent id="s"/>
        <intermediateCatchEvent id="wait">
          <timerEventDefinition><timeDuration>PT1M30S</timeDuration></timerEventDefinition>
        </intermediateCatchEvent>
        <task id="t" name="done"/><endEvent id="e"/>
        <sequenceFlow id="f1" sourceRef="s" targetRef="wait"/>
        <sequenceFlow id="f2" sourceRef="wait" targetRef="t"/>
        <sequenceFlow id="f3" sourceRef="t" targetRef="e"/>
    """)
    process = BpmnProcess(graph=graph, state=State, agents={"done": done})

    assert (await process(State())).done
    assert slept == [90]


async def test_subprocess_runs_over_the_same_state() -> None:
    graph = inline("""
        <startEvent id="s"/>
        <subProcess id="sub">
          <startEvent id="ss"/><task id="a" name="a"/><endEvent id="se"/>
          <sequenceFlow id="i1" sourceRef="ss" targetRef="a"/>
          <sequenceFlow id="i2" sourceRef="a" targetRef="se"/>
        </subProcess>
        <task id="b" name="b"/><endEvent id="e"/>
        <sequenceFlow id="f1" sourceRef="s" targetRef="sub"/>
        <sequenceFlow id="f2" sourceRef="sub" targetRef="b"/>
        <sequenceFlow id="f3" sourceRef="b" targetRef="e"/>
    """)

    async def after(state: State) -> object:
        return {"papers": state.web + 1}

    process = BpmnProcess(
        graph=graph, state=State, agents={"a": returns({"web": 1}), "b": after}
    )
    state = await process(State())

    assert (state.web, state.papers) == (1, 2)


@contextmanager
def logfire_span(name: str, **attributes: object) -> Generator[trace.Span]:
    """A span of pydantic-graph as Logfire would record it."""
    with provider().get_tracer("logfire").start_as_current_span(name) as span:
        yield span


async def test_traced_and_typed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pydantic_graph.graph_builder, "logfire_span", logfire_span)

    async def combine(state: State) -> int:
        return state.web + state.papers

    process = BpmnProcess(
        graph=load("parallel"),
        state=State,
        agents={
            "web": returns({"web": 1}),
            "papers": returns({"papers": 2}),
            "combine": combine,
        },
        outputs={"combine": "summary"},
    )
    trace = await run(process, State(), RunConfig(policy=allow_all))

    assert trace.output.summary == 3
    assert {
        str(span.attributes[NODE]) for span in trace.walk() if NODE in span.attributes
    } == {"web", "papers", "combine"}
    assert otel.operation(trace.root) == "invoke_workflow"
    assert sorted(otel.agents(trace.root)) == [
        "BpmnProcess",
        "combine",
        "papers",
        "web",
    ]
    assert {span.name for span in trace.walk() if span.scope == "logfire"} >= {
        "run graph process",
        "run node combine",
    }
    assert sorted(step.name for step in Trajectory.of(trace).steps) == [
        "combine",
        "papers",
        "web",
    ]

    with pytest.raises(ValueError, match="unknown fields of the state: unknown"):
        await run_graph(
            "parallel",
            FakeContext(
                agents={
                    "web": returns({"unknown": 1}),
                    "papers": returns({}),
                    "combine": returns(0),
                }
            ),
        )


async def test_decisions_recorded() -> None:
    process = BpmnProcess(
        graph=GATE,
        state=State,
        agents={"publisher": returns({"published": True})},
        functions={"words": lambda text: len(text.split())},
    )

    for task, flows in [("a long task", ["long"]), ("short", ["skip"])]:
        trace = await run(process, State(task=task), RunConfig(policy=allow_all))

        assert [
            (span.attributes[NODE], span.attributes[FLOWS])
            for span in trace.walk()
            if FLOWS in span.attributes
        ] == [("check", flows)]


def test_conditions_cannot_mutate_the_state() -> None:
    @dataclass
    class Tagged:
        tags: list[str]

    state = Tagged(tags=[])

    with pytest.raises(InvalidExpression):
        condition("tags.append('x')", {})(state)

    assert state.tags == [] and condition("tags.count('x') == 0", {})(state)
