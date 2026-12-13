from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

import pytest
from pydantic import TypeAdapter, ValidationError

from exar import otel
from exar.agents import call, run_sync
from exar.errors import Refused, UnknownName
from exar.policy import Effect, Rules, allow_all
from exar.tools import effect
from exar.typing import Action, RunConfig, Verdict
from exar.workflows import (
    Attempt,
    Bpmn,
    Chain,
    EvaluateOptimize,
    Grounded,
    Named,
    Parallel,
    Rag,
    Route,
)


async def classify(x: int) -> str:
    return "even" if x % 2 == 0 else "odd"


@effect("read")
async def half(x: int) -> int:
    return x // 2


async def triple(x: int) -> int:
    return 3 * x + 1


async def total(xs: Sequence[int]) -> int:
    return sum(xs)


async def improve(draft: Attempt[None, int] | None) -> int:
    return draft.output + 1 if draft is not None else 1


async def judge(attempt: Attempt[None, int]) -> Verdict:
    return Verdict(score=1 - attempt.output / 10, passed=attempt.output >= 3)


async def search(query: str) -> list[str]:
    return [f"doc about {query}"]


async def answer(grounded: Grounded[str, list[str]]) -> str:
    return f"{grounded['query']}: {grounded['context'][0]}"


HALF, TRIPLE = half, triple


def test_workflows() -> None:
    route = Route(classifier=classify, routes={"even": HALF, "odd": TRIPLE})

    assert [run_sync(route, x, RunConfig(policy=allow_all)).output for x in (4, 3)] == [
        2,
        10,
    ]
    assert (
        run_sync(
            Chain(agents=[Parallel(agents=[HALF, TRIPLE]), total]),
            4,
            RunConfig(policy=allow_all),
        ).output
        == 15
    )
    assert (
        run_sync(
            Rag(retrieve=search, generate=answer),
            "cbr",
            RunConfig(policy=allow_all),
        ).output
        == "cbr: doc about cbr"
    )


def test_nested_trace_policy_and_limits() -> None:
    pipeline = Chain(agents=[HALF, Chain(agents=[TRIPLE])])
    trace = run_sync(pipeline, 8, RunConfig(policy=allow_all))
    [first, nested] = trace.root.children

    assert trace.output == 13
    assert otel.operation(trace.root) == otel.operation(nested) == "invoke_workflow"
    assert (
        otel.agent_name(first),
        otel.workflow_name(nested),
        otel.agents(trace.root),
    ) == (
        "half",
        "Chain",
        ("Chain", "half", "triple"),
    )

    with pytest.raises(Refused, match="maximum depth"):
        run_sync(pipeline, 8, RunConfig(policy=allow_all, max_depth=1))

    with pytest.raises(Refused, match="denied agent 'triple'"):
        run_sync(
            pipeline,
            8,
            RunConfig(policy=Rules(by_name={"triple": "ask"}, default="allow")),
        )

    asked: list[Action] = []

    async def approve(action: Action) -> bool:
        asked.append(action)

        return True

    # Undeclared effects fail closed: the policy asks about `triple`, but not about `half` or the workflows.
    assert (
        run_sync(
            pipeline, 8, RunConfig(policy=Effect(execute="ask"), approve=approve)
        ).output
        == 13
    )
    assert [(a.name, a.effect, a.depth) for a in asked] == [("triple", "execute", 2)]


async def test_an_invocation_outside_a_run_decides_nothing_below_it() -> None:
    async def leaf(x: str) -> int:
        return len(x)

    assert await call(leaf, "abc") == 3

    with pytest.raises(RuntimeError, match="outside a run"):
        await call(Chain(agents=[leaf]), "abc")


def test_parallel_raises_the_first_failure() -> None:
    async def boom(x: int) -> int:
        raise KeyError(x)

    with pytest.raises(KeyError):
        run_sync(
            Parallel(agents=[HALF, boom]),
            4,
            RunConfig(policy=allow_all),
        )


def test_evaluate_optimize_prefers_a_pass_and_keeps_the_best_failure() -> None:
    optimize = EvaluateOptimize(generator=improve, evaluator=judge, max_rounds=5)
    config = RunConfig(policy=allow_all)

    assert run_sync(optimize, None, config).output == 3
    assert run_sync(replace(optimize, max_rounds=2), None, config).output == 1


def test_evaluate_optimize_needs_a_round() -> None:
    with pytest.raises(ValueError, match="max_rounds"):
        EvaluateOptimize(
            generator=improve,
            evaluator=judge,
            max_rounds=0,
        )


def test_bpmn_check_reads_only_the_selected_process(tmp_path: Path) -> None:
    file = tmp_path / "flow.bpmn"
    file.write_text(
        '<definitions xmlns="http://www.omg.org/spec/BPMN/20100524/MODEL">'
        '<process id="a"><startEvent id="a0"/><task id="a1" name="half"/><endEvent id="a2"/>'
        '<sequenceFlow id="af0" sourceRef="a0" targetRef="a1"/>'
        '<sequenceFlow id="af1" sourceRef="a1" targetRef="a2"/></process>'
        '<process id="b"><startEvent id="b0"/><task id="b1" name="later"/><endEvent id="b2"/>'
        '<sequenceFlow id="bf0" sourceRef="b0" targetRef="b1"/>'
        '<sequenceFlow id="bf1" sourceRef="b1" targetRef="b2"/></process>'
        "</definitions>"
    )

    Bpmn(file=file, process="a", agents={"half": HALF}).check(["later"])

    with pytest.raises(UnknownName, match="later"):
        Bpmn(file=file, process="b", agents={"half": HALF}).check(["later"])


async def test_named_agents_keep_their_registry_keys_when_renamed() -> None:
    async def original(task: int) -> int:
        return task

    context = {"agents": {"original": original, "alias": original}}
    named = TypeAdapter(Named[int, int])
    alias = named.validate_python("alias", context=context)
    adapter = TypeAdapter(Chain[int, int])
    chain = adapter.validate_python({"agents": ["original"]}, context=context)
    original.__name__ = "renamed"

    assert await alias(1) == 1
    assert named.dump_python(alias) == "alias"
    assert chain.agents[0] is original
    assert adapter.dump_python(chain)["agents"] == ["original"]


def test_chain_resolves_agent_names_from_the_validation_context() -> None:
    adapter = TypeAdapter(Chain[int, int])
    source = {"agents": [HALF, "again"]}
    chain = adapter.validate_python(
        source, context={"agents": {"half": HALF, "again": HALF}}
    )

    assert adapter.dump_python(chain)["agents"] == ["half", "again"]
    assert adapter.dump_python(replace(chain, agents=[HALF]))["agents"] == ["half"]

    assert run_sync(chain, 8, RunConfig(policy=allow_all)).output == 2
    assert isinstance(chain.agents, list)
    chain.agents.append(TRIPLE)
    assert adapter.dump_python(chain)["agents"] == ["half", "again", "triple"]

    with pytest.raises(ValidationError, match="half"):
        TypeAdapter(Chain[int, int]).validate_python({"agents": ["half"]})


def test_route_serializes_current_agents_with_their_registry_names() -> None:
    adapter = TypeAdapter(Route[int, int])
    route = adapter.validate_python(
        {"classifier": classify, "routes": MappingProxyType({"even": "again"})},
        context={"agents": {"again": HALF}},
    )

    assert adapter.dump_python(route)["routes"] == {"even": "again"}
    assert isinstance(route.routes, dict)
    route.routes["even"] = TRIPLE
    assert adapter.dump_python(route)["routes"] == {"even": "triple"}
