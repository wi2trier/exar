from collections.abc import Callable, Sequence
from copy import replace
from dataclasses import dataclass
from pathlib import Path

import anyio
import pytest
from cbrkit.adapt.llm import Rewrite
from cbrkit.indexable import InMemory
from cbrkit.io import FileStorage, Source, TypedStorage
from cbrkit.maintain import Maintainer
from cbrkit.model.graph import bpmn_document, from_bpmn, parse_bpmn
from cbrkit.retain import Retainer
from cbrkit.retrieve import Blend, Retriever
from cbrkit.sim import Transpose
from cbrkit.sim.strings import WordCoverage
from cbrkit.typing import Batch, Case, CbrFunc, Patch, Selection, Unbounded
from pydantic import TypeAdapter

from exar import otel
from exar.agents import call, run
from exar.bpmn import PROCESS, BpmnProcess, substitute_agents
from exar.cbrkit import Adapt
from exar.errors import Refused
from exar.experience import (
    REWRITE,
    CbrCycle,
    Process,
    ProcessReuse,
    StorageExperience,
    Substitute,
    Trajectories,
    Trajectory,
    by_process,
)
from exar.policy import allow_all
from exar.spec import Spec, build
from exar.typing import (
    Adaptation,
    Assessment,
    Edit,
    Failed,
    Hit,
    RunConfig,
    Trace,
    Verdict,
)
from exar.workflows import Chain

DATA = Path(__file__).parent / "data"
WORDS = WordCoverage(case_sensitive=False)
LAID_OUT = """<?xml version="1.0" encoding="UTF-8"?>
<definitions xmlns="http://www.omg.org/spec/BPMN/20100524/MODEL"
    xmlns:bpmndi="http://www.omg.org/spec/BPMN/20100524/DI"
    xmlns:dc="http://www.omg.org/spec/DD/20100524/DC"
    xmlns:camunda="http://camunda.org/schema/1.0/bpmn" id="d">
  <process id="p">
    <subProcess id="sub">
      <task id="t" name="writer" camunda:assignee="ann">
        <extensionElements><camunda:properties/></extensionElements>
      </task>
    </subProcess>
  </process>
  <bpmndi:BPMNDiagram id="diagram">
    <bpmndi:BPMNPlane id="plane" bpmnElement="p">
      <bpmndi:BPMNShape id="shape" bpmnElement="t">
        <dc:Bounds x="1" y="2" width="3" height="4"/>
      </bpmndi:BPMNShape>
    </bpmndi:BPMNPlane>
  </bpmndi:BPMNDiagram>
</definitions>
"""


def returning[T](value: T):
    async def agent(_: object) -> T:
        return value

    return agent


async def upper(text: str) -> str:
    return text.upper()


def contains[I, O](text: str):
    async def revise(trace: Trace[I, O]) -> Assessment[I, O]:
        passed = text in str(trace.output)
        verdict = Verdict(score=float(passed), passed=passed)

        return Assessment(trace=trace, verdict=verdict)

    return revise


async def test_storage_experience(tmp_path: Path) -> None:
    storage = TypedStorage[int, Case[str, Assessment[str, str | Failed]]](
        storage=FileStorage(path=tmp_path / "cases.json", source=Source(format="json")),
        adapter=TypeAdapter(Case[str, Assessment[str, str | Failed]]),
    )
    cases = StorageExperience.of(
        storage, WORDS, maintainer=Maintainer(measure=WORDS, duplicate=0.99)
    )
    revise = contains("4")

    for task, output in [
        ("Add 2 and 2", "4"),
        ("Add 2 and 3", "6"),
        ("Add 2 and 2", "4"),
    ]:
        trace = await run(returning(output), task, RunConfig(policy=allow_all))
        assert len(await cases.retain([await revise(trace)])) == 1

    # The failed run matches best but ranks last.
    retrieved = await cases.retrieve("Add 2 and 3", limit=3)

    assert [hit.value.trace.output for hit in retrieved] == ["4", "4", "6"]

    # The duplicate run that passed is removed, the failed run of the same task stays apart.
    removed = await cases.maintain()

    assert [(change.op, change.rule) for change in removed] == [
        ("remove", "redundancy")
    ]

    forgotten = await cases.forget(
        lambda run: not run.verdict.passed, reason="Requested"
    )

    assert len(forgotten) == 1 and len(await storage.get_index()) == 1


async def test_cycle_and_chain_keep_their_registry_keys() -> None:
    cases = StorageExperience[int, str, str].of(InMemory(key_type=int), WORDS)
    context = {
        "agents": {"first": upper, "second": upper, "check": contains("A")},
        "experiences": {"history": cases},
    }
    workflows = {
        "pipeline": {"kind": "chain", "agents": ["first", "second"]},
        "cycle": {
            "kind": "cbr_cycle",
            "reuse": "pipeline",
            "revise": "check",
            "experience": "history",
            "maintain_every": 2,
        },
    }
    spec = Spec.model_validate({"workflows": workflows}, context=context)
    loaded = Spec.model_validate_json(spec.model_dump_json(), context=context)
    app = build(loaded)
    cycle = app.workflows["cycle"]
    pipeline = app.workflows["pipeline"]

    assert isinstance(pipeline, Chain) and all(
        agent is upper for agent in pipeline.agents
    )
    assert isinstance(cycle, CbrCycle) and cycle.experience is cases
    assert cycle.reuse is pipeline

    trace = await run(cycle, "a", RunConfig(policy=allow_all))

    assert trace.output == "A"
    assert [hit.value.trace.output for hit in await cases.retrieve("a")] == ["A"]
    assert loaded.model_dump()["workflows"]["pipeline"] == workflows["pipeline"]
    assert loaded.model_dump_json() == spec.model_dump_json()


async def test_cbr_cycle_with_trajectories() -> None:
    cases = StorageExperience[int, str, str].of(InMemory(key_type=int), WORDS)
    seen: list[str] = []

    async def lead(task: str) -> str:
        seen.append(task)
        await call(upper, task, name="writer")

        return "4"

    cycle = CbrCycle[str, str](
        experience=cases,
        reuse=lead,
        revise=contains("4"),
        hints=Trajectories(
            adaptation=Substitute(available={"author": "writer of texts"})
        ),
        augment=lambda task, hints: f"{hints}\n\n{task}",
    )

    assert (await run(cycle, "Add 2 and 2", RunConfig(policy=allow_all))).output == "4"
    assert (
        await run(cycle, "Add 2 and 2 again", RunConfig(policy=allow_all))
    ).output == "4"
    assert seen[0] == "Add 2 and 2"
    assert seen[1].endswith("Add 2 and 2 again") and "1. agent author" in seen[1]

    [stored] = [hit.value for hit in await cases.retrieve("Add", limit=1)]

    assert stored.trace.task == "Add 2 and 2"
    assert Trajectory.of(stored.trace).references == {"writer"}


async def test_trajectories_adapt_runs_concurrently() -> None:
    arrived: list[Trajectory] = []
    both = anyio.Event()

    async def adapt(trajectory: Trajectory, _past: object, _task: object) -> Trajectory:
        arrived.append(trajectory)

        if len(arrived) == 2:
            both.set()

        await both.wait()

        return trajectory

    trace = await run(upper, "hi", RunConfig(policy=allow_all))
    runs = [Assessment(trace=trace, verdict=Verdict(score=1.0, passed=True))] * 2

    with anyio.fail_after(5):
        assert "<task>" in await Trajectories(adaptation=adapt)(runs, "hello")


async def test_storage_experience_keeps_failed_and_passed_runs_of_a_task() -> None:
    cases = StorageExperience[int, str, str].of(
        InMemory(key_type=int), WORDS, retainer=Retainer(measure=WORDS, duplicate=0.99)
    )

    for output in ["4", "5", "4"]:
        trace = await run(returning(output), "Add 2 and 2", RunConfig(policy=allow_all))
        await cases.retain([await contains("4")(trace)])

    assert sorted(
        hit.value.verdict.passed for hit in await cases.retrieve("Add 2 and 2")
    ) == [
        False,
        True,
    ]


@pytest.mark.parametrize(
    ("retriever", "failures"),
    [
        (None, None),
        (Retriever(measure=WORDS, limit=1), 1),
        (Blend(retrievers=[Retriever(measure=WORDS)], limit=1), 1),
    ],
)
async def test_storage_experience_ranks_verdicts_before_the_limit(
    retriever: CbrFunc[int, Case[str, Assessment[str, str | Failed]]] | None,
    failures: int | None,
) -> None:
    cases = StorageExperience[int, str, str].of(
        InMemory(key_type=int), WORDS, retriever=retriever
    )

    for task, output, copies in [
        ("Add 2 and 3", "5", failures or cases.system.limits.max_limit),
        ("Add 2 and 2", "4", 1),
    ]:
        trace = await run(returning(output), task, RunConfig(policy=allow_all))
        await cases.retain([await contains("4")(trace)] * copies)

    for passed in (False, True):
        [hit] = await cases.retrieve("Add 2 and 3", limit=1, passed=passed)

        assert hit.value.trace.output == "4" and hit.score == 0.75


async def test_experience_honors_storage_search_on_a_retriever_subclass() -> None:
    class Search[V](Retriever[V, float]):
        searches_storage = True

        async def __call__[K](
            self, batches: Sequence[Batch[K, V]], /
        ) -> list[Selection[K, V, float]]:
            assert all(isinstance(batch.casebase, Unbounded) for batch in batches)

            return [Selection({}, {}) for _ in batches]

    cases = StorageExperience[int, str, str].of(
        InMemory(key_type=int), WORDS, retriever=Search(measure=WORDS)
    )

    assert await cases.retrieve("task") == []


async def test_storage_experience_retains_a_batch_as_one_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patches: list[Patch[int, object]] = []
    patch_index = InMemory.patch_index

    async def counted(
        self: InMemory[int, object], patch: Patch[int, object], /
    ) -> Sequence[int]:
        patches.append(patch)

        return await patch_index(self, patch)

    monkeypatch.setattr(InMemory, "patch_index", counted)
    cases = StorageExperience[int, str, str].of(
        InMemory(key_type=int), WORDS, retainer=Retainer(measure=WORDS, duplicate=0.99)
    )
    trace = await run(returning("4"), "Add 2 and 2", RunConfig(policy=allow_all))
    assessment = await contains("4")(trace)
    changes = await cases.retain([assessment, assessment])

    assert [change.op for change in changes] == ["add"]
    assert len(patches) == 1


async def test_cbr_cycle_maintains_the_experience_every_n_runs() -> None:
    cases = StorageExperience[int, str, str].of(
        InMemory(key_type=int),
        WORDS,
        maintainer=Maintainer(measure=WORDS, duplicate=0.99),
    )
    cycle = CbrCycle[str, str](
        experience=cases,
        reuse=returning("4"),
        revise=contains("4"),
        maintain_every=2,
    )

    for current in (cycle, replace(cycle)):
        await run(current, "Add 2 and 2", RunConfig(policy=allow_all))

    assert len(await cases.system.storage.get_index()) == 1


class Plain:
    """An experience that cannot be maintained."""

    async def retrieve(
        self, task: str, /, *, limit: int = 3, passed: bool = False
    ) -> list[Hit[int, Assessment[str, str | Failed]]]:
        return []

    async def retain(
        self, assessments: Sequence[Assessment[str, str | Failed]], /
    ) -> list[Edit[int, Assessment[str, str | Failed]]]:
        return []

    async def forget(
        self,
        select: Callable[[Assessment[str, str | Failed]], bool],
        /,
        *,
        reason: str,
    ) -> list[Edit[int, Assessment[str, str | Failed]]]:
        return []


def test_cbr_cycle_validates_maintenance_on_creation() -> None:
    with pytest.raises(ValueError, match="cannot be maintained"):
        CbrCycle[str, str](
            experience=Plain(),
            reuse=returning("4"),
            revise=contains("4"),
            maintain_every=2,
        )


async def test_cbr_cycle_retains_failed_run() -> None:
    cases = StorageExperience[int, str, str].of(InMemory(key_type=int), WORDS)

    async def broken(task: str) -> str:
        raise ValueError("boom")

    cycle = CbrCycle[str, str](
        experience=cases, reuse=broken, revise=contains("never revised")
    )

    with pytest.raises(ValueError, match="boom"):
        await run(cycle, "Add 2 and 2", RunConfig(policy=allow_all))

    [hit] = await cases.retrieve("Add 2 and 2")

    assert hit.value.trace.task == "Add 2 and 2" and isinstance(
        hit.value.trace.output, Failed
    )
    assert hit.value.verdict == Verdict(score=0.0, passed=False)
    assert otel.error_type(hit.value.trace.root) == "ValueError"


async def test_cbr_cycle_does_not_retain_refusal() -> None:
    cases = StorageExperience[int, str, str].of(InMemory(key_type=int), WORDS)

    async def deep(task: str) -> str:
        return await call(upper, task)

    cycle = CbrCycle[str, str](experience=cases, reuse=deep, revise=contains("A"))

    with pytest.raises(Refused):
        await run(
            cycle,
            "a",
            RunConfig(policy=lambda action: "deny" if action.depth > 1 else "allow"),
        )

    assert await cases.retrieve("a") == []


@dataclass(slots=True, frozen=True, kw_only=True)
class Review:
    draft: str
    score: float = 0.0
    publish: str = ""
    verdict: str = ""


async def test_process_reuse() -> None:
    process = BpmnProcess(
        graph=from_bpmn(parse_bpmn((DATA / "exclusive.bpmn").read_text())),
        state=Review,
        agents={
            "scorer": returning({"score": 0.9}),
            "publisher": returning({"publish": "old"}),
            "rejecter": returning("rejected"),
        },
        outputs={"reject": "verdict"},
    )
    cases = StorageExperience[int, Review, Review].of(
        InMemory(key_type=int),
        Transpose(measure=WORDS, conversion=lambda state: state.draft),
    )
    # The deployment replaced the publisher by the printer.
    agents = {
        "scorer": returning({"score": 0.9}),
        "printer": returning({"publish": "printed"}),
        "rejecter": returning("rejected"),
    }

    # The template runs the retrieved processes over the agents of the deployment.
    template = BpmnProcess(
        graph=substitute_agents(process.graph, {"publisher": "printer"}),
        state=Review,
        agents=agents,
        outputs={"reject": "verdict"},
    )

    def cycle(
        adaptation: Adaptation[Review, Process] | None = None,
    ) -> CbrCycle[Review, Review]:
        return CbrCycle(
            experience=cases,
            reuse=ProcessReuse(
                experience=cases,
                process=template,
                fallback=process,
                adaptation=adaptation,
            ),
            revise=contains("publish='"),
        )

    # Without a case the hand-written fallback runs and its process is retained.
    assert (
        await run(cycle(), Review(draft="A draft"), RunConfig(policy=allow_all))
    ).output.publish == "old"

    [hit] = await cases.retrieve(Review(draft="A draft"))
    recorded = Process.of(hit.value.trace)

    assert recorded is not None and "publisher" in recorded.references

    # The unadapted process is invalid for the deployment, so the fallback runs again.
    assert (
        await run(cycle(), Review(draft="A draft"), RunConfig(policy=allow_all))
    ).output.publish == "old"

    substitute = Substitute(
        available={"printer": "publisher of drafts", "scorer": "", "rejecter": ""}
    )

    assert (
        await run(
            cycle(substitute),
            Review(draft="Another draft"),
            RunConfig(policy=allow_all),
        )
    ).output.publish == "printed"

    async def model[T](prompts: Sequence[str], response_type: type[T]) -> list[T]:
        assert response_type is Process and "A third draft" in prompts[0]

        return [response_type(bpmn=recorded.rename({"publisher": "printer"}).bpmn)]

    rewrite = Rewrite[Case[Review, Process]](
        model=model,
        instructions=REWRITE,
        context={"available": {"printer": "Publishes drafts"}},
    )

    assert (
        await run(
            cycle(Adapt(func=rewrite)),
            Review(draft="A third draft"),
            RunConfig(policy=allow_all),
        )
    ).output.publish == "printed"


def draft_of(review: Review) -> str:
    return review.draft


async def test_retrieval_by_task_and_process() -> None:
    wanted = from_bpmn(parse_bpmn((DATA / "exclusive.bpmn").read_text()))
    other = from_bpmn(
        parse_bpmn(
            '<definitions xmlns="http://www.omg.org/spec/BPMN/20100524/MODEL"><process id="p">'
            '<startEvent id="s"/><task id="t" name="writer"/><endEvent id="e"/>'
            '<sequenceFlow id="f1" sourceRef="s" targetRef="t"/><sequenceFlow id="f2" sourceRef="t" targetRef="e"/>'
            "</process></definitions>"
        )
    )
    agents = {
        "scorer": returning({"score": 0.9}),
        "publisher": returning({"publish": "done"}),
        "rejecter": returning("no"),
        "writer": returning({}),
    }
    config = RunConfig(policy=allow_all)
    task = Transpose(measure=WORDS, conversion=draft_of)
    cases = StorageExperience[int, Review, Review].of(
        InMemory(key_type=int), task, retriever=by_process(task, wanted)
    )

    for graph, draft in [
        (other, "write a poem"),
        (wanted, "write a poem"),
        (wanted, "other topic"),
    ]:
        outputs = {"reject": "verdict"} if graph is wanted else {}
        process = BpmnProcess(graph=graph, state=Review, agents=agents, outputs=outputs)
        trace = await run(process, Review(draft=draft), config)

        await cases.retain(
            [Assessment(trace=trace, verdict=Verdict(score=1, passed=True))]
        )

    hits = await cases.retrieve(Review(draft="write a poem"))
    processes = [Process.of(hit.value.trace) for hit in hits]

    # The same task with the process that is wanted ranks before the same task with another one,
    # and before another task with the process that is wanted.
    assert [
        (hit.value.trace.task.draft, p and p.graph == wanted)
        for hit, p in zip(hits, processes, strict=True)
    ] == [
        ("write a poem", True),
        ("write a poem", False),
        ("other topic", True),
    ]


async def test_retrieval_by_process_skips_malformed_processes() -> None:
    wanted = from_bpmn(parse_bpmn((DATA / "exclusive.bpmn").read_text()))
    cases = StorageExperience[int, str, str].of(
        InMemory(key_type=int), WORDS, retriever=by_process(WORDS, wanted)
    )
    trace = await run(returning("4"), "Add 2 and 2", RunConfig(policy=allow_all))
    broken = replace(
        trace, root=replace(trace.root, attributes={PROCESS: "<definitions"})
    )
    await cases.retain([await contains("4")(broken)])

    assert [hit.value.trace.task for hit in await cases.retrieve("Add 2 and 2")] == [
        "Add 2 and 2"
    ]


def test_process_rename_keeps_document() -> None:
    process = Process(bpmn=LAID_OUT)
    renamed = process.rename({"writer": "author"})

    assert bpmn_document(process.rename({}).graph) == bpmn_document(process.graph)
    assert renamed.references == {"author"}
    assert renamed.graph.nodes["t"].value == {
        **process.graph.nodes["t"].value,
        "agent": "author",
    }
    assert all(part in renamed.bpmn for part in ("BPMNShape", "assignee", "properties"))
