import inspect
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Annotated, Any

import pytest
from cbrkit.indexable import InMemory, Search
from cbrkit.maintain import Maintainer
from cbrkit.model import Changes
from cbrkit.retrieve import Retriever
from cbrkit.sim.attribute_value import AttributeValue
from cbrkit.sim.numbers import Linear
from cbrkit.sim.strings import Levenshtein
from cbrkit.system import Outcome, System, load
from cbrkit.typing import Batch, CbrFunc, Patch, Selection, Storage
from pydantic import Field

import exar.memory
from exar.agents import run
from exar.cbrkit import (
    IndexMemory,
    Resolved,
    StorageMemory,
    WritableIndexMemory,
    case_base_tools,
)
from exar.cbrkit.convert import from_changes, to_changes
from exar.errors import Conflict, Refused, Retry
from exar.helpers import effect_of
from exar.policy import Effect
from exar.typing import Action, Add, Edit, Remove, RunConfig

type Car = dict[str, float]


def system_of(files: dict[str, bytes]) -> System[Any, Any]:
    return System.from_loaded(load(files))


async def test_storage_memory() -> None:
    memory = StorageMemory[int, str](
        storage=InMemory({0: "retrieve", 1: "reuse"}, key_type=int),
        retriever=lambda limit: [Retriever(measure=Levenshtein(), limit=limit)],
        conversion=str,
    )
    await memory.write([Add(value="retain", reason="new")])

    assert [hit.key for hit in await memory.search("retained", limit=1)] == [2]
    assert await memory.keys() == [0, 1, 2]
    assert await memory.read([0, 2, 5]) == {0: "retrieve", 2: "retain"}


@dataclass(slots=True, kw_only=True)
class Cases[V](InMemory[int, V]):
    index: CbrFunc[int, str]

    def retriever(
        self, *, search: Search | None = None, limit: int | None = None
    ) -> CbrFunc[int, str]:
        return self.index


async def test_index_memory() -> None:
    texts = {0: "retrieve", 1: "reuse", 2: "retain"}

    async def index(
        batches: Sequence[Batch[int, str]], /
    ) -> Sequence[Selection[int, str]]:
        return await Retriever(measure=Levenshtein())(
            [Batch(texts, batch.query) for batch in batches]
        )

    storage = Cases({0: ("retrieve", 0), 1: ("reuse", 1)}, key_type=int, index=index)
    memory = IndexMemory[int, tuple[str, int]](storage=storage)
    assert not hasattr(memory, "write")
    assert len(exar.memory.memory_tools(memory)) == 2

    assert [hit.value for hit in await memory.search("retained", limit=2)] == [
        ("retrieve", 0)
    ]

    writer = WritableIndexMemory[int, tuple[str, int]](storage=storage)
    await writer.write([Add(value=("retain", 2), reason="new")])

    assert await memory.read([2]) == {2: ("retain", 2)}


async def test_index_memory_fuses_the_queries_in_one_batch_before_the_limit() -> None:
    rankings = {"q1": [0, 1, 2], "q2": [3, 4, 2]}
    calls: list[list[str]] = []

    async def index(
        batches: Sequence[Batch[int, str]], /
    ) -> Sequence[Selection[int, str]]:
        calls.append([batch.query for batch in batches])

        return [
            Selection(
                {k: str(k) for k in rankings[batch.query]},
                {k: 1 / (i + 1) for i, k in enumerate(rankings[batch.query])},
            )
            for batch in batches
        ]

    memory = IndexMemory[int, str](
        storage=Cases({key: str(key) for key in range(5)}, key_type=int, index=index)
    )

    # 2 ranks third in both rankings, which fusing them before the limit finds.
    assert [hit.key for hit in await memory.search("q1", "q2", limit=1)] == [2]
    assert calls == [["q1", "q2"]]


async def test_storage_memory_inserts_keyed_additions_and_translates_conflicts() -> (
    None
):
    memory = StorageMemory[int, str](
        storage=InMemory({0: "a"}, key_type=int),
        retriever=lambda limit: [],
        conversion=str,
    )
    changes = await memory.write([Add(key=5, value="b", reason="r")])

    assert changes[0].key == 5 and await memory.read([5]) == {5: "b"}

    with pytest.raises(Conflict):
        await memory.write([Add(key=0, value="b", reason="r")])

    with pytest.raises(Conflict):
        await memory.write([Remove(key=0, reason="r")], expected={0: "x"})

    # A scoped read-modify-write expects only the entry it read.
    await memory.write([Remove(key=0, reason="r")], expected={0: "a"})

    assert await memory.read([0, 5]) == {5: "b"}


async def test_in_memory_memory_scores_by_a_cbrkit_measure() -> None:
    memory = exar.memory.InMemory[int, str](
        key_type=int, entries={0: "retrieve", 1: "retain"}, measure=Levenshtein()
    )

    assert [hit.key for hit in await memory.search("retained", limit=1)] == [1]


def test_changes_keep_their_provenance() -> None:
    changes: list[Edit[int, str]] = [
        Remove(key=1, reason="old", rule="duplicate", score=0.9, related=(0,)),
        Add(value="a", reason="new"),
    ]

    assert from_changes(to_changes(changes).items, str) == changes


async def test_case_base_tools_have_the_effects_of_their_operations_and_review_changes() -> (
    None
):
    files = {"cars.json": b'[{"price": 1.0}, {"price": 2.0}]'}
    tools = case_base_tools(system_of(files))
    asked: list[Action] = []

    async def approve(action: Action) -> bool:
        asked.append(action)

        return False

    assert {name: effect_of(tool) for name, tool in tools.items()} == {
        "describe": "read",
        "retrieve": "read",
        "reuse": "read",
        "retain": "write",
        "cycle": "write",
    }
    reviewed = case_base_tools(system_of(files), reviewed=True)

    assert list(reviewed) == ["describe", "retrieve", "reuse", "retain"]

    async def agent(task: str) -> object:
        return await reviewed["retain"](
            query={"price": 3.0}, solutions=[{"price": 3.0}]
        )

    config = RunConfig(policy=Effect(write="ask"), approve=approve)

    with pytest.raises(Refused):
        await run(agent, "go", config)

    assert [(action.name, action.target) for action in asked] == [("retain", None)]
    assert isinstance(asked[0].details, dict)
    assert asked[0].details["rule"] == "solution"


async def test_reviewed_tools_apply_only_the_reviewed_changes() -> None:
    files = {"cars.json": b'[{"price": 1.0}, {"price": 1.01}, {"price": 9.0}]'}
    system = system_of(files)
    measure = AttributeValue(attributes={"price": Linear(max_distance=10)})
    system = replace(system, maintainer=Maintainer(measure=measure, duplicate=0.95))
    maintain = case_base_tools(system, reviewed=True)["maintain"]
    preview = await maintain(dry_run=True)

    assert isinstance(preview.data, Outcome) and not preview.data.hits
    assert preview.data.changes is not None and not preview.data.changes.applied
    assert "1 planned change." in preview.text
    assert len(await system.storage.get_index()) == 3

    async def approve(action: Action) -> bool:
        assert isinstance(system.storage, Storage)
        await system.storage.patch_index(
            Patch(insert={3: {"price": 5.0}}, expected=None)
        )

        return True

    async def agent(task: str) -> object:
        return await maintain()

    config = RunConfig(policy=Effect(write="ask"), approve=approve)

    with pytest.raises(Retry, match="changed while its changes were reviewed"):
        await run(agent, "go", config)

    assert len(await system.storage.get_index()) == 4


async def test_case_base_tools_resolve_a_system_per_call_and_commit_all_changes() -> (
    None
):
    systems = {"cars": system_of({"cars.json": b'[{"price": 1.0}]'})}
    committed: list[Changes[int, Car]] = []

    async def commit(changes: Changes[int, Car]) -> str:
        committed.append(changes)

        return "Committed."

    async def resolve(
        name: Annotated[str, Field(description="The case base.")],
    ) -> Resolved[Car, int]:
        return Resolved(system=systems[name], commit=commit)

    retain = case_base_tools(resolve, dry_run=True)["retain"]
    solutions = [{"price": 2.0}]
    parameters = inspect.signature(retain).parameters

    assert list(parameters) == ["name", "query", "solutions", "dry_run"]
    assert parameters["dry_run"].default is True

    planned = await retain("cars", query={"price": 2.0}, solutions=solutions)

    assert committed == []
    assert "1 planned change." in planned.text
    assert "add (solution" in planned.text
    assert planned.text.endswith("Call again with dry_run=false to make these changes.")

    written = await retain(
        "cars", query={"price": 2.0}, solutions=solutions, dry_run=False
    )

    assert written.text.endswith("Committed.")
    assert [change.op for change in committed[0].items] == ["add"]
    assert len(await systems["cars"].storage.get_index()) == 1

    with pytest.raises(Retry, match="do not fit"):
        await retain("cars", query={"price": 2.0}, solutions=[{"price": "cheap"}])


async def test_case_base_tools_tell_the_ranking_the_case_base_and_what_the_query_cannot_match() -> (
    None
):
    rows = [(1, "petrol"), (2, "diesel")] * 2
    cases = "".join(f'{{"price": {price}, "fuel": "{fuel}"}},' for price, fuel in rows)
    files = {"cars.json": f"[{cases.rstrip(',')}]".encode()}
    tools = case_base_tools(system_of(files))

    described = await tools["describe"]()
    ranked = await tools["retrieve"](query={"price": 2, "fuel": "Diesel"}, limit=2)
    keyed = await tools["retrieve"](key=1, limit=1)
    missing = await tools["retrieve"](query={"fuel": "hybrid", "price": 9}, limit=2)

    assert described.text.startswith("4 records compared by attribute_value")
    assert "| fuel | equality " in described.text
    assert "| price | linear " in described.text
    assert "| # | key | score | price | fuel |" in ranked.text
    assert "| 1 | 1 | 1.00 | 2 (1.00) | diesel (1.00) |" in ranked.text
    assert "|  | query |  | 2 | diesel |" in keyed.text
    assert "| 1 | 3 | 1.00 | 2 (1.00) | diesel (1.00) |" in keyed.text
    assert missing.text.startswith("No case shares anything with the query")
    assert "Note: fuel hybrid is none of its values (diesel, petrol)" in missing.text
    assert "Note: price 9 is above the largest value 2 of the records." in missing.text

    for query in ({}, {"fuel": " ", "price": None}):
        with pytest.raises(Retry, match="no attribute.*describe"):
            await tools["retrieve"](query=query)

    with pytest.raises(Retry, match="unknown attributes colour.*describe"):
        await tools["retrieve"](query={"colour": "red"})


async def test_resolved_tools_refuse_an_operation_the_system_does_not_enable() -> None:
    system = replace(system_of({"cars.json": b'[{"price": 1.0}]'}), retainer=None)

    async def resolve(name: str) -> System[Any, Any]:
        return system

    retain = case_base_tools(resolve)["retain"]

    with pytest.raises(Retry, match="does not enable retain"):
        await retain("cars", query={"price": 2.0}, solutions=[{"price": 2.0}])
