import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import httpx2
import pytest
import sqlalchemy as sa
from pydantic_core import to_json

from exar import spec as specs
from exar.agents import run
from exar.errors import Refused
from exar.helpers import effect_of, get_name
from exar.memory import Gated, Mounted
from exar.policy import Rules
from exar.spec import Spec, build, load
from exar.tools import as_result, effect
from exar.tools.sql import Sql
from exar.tools.web import WebFetch
from exar.tools.web.session import WebSession

DATA = Path(__file__).parent / "data"


@effect("read")
async def scorer(state: object) -> dict[str, float]:
    return {"score": 0.9}


@effect("read")
async def publisher(state: object) -> str:
    return "published"


async def rejecter(state: object) -> str:
    return "rejected"


AGENTS = {
    name: func
    for name, func in {
        "scorer": scorer,
        "publisher": publisher,
        "rejecter": rejecter,
    }.items()
}


@dataclass(slots=True, frozen=True, kw_only=True)
class Review:
    score: float = 0.0
    accept: str = ""


def spec_file(tmp_path: Path) -> Path:
    mount = {"target": "/notes", "source": str(tmp_path)}
    path = tmp_path / "spec.json"
    path.write_bytes(
        to_json(
            {
                "version": 1,
                "workflows": {
                    "review": {
                        "kind": "bpmn",
                        "file": str(DATA / "exclusive.bpmn"),
                        "outputs": {"accept": "accept"},
                    },
                    "pipeline": {"kind": "chain", "agents": ["review"]},
                    "guarded": {"kind": "chain", "agents": ["rejecter"]},
                },
                "memories": {
                    "notes": {
                        "kind": "gated",
                        "memory": {
                            "kind": "mounted",
                            "mounts": [{**mount, "write": "allow"}],
                        },
                        "policy": {"kind": "effect", "write": "deny"},
                    }
                },
                "tools": [
                    {"kind": "grep", "mounts": [mount], "engine": {"kind": "python"}},
                    {
                        "kind": "sql",
                        "engine": "db",
                        "prefix": "crm_",
                        "tables": ["orders"],
                    },
                    {"kind": "web_fetch", "client": "web", "session": "run"},
                ],
                "policy": {
                    "kind": "rules",
                    "by_name": {"rejecter": "deny"},
                    "default": "allow",
                },
                "max_depth": 3,
            }
        )
    )

    return path


async def test_build(tmp_path: Path) -> None:
    engine = sa.create_engine("sqlite://")
    client = httpx2.AsyncClient()
    session = WebSession()
    spec = load(
        spec_file(tmp_path),
        agents=AGENTS,
        engines={"db": lambda: engine},
        clients={"web": lambda: client},
        sessions={"run": lambda: session},
    )
    _, query, fetch = spec.tools

    assert isinstance(query, Sql) and query.engine() is engine
    assert (
        isinstance(fetch, WebFetch)
        and fetch.client() is client
        and fetch.session() is session
    )
    dump = spec.model_dump(mode="json")

    assert Spec.model_validate(dump, context={"agents": AGENTS}).tools == spec.tools
    assert dump["workflows"]["review"]["outputs"] == {"accept": "accept"}

    app = build(spec)
    notes = app.memories["notes"]

    assert isinstance(notes, Gated) and isinstance(notes.memory, Mounted)
    assert [get_name(tool) for tool in app.tools] == [
        "grep",
        "crm_tables",
        "crm_describe",
        "crm_select",
        "web_fetch",
    ]
    assert app.config.policy == Rules(by_name={"rejecter": "deny"}, default="allow")

    trace = await run(app.workflows["pipeline"], Review(), app.config)

    assert trace.output == Review(score=0.9, accept="published")

    with pytest.raises(Refused, match="rejecter"):
        await run(app.workflows["guarded"], Review(), app.config)


def test_round_trip() -> None:
    spec = Spec.model_validate(
        {
            "workflows": {
                "inner": {"kind": "chain", "agents": ["scorer"]},
                "outer": {
                    "kind": "route",
                    "classifier": "scorer",
                    "routes": {"x": "inner"},
                },
            }
        },
        context={"agents": AGENTS},
    )
    dump = spec.model_dump()

    assert dump["workflows"]["outer"]["routes"] == {"x": "inner"}
    assert Spec.model_validate(dump, context={"agents": AGENTS}).model_dump() == dump


@pytest.mark.parametrize(
    "raw",
    [
        '{"policy": {"foo": 1}}',
        '{"policy": "allow"}',
        '{"memories": {"m": "x"}}',
        '{"workflows": {"w": {"kind": "chain", "agents": [{"x": 1}]}}}',
    ],
)
def test_data_is_no_custom_implementation(raw: str) -> None:
    with pytest.raises(ValueError):
        Spec.model_validate_json(raw)


def test_workflow_names_must_be_strings() -> None:
    chain = {"kind": "chain", "agents": []}

    with pytest.raises(ValueError, match="valid string"):
        Spec.model_validate({"workflows": {1: chain, "1": chain}})


def test_forward_references_wait_for_all_dependencies() -> None:
    workflows = {
        "first": {"kind": "chain", "agents": ["second", "third"]},
        "second": {"kind": "chain", "agents": ["third"]},
        "third": {"kind": "chain", "agents": ["scorer"]},
    }

    with patch.object(
        specs._WORKFLOW, "validate_python", wraps=specs._WORKFLOW.validate_python
    ) as validate:
        spec = Spec.model_validate({"workflows": workflows}, context={"agents": AGENTS})

    assert list(spec.workflows) == list(workflows)
    assert validate.call_count <= 5


def test_unknown_name() -> None:
    with pytest.raises(ValueError, match="unknown names or form a cycle"):
        Spec.model_validate(
            {
                "workflows": {
                    "flow": {"kind": "route", "classifier": "a", "routes": {"x": "b"}}
                }
            }
        )


def test_a_bpmn_process_waits_for_the_workflows_it_calls_and_real_errors_surface() -> (
    None
):
    process = {"kind": "bpmn", "file": str(DATA / "exclusive.bpmn")}
    spec = Spec.model_validate(
        {
            "workflows": {
                "review": process,
                "publisher": {"kind": "chain", "agents": []},
            }
        },
        context={"agents": {"scorer": scorer, "rejecter": rejecter}},
    )

    assert set(spec.workflows) == {"review", "publisher"}

    with pytest.raises(ValueError, match="Invalid process"):
        Spec.model_validate(
            {"workflows": {"loop": {"kind": "bpmn", "file": str(DATA / "loop.bpmn")}}},
            context={"agents": AGENTS},
        )


def test_cycle() -> None:
    with pytest.raises(ValueError, match="unknown names or form a cycle"):
        Spec.model_validate(
            {
                "workflows": {
                    "a": {"kind": "chain", "agents": ["b"]},
                    "b": {"kind": "chain", "agents": ["a"]},
                }
            }
        )


async def test_case_base(tmp_path: Path) -> None:
    from cbrkit.io import Source, companion
    from cbrkit.spec import infer, write
    from cbrkit.system import Outcome

    cases = {"a": {"task": "plan a trip"}, "b": {"task": "write a report"}}
    casebase = tmp_path / "cases.json"
    casebase.write_bytes(to_json(cases))
    write(
        companion(casebase, "sidecar"),
        infer(cases, Source(format="json", key_type="str")),
    )
    spec = Spec.model_validate(
        {
            "$schema": "https://example.org/exar.json",
            "tools": [
                {"kind": "case_base", "casebase": str(casebase), "prefix": "cases_"}
            ],
        }
    )

    tools = build(spec).tools

    assert Spec.model_validate_json(spec.model_dump_json()) == spec
    assert [(get_name(tool), effect_of(tool)) for tool in tools] == [
        ("cases_describe", "read"),
        ("cases_retrieve", "read"),
        ("cases_reuse", "read"),
        ("cases_retain", "write"),
        ("cases_cycle", "write"),
    ]

    result = as_result(await tools[1](query={"task": "write a report"}, limit=1))

    assert isinstance(result.data, Outcome) and [
        hit.key for hit in result.data.hits
    ] == ["b"]


def test_members_get_their_kind_from_their_own_modules() -> None:
    code = (
        "from pydantic import TypeAdapter\n"
        "from exar.experience import CbrCycle\n"
        "from exar.memory import Gated, InMemory\n"
        "from exar.tools.files import Read\n"
        "from exar.workflows import Chain\n"
        "gated = TypeAdapter(Gated).dump_python(Gated(memory=InMemory(key_type=str)))\n"
        "print(Read.kind, Chain.kind, CbrCycle.kind, gated['memory']['kind'])\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert result.stdout.split() == ["read", "chain", "cbr_cycle", "in_memory"]
