import ast
import subprocess
import sys
import tomllib
from pathlib import Path

from exar._lazy import EXTRAS

ROOT = Path(__file__).parents[1]

OPTIONAL = frozenset(
    {
        "PIL",
        "a2a",
        "cbrkit",
        "claude_agent_sdk",
        "fastmcp",
        "pydantic_ai",
        "pydantic_evals",
        "pydantic_graph",
        "simpleeval",
    }
)


def test_core_imports_no_extras() -> None:
    code = "import exar, sys; print(*sys.modules)"
    output = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    modules = set(output.split())

    assert not {name.partition(".")[0] for name in modules} & OPTIONAL
    assert not {"exar.eval", "exar.ingest"} & modules


def test_spec_needs_extras_only_for_the_tools_it_lists() -> None:
    code = """
import sys

import pydantic_ai

for name in ("sqlalchemy", "httpx2", "trafilatura", "markdownify", "duckdb", "polars", "PIL", "cv2"):
    sys.modules[name] = None

from exar.errors import MissingExtra

from exar.spec import Spec, build

assert len(build(Spec.model_validate({"tools": [{"kind": "ls", "mounts": []}]})).tools) == 1

for tool in ({"kind": "sql", "engine": "db"}, {"kind": "table", "mounts": []}, {"kind": "view", "mounts": []}):
    try:
        build(Spec.model_validate({"tools": [tool]}))
    except MissingExtra as error:
        print(error)
"""
    output = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout

    assert all(f"exar[{extra}]" in output for extra in ("sql", "table", "media"))


def test_missing_dependencies_fail_once_per_batch() -> None:
    code = """
import asyncio
import sys

sys.modules["httpx2"] = sys.modules["PIL"] = None

from exar.errors import MissingExtra
from exar.tools.media import BinaryRead, View
from exar.tools.web import HostClient, HostSession, Searxng, WebFetch, WebQuery, WebRead, WebSearch, WebSession

session = WebSession()
urls = ["https://example.org/a", "https://example.org/b"]
web = {"client": HostClient("web"), "session": HostSession("web", func=lambda: session)}
search = WebSearch(**web, backend=Searxng(url="https://example.org"))

async def check() -> None:
    for tool, items in (
        (WebFetch(**web), [WebRead(url=url) for url in urls]),
        (search, [WebQuery(query=q) for q in ("a", "b")]),
        (View(mounts=[]), [BinaryRead(file_path=f"{i}.png") for i in range(2)]),
    ):
        try:
            await tool.run(items)
        except MissingExtra as error:
            assert f"exar[{tool.extra}]" in str(error)
        else:
            raise AssertionError(tool.name)

asyncio.run(check())
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_processes_name_the_bpmn_extra() -> None:
    code = """
import sys

sys.modules["cbrkit"] = None

import exar.experience

try:
    exar.experience.ProcessReuse
except AttributeError as error:
    print(error)
"""
    output = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout

    assert "exar[bpmn]" in output


def _named_extras() -> tuple[set[str], set[str]]:
    """The extras that source names to hint at, and those it checks to be installed, `require` and `ToolConfig.extra`."""
    hinted: set[str] = set()
    required: set[str] = set()

    for path in (ROOT / "src").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            match node:
                case ast.Call(
                    func=ast.Attribute(value=ast.Name(id="EXTRAS"), attr="hint"),
                    args=[_, ast.Constant(value=str() as extra)],
                ):
                    hinted.add(extra)
                case ast.Call(
                    func=ast.Attribute(value=ast.Name(id="EXTRAS"), attr="require"),
                    args=[_, ast.Constant(value=str() as extra)],
                ):
                    required.add(extra)
                case ast.AnnAssign(
                    target=ast.Name(id="extra"),
                    value=ast.Constant(value=str() as extra),
                ):
                    required.add(extra)

    return hinted, required


def test_extras_exist_and_the_ones_checked_are_mapped() -> None:
    declared = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"][
        "optional-dependencies"
    ].keys()
    mapped = set(EXTRAS.mapping.values())
    hinted, required = _named_extras()

    assert mapped | hinted | required <= declared
    # `require` checks the imports mapped to an extra, so one without any checks nothing.
    assert required <= mapped
