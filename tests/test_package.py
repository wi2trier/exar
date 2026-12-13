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
    code = """
import sys
import exar

assert "ingest" in dir(exar)
assert "exar.ingest" not in sys.modules
assert "parsers" in dir(exar.ingest)
assert "files" in dir(exar.tools)
assert callable(exar.tools.effect)
assert "exar.spec" not in sys.modules
assert "exar.tools.files" not in sys.modules
assert "exar.ingest.parsers" not in sys.modules
assert exar.tools.files.Grep.__name__ == "Grep"
assert exar.ingest.registry.Registry.__name__ == "Registry"
assert "exar.tools.web" not in sys.modules
assert not hasattr(exar.ingest, "Docling")
print(*sys.modules)
"""
    output = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    modules = set(output.split())

    assert not {name.partition(".")[0] for name in modules} & OPTIONAL
    assert not {"exar.eval", "exar.ingest.parsers"} & modules


def test_public_submodules() -> None:
    code = """
import pkgutil
import sys
from types import ModuleType

import exar

assert "mcp_client" in dir(exar.pydantic_ai)
assert "exar.pydantic_ai.mcp_client" not in sys.modules
assert exar.eval.export is exar.eval.datasets.export
assert exar.eval.optimize is exar.eval.optimization.optimize

packages = [exar]
while packages:
    package = packages.pop()
    for _, name, is_package in pkgutil.iter_modules(package.__path__):
        if name.startswith("_"):
            continue
        assert name in package.__all__ and name in dir(package), (package, name)
        module = getattr(package, name)
        assert isinstance(module, ModuleType), (package, name)
        if is_package:
            packages.append(module)
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_missing_submodule_dependencies_name_the_extra() -> None:
    code = """
import sys
import exar
from exar.errors import MissingExtra

for package, name, dependency, extra in [
    (exar.ingest, "repair", "tree_sitter", "ingest"),
    (exar.pydantic_ai, "mcp_client", "fastmcp", "mcp"),
    (exar.pydantic_ai, "mcp_client", "mcp", "mcp"),
]:
    sys.modules[dependency] = None
    try:
        getattr(package, name)
    except AttributeError as error:
        assert isinstance(error.__cause__, MissingExtra)
        assert f"exar[{extra}]" in str(error)
    else:
        raise AssertionError(name)
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_spec_needs_extras_only_for_the_tools_it_lists() -> None:
    code = """
import sys

import pydantic_ai

for name in ("sqlalchemy", "httpx2", "trafilatura", "markdownify", "duckdb", "polars", "PIL", "cv2"):
    sys.modules[name] = None

import exar
from exar.errors import MissingExtra
from exar.spec import Spec, build

assert exar.tools.TOOLS.by_kind["read"] is exar.tools.files.Read
try:
    exar.ingest.parsers
except AttributeError as error:
    assert isinstance(error.__cause__, MissingExtra)
    assert "exar[ingest]" in str(error)
else:
    raise AssertionError("parsers require Pillow")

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
from exar.tools.web import HostClient, WebFetch, WebSearch
from exar.tools.web.backends import Searxng
from exar.tools.web.models import WebQuery, WebRead
from exar.tools.web.session import HostSession, WebSession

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
