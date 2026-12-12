import inspect
from dataclasses import dataclass

import pytest
from pydantic import BaseModel

from exar.errors import Retry
from exar.helpers import effect_of, get_name
from exar.mcp import hinted_effect
from exar.tools import (
    ItemFailure,
    ToolConfig,
    as_result,
    as_tool,
    effect,
    to_spec,
)
from exar.tools.batch import BatchShare, serve_batch
from exar.typing import File, ToolResult, ToolSpec


async def test_serve_batch() -> None:
    async def read(path: str, share: BatchShare) -> ToolResult[str]:
        if path.startswith("/missing"):
            raise Retry(f"{path} not found")

        return ToolResult(data=path.upper(), text=path.upper())

    result = await serve_batch(["/a", "/missing", "/a"], read, key=str, concurrency=2)

    assert result.data == (
        "/A",
        ItemFailure(item="/missing", reason="/missing not found"),
    )

    with pytest.raises(Retry, match="Every item failed"):
        await serve_batch(["/missing-1", "/missing-2"], read, key=str)

    with pytest.raises(Retry, match="^/missing: /missing not found$"):
        await serve_batch(["/missing"], read, key=str)


def test_declared() -> None:
    def tool() -> None: ...

    assert effect_of(tool) == "execute"
    assert effect_of(effect("read")(tool)) == "read"

    class Flow:
        name = "flow"

    assert get_name(Flow) == "flow"

    vars(tool)["effect"] = "delete"

    with pytest.raises(ValueError):
        effect_of(tool)


def test_as_tool() -> None:
    class Echo:
        async def __call__(self, text: str) -> str:
            """Repeats the text."""
            return text

    tool = as_tool(
        Echo().__call__, name="say", effect="read", arguments={"text": "What to say."}
    )
    plain = as_tool(Echo().__call__, name="say", effect="read", description="Says it.")

    assert (get_name(tool), tool.__doc__, effect_of(tool)) == (
        "say",
        "Repeats the text.",
        "read",
    )
    assert plain.__doc__ == "Says it."
    assert (
        inspect.signature(tool)
        .parameters["text"]
        .annotation.__metadata__[0]
        .description
        == "What to say."
    )

    with pytest.raises(ValueError, match="no parameters other"):
        as_tool(Echo().__call__, name="say", effect="read", arguments={"other": "x"})


async def test_as_tool_of_a_sync_callable() -> None:
    tool = as_tool(str.upper, name="shout", effect="read")

    assert await tool("hi") == "HI"


class Point(BaseModel):
    x: int


async def test_describe_a_plain_tool() -> None:
    @effect("write")
    async def move(point: Point, steps: int = 1) -> int:
        """Moves a point.

        Args:
            point: Where to start.
            steps: How far to go.
        """
        return point.x + steps

    spec = to_spec(move)

    assert (spec.name, spec.description, spec.effect) == (
        "move",
        "Moves a point.",
        "write",
    )
    assert spec.schema == {
        "$defs": {
            "Point": {
                "properties": {"x": {"type": "integer"}},
                "required": ["x"],
                "title": "Point",
                "type": "object",
            }
        },
        "additionalProperties": False,
        "properties": {
            "point": {"$ref": "#/$defs/Point", "description": "Where to start."},
            "steps": {"default": 1, "description": "How far to go.", "type": "integer"},
        },
        "required": ["point"],
        "type": "object",
    }
    assert await spec(point={"x": 1}, steps="2") == 3

    with pytest.raises(Retry, match="Input should be a valid integer"):
        await spec(point={"x": "a"})


async def test_to_spec_keeps_a_spec_and_a_configured_class() -> None:
    async def echo(**arguments: object) -> object:
        return arguments

    spec = ToolSpec(
        name="echo", description="Echoes.", schema={}, effect="read", call=echo
    )

    class Counter:
        effect = "read"

        async def __call__(self, count: int) -> int:
            """Counts."""
            return count

    described = to_spec(spec)

    assert (described.name, described.description, described.effect) == (
        "echo",
        "Echoes.",
        "read",
    )
    assert await described(a=1) == {"a": 1}
    assert to_spec(Counter()).schema["properties"] == {"count": {"type": "integer"}}


@dataclass(slots=True, frozen=True, kw_only=True)
class Echo(ToolConfig[str]):
    async def run(self, text: str) -> str:
        """Echoes."""
        return text


def test_configured_tools_are_no_tools_but_make_them() -> None:
    echo = Echo(
        name="say", description="Repeats it.", arguments={"text": "What to repeat."}
    )
    spec = to_spec(echo.tool())

    assert not callable(echo)
    assert (spec.name, spec.description) == ("say", "Repeats it.")
    assert "What to repeat." in str(spec.schema)


def test_results_read_the_same_whether_plain_or_rich() -> None:
    rich = ToolResult(
        data={"a": 1},
        text="one",
        files=(File(name="a", media_type="image/png", data=b"png"),),
    )

    assert as_result("x") == ToolResult(data="x", text="x")
    assert as_result({"a": 1}).text == '{"a":1}'
    assert as_result(rich) is rich

    def count() -> ToolResult[int]:
        return as_result(1)

    assert count().data == 1


def test_hinted_effect_inverts_the_announced_effect() -> None:
    assert hinted_effect({"readOnlyHint": True}) == "read"
    assert hinted_effect({"destructiveHint": False, "openWorldHint": False}) == "write"
    assert hinted_effect(None) == "execute"
