"""Describes tools by data, without a framework: the name, description, JSON schema, and effect every integration serves."""

import functools
import inspect
from collections.abc import Awaitable, Callable, Mapping
from typing import override

from pydantic import ValidationError, validate_call
from pydantic.experimental.arguments_schema import generate_arguments_schema
from pydantic.json_schema import GenerateJsonSchema, JsonSchemaValue

from .._shared.docstrings import parse_docstring
from ..errors import Retry
from ..helpers import effect_of, get_name
from ..typing import Effect, JsonEntry, Tool, ToolSpec

__all__ = ["checked_spec", "to_spec"]


class _Untitled(GenerateJsonSchema):
    """Leaves out the titles of properties, which only repeat their names."""

    @override
    def field_title_should_be_set(self, schema: object) -> bool:
        return False


type _Arguments = tuple[tuple[object, ...], dict[str, object]]


def _checked(call: Callable[..., object], /) -> Callable[..., _Arguments]:
    """The validation of the arguments of a call, which returns the arguments to call it with, or raises `Retry`."""

    @functools.wraps(call)
    def arguments(*args: object, **kwargs: object) -> _Arguments:
        return args, kwargs

    validate = validate_call(arguments)

    def check(**given: object) -> _Arguments:
        try:
            return validate(**given)
        except ValidationError as error:
            raise Retry(str(error)) from error

    return check


def checked_spec(
    *,
    name: str,
    description: str,
    schema: Mapping[str, JsonEntry],
    effect: Effect,
    call: Callable[..., Awaitable[object]],
) -> ToolSpec:
    """A spec whose call refuses with `Retry` an argument the schema does not declare and a required one that is missing or null.

    Types are left to `call`, since the schema of a spec tool is only what its model is shown.
    """
    properties = schema.get("properties")
    required = schema.get("required")
    known = properties.keys() if isinstance(properties, Mapping) else set[str]()
    needed = (
        [item for item in required if isinstance(item, str)]
        if isinstance(required, list)
        else []
    )

    async def checked(**arguments: object) -> object:
        if unknown := sorted(arguments.keys() - known):
            raise Retry(f"unknown arguments {', '.join(unknown)}.")

        if missing := [item for item in needed if arguments.get(item) is None]:
            raise Retry(f"missing required arguments {', '.join(missing)}.")

        return await call(**arguments)

    return ToolSpec(
        name=name, description=description, schema=schema, effect=effect, call=checked
    )


def to_spec(tool: Tool, /) -> ToolSpec:
    """A tool as a `exar.typing.ToolSpec`, the one form every framework integration serves, a spec as it is.

    Any other tool gets the description and the JSON schema of its docstring and signature,
    and its name and effect are those it declares (`exar.helpers.get_name` and `exar.helpers.effect_of`).
    The spec validates the arguments before it calls the tool, an invalid one raising `exar.errors.Retry`.

    Examples:
        >>> import asyncio
        >>> from exar.tools import effect
        >>> @effect("read")
        ... async def add(a: int, b: int) -> int:
        ...     '''Adds two numbers.
        ...
        ...     Args:
        ...         a: The first number.
        ...         b: The second number.
        ...     '''
        ...     return a + b
        >>> spec = to_spec(add)
        >>> spec.name, spec.description, spec.effect
        ('add', 'Adds two numbers.', 'read')
        >>> spec.schema["properties"]["a"]
        {'type': 'integer', 'description': 'The first number.'}
        >>> asyncio.run(spec(a=1, b="2"))
        3
    """
    if isinstance(tool, ToolSpec):
        return tool

    call = (
        tool
        if inspect.isroutine(tool) or isinstance(tool, functools.partial)
        else tool.__call__
    )
    doc = inspect.getdoc(call.func if isinstance(call, functools.partial) else call)
    description, parameters = parse_docstring(doc or "")
    schema: JsonSchemaValue = _Untitled().generate(
        generate_arguments_schema(call, schema_type="arguments")
    )

    for name, entry in schema.get("properties", {}).items():
        if name in parameters:
            entry.setdefault("description", parameters[name])

    check = _checked(call)

    async def validated(**given: object) -> object:
        args, kwargs = check(**given)

        return await tool(*args, **kwargs)

    return ToolSpec(
        name=get_name(tool),
        description=description,
        schema=schema,
        effect=effect_of(tool),
        call=validated,
    )
