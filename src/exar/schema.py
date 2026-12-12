"""Serialized forms and JSON Schemas derived from classes and their docstrings.

Descriptions come from Google-style docstrings,
the summary of a class and the `Args` section for its fields,
so the code stays the only source of the schemas offered to users and language models.
Configurable classes are keyword-only dataclasses made `serializable`, or pydantic models deriving from `Model`.
The configurable implementations of a protocol form a `Family`, which serializes each by its `kind`, the class name in snake case (`kind_of`),
a field of a family is `Open` to any other implementation of the protocol in Python code,
a field that only Python code sets is `PythonOnly`, one that a frozen dataclass derives from its other fields is `Derived`,
and a field that holds a value of the host, such as an agent, is a `Ref` that serialized forms name.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import NoneType
from typing import Annotated, Any, Literal

from pydantic import Discriminator, GetCoreSchemaHandler, Tag, ValidationInfo
from pydantic.json_schema import SkipJsonSchema
from pydantic_core import CoreSchema, core_schema

from ._shared.docstrings import describe
from ._shared.family import Family, kind_of
from ._shared.host import get_name
from ._shared.models import Derived, Model, PythonOnly, derive, serializable
from .errors import UnknownName
from .typing import Agent

__all__ = [
    "Derived",
    "Family",
    "Model",
    "Open",
    "PythonOnly",
    "Ref",
    "derive",
    "describe",
    "kind_of",
    "serializable",
]


_DATA = (Mapping, str, bytes, int, float, list, tuple, NoneType)
"""What parsed data such as JSON holds, which is never a value of the host or an implementation of a protocol."""


def _open_tag(value: object) -> Literal["kind", "custom"]:
    """Data and the members of the family go to the family, which validates them by their kind, and only another object is custom.

    Examples:
        >>> _open_tag({"kind": "x"}), _open_tag({}), _open_tag("allow"), _open_tag(len)
        ('kind', 'kind', 'kind', 'custom')
    """
    return (
        "kind"
        if isinstance(value, _DATA) or getattr(value, "kind", None) is not None
        else "custom"
    )


@dataclass(slots=True, frozen=True)
class Open:
    """Annotates a field of a protocol that takes the members of a family by their kind or any other implementation in Python code.

    Serialized forms and JSON Schemas only know the members, as of `Annotated[Policy, Open(POLICIES)]`,
    so data such as a mapping or a string always goes to the family, and only another object of Python code is taken as it is.
    A plain family field refuses other implementations, which validating a model built in Python code would reject.

    Args:
        family: The configurable implementations.
    """

    family: Family

    def __get_pydantic_core_schema__(
        self, source: object, handler: GetCoreSchemaHandler, /
    ) -> CoreSchema:
        return handler.generate_schema(
            Annotated[
                Annotated[Any, self.family, Tag("kind")]
                | Annotated[SkipJsonSchema[Any], Tag("custom")],
                Discriminator(_open_tag),
            ]
        )


@dataclass(slots=True, frozen=True)
class _Binding[T]:
    """Keep the registry key when there is no workflow to store it on."""

    key: str
    target: T

    @property
    def name(self) -> str:
        return get_name(self.target)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.target, name)


class _BoundAgent[I, O](_Binding[Agent[I, O]]):
    __slots__ = ()

    async def __call__(self, task: I, /) -> O:
        return await self.target(task)


def _reference_name(value: Any) -> str:
    return value.key if isinstance(value, _Binding) else get_name(value)


@dataclass(slots=True, frozen=True)
class Ref:
    """Annotates a field that holds a value of the host, which serialized forms name and validation resolves.

    A name is looked up in the mapping that the validation context holds under the scope,
    such as `{"agents": {...}}` for `Annotated[Agent[I, O], Ref("agents")]`,
    other data such as a mapping is refused, and any other value of Python code is taken as it is.
    Each reference serializes by its original registry key, even if several keys name the same value.
    Direct Python values serialize by `exar.helpers.get_name`.

    Args:
        scope: The key of the mapping of the validation context.
    """

    scope: Literal["agents", "experiences"]

    def __get_pydantic_core_schema__(
        self, source: object, handler: GetCoreSchemaHandler, /
    ) -> CoreSchema:
        return core_schema.with_info_plain_validator_function(
            self._resolve,
            serialization=core_schema.plain_serializer_function_ser_schema(
                _reference_name, return_schema=core_schema.str_schema()
            ),
            json_schema_input_schema=core_schema.str_schema(),
        )

    def _resolve(self, value: Any, info: ValidationInfo) -> Any:
        """Bind a name to its host value and leave direct Python values alone."""
        if not isinstance(value, _DATA):
            return value

        what = self.scope.removesuffix("s")

        # pydantic reports a ValueError as a validation error, but no TypeError
        if not isinstance(value, str):
            raise ValueError(  # noqa: TRY004
                f"An {what} is named by a string, not {type(value).__name__}"
            )

        context = info.context or {}

        if (found := context.get(self.scope, {}).get(value)) is None:
            raise UnknownName(f"No {what} named {value!r}", [value])

        # Mark the whole field so a list can name the same agent several ways.
        aliases = info.data.get("_aliases") if info.data else None

        if aliases is None or not info.field_name:
            if self.scope == "agents":
                return _BoundAgent(value, found)

            return _Binding(value, found)

        aliases[info.field_name] = (found, value)

        return found
