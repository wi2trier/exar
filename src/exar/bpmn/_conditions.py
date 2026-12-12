"""Conditions of sequence flows, evaluated by simpleeval over the fields of the state."""

import ast
import dataclasses
from collections.abc import Callable, Collection, Iterator, Mapping
from types import MappingProxyType
from typing import override

from pydantic import BaseModel
from simpleeval import (
    BASIC_ALLOWED_ATTRS,
    DEFAULT_FUNCTIONS,
    DEFAULT_NAMES,
    InvalidExpression,
    SimpleEval,
)

__all__ = ["condition", "fields"]


def fields(kind: type, /) -> tuple[str, ...] | None:
    """The fields of a pydantic model or dataclass type, None for any other type."""
    if issubclass(kind, BaseModel):
        return tuple(kind.model_fields)

    if dataclasses.is_dataclass(kind):
        return tuple(f.name for f in dataclasses.fields(kind))

    return None


_IMMUTABLE: Mapping[type, type] = MappingProxyType[type, type](
    {
        list: tuple,
        set: frozenset,
        dict: MappingProxyType,
    }
)
"""The immutable counterparts of the mutable builtins, whose attributes a condition may use of them, so it cannot change the state."""


class _Attributes(Mapping[type | None, Collection[str]]):
    """The `allowed_attrs` of simpleeval: its basic attributes without those that mutate, and the fields of models and dataclasses."""

    @override
    def __getitem__(self, kind: type | None, /) -> Collection[str]:
        if kind is not None and (names := fields(kind)) is not None:
            return names

        names = BASIC_ALLOWED_ATTRS[kind]

        if (twin := _IMMUTABLE.get(kind) if kind is not None else None) is not None:
            return [name for name in names if hasattr(twin, name)]

        return names

    @override
    def __iter__(self) -> Iterator[type | None]:
        return iter(BASIC_ALLOWED_ATTRS)

    @override
    def __len__(self) -> int:
        return len(BASIC_ALLOWED_ATTRS)


_ATTRIBUTES = _Attributes()


def condition(
    text: str,
    functions: Mapping[str, Callable[..., object]],
    names: Collection[str] | None = None,
    /,
) -> Callable[[object], bool]:
    """Parses a condition into a predicate over a state, a pydantic model or dataclass.

    simpleeval evaluates the condition with the fields of the state as names,
    its default functions and `functions`, and access to the basic attributes of builtins
    and the fields of nested models and dataclasses.

    Args:
        text: The condition.
        functions: The functions besides the default ones of simpleeval.
        names: The fields of the state that the names of the condition are checked against, None to skip the check.

    Raises:
        ValueError: If the text is no expression, a function is forbidden, or a name is no field or function.

    Examples:
        >>> from dataclasses import dataclass
        >>> @dataclass(slots=True, frozen=True, kw_only=True)
        ... class Review:
        ...     score: float
        ...     status: str
        >>> holds = condition("score >= 0.7 and short(status)", {"short": lambda text: len(text) < 5})
        >>> holds(Review(score=0.9, status="done")), holds(Review(score=0.9, status="pending"))
        (True, False)
        >>> condition("score >=", {})
        Traceback (most recent call last):
        ValueError: Invalid condition 'score >='
        >>> condition("score > limit", {}, ["score"])
        Traceback (most recent call last):
        ValueError: Condition 'score > limit' uses the unknown name 'limit'
    """
    functions = {**DEFAULT_FUNCTIONS, **functions}

    try:
        tree = SimpleEval.parse(text)
        _ = SimpleEval(functions=functions)
    except (SyntaxError, InvalidExpression) as error:
        raise ValueError(f"Invalid condition {text!r}") from error

    if names is not None:
        used = [node for node in ast.walk(tree) if isinstance(node, ast.Name)]
        loaded = {node.id for node in used if isinstance(node.ctx, ast.Load)}
        bound = {node.id for node in used if isinstance(node.ctx, ast.Store)}

        if unknown := sorted(loaded - bound - {*names, *functions, *DEFAULT_NAMES}):
            raise ValueError(
                f"Condition {text!r} uses the unknown name {', '.join(map(repr, unknown))}"
            )

    def holds(state: object) -> bool:
        names = {name: getattr(state, name) for name in fields(type(state)) or ()}
        evaluator = SimpleEval(
            functions=functions, names=names, allowed_attrs=_ATTRIBUTES
        )

        return bool(evaluator.eval(text, previously_parsed=tree))

    return holds
