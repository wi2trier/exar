"""Translations between the change records and errors of exar and the copies of them in cbrkit."""

from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager
from dataclasses import fields
from typing import Any, overload

import cbrkit.errors
import cbrkit.model
import cbrkit.typing

from .. import errors as exar_errors
from ..typing import Add, Change, Edit, Remove, Update

__all__ = ["from_changes", "to_changes", "translated"]

_CBRKIT_CHANGES: dict[type[Change[Any]], Callable[..., Any]] = {
    Add: cbrkit.typing.Add,
    Update: cbrkit.typing.Update,
    Remove: cbrkit.typing.Remove,
}
_EXAR_CHANGES: dict[type[cbrkit.typing.Change[Any]], Callable[..., Any]] = {
    cbrkit.typing.Add: Add,
    cbrkit.typing.Update: Update,
    cbrkit.typing.Remove: Remove,
}
_EXAR_ERRORS: dict[type[Exception], type[Exception]] = {
    cbrkit.errors.Refused: exar_errors.Refused,
    cbrkit.errors.Conflict: exar_errors.Conflict,
    cbrkit.errors.Unbound: exar_errors.Unbound,
    cbrkit.errors.MissingExtra: exar_errors.MissingExtra,
}


def _copy(
    change: Change[Any] | cbrkit.typing.Change[Any],
    kinds: dict[Any, Callable[..., Any]],
    /,
    **values: object,
) -> Any:
    """The change as the record that `kinds` maps its class to, with the fields of `values` replaced."""
    return kinds[type(change)](
        **{f.name: getattr(change, f.name) for f in fields(change)} | values
    )


def to_changes[K, V](changes: Iterable[Edit[K, V]], /) -> cbrkit.model.Changes[K, V]:
    """The changes of a write to a memory as cbrkit changes of an application.

    Examples:
        >>> from exar.typing import Remove
        >>> to_changes([Remove(key=1, reason="old", rule="duplicate", related=(2,))]).items
        (Remove(reason='old', rule='duplicate', score=None, related=(2,), key=1, op='remove'),)
    """
    return cbrkit.model.Changes[K, V](
        items=tuple(_copy(change, _CBRKIT_CHANGES) for change in changes)
    )


@overload
def from_changes[K, V](
    changes: Iterable[
        cbrkit.typing.Add[K, V] | cbrkit.typing.Update[K, V] | cbrkit.typing.Remove[K]
    ],
    /,
) -> list[Edit[K, V]]: ...
@overload
def from_changes[K, V, W](
    changes: Iterable[
        cbrkit.typing.Add[K, V] | cbrkit.typing.Update[K, V] | cbrkit.typing.Remove[K]
    ],
    value: Callable[[V], W],
    /,
) -> list[Edit[K, W]]: ...
def from_changes(
    changes: Iterable[
        cbrkit.typing.Add[Any, Any]
        | cbrkit.typing.Update[Any, Any]
        | cbrkit.typing.Remove[Any]
    ],
    value: Callable[[Any], Any] | None = None,
    /,
) -> list[Edit[Any, Any]]:
    """cbrkit changes as the changes of a memory, with each value converted if a function is given.

    Examples:
        >>> from_changes([cbrkit.typing.Add(key=1, value="a", reason="new", rule="solution")], str.upper)
        [Add(reason='new', rule='solution', score=None, related=(), value='A', key=1, op='add')]
    """
    return [
        _copy(change, _EXAR_CHANGES)
        if value is None or isinstance(change, cbrkit.typing.Remove)
        else _copy(change, _EXAR_CHANGES, value=value(change.value))
        for change in changes
    ]


@contextmanager
def translated() -> Generator[None]:
    """Raises the errors of cbrkit as those of exar of the same kind, so hosts catch one hierarchy.

    Examples:
        >>> with translated():
        ...     raise cbrkit.errors.Conflict("changed")
        Traceback (most recent call last):
        ...
        exar.errors.Conflict: changed
    """
    try:
        yield
    except (cbrkit.errors.Error, cbrkit.errors.MissingExtra) as error:
        raise _EXAR_ERRORS.get(type(error), exar_errors.Error)(str(error)) from error
