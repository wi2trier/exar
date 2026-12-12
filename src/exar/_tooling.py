"""The conventions of tools that `exar.tools` exports, which the modules of exar import from here, so none of them imports the tools."""

import contextlib
import functools
import inspect
from collections.abc import (
    Awaitable,
    Callable,
    Collection,
    Generator,
    Mapping,
)
from dataclasses import dataclass, field
from types import UnionType
from typing import (
    Annotated,
    ClassVar,
    Protocol,
    Union,
    get_args,
    get_origin,
    overload,
)

from pydantic import Field
from pydantic.fields import FieldInfo
from pydantic_core import to_jsonable_python

from ._lazy import EXTRAS
from ._shared.aio import to_thread
from ._shared.docstrings import with_signature
from .agents import depth
from .errors import Conflict, Retry
from .helpers import declare
from .text import as_text
from .typing import Action, Effect, JsonEntry, Tool, ToolResult

__all__ = [
    "MAX_BATCH_ITEMS",
    "ToolConfig",
    "as_result",
    "as_tool",
    "effect",
    "retry_on",
    "retry_refused",
    "tool_action",
    "translate_retry",
]


type _MaybeAwaitable[T] = T | Awaitable[T]

MAX_BATCH_ITEMS = 10
"""Default cap on the items one list argument of a tool may carry."""


def effect[F: Callable[..., object]](effect: Effect, /) -> Callable[[F], F]:
    """Declares what calling a tool changes, read by policies through `exar.helpers.effect_of`.

    Examples:
        >>> from exar.helpers import effect_of
        >>> @effect("write")
        ... async def save(text: str) -> str:
        ...     return text
        >>> effect_of(save)
        'write'
    """
    return lambda func: declare(func, effect)


def as_result[T](result: T | ToolResult[T], /) -> ToolResult[T]:
    """The `exar.typing.ToolResult` of a tool's result, a plain value being its own data and text.

    A string is its text as it is and anything else is read as JSON, so a tool that needs no more returns the plain value.
    Every consumer reads a result through this function once, and a tool annotated `ToolResult[T]` may return it for a plain `T`.

    Examples:
        >>> as_result("x")
        ToolResult(data='x', text='x', files=())
        >>> as_result({"a": 1}).text
        '{"a":1}'
        >>> as_result(as_result("x")).text
        'x'
    """
    return (
        result
        if isinstance(result, ToolResult)
        else ToolResult(data=result, text=as_text(result))
    )


@contextlib.contextmanager
def retry_on(*errors: type[Exception]) -> Generator[None]:
    """Turns errors the model can fix, such as a refused write or an unknown key, into `Retry`.

    Examples:
        >>> with retry_on(KeyError):
        ...     {}["missing"]
        Traceback (most recent call last):
        exar.errors.Retry: 'missing'
    """
    try:
        yield
    except errors as error:
        raise Retry(str(error)) from error


@contextlib.contextmanager
def retry_refused() -> Generator[None]:
    """Turns the refusals and conflicts of a memory, which are `ValueError`s and `exar.errors.Conflict`s, into `Retry`.

    Examples:
        >>> with retry_refused():
        ...     raise ValueError("read-only")
        Traceback (most recent call last):
        exar.errors.Retry: read-only
    """
    with retry_on(Conflict, ValueError):
        yield


def translate_retry[**P, R](
    func: Callable[P, Awaitable[R]], error: Callable[[str], Exception], /
) -> Callable[P, Awaitable[R]]:
    """Wraps a tool so that `Retry` becomes the retry signal of a framework, such as `pydantic_ai.ModelRetry`.

    Examples:
        >>> import asyncio
        >>> async def fail() -> None:
        ...     raise Retry("try again")
        >>> asyncio.run(translate_retry(fail, RuntimeError)())
        Traceback (most recent call last):
        RuntimeError: try again
    """

    @functools.wraps(func)
    async def call(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return await func(*args, **kwargs)
        except Retry as retry:
            raise error(str(retry)) from retry

    return call


@overload
def as_tool[**P, R](
    call: Callable[P, Awaitable[R]],
    /,
    *,
    name: str,
    effect: Effect,
    description: str | None = ...,
    arguments: Mapping[str, str] | None = ...,
    guidance: str = ...,
    notes: str = ...,
    max_items: int | None = ...,
) -> Callable[P, Awaitable[R]]: ...


@overload
def as_tool[**P, R](
    call: Callable[P, R],
    /,
    *,
    name: str,
    effect: Effect,
    description: str | None = ...,
    arguments: Mapping[str, str] | None = ...,
    guidance: str = ...,
    notes: str = ...,
    max_items: int | None = ...,
) -> Callable[P, Awaitable[R]]: ...


def as_tool[**P, R](
    call: Callable[P, _MaybeAwaitable[R]],
    /,
    *,
    name: str,
    effect: Effect,
    description: str | None = None,
    arguments: Mapping[str, str] | None = None,
    guidance: str = "",
    notes: str = "",
    max_items: int | None = None,
) -> Callable[P, Awaitable[R]]:
    """Turns a callable, such as the bound `run` of a configured tool, into a tool, a coroutine function with a name, an effect, and optionally other wording.

    A synchronous function runs in a worker thread, see `exar.helpers.to_thread`.

    The description of the tool is `description`, else the docstring of the call
    with the `guidance` leading its body and the `notes` following it,
    `arguments` replace the descriptions of parameters by their names,
    and `max_items` caps every list parameter.
    The call keeps its signature, so the schema of the tool stays the one of its typed parameters.

    Raises:
        ValueError: If `arguments` names a parameter the call does not have.

    Examples:
        >>> from exar.helpers import effect_of
        >>> class Echo:
        ...     async def __call__(self, text: str) -> str:
        ...         return text
        >>> tool = as_tool(Echo().__call__, name="say", effect="read", description="Repeats the text.", arguments={"text": "What to say."})
        >>> tool.__name__, tool.__doc__, effect_of(tool)
        ('say', 'Repeats the text.', 'read')
        >>> inspect.signature(tool).parameters["text"].annotation.__metadata__[0].description
        'What to say.'
        >>> class Sum:
        ...     async def __call__(self, numbers: list[int]) -> int:
        ...         return sum(numbers)
        >>> tool = as_tool(Sum().__call__, name="sum", effect="read", max_items=2)
        >>> inspect.signature(tool).parameters["numbers"].annotation.__metadata__[0].metadata
        [MaxLen(max_length=2)]
    """
    signature = inspect.signature(call, eval_str=True)

    if unknown := sorted((arguments or {}).keys() - signature.parameters.keys()):
        raise ValueError(f"{name} has no parameters {', '.join(unknown)}")

    if description is None and (guidance or notes):
        summary, _, body = (inspect.getdoc(call) or "").partition("\n\n")
        lead = f"{guidance}\n" if guidance else ""
        end = f"\n\n{notes}" if notes else ""
        description = f"{summary}\n\n{lead}{body}{end}"

    parameters = [
        parameter.replace(annotation=Annotated[parameter.annotation, *fields])
        if (fields := _fields(parameter, arguments or {}, max_items))
        else parameter
        for parameter in signature.parameters.values()
    ]

    @functools.wraps(call)
    async def tool(*args: P.args, **kwargs: P.kwargs) -> R:
        if inspect.iscoroutinefunction(call):
            return await call(*args, **kwargs)

        result = await to_thread(call, *args, **kwargs)

        if inspect.isawaitable(result):
            return await result

        return result

    tool.__name__ = tool.__qualname__ = name
    tool.__doc__ = description or inspect.getdoc(call)
    with_signature(tool, signature.replace(parameters=parameters))

    return declare(tool, effect)


def _fields(
    parameter: inspect.Parameter, arguments: Mapping[str, str], max_items: int | None
) -> list[FieldInfo]:
    """The fields `as_tool` adds to the annotation of a parameter, its description and its cap."""
    fields: list[FieldInfo] = []

    if (description := arguments.get(parameter.name)) is not None:
        fields.append(Field(description=description))

    if max_items is not None and _is_list(parameter.annotation):
        fields.append(Field(max_length=max_items))

    return fields


def _is_list(annotation: object) -> bool:
    """Whether a type is a list, a tuple, a set, or another collection of items, also if annotated or optional.

    Examples:
        >>> _is_list(Annotated[list[int] | None, "items"]), _is_list(tuple[int, ...]), _is_list(set[int])
        (True, True, True)
        >>> _is_list(int | None), _is_list(str), _is_list(dict[str, int])
        (False, False, False)
    """
    origin = get_origin(annotation)

    if origin is Annotated:
        return _is_list(get_args(annotation)[0])

    if origin in (Union, UnionType):
        return any(_is_list(member) for member in get_args(annotation))

    kind = origin or annotation

    return (
        isinstance(kind, type)
        and issubclass(kind, Collection)
        and not issubclass(kind, str | bytes | Mapping)
    )


def tool_action(
    name: str,
    effect: Effect,
    args: object = None,
    metadata: Mapping[str, JsonEntry] | None = None,
    *,
    target: str | None = None,
) -> Action:
    """The action of calling a tool, which a policy decides on, at the depth of the running agent (`exar.agents.depth`).

    The arguments become its details as JSON, and the metadata is what the tool declares about itself,
    such as the metadata of a pydantic-ai tool, so a policy can decide by more than the effect.
    The target is the key or path the call writes to, such as the key of a memory entry.

    Examples:
        >>> action = tool_action("mail", "write", {"to": "ada"})
        >>> action.name, action.effect, action.details
        ('mail', 'write', {'to': 'ada'})
    """
    return Action(
        kind="tool",
        name=name,
        effect=effect,
        target=target,
        depth=depth(),
        details=to_jsonable_python(args, fallback=str),
        metadata=metadata or {},
    )


class _Configured[R](Protocol):
    """A configured tool, the wording and limits of `ToolConfig` and the method `run` that is the tool."""

    effect: ClassVar[Effect]
    extra: ClassVar[str | None]

    @property
    def name(self) -> str: ...
    @property
    def description(self) -> str | None: ...
    @property
    def arguments(self) -> Mapping[str, str]: ...
    @property
    def guidance(self) -> str: ...
    @property
    def notes(self) -> str: ...
    @property
    def max_items(self) -> int: ...
    @property
    def run(self) -> Callable[..., Awaitable[R]]: ...


def _tool[R](config: _Configured[R]) -> Tool[R]:
    if config.extra is not None:
        EXTRAS.require(type(config).__name__, config.extra)

    return as_tool(
        config.run,
        name=config.name,
        effect=config.effect,
        description=config.description,
        arguments=config.arguments,
        guidance=config.guidance,
        notes=config.notes,
        max_items=config.max_items,
    )


@dataclass(slots=True, frozen=True, kw_only=True)
class ToolConfig:
    """The wording and limits that every configured tool shares as data, the fields of a keyword-only dataclass.

    A configured tool adds its own fields and defines the tool as its async method `run`, which `tool()` turns into a plain function.
    Its class variable `effect` tells what calling it changes, `"execute"` as for any unknown effect unless a class declares another,
    and `extra` names the extra its calls need, which `tool()` checks before the first call imports it.
    It is no tool itself, so a host cannot pass it where its wording and limits would be lost.
    A list argument is served item by item, such as with `exar.tools.batch.serve_batch`, at most `concurrency` at once.

    Args:
        name: Name of the tool.
        description: Description of the tool, that of `run` with the guidance and notes if None.
        arguments: Descriptions of the arguments by name, which replace those of `run`.
        guidance: What to add to the description before the body of `run`, such as when to prefer another tool.
        notes: What to add to the description after it, such as which entries are left out.
        max_items: Most items of a list argument, the cap of its schema.
        concurrency: Most items of a list argument served at once.
    """

    effect: ClassVar[Effect] = "execute"
    extra: ClassVar[str | None] = None

    name: str
    description: str | None = None
    arguments: Mapping[str, str] = field(default_factory=dict)
    guidance: str = ""
    notes: str = ""
    max_items: int = MAX_BATCH_ITEMS
    concurrency: int = 4

    def tool[R](self: _Configured[R]) -> Tool[R]:
        """The `run` of the configured tool as a plain function, named and described by the wording of its config.

        Raises:
            exar.errors.MissingExtra: If the extra that the calls need is missing, checked before the first call imports it.
        """
        return _tool(self)

    def tools[R](self: _Configured[R]) -> tuple[Tool[R]]:
        """The one tool, see `tool`, as a configured class that offers several returns them, such as `exar.tools.sql.Sql`."""
        return (_tool(self),)
