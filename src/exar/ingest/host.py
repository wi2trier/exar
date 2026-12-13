"""Building parsers and chunkers from the options of an operator, and running them off the event loop.

A host, such as a server, builds every component with `configure`
from the facts of its `Host` the component has a field for, then the options of its operator,
which the pydantic annotations of the component validate,
and `fingerprint` names what a component was configured as, such as the chunker that made an index,
leaving out the options marked `RUNTIME`.
`Offloaded` runs a synchronous component in an executor, such as an `exar.ingest.executors.ProcessPool`,
and `offloaded` does both steps at once.
A component may `prepare` (`exar.typing.Preparable`), loading ahead of its first call every model that call would download,
so a host can fetch them and then run offline, see `prepare`.
"""

import inspect
from collections.abc import Callable, Mapping
from concurrent.futures import Executor
from dataclasses import dataclass, field, fields
from typing import Annotated, Literal, Protocol

from pydantic import (
    Field,
    GetCoreSchemaHandler,
    PydanticSchemaGenerationError,
)
from pydantic.fields import FieldInfo
from pydantic_core import CoreSchema, PydanticSerializationError, core_schema

from .._shared.family import adapter
from ..helpers import run_in_executor
from ..memory import digest
from ..typing import Preparable, SyncPreparable

__all__ = [
    "COMPONENT",
    "RUNTIME",
    "Device",
    "Host",
    "IncompleteConversion",
    "Offloaded",
    "RemoteOcr",
    "configure",
    "fingerprint",
    "offloaded",
    "prepare",
    "prepare_sync",
]

type Device = Literal["cpu", "cuda", "mps"]
"""Where the models of a component run."""

RUNTIME: FieldInfo = Field(exclude=True)
"""Marks an option that tunes how a component runs, not what it outputs, such as `threads: Annotated[int, RUNTIME] = 1`, which `fingerprint` leaves out."""


class _Component:
    """The pydantic schema of a field holding a component, which takes any value and dumps it as its `fingerprint`."""

    def __get_pydantic_core_schema__(
        self, source: object, handler: GetCoreSchemaHandler, /
    ) -> CoreSchema:
        return core_schema.any_schema(
            serialization=core_schema.plain_serializer_function_ser_schema(fingerprint)
        )


COMPONENT = _Component()
"""Marks a field holding a component, such as the parser a wrapper runs, `parser: Annotated[Parser, COMPONENT]`, which `fingerprint` counts by its own fingerprint."""


async def prepare(component: object, /) -> None:
    """Prepares a component that can, loading the models its first call would download, and does nothing for any other.

    Its `prepare` is a coroutine function, such as that of an `Offloaded` component.
    """
    if isinstance(component, Preparable):
        await component.prepare()


def prepare_sync(component: object, /) -> None:
    """Prepares a synchronous component that can, as `prepare` does, and does nothing for any other.

    Synchronous wrappers prepare the components they hold with it.
    """
    if isinstance(component, SyncPreparable):
        component.prepare()


@dataclass(slots=True, frozen=True)
class Offloaded[A, R]:
    """A synchronous component run off the event loop, in an executor that may pickle it.

    Args:
        func: The synchronous component, such as an `exar.typing.SyncParser` or an `exar.typing.SyncChunker`.
        executor: Where it runs, in a worker thread if None.
    """

    func: Callable[[A], R]
    executor: Executor | None = None

    async def __call__(self, arg: A, /) -> R:
        return await run_in_executor(self.executor, self.func, arg)

    async def prepare(self) -> None:
        """Prepares the component where it runs, so a worker process loads the models it would."""
        await run_in_executor(self.executor, prepare_sync, self.func)


@dataclass(slots=True, frozen=True, kw_only=True)
class RemoteOcr:
    """A vision-language model that reads whole pages over an OpenAI-compatible API in place of a local OCR engine.

    It receives only the pages that need OCR, each rendered as an image,
    over a connection to `base_url` alone, which follows no redirect and takes no proxy from the environment.

    Args:
        preset: Docling's VLM preset of the model, such as `lightonocr3_4b`, which sets its prompt and output format.
        base_url: The base URL of the API, such as `http://localhost:8000/v1`.
        model: The name the server serves the model under, the one of the preset if None.
        api_key: The bearer key of the server, if it needs one.
        concurrency: Pages in flight at once.
        timeout: Seconds a page may take.
        unix_socket: The socket the server listens on, which replaces the host of `base_url` as the destination.
        proxy: The URL of the HTTP proxy the connection goes through, none by default, ignored over a `unix_socket`.
    """

    preset: str
    base_url: Annotated[str, RUNTIME]
    model: str | None = None
    api_key: Annotated[str | None, RUNTIME] = field(default=None, repr=False)
    concurrency: Annotated[int, RUNTIME] = 4
    timeout: Annotated[float, RUNTIME] = 300
    unix_socket: Annotated[str | None, RUNTIME] = None
    proxy: Annotated[str | None, RUNTIME] = None


class IncompleteConversion(Exception):
    """A parser did not read every page of a document, such as for a failed OCR, a timeout, or a truncated or filtered answer of a `RemoteOcr`.

    A host takes it for a failed conversion, see `exar.ingest.parsers.cut_short`, which it retries later,
    and drops what the document converted to before, since that no longer matches the source.
    So a document that a parser always reads only in part, such as one with a page its OCR always fails on,
    fails every retry and stays without a conversion.
    """


@dataclass(slots=True, frozen=True, kw_only=True)
class Host:
    """What a host tells every component, each one taking the facts it has a field for.

    Plain data apart from the executor, so the facts reach worker processes.
    """

    executor: Executor | None = None
    """Where the synchronous components run, see `Offloaded`."""

    threads: int = 1
    batch_size: int = 8
    max_image_pixels: int | None = None
    ocr_languages: tuple[str, ...] = ("eng",)
    skip_ocr_with_text: bool = True
    extract_assets: bool = True
    classify_assets: bool = False
    device: Device = "cpu"
    remote_ocr: RemoteOcr | None = None


_HOST = Host()


def configure[C](
    cls: type[C],
    options: Mapping[str, object],
    host: Host = _HOST,
    /,
    **defaults: object,
) -> C:
    """Builds a component from the host facts it has a field for, its defaults, then the options of the operator.

    Raises:
        ValueError: For an option the component has no field for, which would otherwise be ignored unseen.
        ValidationError: For an option value the field refuses.

    Examples:
        >>> from exar.ingest.chunkers import TokenChunker, Whole
        >>> configure(TokenChunker, {"size": "512"})
        TokenChunker(overlap=0, tokenizer='character', size=512)
        >>> configure(Whole, {"size": 1})
        Traceback (most recent call last):
        ValueError: Whole takes no option size
    """
    names = inspect.signature(cls).parameters.keys()

    if unknown := sorted(options.keys() - names):
        raise ValueError(
            f"{getattr(cls, '__name__', cls)} takes no option {', '.join(unknown)}"
        )

    facts = {
        name: getattr(host, name)
        for name in (item.name for item in fields(host))
        if name in names
    }

    return adapter(cls).validate_python(facts | defaults | dict(options))


class _Sync[A, R](Protocol):
    def __call__(self, arg: A, /) -> R: ...


def offloaded[A, R](
    cls: type[_Sync[A, R]], /, **defaults: object
) -> Callable[[Mapping[str, object], Host], Offloaded[A, R]]:
    """Builds a synchronous component with `configure` and runs it on the executor of the host.

    Examples:
        >>> import asyncio
        >>> from exar.ingest.chunkers import Whole
        >>> chunk = offloaded(Whole)({}, Host())
        >>> [part.text for part in asyncio.run(chunk("some text"))]
        ['some text']
    """

    def build(options: Mapping[str, object], host: Host) -> Offloaded[A, R]:
        return Offloaded(configure(cls, options, host, **defaults), host.executor)

    return build


def fingerprint(component: object, /) -> str:
    """The digest of a configured component, such as a chunker, by its class and its options without the `RUNTIME` ones.

    The versions of the libraries it runs on never count.
    An `Offloaded` component is the component it runs.

    Raises:
        TypeError: For a component whose options pydantic cannot dump, such as one of an arbitrary class.

    Examples:
        >>> from exar.ingest.chunkers import TokenChunker
        >>> from exar.ingest.parsers import Docling, WithMacros
        >>> fingerprint(TokenChunker(size=512)) == fingerprint(offloaded(TokenChunker)({"size": "512"}, Host()))
        True
        >>> fingerprint(TokenChunker(size=512)) == fingerprint(TokenChunker(size=256))
        False
        >>> fingerprint(Docling(threads=4)) == fingerprint(Docling())
        True
        >>> fingerprint(WithMacros(parser=Docling(threads=4))) == fingerprint(WithMacros(parser=Docling()))
        True
        >>> fingerprint(lambda text: [])
        Traceback (most recent call last):
        TypeError: function has options pydantic cannot dump
    """
    if isinstance(component, Offloaded):
        return fingerprint(component.func)

    cls = type(component)

    try:
        options = adapter(cls).dump_json(component).decode()
    except (PydanticSchemaGenerationError, PydanticSerializationError) as error:
        raise TypeError(
            f"{cls.__qualname__} has options pydantic cannot dump"
        ) from error

    return digest(f"{cls.__module__}.{cls.__qualname__} {options}")
