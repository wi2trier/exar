"""`Jq`, which filters JSON documents with `jq`."""

import re
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Annotated, ClassVar

import anyio.to_thread
from pydantic import Field, JsonValue
from pydantic_core import to_json

from ..._tooling import ToolConfig
from ...errors import Retry
from ...memory.mounts import Mount, Mounts, current
from ...schema import PythonOnly, serializable
from ...subprocess import require, run, sanitized_env
from ...text import hint_suffix
from ...typing import Effect, ToolResult
from ..batch import BatchData, BatchShare, batch_field, serve_batch
from ..common import (
    MAX_DOCUMENT_CHARS,
    Hint,
    no_hint,
    read_text_or_retry,
    resolve_file_or_retry,
)
from ._command import failing_as_command

__all__ = [
    "SHAPE_FILTER",
    "Jq",
    "JqResult",
    "jq_filter",
]

SHAPE_FILTER = (
    'def shape: if type == "object" '
    "then (to_entries | map({(.key): (.value | type)}) | add // {}) "
    'elif type == "array" '
    "then {array: length, element: (if length > 0 then (.[0] | shape) else null end)} "
    "else type end; shape"
)
"""The filter a call of `Jq` with no filter runs: the document's keys and their types.

The cheap first call, since a filter cannot be written without knowing the keys of a document,
and the only other way to learn them is `.`, which returns the whole file.
"""


_JSON_SUFFIXES = frozenset({".json"})

_DIRECTIVE = re.compile(
    r"(?:[ \t\r\n]++|#(?:[^\\\n]|\\\r?\n|\\.)*+)*+(?:import|include|module)\b",
    re.DOTALL,
)
"""A program that starts, after the whitespace and comments of jq, with the keyword of a directive that makes jq read a module.

A module is a file that an absolute `search` path puts anywhere on disk.
The lexer of jq ends a comment at a newline or a carriage return and newline that no odd run of backslashes escapes,
and treats every other character, such as a lone carriage return or a Unicode line separator, as part of the comment.
"""


def _starts_with_directive(program: str) -> bool:
    """Whether a jq program starts, after its whitespace and comments, with a module directive.

    Jq allows directives only there, so a keyword anywhere else is a string, a field, or a syntax error that jq handles itself.

    >>> [_starts_with_directive(program) for program in ('# a\\n include "x"; .', '.include', 'select(.type == "module")')]
    [True, False, False]
    """
    return _DIRECTIVE.match(program) is not None


async def jq_filter(filter_expr: str, document: str) -> list[JsonValue]:
    """Runs a jq filter against a JSON *document*.

    The document is passed as the text it was read as rather than as a parsed object:
    jq parses it either way, so decoding it here only to re-encode it would hold a large file in memory twice
    and move a malformed-JSON error out of the message of jq and into a traceback of our own.

    The filter sees the document alone: module directives are refused, and jq runs in an empty folder without the environment of the server,
    which `$ENV` would otherwise expose.

    Args:
        filter_expr: A jq filter expression, such as `.[] | .name`.
        document: JSON text to filter.

    Returns:
        The parsed JSON values the filter produced.

    Raises:
        Retry: If the document or the filter is invalid, or jq cannot run, fails, times out, or writes too much.
    """
    if _starts_with_directive(filter_expr):
        raise Retry(
            "jq failed: module directives are not available, so the filter may not start with import, include, or module"
        )

    # jq exits 2 for usage errors, 3 for compile errors, and 5 on bad input.
    # An empty folder as the library path and the working directory leaves a relative import no module to find.
    # An absolute `search` path of an import still reaches any file, which jq has no option to refuse, so the guard above is the barrier.
    with (
        tempfile.TemporaryDirectory() as empty,
        failing_as_command("jq", "narrow the filter", filter_expr),
    ):
        result = await run(
            ["jq", "-c", "-L", empty, "--", filter_expr],
            stdin=document.encode("utf-8"),
            cwd=Path(empty),
            env=sanitized_env(),
        )

    return list(result.stdout_ndjson())


JqFilePathsArg = Annotated[
    list[str],
    batch_field(
        "Full workspace paths of the JSON documents to filter, each with the same filter."
    ),
]
JqFilterArg = Annotated[
    str | None,
    Field(
        description=(
            "jq filter expression to run against each document, e.g. "
            "`.items | map(.name)`. Omit it to get the top-level keys and "
            "their types (for an array, its length and the shape of its first "
            "element), which is the cheap first call."
        ),
    ),
]


@dataclass(slots=True, frozen=True, kw_only=True)
class JqResult:
    """The values a filter produced, one entry per output jq emitted."""

    file_path: str
    filter: str
    values: tuple[JsonValue, ...] = ()
    encoding: str | None = None


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Jq(ToolConfig[ToolResult[BatchData[JqResult]]]):
    """Filters JSON documents below mounts with the `jq` binary, which must be installed, a tool of effect `"read"`.

    The filter runs over the whole document and returns only what it selects.
    A call without a filter returns the top-level keys and their types (`SHAPE_FILTER`).
    Each document is filtered on its own, so one that fails is reported under its path.

    Args:
        mounts: The mounts of the documents, a sequence or a function of the run.
        max_document_chars: Most characters of one document, which is decoded whole.
        hint: What to add to a refusal of a directory or a file of another format, a tool to use instead.

    Examples:
        >>> import asyncio, tempfile
        >>> from pathlib import Path
        >>> from exar.memory import Mount
        >>> folder = Path(tempfile.mkdtemp())
        >>> _ = (folder / "a.json").write_text('{"items": [{"name": "x"}]}')
        >>> jq = Jq(mounts=[Mount(source=folder)])
        >>> print(asyncio.run(jq.run(["a.json"], ".items | map(.name)")).text)
        ==> a.json <==
        ["x"]
    """

    mounts: Mounts
    effect: ClassVar[Effect] = "read"
    name: str = "jq"
    max_document_chars: int = MAX_DOCUMENT_CHARS
    hint: PythonOnly[Hint] = no_hint

    def __post_init__(self) -> None:
        require("jq")

    async def _filter(
        self, mounts: Sequence[Mount], file_path: str, filter: str | None
    ) -> ToolResult[JqResult]:
        mount, local, _absolute = resolve_file_or_retry(mounts, file_path, self.hint)

        if PurePosixPath(file_path).suffix.lower() not in _JSON_SUFFIXES:
            raise Retry(
                f"'{file_path}' is not a JSON document. Filterable formats: "
                f"{', '.join(sorted(_JSON_SUFFIXES))}.{self.hint('format', file_path)}"
            )

        decoded = await anyio.to_thread.run_sync(
            read_text_or_retry, mount, local, file_path, self.max_document_chars
        )

        values = await jq_filter(filter or SHAPE_FILTER, decoded.text)

        result = JqResult(
            file_path=file_path,
            filter=filter or SHAPE_FILTER,
            values=tuple(values),
            encoding=decoded.encoding,
        )
        body = "\n".join(to_json(value).decode() for value in result.values)
        hints = ["shape only, pass a filter to select values"] if filter is None else []

        return ToolResult(
            data=result, text=(body or "(no values)") + hint_suffix(hints)
        )

    async def run(
        self, file_paths: JqFilePathsArg, filter: JqFilterArg = None
    ) -> ToolResult[BatchData[JqResult]]:
        """Filter one or more JSON documents with a jq expression.

        Prefer this over reading a JSON document: the filter runs over the
        whole file and returns only what it selects, where a line read spends
        the context on the records the question does not need.  Call it without
        a filter first to learn the top-level keys and their types.  Each
        document is filtered on its own and reported under its path.
        """
        mounts = current(self.mounts)

        async def run(file_path: str, _share: BatchShare) -> ToolResult[JqResult]:
            return await self._filter(mounts, file_path, filter)

        return await serve_batch(file_paths, run, key=str, concurrency=self.concurrency)
