"""The engines of `Grep`, which count and read the matches of a pattern in files below a folder."""

import re
from collections.abc import Callable, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Protocol, override

from ...errors import Retry
from ...helpers import run_in_executor
from ...ingest.executors import LazyPool, ProcessPool
from ...memory.mounts import MAX_FILE_BYTES, open_beneath
from ...schema import Derived, Family, Open, derive, serializable
from ...subprocess import require
from ...text import decode
from ..common import DEFAULT_WORKERS
from ._match import GrepLine, GrepMatch, GrepQuery
from .rg import rg_count, rg_search

__all__ = [
    "GREP_ENGINES",
    "AnyGrepEngine",
    "GrepEngine",
    "GrepLine",
    "GrepMatch",
    "GrepQuery",
    "Python",
    "Ripgrep",
]


class GrepEngine(Protocol):
    """Counts and reads the matches of a pattern in the files below a folder, which `Grep` calls.

    The `Python` and `Ripgrep` engines are the ones a spec names, and Python code passes any other.
    `Grep` lists the files, so every engine searches the same ones, by path relative to the folder.
    Each raises `Retry` for what the model can correct, such as a pattern that cannot be parsed
    or an output past the limit, which a narrower pattern avoids.
    """

    async def count(
        self, query: GrepQuery, root: Path, files: Sequence[str]
    ) -> dict[str, int]:
        """The number of matching lines by path, for the files that have any."""
        ...

    async def search(
        self, query: GrepQuery, root: Path, files: Sequence[str]
    ) -> list[GrepMatch]:
        """The match blocks of the files, each with its context lines."""
        ...


def _compile(query: GrepQuery) -> re.Pattern[str]:
    try:
        return re.compile(
            re.escape(query.pattern) if query.literal else query.pattern,
            0 if query.case_sensitive else re.IGNORECASE,
        )
    except re.error as error:
        raise Retry(f"Invalid pattern: {error}") from error


def _lines(root: Path, local: str) -> list[str] | None:
    """The lines of a text file, `None` for a missing file, one that is no text, or one over `MAX_FILE_BYTES`."""
    try:
        with open_beneath(root, local) as file:
            content = file.read(MAX_FILE_BYTES + 1)
    except OSError:
        return None

    if len(content) > MAX_FILE_BYTES or (decoded := decode(content)) is None:
        return None

    lines = decoded.text.split("\n")

    if not lines[-1]:
        lines.pop()

    return [line.removesuffix("\r") for line in lines]


def _blocks(
    lines: Sequence[str], regex: re.Pattern[str], context: int, max_count: int | None
) -> list[tuple[GrepLine, ...]]:
    """The match blocks of lines, where runs of matches with their context lines are one block each."""
    starts: dict[int, int] = {}

    for index, line in enumerate(lines):
        if max_count is not None and len(starts) >= max_count:
            break

        if found := regex.search(line):
            starts[index] = found.start()

    ranges: list[list[int]] = []

    for index in starts:
        first, last = max(index - context, 0), min(index + context, len(lines) - 1)

        if context and ranges and first <= ranges[-1][1] + 1:
            ranges[-1][1] = last
        else:
            ranges.append([first, last])

    return [
        tuple(
            GrepLine(
                line_number=number + 1,
                text=lines[number],
                is_match=number in starts,
                match_start=starts.get(number),
            )
            for number in range(first, last + 1)
        )
        for first, last in ranges
    ]


def _count(query: GrepQuery, root: Path, files: Sequence[str]) -> dict[str, int]:
    """The counts of `Python.count`, which run in a worker process."""
    regex = _compile(query)
    counts: dict[str, int] = {}

    for local in files:
        lines = _lines(root, local)

        if lines and (found := sum(bool(regex.search(line)) for line in lines)):
            counts[local] = found

    return counts


def _search(query: GrepQuery, root: Path, files: Sequence[str]) -> list[GrepMatch]:
    """The blocks of `Python.search`, which run in a worker process."""
    regex = _compile(query)

    return [
        GrepMatch(file_path=local, lines=block)
        for local in files
        for block in _blocks(
            _lines(root, local) or (), regex, query.context_lines, query.max_count
        )
    ]


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Python(GrepEngine):
    """Searches with the regular expressions of Python's `re` module, which needs nothing installed.

    The files are read whole, so it suits folders of notes and documents and `Ripgrep` large trees,
    and it skips files over 8 MiB.
    A pattern is model input that may backtrack without end, so every call scans in a warm worker process,
    which is killed once the call outlives `timeout_seconds` and refused with a `Retry`.
    The workers start with the first call and are daemonic, and `pool.shutdown()` stops them earlier, such as with the server.

    Args:
        timeout_seconds: Most seconds that one call spends scanning, which the worker is killed after.
    """

    timeout_seconds: float = 10.0
    pool: Derived[Executor] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        derive(
            self,
            pool=LazyPool(
                lambda: ProcessPool(DEFAULT_WORKERS, timeout=self.timeout_seconds)
            ),
        )

    async def _scan[**P, R](
        self, func: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs
    ) -> R:
        try:
            return await run_in_executor(self.pool, func, *args, **kwargs)
        except TimeoutError as error:
            raise Retry(
                "The pattern takes too long to match, so simplify it, "
                "such as by avoiding nested repetitions, or search for a literal"
            ) from error

    @override
    async def count(
        self, query: GrepQuery, root: Path, files: Sequence[str]
    ) -> dict[str, int]:
        return await self._scan(_count, query, root, files)

    @override
    async def search(
        self, query: GrepQuery, root: Path, files: Sequence[str]
    ) -> list[GrepMatch]:
        return await self._scan(_search, query, root, files)


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Ripgrep(GrepEngine):
    """Searches with the `rg` binary of ripgrep, which must be installed and is much faster on large trees.

    It reads legacy encodings like ripgrep does.
    """

    def __post_init__(self) -> None:
        require("rg")

    @override
    async def count(
        self, query: GrepQuery, root: Path, files: Sequence[str]
    ) -> dict[str, int]:
        return await rg_count(query, root, files)

    @override
    async def search(
        self, query: GrepQuery, root: Path, files: Sequence[str]
    ) -> list[GrepMatch]:
        return await rg_search(query, root, files)


GREP_ENGINES = Family("grep engine", (Python, Ripgrep))
"""The engines of `Grep` a spec names, which count and read the matches of a pattern in files below a folder."""

type AnyGrepEngine = Annotated[GrepEngine, Open(GREP_ENGINES)]
"""One of `GREP_ENGINES` or any other `GrepEngine` of Python code, which serialized forms and JSON Schemas only know as one of `GREP_ENGINES`."""
