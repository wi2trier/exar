"""The typed async wrappers of ripgrep that `Ripgrep` uses, which raise a `Retry` the model can read for every failure."""

import base64
import logging
from collections.abc import Iterator, Sequence
from itertools import batched
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from ..._shared.aio import gather
from ...subprocess import SubprocessError, SubprocessResult, run, sanitized_env
from ...text import decode
from ..common import DEFAULT_WORKERS
from ._command import failing_as_command
from ._match import GrepLine, GrepMatch, GrepQuery

__all__ = ["rg_count", "rg_search"]

logger = logging.getLogger(__name__)


def _decode(raw: bytes) -> str | None:
    """Bytes ripgrep reported as text, ``None`` where they are not text at all."""
    decoded = decode(raw)
    return decoded.text if decoded is not None else None


class _RgText(BaseModel):
    """ripgrep's "arbitrary data" object, in either form it is emitted in.

    ripgrep fills in ``text`` only for valid UTF-8 and falls back to base64
    ``bytes`` for everything else, such as a line out of a Latin-1 file or a
    filename the filesystem never validated.
    """

    model_config = ConfigDict(frozen=True)

    text: str | None = None
    bytes: str | None = None

    def decode(self) -> str | None:
        """Return the value as text, decoding the base64 fallback.

        The fallback goes through the shared decoder, so legacy Western
        content reads back as text instead of being lost.  ``None`` means
        neither form was filled in, or the bytes are not text at all.
        """
        if self.text is not None:
            return self.text
        if self.bytes is None:
            return None

        try:
            raw = base64.b64decode(self.bytes)
        except ValueError:
            return None

        return _decode(raw)


class _RgSubmatch(BaseModel):
    """Where one match sits in its line, as a byte offset."""

    model_config = ConfigDict(frozen=True)

    start: int


class _RgLineData(BaseModel):
    """The payload of a ``match`` or ``context`` event."""

    model_config = ConfigDict(frozen=True)

    path: _RgText
    lines: _RgText
    line_number: int
    submatches: tuple[_RgSubmatch, ...] = ()

    def match_start(self) -> int | None:
        """The first match's offset in characters rather than ripgrep's bytes.

        ``None`` for a context line, and for a line ripgrep could only hand
        over as bytes, whose decoded characters no longer line up with them.
        """
        if not self.submatches or self.lines.text is None:
            return None

        start = self.submatches[0].start

        if self.lines.text.isascii():
            return start

        return len(self.lines.text.encode()[:start].decode(errors="ignore"))


class _RgLineEvent(BaseModel):
    """An event carrying one matching or surrounding line."""

    model_config = ConfigDict(frozen=True)

    type: Literal["match", "context"]
    data: _RgLineData


_FILES_PER_RUN = 1_000
"""Most files one run of ripgrep names, which keeps its command line far below ``ARG_MAX``."""


async def _rg(
    flags: Sequence[str],
    query: GrepQuery,
    root: Path,
    files: Sequence[str],
    narrow: str,
) -> list[SubprocessResult]:
    """The results of ripgrep for the files in batches that run in parallel, each path relative to *root*.

    ripgrep exits 1 when there are no matches, which is no error, and 2 for a file
    it could not read as well as for a pattern it could not parse, which only
    the former survives with output.

    Raises:
        Retry: If a run fails without any output, mostly on a pattern it cannot parse, or its output exceeds the limit.
    """
    flags = [
        "--no-config",
        *flags,
        *([] if query.case_sensitive else ["--ignore-case"]),
        *(["--fixed-strings"] if query.literal else []),
    ]

    with failing_as_command("rg", narrow, query.pattern):
        results = await gather(
            lambda batch: run(
                ["rg", *flags, "--", query.pattern, *batch],
                allowed_returncodes=(1, 2),
                cwd=root,
                env=sanitized_env(),
            ),
            batched(files, _FILES_PER_RUN),
            limit=DEFAULT_WORKERS,
        )

        for result in results:
            if result.returncode == 2:
                if not result.stdout:
                    raise SubprocessError(result)

                logger.warning(
                    "rg skipped files below %s: %s", root, result.stderr_text.strip()
                )

    return results


async def rg_count(
    query: GrepQuery, root: Path, files: Sequence[str]
) -> dict[str, int]:
    """Count the matching lines of every file of *files* below *root*, for those that have any.

    ripgrep runs with *root* as its working directory, so the *files* are named by path relative to it
    and come back that way.
    A named file is searched whatever the ignore files say, so a workspace under an ignored directory stays searchable.

    Raises:
        Retry: If ripgrep fails, mostly on a pattern it cannot parse, or its output exceeds the limit.
    """
    results = await _rg(
        ["--count", "--null", "--with-filename"],
        query,
        root,
        files,
        "narrow the pattern or the glob",
    )
    counts: dict[str, int] = {}

    # `--null` ends a path with NUL and a count with a newline, which a path may hold too,
    # so the output is read as `path NUL count NL` pairs rather than as lines.
    for result in results:
        raw, *fields = result.stdout.split(b"\0")

        for field in fields:
            count, _, following = field.partition(b"\n")

            if (path := _decode(raw)) is not None:
                counts[path] = int(count)

            raw = following

    return counts


def _block(path: str | None, lines: list[GrepLine]) -> Iterator[GrepMatch]:
    """The block of *lines* under *path*, or none before the first line."""
    if lines and path is not None:
        yield GrepMatch(file_path=path, lines=tuple(lines))


def _blocks(result: SubprocessResult, *, context_lines: int) -> Iterator[GrepMatch]:
    """The match blocks of one ``--json`` run."""
    block_lines: list[GrepLine] = []
    block_path: str | None = None

    for raw in result.stdout.splitlines():
        try:
            event = _RgLineEvent.model_validate_json(raw)

        # Any other event, such as the begin or end of a file, delimits a block,
        # and so does one this wrapper does not model, which costs that line rather than every result.
        except ValidationError:
            logger.debug("Skipping unmodeled ripgrep event: %r", raw)
            yield from _block(block_path, block_lines)
            block_lines = []
            block_path = None

            continue

        line_path = event.data.path.decode()
        text = event.data.lines.decode()

        if line_path is None or text is None:
            logger.debug("Skipping undecodable ripgrep line: %r", raw)

            continue

        is_match = event.type == "match"

        # Without --context, consecutive matches have no separator,
        # so flush the previous block before starting a new one.
        if is_match and context_lines == 0:
            yield from _block(block_path, block_lines)
            block_lines = []

        block_path = line_path
        block_lines.append(
            GrepLine(
                line_number=event.data.line_number,
                # Strip the terminator in both spellings: a CRLF source would
                # otherwise carry a carriage return into every formatted line.
                text=text.rstrip("\r\n"),
                is_match=is_match,
                match_start=event.data.match_start(),
            )
        )

    yield from _block(block_path, block_lines)


async def rg_search(
    query: GrepQuery, root: Path, files: Sequence[str]
) -> list[GrepMatch]:
    """Search the *files* below *root* for the pattern of the *query* using ripgrep.

    The files are named rather than walked, since the caller found which ones to search,
    so it reads the lines of only those it shows.
    They are searched in parallel and come back in no particular order.

    Returns:
        Match blocks parsed from ripgrep's JSON output, each path relative to
        *root*.  Each block contains one or more lines, and ``is_match``
        distinguishes matching lines from surrounding context.

    Raises:
        Retry: If ripgrep cannot run, fails, times out, or its output exceeds the limit.
    """
    flags = [
        "--json",
        *(["--context", str(query.context_lines)] if query.context_lines else []),
        *(["--max-count", str(query.max_count)] if query.max_count else []),
    ]
    results = await _rg(
        flags, query, root, files, "narrow the pattern or show fewer lines"
    )

    return [
        block
        for result in results
        for block in _blocks(result, context_lines=query.context_lines)
    ]
