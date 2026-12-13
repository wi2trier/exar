"""`Grep`, which finds the lines of files that match a pattern."""

from collections import defaultdict
from collections.abc import Callable, Container, Sequence
from copy import replace
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import PurePosixPath
from stat import S_ISREG
from typing import Annotated, ClassVar, Literal

import anyio.to_thread
from pydantic import Field

from ..._shared.aio import gather
from ..._tooling import ToolConfig
from ...errors import Retry
from ...memory import Mount
from ...memory.mounts import Mounts, current, narrow
from ...schema import Derived, PythonOnly, serializable
from ...text import LineClip, hint_suffix
from ...typing import Effect, ToolResult
from ..common import (
    DEFAULT_EXCLUDE_DIRS,
    FullLinesArg,
    Hint,
    IncludeIgnoredArg,
    WorkerLimiter,
    line_clip,
    no_hint,
    omission_hints,
)
from .engines import AnyGrepEngine, GrepLine, GrepMatch, GrepQuery, Python

__all__ = [
    "BLOCK_SEP",
    "GROUP_SEP",
    "MAX_RESULTS",
    "Grep",
    "GrepContextArg",
    "GrepOutputMode",
    "GrepPatternArg",
    "format_matches",
]

BLOCK_SEP = "\n---\n"
"""Separator placed between distinct blocks in formatted output."""

GROUP_SEP = "\n--\n"
"""Lighter rule than `BLOCK_SEP` for sub-blocks under one heading.

Marks a gap between discontiguous runs that share a heading without repeating the heading.
"""


MAX_RESULTS = 10_000
"""Ceiling on `max_results`, which bounds what a search holds in memory."""

_MAX_CONTEXT = 100
"""Ceiling on `context`, since every block holds its context lines too."""

type GrepOutputMode = Literal["content", "files_with_matches", "count"]

GrepPatternArg = Annotated[
    str,
    Field(
        description=(
            "Text or regular expression pattern to search for. Write it in the "
            "language the documents are likely written in, and retry in another "
            "language (e.g. English or the user's) when nothing matches."
        ),
    ),
]
GrepGlobArg = Annotated[
    str | None,
    Field(
        description=(
            "Optional glob restricting which files are searched, matched "
            "against workspace-relative paths (e.g. `*.md` or `reports/*.txt`). "
            "Lead with a scope prefix to restrict the operation to that one scope; "
            "without a prefix it spans every scope you can access."
        ),
    ),
]
GrepContextArg = Annotated[
    int,
    Field(
        description="Number of context lines to include before and after a match.",
        ge=0,
        le=_MAX_CONTEXT,
    ),
]
GrepMaxResultsArg = Annotated[
    int,
    Field(
        description=(
            "Maximum number of matching lines to return, or of files in the "
            "`files_with_matches` and `count` modes."
        ),
        ge=1,
        le=MAX_RESULTS,
    ),
]
GrepCaseSensitiveArg = Annotated[
    bool,
    Field(
        description=(
            "When true, match case exactly.  Defaults to case-insensitive search."
        ),
    ),
]
GrepLiteralArg = Annotated[
    bool,
    Field(
        description=(
            "When true, treat `pattern` as a literal string rather than a "
            "regular expression.  Use this to search for characters like "
            "`.`, `(`, or `?` without escaping them."
        ),
    ),
]
GrepOutputModeArg = Annotated[
    GrepOutputMode,
    Field(
        description=(
            "Output mode: `content` returns match blocks with context, "
            "`files_with_matches` returns only the filenames that contain "
            "a match, and `count` returns per-file match counts.  Use the "
            "lighter modes to scope a broad search before drilling into "
            "specific matches."
        ),
    ),
]


@dataclass(slots=True, frozen=True)
class _Hit:
    """A file with matches, under the mount that found it."""

    mount: Mount
    local: str
    count: int
    """How many of its lines match."""

    @property
    def file_path(self) -> str:
        """The file as every result spells it."""
        return self.mount.render(self.local)


def _never(local: str, matched: Container[str], /) -> bool:
    return False


def _cut(block: GrepMatch, left: int) -> tuple[GrepMatch, int]:
    """A block up to a number of matching lines, cut after its last kept one, and what is left.

    Examples:
        >>> line = GrepLine(line_number=1, text="x", is_match=True)
        >>> block, left = _cut(GrepMatch(file_path="a", lines=(line, line)), 1)
        >>> len(block.lines), left
        (1, 0)
    """
    lines: list[GrepLine] = []

    for line in block.lines:
        if line.is_match:
            if not left:
                break

            left -= 1

        lines.append(line)

    return replace(block, lines=tuple(lines)), left


def format_matches(matches: Sequence[GrepMatch], clip: LineClip) -> str:
    """Renders matches with each document path once as a heading.

    Every line then carries only its number with `:` for matches and `-` for context.
    Distinct documents are split by `BLOCK_SEP` and discontiguous blocks within a document by `GROUP_SEP`.
    """
    parts: list[str] = []
    prev_file: str | None = None

    for m in matches:
        if prev_file is None:
            head = f"{m.file_path}\n"
        elif m.file_path != prev_file:
            head = f"{BLOCK_SEP}{m.file_path}\n"
        else:
            head = GROUP_SEP

        prev_file = m.file_path

        for i, line in enumerate(m.lines):
            prefix = head if i == 0 else "\n"
            mark = ":" if line.is_match else "-"

            # A match is clipped around its hit, so the cut never takes it.
            text = (
                clip.around(line.text, line.match_start or 0)
                if line.is_match
                else clip(line.text)
            )
            parts.append(f"{prefix}{line.line_number}{mark}{text}")

    return "".join(parts)


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Grep(ToolConfig[ToolResult[list[GrepMatch]]]):
    """Searches the files below mounts for a pattern, a tool of effect `"read"`.

    Every mode counts the matches of every file in one parallel run per mount,
    and the content mode then reads the lines of only the files it shows, in path order up to `max_results`,
    so what a search holds is bounded by what it renders while its hints still know the total.
    A matching line is clipped around its match, so the cut never takes the hit itself,
    and a context line from its start, and `full_lines` lifts the clip from both.

    Args:
        mounts: The mounts to search, a sequence or a function of the run.
        engine: Scans the files, pure Python or ripgrep as one of `GREP_ENGINES` in the spec, or any `GrepEngine` of Python code.
        max_line_chars: Characters per line before it is clipped, which keeps long lines from flooding the context.
        exclude_dirs: Names of directories that no search enters unless `include_ignored` is set.
        binary_suffixes: Suffixes of files whose bytes are no text, which a glob must not name alone,
            since a search never opens them and would answer no matches for a file it never read.
        hidden: What `include_ignored` reveals, as the hint on hidden files names it.
        guidance: What to add to the description before how it searches, such as when to prefer another tool.
        notes: What to add to the description after it, such as which duplicate files are left out.
        hint: What to add to a refusal of a glob, a tool to use instead.
        shadowed: Whether a file with matches is dropped for another with matches that represents it,
            given the file and every file of the root with matches, such as an original and its converted text.
        limiter: Bounds the scans that run at once, four by default, and is shared between tools by passing it to each.

    Examples:
        >>> import asyncio, tempfile
        >>> from pathlib import Path
        >>> folder = Path(tempfile.mkdtemp())
        >>> _ = (folder / "a.md").write_text("one\\ntwo\\nthree\\n")
        >>> grep = Grep(mounts=[Mount(source=folder, target="/notes")])
        >>> print(asyncio.run(grep.run("T[WH]", context=0)).text)
        /notes/a.md
        2:two
        --
        3:three
    """

    mounts: Mounts
    engine: AnyGrepEngine = field(default_factory=Python)
    effect: ClassVar[Effect] = "read"
    name: str = "grep"
    max_line_chars: int = 200
    exclude_dirs: tuple[str, ...] = DEFAULT_EXCLUDE_DIRS
    binary_suffixes: frozenset[str] = frozenset()
    hidden: str = "common build and vendor directories"
    hint: PythonOnly[Hint] = no_hint
    shadowed: PythonOnly[Callable[[str, Container[str]], bool]] = _never
    limiter: Derived[WorkerLimiter] = field(
        default_factory=WorkerLimiter, repr=False, compare=False
    )

    def _binary_glob(self, glob: str | None) -> str:
        """The refusal of a glob that can only match files whose bytes are no text, empty for any other."""
        if not glob or PurePosixPath(glob).suffix.lower() not in self.binary_suffixes:
            return ""

        return (
            f"'{glob}' matches only files whose bytes are not text, which a search "
            f"never opens, so it can only ever report no matches.{self.hint('binary', glob)}"
        )

    def _candidates(
        self, mounts: Sequence[Mount], mount: Mount, glob: str | None, ignoring: bool
    ) -> tuple[list[str], int]:
        """The visible files and the number of hidden entries, counting a skipped tree once."""

        def hidden(local: str) -> bool:
            return local.rpartition("/")[2] in self.exclude_dirs or mount.hides(local)

        visible: list[str] = []
        skipped = 0

        for local, status in mount.walk(
            "", glob, mounts=mounts, dirs=ignoring, prune=hidden if ignoring else None
        ):
            if ignoring and hidden(local):
                skipped += 1
            elif S_ISREG(status.st_mode):
                visible.append(local)

        return visible, skipped

    async def _hits(
        self,
        mounts: Sequence[Mount],
        mount: Mount,
        query: GrepQuery,
        glob: str | None,
        ignoring: bool,
    ) -> tuple[list[_Hit], int]:
        """The files with matches in one mount, and how many files it hid.

        One run per mount, each anchored in its own folder, so an unprefixed `reports/*.txt`
        names that subdirectory of every mount the call spans,
        while a prefixed one has already narrowed the mounts to the one it names.
        The engine scans the files that the mount lists once, so both engines see the same ones.
        """
        root = mount.root()

        if not root.exists():
            return [], 0

        async with self.limiter:
            files, hidden = await anyio.to_thread.run_sync(
                self._candidates, mounts, mount, glob, ignoring
            )
            counts = await self.engine.count(query, root, files)

        return [
            _Hit(mount, local, count)
            for local, count in counts.items()
            if not self.shadowed(local, counts)
        ], hidden

    async def _blocks(
        self, hits: Sequence[_Hit], query: GrepQuery, limit: int
    ) -> list[GrepMatch]:
        """The match blocks of the leading hits, up to a limit of matching lines.

        The counts say which files the limit reaches, so only those are read for their lines,
        and the last one is cut after its last line shown.
        """
        leading: list[_Hit] = []
        reached = 0

        for hit in hits:
            if reached >= limit:
                break

            leading.append(hit)
            reached += hit.count

        groups = [
            (mount, [hit.local for hit in group])
            for mount, group in groupby(leading, key=lambda hit: hit.mount)
        ]

        async def search(group: tuple[Mount, list[str]]) -> list[GrepMatch]:
            async with self.limiter:
                return await self.engine.search(
                    replace(query, max_count=limit),
                    group[0].root(),
                    group[1],
                )

        found = await gather(search, groups)
        blocks: defaultdict[str, list[GrepMatch]] = defaultdict(list)

        for (mount, _files), matches in zip(groups, found, strict=True):
            for match in matches:
                block = replace(match, file_path=mount.render(match.file_path))
                blocks[block.file_path].append(block)

        kept: list[GrepMatch] = []
        left = limit

        for hit in leading:
            for block in blocks[hit.file_path]:
                if left:
                    block, left = _cut(block, left)
                    kept.append(block)

        return kept

    async def run(
        self,
        pattern: GrepPatternArg,
        glob: GrepGlobArg = None,
        context: GrepContextArg = 2,
        max_results: GrepMaxResultsArg = 50,
        case_sensitive: GrepCaseSensitiveArg = False,
        literal: GrepLiteralArg = False,
        output_mode: GrepOutputModeArg = "content",
        include_ignored: IncludeIgnoredArg = False,
        full_lines: FullLinesArg = False,
    ) -> ToolResult[list[GrepMatch]]:
        """Search documents for a pattern.

        Defaults to case-insensitive regex search.  Set ``literal=True``
        to disable regex interpretation, or ``case_sensitive=True`` for
        exact case matching.  Use ``output_mode`` to switch between full
        match context, filenames only, or per-file counts.
        """
        if refusal := self._binary_glob(glob):
            raise Retry(refusal)

        query = GrepQuery(
            pattern=pattern,
            case_sensitive=case_sensitive,
            literal=literal,
            context_lines=context,
        )
        ignoring = not include_ignored
        # A prefix of a mount on the glob narrows the search to that mount.
        # The pattern stays raw, since it matches file content, which is never normalized.
        mounts = current(self.mounts)
        scoped, glob = narrow(mounts, glob)
        results = await gather(
            lambda mount: self._hits(mounts, mount, query, glob, ignoring), scoped
        )
        hits = sorted(
            (hit for batch, _hidden in results for hit in batch),
            key=lambda hit: hit.file_path,
        )
        hints: list[str] = []

        # The structured data is what backs the text, since a client cites what it is given:
        # the blocks shown in content mode, and in the counting modes, which show no line, the files listed.
        if output_mode == "content":
            clip = line_clip(self.max_line_chars, full_lines)
            data = await self._blocks(hits, query, max_results)
            body = format_matches(data, clip)
            total = sum(hit.count for hit in hits)
            hints += clip.hints()
        else:
            listed = hits[:max_results]
            data = [GrepMatch(file_path=hit.file_path, lines=()) for hit in listed]
            body = "\n".join(
                hit.file_path
                if output_mode == "files_with_matches"
                else f"{hit.file_path}: {hit.count}"
                for hit in listed
            )
            total = len(hits)

        hints += omission_hints(
            hidden=sum(hidden for _batch, hidden in results),
            max_results=max_results,
            total=total,
            what=self.hidden,
        )

        return ToolResult(data=data, text=(body or "(no matches)") + hint_suffix(hints))
