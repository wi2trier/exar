"""What the engines of `Grep` look for and the matches they report."""

from dataclasses import dataclass

__all__ = ["GrepLine", "GrepMatch", "GrepQuery"]


@dataclass(slots=True, frozen=True, kw_only=True)
class GrepQuery:
    """What an engine looks for in the files it is given.

    Args:
        pattern: Regular expression, or the text itself if `literal`.
        case_sensitive: Whether to match case exactly.
        literal: Whether the pattern is the text itself and no regular expression.
        context_lines: Lines before and after each match that a search reports.
        max_count: Most matching lines that a search reports per file, all if None.
    """

    pattern: str
    case_sensitive: bool = False
    literal: bool = False
    context_lines: int = 0
    max_count: int | None = None


@dataclass(slots=True, frozen=True, kw_only=True)
class GrepLine:
    """A single line in a match block."""

    line_number: int
    text: str
    is_match: bool
    match_start: int | None = None
    """Character offset of the first match in *text*, ``None`` for context."""


@dataclass(slots=True, frozen=True, kw_only=True)
class GrepMatch:
    """A match block in a document with a path relative to the search root."""

    file_path: str
    lines: tuple[GrepLine, ...]
