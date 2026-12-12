"""The arguments and results of `exar.tools.media.View`, which import no decoder."""

from dataclasses import dataclass
from typing import Annotated

from pydantic import ConfigDict, Field

from .batch import batch_field

__all__ = [
    "MAX_BYTES",
    "MAX_VIDEO_BYTES",
    "BinaryRead",
    "BinaryReadResult",
    "BinaryReadsArg",
]

MAX_BYTES = 20 * 1024 * 1024
"""Default cap on the bytes of an image or document read off disk."""

MAX_VIDEO_BYTES = 128 * 1024 * 1024
"""Default cap on the bytes of a video, which is read whole into memory to be sampled and exceeds the upload cap of hivegent (50 MiB)."""


BinaryFilePathArg = Annotated[
    str,
    Field(description="Full workspace path of the image, PDF, SVG, or video to read."),
]
PagesArg = Annotated[
    str | None,
    Field(
        description=(
            "PDF and TIFF only: pages to extract, 1-indexed. Accepts a single page "
            "(`3`), a range (`2-5`), or a comma-separated list (`1,3,5-7`). "
            "Omit to send the whole document. Rejected for other inputs."
        ),
    ),
]


@dataclass(slots=True, frozen=True, kw_only=True)
class BinaryRead:
    """One image, document, or video to attach, with the pages of a PDF or TIFF to take."""

    __pydantic_config__ = ConfigDict(extra="forbid")

    file_path: BinaryFilePathArg
    pages: PagesArg = None

    @property
    def key(self) -> str:
        """The path, plus the page selection when one was made.

        Examples:
            >>> BinaryRead(file_path="~/a.pdf", pages="2-3").key
            '~/a.pdf (pages=2-3)'
        """
        pages = f" (pages={self.pages})" if self.pages else ""

        return f"{self.file_path}{pages}"


BinaryReadsArg = Annotated[
    list[BinaryRead],
    batch_field(
        "Files to attach. Several files share one call's image budget, so ask "
        "for the pages and files you need rather than whole documents."
    ),
]


@dataclass(slots=True, frozen=True, kw_only=True)
class BinaryReadResult:
    """Summary of a binary document read."""

    file_path: str
    media_type: str
    size: int
    pages: tuple[int, ...] = ()
    frames: int = 0
    duration: float | None = None
