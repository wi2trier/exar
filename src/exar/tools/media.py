"""A tool that shows images, PDFs, SVGs, and videos below mounts to a model that sees, configured as a serializable class.

`View` attaches the visuals to its result, so a model can inspect what a textual conversion of a document lost:
images are encoded anew in a format every model reads, and videos and animations are sampled to still frames, which no chat model takes natively.
A PDF is rendered to one image per page for servers that only take images, or forwarded as a PDF for providers that take documents,
and a TIFF is rendered page by page too.
The decoders are those of `exar.ingest.media`, which need the `media` extra
only when the tool is built or called,
and run in the `executor` of the tool, such as an `exar.ingest.ProcessPool` that isolates them,
since a decoder crashing on untrusted input belongs in a process of its own.
"""

from dataclasses import dataclass
from typing import ClassVar

from .._lazy import EXTRAS
from ..schema import serializable
from ..typing import Effect, ToolResult
from ._media_model import (
    MAX_BYTES,
    MAX_VIDEO_BYTES,
    BinaryRead,
    BinaryReadResult,
    BinaryReadsArg,
    ViewFields,
)
from .batch import BatchData

__all__ = [
    "MAX_BYTES",
    "MAX_VIDEO_BYTES",
    "BinaryRead",
    "BinaryReadResult",
    "View",
]


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class View(ViewFields):
    """Attaches images, PDFs, SVGs, and videos below mounts to its result, a tool of effect `"read"` for models that see.

    The image cap of a request bounds the whole call, since every attachment reaches the model in one request,
    so the files that become images divide it between them before any of them is rendered.
    A PDF forwarded natively spends none of it.

    Args:
        mounts: The mounts of the files, a sequence or a function of the run.
        pdf: Whether a PDF is rendered to an image per page or forwarded as a PDF.
        max_bytes: Most bytes of an image or document read off disk.
        max_video_bytes: Most bytes of a video, which is read whole into memory to be sampled, so larger than `max_bytes`.
        max_pages: Most pages rendered from a PDF or TIFF.
        max_frames: Most frames sampled from a video or animation.
        max_dimension: Longest side of a rendered page or sampled frame in pixels.
        max_images: The image cap of the request, which bounds the pages and frames of a call, none without one.
        hint: What to add to a refusal of a directory or of a file that cannot be shown, a tool to use instead.
        media_type: The media type of a file that can be shown, `None` for one that cannot, `exar.ingest.vision_media_type` by default.
        executor: Runs the decoders, such as an `exar.ingest.ProcessPool` that isolates them,
            in a worker thread if None.
            A crash or a timeout of a worker is refused like input the decoders cannot read.
    """

    effect: ClassVar[Effect] = "read"
    name: str = "view"

    extra: ClassVar[str | None] = "media"

    async def run(
        self, files: BinaryReadsArg
    ) -> ToolResult[BatchData[BinaryReadResult]]:
        """Read images, PDFs, SVGs, or videos and attach them to the tool result.

        Use this when the textual conversion of a document is missing
        information that only the original visual (chart, diagram,
        layout, photo, animation) can convey.  The visuals are attached
        inline with the tool return for the model to inspect.

        Supported types: PDF, Illustrator, TIFF, SVG, raster images
        (PNG, JPEG, GIF, WebP, AVIF, HEIC, BMP, ICO, PSD, ...), and
        videos (MP4, WebM, MOV, MKV, AVI).
        Videos and animated images are represented by a bounded set of
        still frames sampled evenly across their timeline, each labeled
        with its timestamp.  For PDFs and TIFFs, pass ``pages`` to select
        a subset (e.g. ``"3"``, ``"2-5"``, ``"1,3,5-7"``); omit it to read
        the whole document.  ``pages`` is rejected for other inputs.
        """
        with EXTRAS.hint("View", "media"):
            from ._media import view_files

        return await view_files(self, files)
