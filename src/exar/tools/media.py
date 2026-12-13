"""A tool that shows images, PDFs, SVGs, and videos below mounts to a model that sees, configured as a serializable class.

`View` attaches the visuals to its result, so a model can inspect what a textual conversion of a document lost:
images are encoded anew in a format every model reads, and videos and animations are sampled to still frames, which no chat model takes natively.
A PDF is rendered to one image per page for servers that only take images, or forwarded as a PDF for providers that take documents,
and a TIFF is rendered page by page too.
The decoders are those of `exar.ingest.media`, which need the `media` extra
only when the tool is built or called,
and run in the `executor` of the tool, such as an `exar.ingest.executors.ProcessPool` that isolates them,
since a decoder crashing on untrusted input belongs in a process of its own.
"""

from collections.abc import Callable
from concurrent.futures import Executor
from dataclasses import dataclass
from typing import ClassVar, Literal

import anyio.to_thread

from .._lazy import EXTRAS
from .._tooling import ToolConfig
from ..errors import Retry
from ..helpers import run_in_executor
from ..ingest.model import (
    MAX_DIMENSION,
    MAX_FRAMES,
    MAX_PAGES,
    Media,
    PageImage,
    Sample,
    vision_media_type,
)
from ..memory.mounts import Mounts, current
from ..schema import Family, PythonOnly, serializable
from ..typing import Effect, File, ToolResult
from ._media_model import (
    MAX_BYTES,
    MAX_VIDEO_BYTES,
    BinaryRead,
    BinaryReadResult,
    BinaryReadsArg,
)
from .batch import BatchData, BatchShare, serve_batch
from .common import Hint, no_hint, read_bytes_or_retry, resolve_file_or_retry

__all__ = [
    "MAX_BYTES",
    "MAX_VIDEO_BYTES",
    "TOOLS",
    "BinaryRead",
    "BinaryReadResult",
    "View",
]


def _bounded(budget: int, cap: int | None) -> int:
    """A per-file attachment budget bounded by the share of the image cap."""
    return budget if cap is None else min(budget, cap)


def _attached(
    canonical: str, media_type: str, data: bytes, pages: tuple[int, ...] = ()
) -> ToolResult[BinaryReadResult]:
    """The result of forwarding one attachment, with its selected pages when given."""
    size = len(data)
    numbers = f" pages {','.join(map(str, pages))}" if pages else ""

    return ToolResult(
        data=BinaryReadResult(
            file_path=canonical, media_type=media_type, size=size, pages=pages
        ),
        text=f"attached {canonical}{numbers} ({media_type}, {size} bytes)",
        files=(File(name=canonical, media_type=media_type, data=data),),
    )


def _sampled(
    canonical: str, media_type: str, sample: Sample
) -> ToolResult[BinaryReadResult]:
    """The result of frame-sampled media, one PNG attachment per frame stamped with its timestamp."""
    attachments = tuple(
        File(
            name=f"{canonical}#t={frame.timestamp:.1f}s",
            media_type="image/png",
            data=frame.data,
        )
        for frame in sample.frames
    )
    size = sum(len(a.data) for a in attachments)

    return ToolResult(
        data=BinaryReadResult(
            file_path=canonical,
            media_type=media_type,
            size=size,
            frames=len(attachments),
            duration=sample.duration,
        ),
        text=f"attached {len(attachments)} frames sampled evenly from "
        f"{canonical} ({media_type}, duration {sample.duration:.1f}s); "
        "each frame is labeled with its timestamp",
        files=attachments,
    )


def _paged(
    canonical: str, media_type: str, images: tuple[PageImage, ...]
) -> ToolResult[BinaryReadResult]:
    """The result of a rendered document, one image attachment per page."""
    attachments = tuple(
        File(
            name=f"{canonical}#page={image.number}",
            media_type="image/png",
            data=image.data,
        )
        for image in images
    )
    size = sum(len(a.data) for a in attachments)
    selected = tuple(image.number for image in images)
    numbers = ",".join(str(page) for page in selected)

    return ToolResult(
        data=BinaryReadResult(
            file_path=canonical,
            media_type=media_type,
            size=size,
            pages=selected,
        ),
        text=f"rendered {len(attachments)} page(s) ({numbers}) from {canonical} "
        f"as images ({size} bytes)",
        files=attachments,
    )


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class View(ToolConfig[ToolResult[BatchData[BinaryReadResult]]]):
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
        media_type: The media type of a file that can be shown, `None` for one that cannot, `exar.ingest.model.vision_media_type` by default.
        executor: Runs the decoders, such as an `exar.ingest.executors.ProcessPool` that isolates them,
            in a worker thread if None.
            A crash or a timeout of a worker is refused like input the decoders cannot read.
    """

    effect: ClassVar[Effect] = "read"
    extra: ClassVar[str | None] = "media"

    name: str = "view"
    mounts: Mounts
    pdf: Literal["images", "native"] = "images"
    max_bytes: int = MAX_BYTES
    max_video_bytes: int = MAX_VIDEO_BYTES
    max_pages: int = MAX_PAGES
    max_frames: int = MAX_FRAMES
    max_dimension: int = MAX_DIMENSION
    max_images: int | None = None
    hint: PythonOnly[Hint] = no_hint
    media_type: PythonOnly[Callable[[str], str | None]] = vision_media_type
    executor: PythonOnly[Executor | None] = None

    async def _decode[**P, R](
        self,
        failure: str,
        func: Callable[P, R],
        /,
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> R:
        """Runs a decoder in the executor of the view, refusing input it cannot read and a worker that crashed or timed out."""
        from ..ingest.executors import WorkerCrashed

        try:
            return await run_in_executor(self.executor, func, *args, **kwargs)
        except (ValueError, WorkerCrashed, TimeoutError) as error:
            raise Retry(f"{failure}: {error}") from error

    def _renders_images(self, media_type: str | None) -> bool:
        """Whether a file of a media type reaches the model as images, spending the image cap."""
        return media_type is not None and (
            media_type != "application/pdf" or self.pdf == "images"
        )

    async def _pdf_native(
        self, canonical: str, raw: bytes, pages: str | None
    ) -> ToolResult[BinaryReadResult]:
        """Forwards a PDF, or a subset of its pages, as a document."""
        selected: tuple[int, ...] = ()

        if pages is not None:
            with EXTRAS.hint("View", "media"):
                from ..ingest.media import extract_pages

            raw, selected = await self._decode(
                "invalid pages", extract_pages, raw, pages
            )

        return _attached(canonical, "application/pdf", raw, selected)

    async def _video(
        self, canonical: str, raw: bytes, media_type: str, cap: int | None
    ) -> ToolResult[BinaryReadResult]:
        """Samples a video into timestamped frame attachments."""
        with EXTRAS.hint("View", "media"):
            from ..ingest.media import sample_video

        sample = await self._decode(
            "video could not be decoded",
            sample_video,
            raw,
            max_frames=_bounded(self.max_frames, cap),
            max_dimension=self.max_dimension,
        )

        return _sampled(canonical, media_type, sample)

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
            from ..ingest.media import visual

        media_types = {item.key: self.media_type(item.file_path) for item in files}
        images = sum(self._renders_images(kind) for kind in media_types.values())

        if self.max_images is not None and images > self.max_images:
            raise Retry(
                f"At most {self.max_images} files that become images can be attached "
                "in one call, since each needs at least one image."
            )

        mounts = current(self.mounts)

        async def one(
            item: BinaryRead, share: BatchShare
        ) -> ToolResult[BinaryReadResult]:
            media_type = media_types[item.key]
            cap = None if self.max_images is None else share.of(self.max_images)
            mount, local = resolve_file_or_retry(mounts, item.file_path, self.hint)
            canonical = mount.render(local)

            if media_type is None:
                raise Retry(
                    f"'{item.file_path}' is not a format a vision model can be shown"
                    f"{self.hint('media', canonical) or '.'}"
                )

            video = media_type.startswith("video/")

            if video and item.pages is not None:
                raise Retry(
                    f"pages= is only valid for PDF and TIFF inputs, got {media_type}."
                )

            limit = self.max_video_bytes if video else self.max_bytes

            def check(size: int) -> None:
                if size > limit:
                    raise Retry(f"file too large: exceeds {limit} byte limit.")

            raw = await anyio.to_thread.run_sync(
                read_bytes_or_retry, mount, local, canonical, check
            )

            if video:
                return await self._video(canonical, raw, media_type, cap)

            if media_type == "application/pdf" and self.pdf == "native":
                return await self._pdf_native(canonical, raw, item.pages)

            shown = await self._decode(
                f"{canonical} could not be read",
                visual,
                raw,
                media_type,
                pages=item.pages,
                max_pages=_bounded(self.max_pages, cap),
                max_frames=_bounded(self.max_frames, cap),
                max_dimension=self.max_dimension,
            )

            if isinstance(shown, Sample):
                return _sampled(canonical, media_type, shown)

            if not isinstance(shown, Media):
                return _paged(canonical, media_type, shown)

            return _attached(canonical, shown.media_type, shown.data)

        return await serve_batch(
            files,
            one,
            key=lambda item: item.key,
            concurrency=self.concurrency,
            shares=lambda item: self._renders_images(media_types[item.key]),
        )


TOOLS = Family("tool", (View,))
