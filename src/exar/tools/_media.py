"""The calls of `View`, which need the `media` extra and are imported only when the tool is built or called."""

from collections.abc import Callable, Sequence

import anyio.to_thread

from ..errors import Retry
from ..helpers import run_in_executor
from ..ingest.executors import WorkerCrashed
from ..ingest.media import extract_pages, sample_video, visual
from ..ingest.model import Media, PageImage, Sample
from ..memory.mounts import Mount, current
from ..typing import File, ToolResult
from ._media_model import BinaryRead, BinaryReadResult, ViewFields
from .batch import BatchData, BatchShare, serve_batch
from .common import read_bytes_or_retry, resolve_file_or_retry


async def _decode[**P, R](
    view: ViewFields,
    failure: str,
    func: Callable[P, R],
    /,
    *args: P.args,
    **kwargs: P.kwargs,
) -> R:
    """Runs a decoder in the executor of the view, refusing input it cannot read and a worker that crashed or timed out."""
    try:
        return await run_in_executor(view.executor, func, *args, **kwargs)
    except (ValueError, WorkerCrashed, TimeoutError) as error:
        raise Retry(f"{failure}: {error}") from error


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


def _renders_images(view: ViewFields, media_type: str | None) -> bool:
    """Whether a file of a media type reaches the model as images, spending the image cap."""
    return media_type is not None and (
        media_type != "application/pdf" or view.pdf == "images"
    )


def _bounded(budget: int, cap: int | None) -> int:
    """A per-file attachment budget bounded by the share of the image cap."""
    return budget if cap is None else min(budget, cap)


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


async def _pdf_native(
    view: ViewFields, canonical: str, raw: bytes, pages: str | None
) -> ToolResult[BinaryReadResult]:
    """Forwards a PDF, or a subset of its pages, as a document."""
    selected: tuple[int, ...] = ()

    if pages is not None:
        raw, selected = await _decode(view, "invalid pages", extract_pages, raw, pages)

    numbers = f" pages {','.join(str(page) for page in selected)}" if selected else ""

    return ToolResult(
        data=BinaryReadResult(
            file_path=canonical,
            media_type="application/pdf",
            size=len(raw),
            pages=selected,
        ),
        text=f"attached {canonical}{numbers} (application/pdf, {len(raw)} bytes)",
        files=(File(name=canonical, media_type="application/pdf", data=raw),),
    )


async def _video(
    view: ViewFields, canonical: str, raw: bytes, media_type: str, cap: int | None
) -> ToolResult[BinaryReadResult]:
    """Samples a video into timestamped frame attachments."""
    sample = await _decode(
        view,
        "video could not be decoded",
        sample_video,
        raw,
        max_frames=_bounded(view.max_frames, cap),
        max_dimension=view.max_dimension,
    )

    return _sampled(canonical, media_type, sample)


async def _view(
    view: ViewFields,
    mounts: Sequence[Mount],
    item: BinaryRead,
    media_type: str | None,
    share: BatchShare,
) -> ToolResult[BinaryReadResult]:
    """Attaches one file, within its share of the image cap."""
    cap = None if view.max_images is None else share.of(view.max_images)
    mount, local, _absolute = resolve_file_or_retry(mounts, item.file_path, view.hint)
    canonical = mount.render(local)

    if media_type is None:
        raise Retry(
            f"'{item.file_path}' is not a format a vision model can be shown"
            f"{view.hint('media', canonical) or '.'}"
        )

    video = media_type.startswith("video/")

    if video and item.pages is not None:
        raise Retry(f"pages= is only valid for PDF and TIFF inputs, got {media_type}.")

    limit = view.max_video_bytes if video else view.max_bytes

    def check(size: int) -> None:
        if size > limit:
            raise Retry(f"file too large: exceeds {limit} byte limit.")

    raw = await anyio.to_thread.run_sync(
        read_bytes_or_retry, mount, local, canonical, check
    )

    if video:
        return await _video(view, canonical, raw, media_type, cap)

    if media_type == "application/pdf" and view.pdf == "native":
        return await _pdf_native(view, canonical, raw, item.pages)

    shown = await _decode(
        view,
        f"{canonical} could not be read",
        visual,
        raw,
        media_type,
        pages=item.pages,
        max_pages=_bounded(view.max_pages, cap),
        max_frames=_bounded(view.max_frames, cap),
        max_dimension=view.max_dimension,
    )

    if isinstance(shown, Sample):
        return _sampled(canonical, media_type, shown)

    if not isinstance(shown, Media):
        return _paged(canonical, media_type, shown)

    return ToolResult(
        data=BinaryReadResult(
            file_path=canonical, media_type=shown.media_type, size=len(shown.data)
        ),
        text=f"attached {canonical} ({shown.media_type}, {len(shown.data)} bytes)",
        files=(File(name=canonical, media_type=shown.media_type, data=shown.data),),
    )


async def view_files(
    view: ViewFields, files: Sequence[BinaryRead]
) -> ToolResult[BatchData[BinaryReadResult]]:
    """Attaches the files, which divide the image cap between those that become images."""
    media_types = {item.key: view.media_type(item.file_path) for item in files}
    images = sum(_renders_images(view, kind) for kind in media_types.values())

    if view.max_images is not None and images > view.max_images:
        raise Retry(
            f"At most {view.max_images} files that become images can be attached "
            "in one call, since each needs at least one image."
        )

    mounts = current(view.mounts)

    async def run(item: BinaryRead, share: BatchShare) -> ToolResult[BinaryReadResult]:
        return await _view(view, mounts, item, media_types[item.key], share)

    return await serve_batch(
        files,
        run,
        key=lambda item: item.key,
        concurrency=view.concurrency,
        shares=lambda item: _renders_images(view, media_types[item.key]),
    )
