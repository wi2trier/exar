"""Decoding images, PDFs, SVGs, and videos into the still images a vision model reads.

Every image is decoded and encoded anew, so whatever its source, a model sees it upright, opaque,
within the size bound, and without metadata.
The decoders run native code that crashes or hangs on some malformed input,
so run them on untrusted input in an `exar.ingest.executors.ProcessPool` with `max_tasks=1` and a timeout,
which contains their crashes and hangs but is no security boundary, see `exar.ingest.executors`.
They are plain module level functions of picklable arguments for that reason.
`pypdfium2`, `opencv-python-headless`, `resvg-py`, and `pi-heif` are imported on the first call,
the latter two of the `svg` and `heif` extras.
"""

import io
import tempfile
import zlib
from collections.abc import Callable, Generator
from contextlib import contextmanager
from functools import cache, partial
from pathlib import Path
from types import MappingProxyType
from xml.etree import ElementTree

import PIL.Image
from PIL import ImageOps, ImageSequence

from .._lazy import EXTRAS
from ..text import parse_xml
from .model import (
    ANIMATED_MEDIA_TYPES,
    MAX_DIMENSION,
    MAX_FRAMES,
    MAX_PAGES,
    PAGED_MEDIA_TYPES,
    Frame,
    Media,
    PageImage,
    Sample,
    Visual,
)

__all__ = [
    "extract_pages",
    "normalize",
    "png",
    "render_pages",
    "sample_animation",
    "sample_video",
    "still",
    "visual",
]


def png(image: PIL.Image.Image) -> bytes:
    """Encodes a Pillow image as PNG, converting a mode PNG cannot store first.

    Examples:
        >>> import PIL.Image
        >>> png(PIL.Image.new("CMYK", (1, 1)))[:8]
        b'\\x89PNG\\r\\n\\x1a\\n'
    """
    if image.mode == "I":
        image = image.convert("I;16")
    elif image.mode not in {"1", "L", "LA", "P", "RGB", "RGBA", "I;16"}:
        image = image.convert("RGBA" if image.has_transparency_data else "RGB")

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    return buffer.getvalue()


def _flatten(image: PIL.Image.Image, max_dimension: int) -> PIL.Image.Image:
    """An opaque RGB copy of an image, upright and with its longer side at most `max_dimension`, without metadata.

    The image is turned upright in place by its EXIF orientation,
    and shrunk before any conversion, so a large one is never copied at full size.
    Transparent pixels are composited onto white,
    since vision models read no alpha channel and light content on black is unreadable.
    """
    ImageOps.exif_transpose(image, in_place=True)

    # Pillow resizes these modes with NEAREST, which aliases screenshots and diagrams.
    if image.mode in {"1", "P"}:
        image = image.convert("RGBA")

    if (scale := max_dimension / max(image.size)) < 1:
        size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        image = image.resize(size, reducing_gap=2.0)

    if image.mode.startswith("I"):
        # Pillow clips samples of more than 8 bits rather than scaling them.
        image = image.convert("I").point(lambda value: value / 256)

    rgba = image.convert("RGBA")
    flat = PIL.Image.new("RGB", rgba.size, "white")
    flat.paste(rgba, mask=rgba)

    return flat


def still(image: PIL.Image.Image, max_dimension: int) -> bytes:
    """Encodes an image as an upright, opaque PNG whose longer side is at most `max_dimension`.

    Examples:
        >>> data = still(PIL.Image.new("RGBA", (400, 100)), 200)
        >>> PIL.Image.open(io.BytesIO(data)).size
        (200, 50)
    """
    return png(_flatten(image, max_dimension))


_HEIF_MEDIA_TYPES = frozenset({"image/heic", "image/heif"})


@cache
def _heif_registered() -> bool:
    """Registers the HEIF decoder of the `heif` extra with Pillow once, whether it is installed."""
    try:
        from pi_heif import register_heif_opener
    except ModuleNotFoundError:
        return False

    register_heif_opener()

    return True


@contextmanager
def _decoded(data: bytes, media_type: str) -> Generator[PIL.Image.Image]:
    """Opens an image of any format Pillow reads, raising its decoding errors in the block as `ValueError`.

    Raises:
        exar.errors.MissingExtra: For a HEIF image without the `heif` extra.
    """
    if media_type in _HEIF_MEDIA_TYPES and not _heif_registered():
        EXTRAS.require("HEIF decoding", "heif")

    try:
        with PIL.Image.open(io.BytesIO(data)) as image:
            yield image

    except PIL.Image.DecompressionBombError as error:
        raise ValueError(str(error)) from error

    except OSError as error:
        raise ValueError(f"Image could not be decoded: {error}") from error


_SVG_REFERENCES = ("href", "{http://www.w3.org/1999/xlink}href")
_MAX_SVG_BYTES = 64 * 1024 * 1024
"""Most bytes an SVGZ inflates to."""


def _svg_markup(data: bytes) -> str:
    """The markup of an SVG, inflated for an SVGZ, without its references to other files.

    The renderer reads a referenced file off the disk of the host, which a document must not reach,
    so only references within the document and data URLs are kept.

    Examples:
        >>> _svg_markup(b'<svg xmlns="http://www.w3.org/2000/svg"><image href="/etc/a.png"/><use href="#b"/></svg>')
        '<ns0:svg xmlns:ns0="http://www.w3.org/2000/svg"><ns0:image /><ns0:use href="#b" /></ns0:svg>'
    """
    try:
        if data.startswith(b"\x1f\x8b"):
            inflate = zlib.decompressobj(wbits=31)
            data = inflate.decompress(data, _MAX_SVG_BYTES)

            if inflate.unconsumed_tail:
                raise ValueError(f"SVG exceeds {_MAX_SVG_BYTES} bytes inflated")

        root = parse_xml(data)
    except (zlib.error, ElementTree.ParseError) as error:
        raise ValueError(f"SVG could not be parsed: {error}") from error

    for element in root.iter():
        for name in _SVG_REFERENCES:
            if not element.get(name, "#").startswith(("#", "data:")):
                del element.attrib[name]

    return ElementTree.tostring(root, encoding="unicode")


def _render_svg(data: bytes, max_dimension: int) -> PIL.Image.Image:
    """Renders an SVG to fit a square of `max_dimension`, scaling a small one up, since it has no resolution of its own."""
    with EXTRAS.hint("SVG rendering"):
        import resvg_py

    try:
        rendered = resvg_py.svg_to_bytes(
            svg_string=_svg_markup(data), width=max_dimension, height=max_dimension
        )
    except ValueError as error:
        raise ValueError(f"SVG could not be rendered: {error}") from error

    return PIL.Image.open(io.BytesIO(rendered))


_JPEG = ("JPEG", "image/jpeg")
_LOSSY = MappingProxyType(
    {
        "JPEG": _JPEG,
        "MPO": _JPEG,
        "HEIF": _JPEG,
        "AVIF": _JPEG,
        "WEBP": ("WEBP", "image/webp"),
    }
)
"""The format and media type a lossy source is encoded in by its Pillow format, while any other becomes a PNG."""


def normalize(
    data: bytes, media_type: str, max_dimension: int = MAX_DIMENSION
) -> tuple[bytes, str]:
    """Encodes a still image anew as a vision model reads it, returning it with its media type.

    The image is turned upright by its EXIF orientation, composited onto white,
    shrunk to fit `max_dimension`, and encoded without metadata,
    as a JPEG or WebP if its source is lossy, since a photo as a PNG is several times larger, and as a PNG otherwise.
    An SVG is rendered to fit `max_dimension`, of an animation or a multi-page TIFF the first frame is taken.

    Args:
        data: The encoded image.
        media_type: Its declared media type, which tells an SVG and a HEIF apart,
            since Pillow identifies any other format by its content.
        max_dimension: Pixels of the longer side at most.

    Raises:
        ValueError: For an image that cannot be decoded or has more pixels than Pillow decodes.
        exar.errors.MissingExtra: For an SVG without the `svg` extra or a HEIF without the `heif` extra.

    Examples:
        >>> buffer = io.BytesIO()
        >>> PIL.Image.new("RGB", (4000, 1000)).save(buffer, format="JPEG")
        >>> data, media_type = normalize(buffer.getvalue(), "image/jpeg", 1000)
        >>> media_type, PIL.Image.open(io.BytesIO(data)).size
        ('image/jpeg', (1000, 250))
        >>> normalize(b"no image", "image/png")
        Traceback (most recent call last):
        ValueError: Image could not be decoded: cannot identify image file <_io.BytesIO object at ...>
    """
    if media_type == "image/svg+xml":
        return still(_render_svg(data, max_dimension), max_dimension), "image/png"

    with _decoded(data, media_type) as image:
        lossy = _LOSSY.get(image.format or "")
        # A JPEG decodes at a fraction of its size, which spares memory on a large photo.
        image.draft(None, (max_dimension, max_dimension))
        flat = _flatten(image, max_dimension)

    if lossy is None:
        return png(flat), "image/png"

    kind, encoded = lossy
    buffer = io.BytesIO()
    flat.save(buffer, format=kind, quality=85)

    return buffer.getvalue(), encoded


def parse_pages(spec: str, total: int) -> tuple[int, ...]:
    """Parses a selection of 1-based pages such as `"1,3,5-7"`, in order and without duplicates.

    Raises:
        ValueError: For a malformed token or a page beyond `total`.

    Examples:
        >>> parse_pages("1,3,5-7,3", 10)
        (1, 3, 5, 6, 7)
    """
    pages: dict[int, None] = {}

    for token in spec.split(","):
        start, _, end = token.strip().partition("-")

        # Bounded digits keep a huge token from allocating a huge integer.
        if not (
            start.isdecimal()
            and len(start) <= 9
            and (not end or (end.isdecimal() and len(end) <= 9))
        ):
            raise ValueError(f"Invalid page token: {token.strip()!r}")

        first, last = int(start), int(end or start)

        if first < 1 or last < first:
            raise ValueError(f"Invalid page range: {token.strip()!r}")

        if last > total:
            raise ValueError(f"Page {last} exceeds the {total} pages of the document")

        pages.update(dict.fromkeys(range(first, last + 1)))

    return tuple(pages)


def _selected(
    spec: str | None, max_pages: int, truncate: bool, total: int
) -> tuple[int, ...]:
    """The pages of a selection, refusing more than `max_pages`.

    Without a selection all pages, or with `truncate` the first `max_pages` of them.

    Examples:
        >>> _selected(None, 2, True, 5), _selected("4-5", 2, True, 5)
        ((1, 2), (4, 5))
    """
    if spec is None:
        pages = tuple(range(1, (min(total, max_pages) if truncate else total) + 1))
    else:
        pages = parse_pages(spec, total)

    if len(pages) > max_pages:
        raise ValueError(f"{len(pages)} pages exceed the limit of {max_pages}")

    return pages


type _Select = Callable[[int], tuple[int, ...]]
"""Selects the 1-based pages to render of a document by its number of pages."""


def _image_pages(
    data: bytes, media_type: str, select: _Select, max_dimension: int
) -> tuple[PageImage, ...]:
    """Renders the selected frames of a multi-page image such as a TIFF."""
    with _decoded(data, media_type) as image:
        pages: list[PageImage] = []

        for number in select(getattr(image, "n_frames", 1)):
            image.seek(number - 1)
            pages.append(PageImage(number=number, data=still(image, max_dimension)))

        return tuple(pages)


def _pdf_pages(
    data: bytes, select: _Select, max_dimension: int
) -> tuple[PageImage, ...]:
    """Renders the selected pages of a PDF, each at the scale that fits `max_dimension`."""
    import pypdfium2 as pdfium

    try:
        with pdfium.PdfDocument(data) as document:
            pages: list[PageImage] = []

            for number in select(len(document)):
                page = document[number - 1]
                bitmap = page.render(scale=max_dimension / max(page.get_size()))
                pages.append(
                    PageImage(number=number, data=still(bitmap.to_pil(), max_dimension))
                )

            return tuple(pages)
    except pdfium.PdfiumError as error:
        raise ValueError(f"PDF could not be opened: {error}") from error


def render_pages(
    data: bytes,
    media_type: str = "application/pdf",
    spec: str | None = None,
    *,
    max_dimension: int = MAX_DIMENSION,
    max_pages: int = MAX_PAGES,
    truncate: bool = False,
) -> tuple[PageImage, ...]:
    """Renders pages of a PDF or a multi-page image such as a TIFF to opaque PNG images within `max_dimension`.

    Args:
        data: The document.
        media_type: Its media type, any other than a PDF is decoded by Pillow.
        spec: The 1-based pages, such as `"1,3,5-7"`, all if None.
        max_dimension: Pixels of the longer side of a page.
        max_pages: Pages that may be rendered at once.
        truncate: Whether a document of more pages than `max_pages` is cut to its first ones
            rather than refused, without a selection.

    Returns:
        The images of the pages in the order of the selection.

    Raises:
        ValueError: For an invalid selection, too many pages, or an unreadable document.
    """
    select = partial(_selected, spec, max_pages, truncate)

    if media_type == "application/pdf":
        return _pdf_pages(data, select, max_dimension)

    return _image_pages(data, media_type, select, max_dimension)


def extract_pages(pdf: bytes, spec: str) -> tuple[bytes, tuple[int, ...]]:
    """Copies pages of a PDF into a new PDF.

    Returns:
        The new PDF and the 1-based pages it holds.

    Raises:
        ValueError: For an invalid selection or an unreadable PDF.
    """
    import pypdfium2 as pdfium

    try:
        with pdfium.PdfDocument(pdf) as source, pdfium.PdfDocument.new() as target:
            pages = parse_pages(spec, len(source))
            target.import_pages(source, pages=[number - 1 for number in pages])
            buffer = io.BytesIO()
            target.save(buffer)

            return buffer.getvalue(), pages
    except pdfium.PdfiumError as error:
        raise ValueError(f"PDF could not be opened: {error}") from error


def _midpoints(count: int, wanted: int) -> list[int]:
    """Up to `wanted` indices spread evenly over `range(count)`, the midpoints of equal segments.

    Examples:
        >>> _midpoints(4, 8)
        [0, 1, 2, 3]
        >>> _midpoints(100, 4)
        [12, 37, 62, 87]
    """
    if count <= wanted:
        return list(range(count))

    return [int((i + 0.5) * count / wanted) for i in range(wanted)]


def _frame_count(image: PIL.Image.Image) -> int:
    """The frames of an animated image, 1 for a still image or one whose frames fail to count.

    The pages of a multi-page TIFF or the views of an MPO photo are frames to Pillow too,
    but stills to a reader, so only the animated formats are counted.
    """
    if PIL.Image.MIME.get(image.format or "") not in ANIMATED_MEDIA_TYPES:
        return 1

    try:
        return getattr(image, "n_frames", 1)
    except Exception:  # noqa: BLE001
        # Pillow raises well beyond OSError on malformed input.
        return 1


def sample_animation(
    data: bytes, *, max_frames: int = MAX_FRAMES, max_dimension: int = MAX_DIMENSION
) -> Sample | None:
    """Samples frames evenly from an animated GIF, WebP, or APNG, None for a still image.

    An image that fails to open or to count its frames counts as still,
    so the caller takes the path of still images, where decoding reports the error.

    Raises:
        ValueError: If a frame of an animation cannot be decoded.

    Examples:
        >>> sample_animation(png(PIL.Image.new("RGB", (1, 1)))), sample_animation(b"no image")
        (None, None)
    """
    try:
        image = PIL.Image.open(io.BytesIO(data))
    except Exception:  # noqa: BLE001
        return None

    with image:
        if (count := _frame_count(image)) <= 1:
            return None

        frames: list[Frame] = []
        elapsed = 0.0
        wanted = set(_midpoints(count, max_frames))

        try:
            # Frames are decoded in order, since each one is composited onto the previous ones.
            for index, frame in enumerate(ImageSequence.Iterator(image)):
                if index in wanted:
                    frames.append(
                        Frame(
                            timestamp=elapsed / 1000, data=still(frame, max_dimension)
                        )
                    )

                elapsed += frame.info.get("duration") or 100.0
        except OSError as error:
            raise ValueError(f"Image could not be decoded: {error}") from error

    return Sample(frames=tuple(frames), duration=elapsed / 1000)


def visual(
    data: bytes,
    media_type: str,
    *,
    pages: str | None = None,
    max_pages: int = MAX_PAGES,
    truncate: bool = False,
    max_frames: int = MAX_FRAMES,
    max_dimension: int = MAX_DIMENSION,
) -> Visual:
    """What a vision model is shown of an image or a document other than a video.

    The pages of a PDF or TIFF are rendered (`render_pages`),
    an animated GIF, WebP, or APNG is sampled to frames (`sample_animation`),
    and any other image is encoded anew (`normalize`).

    Args:
        data: The encoded file.
        media_type: Its media type, such as from `exar.ingest.model.vision_media_type`.
        pages: The 1-based pages of a PDF or TIFF, such as `"1,3,5-7"`, all if None.
        max_pages: Pages that may be rendered at once.
        truncate: Whether a document of more pages than `max_pages` is cut to its first ones
            rather than refused, without a selection.
        max_frames: Frames sampled from an animation at most.
        max_dimension: Pixels of the longer side of every image at most.

    Raises:
        ValueError: For a file that cannot be decoded, or pages that cannot be selected.
        exar.errors.MissingExtra: For an SVG without the `svg` extra or a HEIF without the `heif` extra.

    Examples:
        >>> visual(png(PIL.Image.new("RGB", (1, 1))), "image/png").media_type
        'image/png'
        >>> visual(b"", "image/png", pages="1")
        Traceback (most recent call last):
        ValueError: pages= is only valid for PDF and TIFF inputs, got image/png.
    """
    if media_type in PAGED_MEDIA_TYPES:
        return render_pages(
            data,
            media_type,
            pages,
            max_dimension=max_dimension,
            max_pages=max_pages,
            truncate=truncate,
        )

    if pages is not None:
        raise ValueError(
            f"pages= is only valid for PDF and TIFF inputs, got {media_type}."
        )

    if media_type in ANIMATED_MEDIA_TYPES and (
        sample := sample_animation(
            data, max_frames=max_frames, max_dimension=max_dimension
        )
    ):
        return sample

    data, encoded = normalize(data, media_type, max_dimension)

    return Media(data=data, media_type=encoded)


def sample_video(
    data: bytes, *, max_frames: int = MAX_FRAMES, max_dimension: int = MAX_DIMENSION
) -> Sample:
    """Samples about one frame per second from a video, at most `max_frames` spread evenly.

    The decoder reads the bytes from a file in a private temporary directory, since the stubs of OpenCV have no typed reader for memory.

    Raises:
        ValueError: If the video cannot be decoded or has no duration.
    """
    import cv2

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder, "video")
        path.write_bytes(data)
        # One decoding thread per video bounds the CPU use of many concurrent videos.
        capture = cv2.VideoCapture(path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])

        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            count = capture.get(cv2.CAP_PROP_FRAME_COUNT)

            if not capture.isOpened() or fps <= 0 or count <= 0:
                raise ValueError("The video has no duration")

            duration = count / fps
            wanted = max(1, min(max_frames, round(duration)))
            frames: list[Frame] = []

            for i in range(wanted):
                timestamp = duration * (i + 0.5) / wanted
                capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
                ok, frame = capture.read()

                if not ok:
                    raise ValueError(f"The video has no frame at {timestamp:.3f}s")

                image = PIL.Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                frames.append(
                    Frame(timestamp=timestamp, data=still(image, max_dimension))
                )

            return Sample(frames=tuple(frames), duration=duration)
        finally:
            capture.release()
