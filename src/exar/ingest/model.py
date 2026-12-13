"""Data of media ingestion: the images decoded from media, and the defaults and media types of decoding, see `exar.typing` for parsed documents and their chunks."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType

from ..typing import Asset, Parsed

__all__ = [
    "ANIMATED_MEDIA_TYPES",
    "BINARY_MEDIA_TYPES",
    "MARKUP_SUFFIXES",
    "MAX_DIMENSION",
    "MAX_FRAMES",
    "MAX_PAGES",
    "PAGED_MEDIA_TYPES",
    "VISION_MEDIA_TYPES",
    "ZIP_CONTAINER_EXTENSIONS",
    "Frame",
    "Media",
    "PageImage",
    "Sample",
    "Visual",
    "binary_media_type",
    "collect_assets",
    "link_images",
    "vision_media_type",
]

MAX_PAGES = 16
"""Default of the pages rendered from one document."""

MAX_FRAMES = 8
"""Default of the frames sampled from one video or animation."""

MAX_DIMENSION = 1024
"""Default of the longest side of a rendered page or sampled frame in pixels."""

VISION_MEDIA_TYPES: Mapping[str, str] = MappingProxyType(
    {
        ".pdf": "application/pdf",
        # An Illustrator file embeds a PDF, which is what a reader is shown.
        ".ai": "application/pdf",
        ".tif": "image/tiff",
        ".tiff": "image/tiff",
        ".svg": "image/svg+xml",
        ".svgz": "image/svg+xml",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".gif": "image/gif",
        ".webp": "image/webp",
        ".avif": "image/avif",
        ".heic": "image/heic",
        ".heif": "image/heif",
        ".jp2": "image/jp2",
        ".bmp": "image/bmp",
        ".ico": "image/vnd.microsoft.icon",
        ".icns": "image/icns",
        ".psd": "image/vnd.adobe.photoshop",
        ".tga": "image/x-tga",
        ".qoi": "image/qoi",
        ".dds": "image/vnd-ms.dds",
        ".pbm": "image/x-portable-bitmap",
        ".pgm": "image/x-portable-graymap",
        ".ppm": "image/x-portable-pixmap",
        ".pnm": "image/x-portable-anymap",
        ".avi": "video/x-msvideo",
        ".mp4": "video/mp4",
        ".webm": "video/webm",
        ".mov": "video/quicktime",
        ".mkv": "video/x-matroska",
    }
)
"""Media types by suffix of the files a vision model is shown, declared so they cannot vary with the registry of the host.

SVG needs the `svg` extra and HEIF the `heif` extra, any other image only Pillow.
"""

PAGED_MEDIA_TYPES = frozenset({"application/pdf", "image/tiff"})
"""The media types of documents rendered page by page, whose pages may be selected."""

ANIMATED_MEDIA_TYPES = frozenset({"image/gif", "image/png", "image/webp"})
"""The media types of images that may be animated, an APNG for PNG, whose frames are sampled."""


def vision_media_type(file_path: str, /) -> str | None:
    """The media type of a file that a vision model can be shown, `None` for any other.

    Examples:
        >>> vision_media_type("a/Scan.PDF"), vision_media_type("a.md")
        ('application/pdf', None)
    """
    return VISION_MEDIA_TYPES.get(PurePosixPath(file_path).suffix.lower())


MARKUP_SUFFIXES = frozenset({".svg"})
"""The suffixes of the vision media that is markup, which a reader of text reads too."""

ZIP_CONTAINER_EXTENSIONS = frozenset({".docx", ".epub", ".odt", ".pptx", ".xlsx"})
"""Document containers from which a converter extracts embedded media."""

BINARY_MEDIA_TYPES: Mapping[str, str] = MappingProxyType(
    {
        suffix: kind
        for suffix, kind in VISION_MEDIA_TYPES.items()
        if suffix not in MARKUP_SUFFIXES
    }
)
"""The vision media types by suffix of the files that are no text."""


def binary_media_type(file_path: str, /) -> str | None:
    """The media type of a file that a vision model can be shown and that is no text, `None` for any other.

    Examples:
        >>> binary_media_type("a.svg"), binary_media_type("a.svgz"), binary_media_type("a.md")
        (None, 'image/svg+xml', None)
    """
    return BINARY_MEDIA_TYPES.get(PurePosixPath(file_path).suffix.lower())


@dataclass(slots=True, frozen=True, kw_only=True)
class Frame:
    """A still PNG image at a point of a timeline in seconds."""

    timestamp: float
    data: bytes


@dataclass(slots=True, frozen=True, kw_only=True)
class Sample:
    """Frames sampled evenly from a video or animation, with its duration in seconds."""

    frames: tuple[Frame, ...]
    duration: float


@dataclass(slots=True, frozen=True, kw_only=True)
class PageImage:
    """A PNG image of a page of a document, with its 1-based number."""

    number: int
    data: bytes


@dataclass(slots=True, frozen=True, kw_only=True)
class Media:
    """An encoded image or document in a prompt to a vision model."""

    data: bytes
    media_type: str


type Visual = Media | Sample | tuple[PageImage, ...]
"""What a vision model is shown of a file: an image, the frames of an animation, or the pages of a document."""


def collect_assets(root: Path, *, limit: int | None = None) -> dict[str, Asset]:
    """Reads every regular file below a directory as an asset keyed by its relative POSIX path.

    Symbolic links are skipped, since one left by a backend could name any file of the host.

    Raises:
        ValueError: If the files hold more than *limit* bytes, checked before any is read.
    """
    files = [
        file
        for file in sorted(root.rglob("*"))
        if file.is_file() and not file.is_symlink()
    ]

    if (
        limit is not None
        and (size := sum(file.stat().st_size for file in files)) > limit
    ):
        raise ValueError(f"The assets hold {size} bytes, more than {limit}")

    return {
        file.relative_to(root).as_posix(): Asset(data=file.read_bytes())
        for file in files
    }


def link_images(
    markdown: str, placeholder: str, assets: Sequence[Asset | None], /
) -> Parsed:
    """Names images in document order and replaces their placeholders with references, one per image.

    *assets* has one entry per placeholder, None for an image that could not be extracted,
    whose placeholder is dropped, so every later reference still names its own image.

    Examples:
        >>> parsed = link_images("a <img> b <img> c <img>", "<img>", [Asset(data=b"x"), None, Asset(data=b"y")])
        >>> parsed.markdown, list(parsed.assets)
        ('a ![](image_000000.png) b  c ![](image_000001.png)', ['image_000000.png', 'image_000001.png'])
    """
    named = [asset for asset in assets if asset is not None]
    names = [f"image_{index:06}.png" for index in range(len(named))]
    unused = iter(names)
    references = [None if asset is None else next(unused) for asset in assets]
    head, *tail = markdown.split(placeholder, len(assets))

    return Parsed(
        markdown=head
        + "".join(
            part if name is None else f"![]({name}){part}"
            for name, part in zip(references, tail, strict=False)
        ),
        assets=dict(zip(names, named, strict=True)),
    )
