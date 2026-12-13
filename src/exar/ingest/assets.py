"""Deciding which extracted images to describe, and describing them with a vision model.

The vision model is injected as a `Describe` callable, so any framework can provide it,
such as an async function returning the output of a pydantic-ai agent for the prompt.
`caption_assets` describes every informative image of a parsed document once,
grounded in the text around each of its occurrences.
"""

import bisect
import io
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Executor
from dataclasses import replace

import anyio.to_thread
import PIL.Image

from .._shared.aio import gather
from ..helpers import run_in_executor
from ..typing import Agent, Asset, AssetRole, Parsed
from ._markdown import Image, images
from .executors import WorkerCrashed
from .media import visual
from .model import Media, Sample, Visual, vision_media_type

__all__ = [
    "ANIMATION_INSTRUCTIONS",
    "IMAGE_INSTRUCTIONS",
    "Describe",
    "caption",
    "caption_assets",
    "contexts",
    "drop_assets",
    "group_assets",
    "informative",
    "perceptual_key",
    "prompt_parts",
    "relink",
]

logger = logging.getLogger(__name__)

# Errors of Pillow on malformed images, DecompressionBombError derives from neither.
_DECODE_ERRORS = (
    PIL.UnidentifiedImageError,
    PIL.Image.DecompressionBombError,
    OSError,
    ValueError,
)

IMAGE_INSTRUCTIONS = (
    "You are writing the canonical, reusable description of an image from a document. "
    "It is stored once and used both as alternative text and as a standalone search result, "
    "so it must stand on its own.\n\n"
    "If the image is a screenshot, photo, or illustration, describe what it shows in one or two sentences, "
    "grounded in the context below.\n"
    "If the image is a table, chart, diagram, or other data figure, transcribe the information it carries, "
    "its values, labels, axes, units, and structure, so nothing that lives only in the figure is lost.\n\n"
    "Be factual and specific. Do not invent details that are not visible. "
    "Do not start with 'This image shows' or similar."
)
"""Asks to describe illustrative images and to transcribe data figures."""

ANIMATION_INSTRUCTIONS = (
    "You are writing the canonical, reusable description of a video or animation from a document, "
    "based on still frames sampled evenly across its timeline, each labeled with its timestamp. "
    "It is stored once and used both as alternative text and as a standalone search result, "
    "so it must stand on its own.\n\n"
    "Describe what it shows and how it progresses over time, the setting, the actions or steps, "
    "any text on screen, and the outcome. Transcribe the steps of a workflow in order.\n\n"
    "Be factual and specific. Do not invent details that are not visible. "
    "Do not start with 'This video shows' or similar."
)
"""Asks to describe how sampled frames progress over time."""


type Describe = Agent[Sequence[str | Media], str]
"""Answers a prompt of text and media with a vision model, any agent of that signature."""


def _decorative_shape(data: bytes) -> bool:
    """Whether an image is tiny or extremely thin, which is almost always page chrome."""
    if len(data) < 2048:
        return True

    try:
        with PIL.Image.open(io.BytesIO(data)) as image:
            width, height = image.size
    except _DECODE_ERRORS:
        return False

    return (
        min(width, height) < 48
        or width * height < 4096
        or max(width, height) / max(min(width, height), 1) > 15
    )


def informative(asset: Asset, /) -> bool:
    """Whether an image is worth describing, by its role or else by its size and shape.

    Examples:
        >>> informative(Asset(data=b"", role=AssetRole.INFORMATIVE))
        True
        >>> informative(Asset(data=b"tiny"))
        False
    """
    if asset.role is not AssetRole.UNKNOWN:
        return asset.role is AssetRole.INFORMATIVE

    return not _decorative_shape(asset.data)


def perceptual_key(data: bytes, size: int = 8) -> int | None:
    """A difference hash of an image that near duplicates share.

    Returns None for undecodable or uniform images,
    which would otherwise all share the same key.

    Examples:
        >>> perceptual_key(b"not an image") is None
        True
        >>> buffer = io.BytesIO()
        >>> PIL.Image.linear_gradient("L").save(buffer, format="PNG")
        >>> perceptual_key(buffer.getvalue()) is None
        True
    """
    try:
        with PIL.Image.open(io.BytesIO(data)) as image:
            pixels = (
                image.convert("L")
                .resize((size + 1, size), PIL.Image.Resampling.BILINEAR)
                .tobytes()
            )
    except _DECODE_ERRORS:
        return None

    bits = 0

    for row in range(size):
        for column in range(size):
            left = pixels[row * (size + 1) + column]
            bits = (bits << 1) | (left > pixels[row * (size + 1) + column + 1])

    return None if bits in (0, (1 << size * size) - 1) else bits


def relink(markdown: str, link: Callable[[str], str | None], /) -> str:
    """Points every image reference at the path *link* returns for its own, dropping it where that is None.

    Only the image syntax of Markdown is rewritten, so prose naming a file and code showing the syntax stay.

    Examples:
        >>> relink("a ![x](a.png) b ![](b.png)", lambda path: None if path == "b.png" else f"img/{path}")
        'a ![x](img/a.png) b '
        >>> relink("![x](a.png) `![x](a.png)`\\n```md\\n![x](a.png)\\n```", lambda _: None)
        ' `![x](a.png)`\\n```md\\n![x](a.png)\\n```'
    """

    def rewrite(image: Image) -> str:
        target = link(image.path)

        return "" if target is None else f"![{image.alt}]({target})"

    return _splice(markdown, images(markdown), rewrite, 0, len(markdown))


def _splice(
    markdown: str,
    images: Iterable[Image],
    rewrite: Callable[[Image], str],
    start: int,
    end: int,
) -> str:
    """The text of *markdown* from *start* to *end* with every one of *images* that lies wholly in it rewritten."""
    parts: list[str] = []
    position = start

    for image in images:
        if start <= image.start and image.end <= end:
            parts.append(markdown[position : image.start])
            parts.append(rewrite(image))
            position = image.end

    parts.append(markdown[position:end])

    return "".join(parts)


def drop_assets(parsed: Parsed, /) -> Parsed:
    """A parsed document without its assets and without any image reference, extracted or not.

    Examples:
        >>> dropped = drop_assets(Parsed(markdown="a ![](a.png) b ![](https://x/b.png)", assets={"a": Asset(data=b"")}))
        >>> dropped.markdown, dict(dropped.assets)
        ('a  b ', {})
    """
    return replace(parsed, markdown=relink(parsed.markdown, lambda _: None), assets={})


def contexts(markdown: str, window: int = 400) -> dict[str, list[str]]:
    """The alternative text and surrounding prose of every image reference, by referenced path.

    Args:
        markdown: The document.
        window: Characters of prose taken on either side of a reference.

    Examples:
        >>> contexts("Click ![the gear](ui.png) to open settings.")["ui.png"]
        ['Alternative text: the gear\\nSurrounding text: Click to open settings.']
    """
    found = images(markdown)
    starts = [image.start for image in found]
    result: dict[str, list[str]] = {}

    def prose(start: int, end: int) -> str:
        # The images of the document are reused, so no window is parsed again.
        near = found[
            bisect.bisect_left(starts, start) : bisect.bisect_left(starts, end)
        ]

        return _splice(markdown, near, lambda _: " ", start, end)

    for image in found:
        around = f"{prose(max(0, image.start - window), image.start)} {prose(image.end, image.end + window)}"
        text = " ".join(around.split())
        alt = image.alt.strip()
        parts = [
            *([f"Alternative text: {alt}"] if alt else []),
            *([f"Surrounding text: {text}"] if text else []),
        ]
        result.setdefault(image.path, []).append("\n".join(parts))

    return result


def prompt_parts(content: Visual) -> list[str | Media]:
    """The parts of a prompt that show a visual to a vision model, each frame or page labeled.

    Examples:
        >>> from exar.ingest.model import PageImage
        >>> prompt_parts((PageImage(number=2, data=b""),))
        ['Page 2:', Media(data=b'', media_type='image/png')]
    """
    if isinstance(content, Media):
        return [content]

    if isinstance(content, Sample):
        labeled = ((f"Frame at {f.timestamp:.1f}s:", f.data) for f in content.frames)
    else:
        labeled = ((f"Page {page.number}:", page.data) for page in content)

    return [
        part
        for label, data in labeled
        for part in (label, Media(data=data, media_type="image/png"))
    ]


async def caption(
    describe: Describe,
    content: Visual,
    contexts: Sequence[str] = (),
    *,
    instructions: str | None = None,
) -> str:
    """Describes an image, the pages of a document, or the frames of a video or animation, once for all the places it appears.

    Args:
        describe: The vision model.
        content: The visual, such as from `exar.ingest.media.visual` or `exar.ingest.media.sample_video`.
        contexts: The text around each occurrence, such as from `contexts`.
        instructions: The task, `IMAGE_INSTRUCTIONS` or `ANIMATION_INSTRUCTIONS` if None.

    Examples:
        >>> import asyncio
        >>> async def echo(prompt):
        ...     return f"{len(prompt)} parts"
        >>> asyncio.run(caption(echo, Media(data=b"", media_type="image/jpeg"), ["Intro"]))
        '2 parts'
    """
    task = instructions or (
        ANIMATION_INSTRUCTIONS if isinstance(content, Sample) else IMAGE_INSTRUCTIONS
    )
    unique = dict.fromkeys(text.strip() for text in contexts if text.strip())

    if unique:
        task += "\n\nContext where this content appears:\n" + "\n\n---\n\n".join(unique)

    if isinstance(content, Sample):
        task += f"\n\nTotal duration: {content.duration:.1f}s."

    return (await describe([task, *prompt_parts(content)])).strip()


def group_assets(
    assets: Mapping[str, Asset], select: Callable[[Asset], bool] = informative
) -> dict[int | str, list[str]]:
    """The names of the selected images in the order of the mapping, near duplicates together, the first of each its representative.

    It decodes the images, so it runs off the event loop.

    Examples:
        >>> same = Asset(data=b"", role=AssetRole.INFORMATIVE)
        >>> group_assets({"b": same, "a": same, "c": Asset(data=b"")})
        {'b': ['b'], 'a': ['a']}
    """
    groups: dict[int | str, list[str]] = {}

    for name, asset in assets.items():
        if select(asset):
            key = perceptual_key(asset.data)
            groups.setdefault(name if key is None else key, []).append(name)

    return groups


async def caption_assets(
    parsed: Parsed,
    describe: Describe,
    *,
    select: Callable[[Asset], bool] = informative,
    concurrency: int = 8,
    executor: Executor | None = None,
) -> Parsed:
    """Captions every selected image of a parsed document, near duplicates once together.

    Each image is decoded with `exar.ingest.media.visual`, of a multi-page one its first pages,
    and one that cannot be decoded keeps its caption.

    Args:
        parsed: The document.
        describe: The vision model.
        select: Whether an image is worth describing.
        concurrency: Most images described at once.
        executor: Runs the decoders, such as an `exar.ingest.executors.ProcessPool` that isolates them,
            in a worker thread if None.

    Returns:
        The document with the captions of the selected images replaced by their descriptions.
    """
    occurrences = contexts(parsed.markdown)
    groups = await anyio.to_thread.run_sync(group_assets, parsed.assets, select)

    async def describe_group(names: list[str]) -> str | None:
        first = names[0]
        texts = [text for name in names for text in occurrences.get(name, [])]

        try:
            content = await run_in_executor(
                executor,
                visual,
                parsed.assets[first].data,
                vision_media_type(first) or "image/png",
                truncate=True,
            )
        except (*_DECODE_ERRORS, WorkerCrashed, TimeoutError):
            logger.warning("Keeping the caption of %s, it could not be decoded", first)

            return None

        return await caption(describe, content, texts)

    captions = await gather(describe_group, groups.values(), limit=concurrency)
    updated = dict(parsed.assets)

    for names, text in zip(groups.values(), captions, strict=True):
        for name in names:
            if text is not None:
                updated[name] = replace(updated[name], caption=text)

    return replace(parsed, assets=updated)
