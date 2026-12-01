"""Ingestion of external documents into the knowledge an agent retrieves.

The building blocks follow the path of a document:

- `model`: Parsed documents, their images, and their chunks.
- `parsers`: Turn source files into Markdown with their images, routed by suffix and with fallbacks.
- `repair`: Repair the prose of parsed Markdown, such as words hyphenated at line ends and footnotes.
- `assets`: Decide which images to describe and caption them with an injected vision model.
- `macros`: Read the VBA, Basic, and Python macros Office and OpenDocument files embed, without running them.
- `media`: Render PDF pages, sample video and animation frames, and sanitize images.
- `chunkers`: Split Markdown and tables into chunks with their character spans and line ranges.
- `coref`: Join chunks that depend on the chunk before them, as an injected `exar.typing.Judge` decides (`CorefMerge`).
- `pipeline`: Chunk a document into a store with its digest and the fingerprint of the chunker (`index_document`).
- `executors`: Run crash-prone native code in worker processes that survive crashes, hangs, and leaks.
- `resources`: Share the models, tokenizers, and converters a process loads, and drop them all with `release`.
- `host`: Build components from the options of an operator, fingerprint them, and run them off the event loop
  (`configure`, `fingerprint`, `offloaded`), where every component can `prepare` the models it would download.

Parsers, chunkers, and media functions are synchronous and picklable, so the caller picks where they run.
Configured components are frozen dataclasses whose fields are their configuration.
Every backend imports its library on the first call and needs the extra of the same name,
and every name of this package imports its module on first access.
"""

from typing import TYPE_CHECKING

from .._lazy import lazy_exports

if TYPE_CHECKING:
    from .assets import (
        ANIMATION_INSTRUCTIONS,
        IMAGE_INSTRUCTIONS,
        Describe,
        caption,
        caption_assets,
        contexts,
        drop_assets,
        informative,
        perceptual_key,
        prompt_parts,
        relink,
    )
    from .chunkers import (
        Chunker,
        MarkdownChunker,
        RecursiveChunker,
        SemanticChunker,
        SentenceChunker,
        TableChunker,
        TokenChunker,
        Whole,
        annotate,
    )
    from .coref import COREF_INSTRUCTIONS, CorefMerge
    from .executors import (
        WORKER_TMP_PREFIX,
        ProcessPool,
        WorkerCrashed,
        limit_threads,
        limit_worker,
        preload_workers,
        release_device_memory,
    )
    from .host import (
        COMPONENT,
        RUNTIME,
        AsyncChunker,
        AsyncParser,
        Device,
        Host,
        IncompleteConversion,
        Offloaded,
        RemoteOcr,
        SyncComponent,
        configure,
        fingerprint,
        offloaded,
    )
    from .macros import Macro, extract_macros
    from .media import (
        extract_pages,
        normalize,
        parse_pages,
        png,
        render_pages,
        sample_animation,
        sample_video,
        still,
        visual,
    )
    from .model import (
        ANIMATED_MEDIA_TYPES,
        BINARY_MEDIA_TYPES,
        MARKUP_SUFFIXES,
        MAX_DIMENSION,
        MAX_FRAMES,
        MAX_PAGES,
        PAGED_MEDIA_TYPES,
        VISION_MEDIA_TYPES,
        Asset,
        AssetRole,
        BBox,
        Chunk,
        Frame,
        Media,
        PageImage,
        Parsed,
        Sample,
        Visual,
        binary_media_type,
        collect_assets,
        link_images,
        vision_media_type,
    )
    from .parsers import (
        Anydoc,
        Docling,
        Email,
        Json,
        Kreuzberg,
        MarkItDown,
        Pandoc,
        Parser,
        PdfInspector,
        PdfOxide,
        Pdftotext,
        PlainText,
        Repaired,
        Route,
        WithFallback,
        WithMacros,
        cut_short,
        failed,
        garbled,
    )
    from .pipeline import ChunkStore, Ingested, index_document
    from .repair import dehyphenate, inline_footnotes

__all__ = [
    "ANIMATED_MEDIA_TYPES",
    "ANIMATION_INSTRUCTIONS",
    "BINARY_MEDIA_TYPES",
    "COMPONENT",
    "COREF_INSTRUCTIONS",
    "IMAGE_INSTRUCTIONS",
    "MARKUP_SUFFIXES",
    "MAX_DIMENSION",
    "MAX_FRAMES",
    "MAX_PAGES",
    "PAGED_MEDIA_TYPES",
    "RUNTIME",
    "VISION_MEDIA_TYPES",
    "WORKER_TMP_PREFIX",
    "Anydoc",
    "Asset",
    "AssetRole",
    "AsyncChunker",
    "AsyncParser",
    "BBox",
    "Chunk",
    "ChunkStore",
    "Chunker",
    "CorefMerge",
    "Describe",
    "Device",
    "Docling",
    "Email",
    "Frame",
    "Host",
    "IncompleteConversion",
    "Ingested",
    "Json",
    "Kreuzberg",
    "Macro",
    "MarkItDown",
    "MarkdownChunker",
    "Media",
    "Offloaded",
    "PageImage",
    "Pandoc",
    "Parsed",
    "Parser",
    "PdfInspector",
    "PdfOxide",
    "Pdftotext",
    "PlainText",
    "ProcessPool",
    "RecursiveChunker",
    "RemoteOcr",
    "Repaired",
    "Route",
    "Sample",
    "SemanticChunker",
    "SentenceChunker",
    "SyncComponent",
    "TableChunker",
    "TokenChunker",
    "Visual",
    "Whole",
    "WithFallback",
    "WithMacros",
    "WorkerCrashed",
    "annotate",
    "binary_media_type",
    "caption",
    "caption_assets",
    "collect_assets",
    "configure",
    "contexts",
    "cut_short",
    "dehyphenate",
    "drop_assets",
    "extract_macros",
    "extract_pages",
    "failed",
    "fingerprint",
    "garbled",
    "index_document",
    "informative",
    "inline_footnotes",
    "limit_threads",
    "limit_worker",
    "link_images",
    "normalize",
    "offloaded",
    "parse_pages",
    "perceptual_key",
    "png",
    "preload_workers",
    "prompt_parts",
    "release_device_memory",
    "relink",
    "render_pages",
    "sample_animation",
    "sample_video",
    "still",
    "vision_media_type",
    "visual",
]

lazy_exports(__name__)
