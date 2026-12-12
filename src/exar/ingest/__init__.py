"""Ingestion of external documents into the knowledge an agent retrieves.

The building blocks follow the path of a document:

- `model`: The images decoded from media and the defaults and media types of decoding, see `exar.typing` for `Parsed`, `Asset`, and `Chunk`.
- `parsers`: Turn source files into Markdown with their images, with fallbacks.
- `repair`: Repair the prose of parsed Markdown, such as words hyphenated at line ends and footnotes.
- `assets`: Decide which images to describe and caption them with an injected vision model.
- `macros`: Read the VBA, Basic, and Python macros Office and OpenDocument files embed, without running them.
- `media`: Render PDF pages, sample video and animation frames, and sanitize images.
- `chunkers`: Split Markdown and tables into chunks with their character spans and line ranges.
- `coref`: Join chunks that depend on the chunk before them, as an injected `exar.typing.Judge` decides (`CorefMerge`).
- `pipeline`: Chunk a document into a store with its digest and the fingerprint of the chunker (`index_document`).
- `executors`: Run crash-prone native code in worker processes that survive crashes, hangs, and leaks, started lazily by a `LazyPool`.
- `registry`: Register components by id with their requirements and extensions, `Registry.route` picks one for a file.
- `resources`: Share the models, tokenizers, and converters a process loads, and drop them all with `release`.
- `host`: Build components from the options of an operator, fingerprint them, and run them off the event loop
  (`configure`, `fingerprint`, `offloaded`), where a component can `prepare` the models it would download.

The components are the protocols of `exar.typing`: `Parser` and `Chunker` are asynchronous,
the ones of this package are the synchronous and picklable `SyncParser` and `SyncChunker`, so the caller picks where they run with `Offloaded`,
and `Preparable` is the optional capability of loading models ahead.
Configured components are frozen dataclasses whose fields are their configuration.
Every backend imports its library on the first call and needs the extra of the same name,
and every name of this package imports its module on first access.
"""

from typing import TYPE_CHECKING

from .._lazy import EXTRAS

if TYPE_CHECKING:
    from .assets import ANIMATION_INSTRUCTIONS as ANIMATION_INSTRUCTIONS
    from .assets import IMAGE_INSTRUCTIONS as IMAGE_INSTRUCTIONS
    from .assets import Describe as Describe
    from .assets import caption as caption
    from .assets import caption_assets as caption_assets
    from .assets import contexts as contexts
    from .assets import drop_assets as drop_assets
    from .assets import group_assets as group_assets
    from .assets import informative as informative
    from .assets import perceptual_key as perceptual_key
    from .assets import prompt_parts as prompt_parts
    from .assets import relink as relink
    from .chunkers import MarkdownChunker as MarkdownChunker
    from .chunkers import RecursiveChunker as RecursiveChunker
    from .chunkers import SemanticChunker as SemanticChunker
    from .chunkers import SentenceChunker as SentenceChunker
    from .chunkers import TableChunker as TableChunker
    from .chunkers import TokenChunker as TokenChunker
    from .chunkers import Whole as Whole
    from .chunkers import annotate as annotate
    from .coref import COREF_INSTRUCTIONS as COREF_INSTRUCTIONS
    from .coref import CorefMerge as CorefMerge
    from .executors import LazyPool as LazyPool
    from .executors import ProcessPool as ProcessPool
    from .executors import WorkerCrashed as WorkerCrashed
    from .executors import limit_threads as limit_threads
    from .executors import limit_worker as limit_worker
    from .executors import preload_workers as preload_workers
    from .executors import release_device_memory as release_device_memory
    from .host import COMPONENT as COMPONENT
    from .host import RUNTIME as RUNTIME
    from .host import Device as Device
    from .host import Host as Host
    from .host import IncompleteConversion as IncompleteConversion
    from .host import Offloaded as Offloaded
    from .host import RemoteOcr as RemoteOcr
    from .host import configure as configure
    from .host import fingerprint as fingerprint
    from .host import offloaded as offloaded
    from .host import prepare as prepare
    from .host import prepare_sync as prepare_sync
    from .macros import extract_macros as extract_macros
    from .media import extract_pages as extract_pages
    from .media import normalize as normalize
    from .media import png as png
    from .media import render_pages as render_pages
    from .media import sample_animation as sample_animation
    from .media import sample_video as sample_video
    from .media import still as still
    from .media import visual as visual
    from .model import ANIMATED_MEDIA_TYPES as ANIMATED_MEDIA_TYPES
    from .model import BINARY_MEDIA_TYPES as BINARY_MEDIA_TYPES
    from .model import MARKUP_SUFFIXES as MARKUP_SUFFIXES
    from .model import MAX_DIMENSION as MAX_DIMENSION
    from .model import MAX_FRAMES as MAX_FRAMES
    from .model import MAX_PAGES as MAX_PAGES
    from .model import PAGED_MEDIA_TYPES as PAGED_MEDIA_TYPES
    from .model import VISION_MEDIA_TYPES as VISION_MEDIA_TYPES
    from .model import Frame as Frame
    from .model import Media as Media
    from .model import PageImage as PageImage
    from .model import Sample as Sample
    from .model import Visual as Visual
    from .model import binary_media_type as binary_media_type
    from .model import collect_assets as collect_assets
    from .model import link_images as link_images
    from .model import vision_media_type as vision_media_type
    from .parsers import Anydoc as Anydoc
    from .parsers import AsyncWithFallback as AsyncWithFallback
    from .parsers import Docling as Docling
    from .parsers import Email as Email
    from .parsers import Json as Json
    from .parsers import Kreuzberg as Kreuzberg
    from .parsers import MarkItDown as MarkItDown
    from .parsers import Pandoc as Pandoc
    from .parsers import PdfInspector as PdfInspector
    from .parsers import PdfOxide as PdfOxide
    from .parsers import Pdftotext as Pdftotext
    from .parsers import PlainText as PlainText
    from .parsers import Repaired as Repaired
    from .parsers import WithMacros as WithMacros
    from .parsers import cut_short as cut_short
    from .parsers import failed as failed
    from .parsers import garbled as garbled
    from .pipeline import ChunkStore as ChunkStore
    from .pipeline import Ingested as Ingested
    from .pipeline import index_document as index_document
    from .registry import Registration as Registration
    from .registry import Registry as Registry
    from .registry import match_extension as match_extension
    from .repair import dehyphenate as dehyphenate
    from .repair import inline_footnotes as inline_footnotes

    __all__: list[str]
else:
    _EXPORTS = {
        "ANIMATED_MEDIA_TYPES": ".model",
        "ANIMATION_INSTRUCTIONS": ".assets",
        "BINARY_MEDIA_TYPES": ".model",
        "COMPONENT": ".host",
        "COREF_INSTRUCTIONS": ".coref",
        "IMAGE_INSTRUCTIONS": ".assets",
        "MARKUP_SUFFIXES": ".model",
        "MAX_DIMENSION": ".model",
        "MAX_FRAMES": ".model",
        "MAX_PAGES": ".model",
        "PAGED_MEDIA_TYPES": ".model",
        "RUNTIME": ".host",
        "VISION_MEDIA_TYPES": ".model",
        "Anydoc": ".parsers",
        "AsyncWithFallback": ".parsers",
        "ChunkStore": ".pipeline",
        "CorefMerge": ".coref",
        "Describe": ".assets",
        "Device": ".host",
        "Docling": ".parsers",
        "Email": ".parsers",
        "Frame": ".model",
        "Host": ".host",
        "IncompleteConversion": ".host",
        "Ingested": ".pipeline",
        "Json": ".parsers",
        "Kreuzberg": ".parsers",
        "LazyPool": ".executors",
        "MarkItDown": ".parsers",
        "MarkdownChunker": ".chunkers",
        "Media": ".model",
        "Offloaded": ".host",
        "PageImage": ".model",
        "Pandoc": ".parsers",
        "PdfInspector": ".parsers",
        "PdfOxide": ".parsers",
        "Pdftotext": ".parsers",
        "PlainText": ".parsers",
        "ProcessPool": ".executors",
        "RecursiveChunker": ".chunkers",
        "Registration": ".registry",
        "Registry": ".registry",
        "RemoteOcr": ".host",
        "Repaired": ".parsers",
        "Sample": ".model",
        "SemanticChunker": ".chunkers",
        "SentenceChunker": ".chunkers",
        "TableChunker": ".chunkers",
        "TokenChunker": ".chunkers",
        "Visual": ".model",
        "Whole": ".chunkers",
        "WithMacros": ".parsers",
        "WorkerCrashed": ".executors",
        "annotate": ".chunkers",
        "binary_media_type": ".model",
        "caption": ".assets",
        "caption_assets": ".assets",
        "collect_assets": ".model",
        "configure": ".host",
        "contexts": ".assets",
        "cut_short": ".parsers",
        "dehyphenate": ".repair",
        "drop_assets": ".assets",
        "extract_macros": ".macros",
        "extract_pages": ".media",
        "failed": ".parsers",
        "fingerprint": ".host",
        "garbled": ".parsers",
        "group_assets": ".assets",
        "index_document": ".pipeline",
        "informative": ".assets",
        "inline_footnotes": ".repair",
        "limit_threads": ".executors",
        "limit_worker": ".executors",
        "link_images": ".model",
        "match_extension": ".registry",
        "normalize": ".media",
        "offloaded": ".host",
        "perceptual_key": ".assets",
        "png": ".media",
        "preload_workers": ".executors",
        "prepare": ".host",
        "prepare_sync": ".host",
        "prompt_parts": ".assets",
        "release_device_memory": ".executors",
        "relink": ".assets",
        "render_pages": ".media",
        "sample_animation": ".media",
        "sample_video": ".media",
        "still": ".media",
        "vision_media_type": ".model",
        "visual": ".media",
    }
    __all__ = list(_EXPORTS)
    __getattr__ = EXTRAS.lazy(__name__, _EXPORTS)
