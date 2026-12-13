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
    from . import (
        assets,
        chunkers,
        coref,
        executors,
        host,
        macros,
        media,
        model,
        parsers,
        pipeline,
        registry,
        repair,
        resources,
    )

__all__ = [
    "assets",
    "chunkers",
    "coref",
    "executors",
    "host",
    "macros",
    "media",
    "model",
    "parsers",
    "pipeline",
    "registry",
    "repair",
    "resources",
]

if not TYPE_CHECKING:
    __getattr__ = EXTRAS.lazy(__name__, submodules=__all__)
