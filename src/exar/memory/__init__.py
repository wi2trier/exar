"""Memories that agents search, read, and write, see the protocol `exar.typing.Memory`.

- `InMemory`: Entries in process, searched by a text measure, such as the scratch memory of a run.
- `Mounted`: Files of mounted folders (`Mount`) as `Document`s with frontmatter metadata, searched by per mount indexes, written one file at a time where a mount allows it.
- `Gated`: Applies a policy to the writes of another memory and runs a hook before them, a policy that denies writes makes it read-only.

A `Gated` memory wraps any of them, `MEMORIES` is the family of its members and `AnyMemory` also admits any other `Memory`,
such as the memories over cbrkit storages of `exar.cbrkit`.
Memories without an index score their entries by an `exar.typing.Measure`, `word_coverage` by default, or any pair measure of cbrkit.

Short-term and long-term memory are two instances of the protocol,
such as a `Mounted` memory over a scratch folder and one over shared folders.
Promoting knowledge is a write to the long-term memory,
whose metadata keeps its confidence and provenance and whose changes keep their reasons.
`memory_tools` exposes a memory to language models as plain async tools, and `exar.tools.files.file_tools` the files of a `Mounted` memory.

Modules:
- `_common`: `digest`, `word_coverage`, `fuse`, `top_hits`, `authorize_changes`, and the ranking of searches.
- `_in_memory`: `InMemory`.
- `_gated`: `Gated`, `MEMORIES`, and `AnyMemory`.
- `_document`: `Document`.
- `mounts`: `Mount`, the folder that memories and file tools share, and the functions over a sequence of mounts.
- `_files`: `Mounted`.
- `_tools`: `memory_tools`.

Examples:
    >>> import asyncio
    >>> memory = InMemory[str, str](key_type=str, entries={"a": "Paris is the capital of France", "b": "Berlin"})
    >>> [(hit.key, hit.score) for hit in asyncio.run(memory.search("capital of France"))]
    [('a', 1.0), ('b', 0.0)]
"""

from . import mounts
from ._common import RRF_K, authorize_changes, digest, fuse, top_hits, word_coverage
from ._document import Document
from ._files import Index, Mounted
from ._gated import MEMORIES, AnyMemory, Gated
from ._in_memory import InMemory
from ._tools import memory_tools
from .mounts import Mount

__all__ = [
    "MEMORIES",
    "RRF_K",
    "AnyMemory",
    "Document",
    "Gated",
    "InMemory",
    "Index",
    "Mount",
    "Mounted",
    "authorize_changes",
    "digest",
    "fuse",
    "memory_tools",
    "mounts",
    "top_hits",
    "word_coverage",
]
