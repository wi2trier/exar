"""Tools that search and read the files below mounts, configured as serializable classes.

Each tool is a keyword-only dataclass like the measures of cbrkit: its fields are plain data, `__call__` is the tool,
and `tool` turns it into the plain function that agent frameworks register, with an effect of `"read"`.
The `mounts` of the files are plain data, or a function of the run for a host that varies them per run,
and the wording of a tool is data too: its `description` and the descriptions of its `arguments` replace the neutral defaults.
Results are `exar.typing.ToolResult`s, the text for the model and the typed data for programs and clients.
The tools that run a binary need it installed: `Ripgrep` needs `rg`, `Jq` needs `jq`.

- `Grep`: Finds the lines of files that match a pattern, with an `engine` that is pure Python (`Python`) or `rg` (`Ripgrep`).
- `Jq`: Filters JSON documents with `jq` instead of reading them.
- `Read`: Reads documents as numbered windows of lines within a budget of characters.
- `Ls`: Lists the files and folders of a tree with their sizes and dates, by pattern or depth.
- `file_tools`: The tools of a `Mounted` memory.
"""

from copy import replace

from ..._tooling import as_tool, retry_refused
from ...memory import Mounted, memory_tools
from ...text import hint_suffix, limit_hints, replace_once
from ...typing import Tool, Update
from .engines import (
    GREP_ENGINES,
    AnyGrepEngine,
    GrepEngine,
    GrepLine,
    GrepMatch,
    GrepQuery,
    Python,
    Ripgrep,
)
from .grep import (
    BLOCK_SEP,
    GROUP_SEP,
    Grep,
    GrepContextArg,
    GrepOutputMode,
    GrepPatternArg,
    format_matches,
)
from .jq import SHAPE_FILTER, Jq, JqResult
from .ls import (
    DocumentSummary,
    Ls,
    LsMaxDepthArg,
    LsPathArg,
)
from .read import (
    DocumentRange,
    DocumentRead,
    Read,
)

__all__ = [
    "BLOCK_SEP",
    "GREP_ENGINES",
    "GROUP_SEP",
    "SHAPE_FILTER",
    "AnyGrepEngine",
    "DocumentRange",
    "DocumentRead",
    "DocumentSummary",
    "Grep",
    "GrepContextArg",
    "GrepEngine",
    "GrepLine",
    "GrepMatch",
    "GrepOutputMode",
    "GrepPatternArg",
    "GrepQuery",
    "Jq",
    "JqResult",
    "Ls",
    "LsMaxDepthArg",
    "LsPathArg",
    "Python",
    "Read",
    "Ripgrep",
    "file_tools",
    "format_matches",
]


def file_tools(
    memory: Mounted, /, name: str = "files", max_results: int = 100
) -> list[Tool]:
    """The tools of `exar.memory.memory_tools` plus tools to list, grep, and edit files, named `<name>_list` and so on.

    A write changes one file at a time, and only where its mount allows it.

    The `grep` is a `Grep` over the mounts of the memory.

    Args:
        memory: The files.
        name: Prefix of the tool names.
        max_results: Most keys that `list` returns.

    Examples:
        >>> [tool.__name__ for tool in file_tools(Mounted(mounts=[]))]
        ['files_search', 'files_read', 'files_write', 'files_list', 'files_grep', 'files_edit']
    """

    async def list_(path: str | None = None) -> str:
        """Lists the keys of the files, one per line.

        Args:
            path: Folder to list, every mount if omitted.
        """
        keys = await memory.keys(path)

        return (
            "\n".join(keys[:max_results])
            + hint_suffix(limit_hints(max_results, len(keys), "narrow the path"))
            or "No files."
        )

    async def edit(key: str, old: str, new: str) -> str:
        """Replaces the one occurrence of a text in a file.

        Args:
            key: Key of the file.
            old: Text to replace, which must occur exactly once.
            new: Replacement.
        """
        with retry_refused():
            document = (await memory.read([key])).get(key)

            if document is None:
                raise ValueError(f"{key!r} does not exist")

            text, _ = replace_once(document.text, old, new)
            change = Update(
                key=key,
                value=replace(document, text=text),
                reason="Edited",
            )
            await memory.write([change], expected={key: document})

        return f"Edited {key}."

    grep = Grep(mounts=memory.mounts, name=f"{name}_grep")

    return [
        *memory_tools(memory, name),
        as_tool(list_, name=f"{name}_list", effect="read"),
        grep.tool(),
        as_tool(edit, name=f"{name}_edit", effect="write"),
    ]
