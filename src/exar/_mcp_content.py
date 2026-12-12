"""What `exar.mcp`, `exar.claude_agent_sdk`, and `exar.pydantic_ai.mcp_client` share of MCP: the results of tools as content blocks
and the effects of tools as annotations, importing only the MCP types."""

import base64
from collections.abc import Mapping
from urllib.parse import quote

from mcp.types import (
    BlobResourceContents,
    ContentBlock,
    EmbeddedResource,
    ImageContent,
    TextContent,
    ToolAnnotations,
)

from .typing import Effect, File, ToolResult

__all__ = ["annotations", "hinted_effect", "tool_content"]


def _content_block(file: File, /) -> ContentBlock:
    """A file of a tool result as an MCP content block, an image or else an embedded resource.

    Examples:
        >>> _content_block(File(name="a", media_type="image/png", data=b"png")).type
        'image'
    """
    encoded = base64.b64encode(file.data).decode("ascii")

    if file.media_type.startswith("image/"):
        return ImageContent(type="image", data=encoded, mime_type=file.media_type)

    return EmbeddedResource(
        type="resource",
        resource=BlobResourceContents(
            uri=f"exar://file/{quote(file.name, safe='')}",
            mime_type=file.media_type,
            blob=encoded,
        ),
    )


def tool_content(result: ToolResult, /) -> list[ContentBlock]:
    """The text and the files of a tool result (`exar.tools.as_result`) as MCP content blocks.

    Examples:
        >>> from exar.tools import as_result
        >>> [block.type for block in tool_content(as_result("x"))]
        ['text']
    """
    return [
        TextContent(type="text", text=result.text),
        *map(_content_block, result.files),
    ]


def annotations(effect: Effect, /) -> ToolAnnotations:
    """The MCP annotations a tool of an effect is announced with.

    Examples:
        >>> annotations("read").read_only_hint, annotations("execute").open_world_hint
        (True, True)
    """
    reads = effect == "read"

    return ToolAnnotations.model_validate(
        {
            "readOnlyHint": reads,
            "destructiveHint": not reads,
            "idempotentHint": reads,
            "openWorldHint": effect == "execute",
        }
    )


def hinted_effect(hints: Mapping[str, bool | None] | None, /) -> Effect:
    """The effect of a tool of another server from its MCP annotations, the inverse of `annotations`.

    A read-only tool reads, one neither destructive nor reaching beyond its server writes,
    and any other executes, the hints defaulting to the pessimistic values of the specification.
    Hints are claims of the server, so only those of a trusted server should count.

    Examples:
        >>> hinted_effect({"readOnlyHint": True}), hinted_effect(None)
        ('read', 'execute')
        >>> hinted_effect({"destructiveHint": False, "openWorldHint": False})
        'write'
    """
    if hints is None:
        return "execute"

    if hints.get("readOnlyHint"):
        return "read"

    if hints.get("destructiveHint") is False and hints.get("openWorldHint") is False:
        return "write"

    return "execute"
