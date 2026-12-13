"""The extras of exar, whose names its modules export lazily, see `exar._shared.lazy`.

So `import exar` never loads an optional dependency,
and a missing extra surfaces on attribute access as an `AttributeError` that names it,
caused by a `exar.errors.MissingExtra`.
"""

from ._shared.lazy import Extras

__all__ = ["EXTRAS"]

EXTRAS = Extras(
    package="exar",
    mapping={
        "a2a": "a2a",
        "anydoc": "anydoc",
        "cbrkit": "cbrkit",
        "chonkie": "chonkie",
        "claude_agent_sdk": "claude-agent-sdk",
        "cv2": "media",
        "docling": "docling",
        "duckdb": "table",
        "fastexcel": "table",
        "fastmcp": "mcp",
        "httpx": "a2a",
        "httpx2": "http",
        "kreuzberg": "kreuzberg",
        "markdownify": "web",
        "markitdown": "markitdown",
        "mcp": "mcp",
        "olefile": "macros",
        "pdf_inspector": "pdf-inspector",
        "pdf_oxide": "pdf-oxide",
        "pi_heif": "heif",
        "PIL": "ingest",
        "polars": "table",
        "pydantic_ai": "pydantic-ai",
        "pydantic_ai_harness": "pydantic-ai",
        "pydantic_graph": "bpmn",
        "pydantic_evals": "eval",
        "pypdfium2": "media",
        "resvg_py": "svg",
        "simpleeval": "bpmn",
        "sqlalchemy": "sql",
        "starlette": "a2a",
        "trafilatura": "web",
        "tree_sitter": "ingest",
        "tree_sitter_markdown": "ingest",
    },
)
