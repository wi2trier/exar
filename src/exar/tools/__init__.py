"""Conventions for tools as typed coroutine functions served unchanged by any agent framework.

A tool declares what it changes with the `effect` decorator, raises `exar.errors.Retry` for input the model can fix,
returns any value or a `exar.typing.ToolResult` of text, data, and files,
and handles lists of items with `exar.tools.batch.serve_batch`.
Tools that need configuration are serializable classes with the fields of `ToolConfig`, whose `run` is the tool,
and whose `tool` turns it into the plain function that frameworks register, with the wording of its schema as data.
The configured class is no tool itself, so its configuration cannot be lost by passing it where a tool belongs,
and a configured class that offers several tools, such as `exar.tools.sql.Sql`, has `tools()` instead.
A `exar.typing.ToolSpec` is a tool whose input schema is data, such as an operation of an API,
and `to_spec` turns any tool into one.
Framework integrations take every tool as a `ToolSpec` through `to_spec`, translate `Retry` with `translate_retry`,
ask policies about the `tool_action` of a call, and read every result with `as_result`.
Nothing here depends on a framework, so the tools and their extras need no agent framework installed.
The text helpers that render and fit tool output are in `exar.text`.
`TOOLS` is the family of the configurable tools, which a spec lists.
"""

from .._tooling import (
    MAX_BATCH_ITEMS,
    ToolConfig,
    as_result,
    as_tool,
    effect,
    retry_on,
    tool_action,
    translate_retry,
)
from ..schema import Family
from ._describe import to_spec
from .batch import BatchData, ItemFailure
from .case_base import CaseBase
from .files import Grep, Jq, Ls, Read
from .http import OpenApi
from .media import View
from .sql import Sql
from .table import Table
from .web import WebFetch, WebSearch

__all__ = [
    "MAX_BATCH_ITEMS",
    "TOOLS",
    "BatchData",
    "ItemFailure",
    "ToolConfig",
    "as_result",
    "as_tool",
    "effect",
    "retry_on",
    "to_spec",
    "tool_action",
    "translate_retry",
]

TOOLS = Family(
    "tool",
    (Read, Ls, Grep, Jq, View, Table, WebFetch, WebSearch, Sql, OpenApi, CaseBase),
)
"""The configurable tools of a spec, whose host-bound names `exar.spec.load` binds."""
