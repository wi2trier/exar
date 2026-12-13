"""pydantic-ai agents configured natively, as exar agents, and capabilities for their runs.

Use `PydanticAiAgent` to run a configured agent, `instrumentation` to trace it,
and `toolset` to expose Exar tools to it.

- `agent` counts usage and traces runs driven by the host.
- `decision` and `generation` provide typed decisions and structured responses.
- `tools` handles tool calls, results, effects, and approvals.
- `mcp_client` and `serve` connect to and expose MCP tools.
- `content` registers message renderers on import. `compaction` and `guards` handle context limits.
- `experience`, `notes`, `state`, and `workspace` maintain context across runs.

Two shapes in the histories that hosts store are a contract, since exar reads them back,
and a change of either is a breaking change that hosts migrate their stored histories for:

- A summary is a request holding a `CompactionPart` without a provider,
  as pydantic-ai's compaction hook stores it (`compaction.is_compaction`, `compaction.compaction_window`).
- A note of `notes.ToolNote` is a response of tool calls followed by a request of their returns,
  found by the name and the arguments of the tool (`notes.latest_read`).

Everything else is configured on the pydantic-ai agent directly, such as delegation to subagents
with the `SubAgents` and `TaskControl` of pydantic-ai-harness, approvals with its `ApprovalReviewer`,
bounded tool returns with its `ToolOutputLimits`,
and declarative agents with `pydantic_ai.Agent.from_file`.
"""

from typing import TYPE_CHECKING

from .._lazy import EXTRAS
from . import agent, content, tools
from .agent import PydanticAiAgent, instrumentation
from .tools import toolset

if TYPE_CHECKING:
    from . import (
        compaction,
        decision,
        experience,
        generation,
        guards,
        mcp_client,
        notes,
        serve,
        state,
        workspace,
    )

__all__ = [
    "PydanticAiAgent",
    "agent",
    "compaction",
    "content",
    "decision",
    "experience",
    "generation",
    "guards",
    "instrumentation",
    "mcp_client",
    "notes",
    "serve",
    "state",
    "tools",
    "toolset",
    "workspace",
]

if not TYPE_CHECKING:
    __getattr__ = EXTRAS.lazy(__name__, submodules=__all__)
