"""pydantic-ai agents configured natively, as exar agents, and capabilities for their runs.

- `PydanticAiAgent`: A run function of a natively configured pydantic-ai agent as an `exar.typing.Agent`.
- `traced_events`: A streamed run that the host drives, such as one a UI adapter streams, as the root of an exar run.
- `instrumentation`: The instrumentation of pydantic-ai into the traces of exar, applied globally
  with `Agent.instrument_all(instrumentation())`.
- `CountUsage`: Counts the usage of every model request toward the exar run, apart from the spans.
- `decide`, `judge`: A `exar.typing.Decide` of any output type and a `exar.typing.Judge` of the probability of yes on any model,
  a decision model fast and calibrated, a language model through structured output.
- `reading_agent`: A pydantic-ai agent of an output type without deps that counts its usage, the base of `decide` and `Generation`.
- `Generation`: Structured responses to many prompts on any model, such as for the language models of cbrkit.
- `toolset`: exar tools as a pydantic-ai toolset, with their effects as metadata (`EFFECT`, `tool_effect`)
  and everything a host sets on tools, `ToolOptions` per tool and a timeout, retries, and metadata for all of them.
  `as_return` turns the `exar.typing.ToolResult` of a tool into the `ToolReturn` its hooks and history see, and `from_return` reads any of them back.
- `call_tool`: Calls a tool of a toolset as a run does, gated and validated, for hosts that serve tools outside a run,
  such as over MCP with `exar.pydantic_ai.serve.mcp_tools`.
- `EffectGate`: Derives native approvals from the `exar.policy` policy of each run by the actions of the tools (`definition_action`),
  whose effects `DeclaredEffects` declares for tools built elsewhere.
- `ExperienceNote`, `ExperienceTool`: Give an agent the hints of past runs of similar tasks (`exar.experience`),
  reported as a read of the tool `retrieve_experience` or retrieved by calling it, for the task their `task` projects a prompt onto, such as its text (`prompt_text`).
- `compaction`: `SummaryCompaction`, a `compact_history` hook, summarizes a history the context window refused or on request,
  keeping the prompt cache, `CompactionWindow` sends later runs only the window from the summary on,
  and `place_compactions` puts each summary of a stored conversation after what it summarized.
- `RecordWorkspace`: Records the files each run changed in its workspace as `exar.experience.FileChanges`,
  compared by `snapshot` and `changes`, for the hints `exar.experience.Files`.
- `ToolNote`, `RunNote`: Report the state of a run as tool results or instructions rendered once per run, keeping the prompt cache.
- `PerRun`: The base of capabilities that derive state when a run starts, such as `RunNote`, instead of mutating themselves.
- `guards`: Guards against slips of models and limits of providers, such as `LenientArguments`, `LimitNotes`, and `PromptImageLimit`,
  and `ToolOutputFence`, which frames every tool result as data without authority.

Two shapes in the histories that hosts store are a contract, since exar reads them back,
and a change of either is a breaking change that hosts migrate their stored histories for:

- A summary is a request holding a `CompactionPart` without a provider,
  as pydantic-ai's compaction hook stores it (`is_compaction`, `compaction_window`).
- A note of `ToolNote` is a response of tool calls followed by a request of their returns,
  found by the name and the arguments of the tool (`latest_read`).

Everything else is configured on the pydantic-ai agent directly, such as delegation to subagents
with the `SubAgents` and `TaskControl` of pydantic-ai-harness, approvals with its `ApprovalReviewer`,
bounded tool returns with its `ToolOutputLimits`,
and declarative agents with `pydantic_ai.Agent.from_file`.
"""

from . import content as content
from .agent import (
    CountUsage,
    Events,
    PydanticAiAgent,
    instrumentation,
    reading_agent,
    traced_events,
)
from .decision import decide, judge
from .experience import ExperienceNote, ExperienceTool, prompt_text
from .generation import Generation
from .notes import Read, Reads, Render, RunNote, ToolNote, latest_read
from .state import PerRun
from .tools import (
    EFFECT,
    DeclaredEffects,
    EffectGate,
    ToolOptions,
    as_return,
    call_tool,
    definition_action,
    from_return,
    offered_tools,
    run_context,
    tool_effect,
    toolset,
)
from .workspace import RecordWorkspace, Snapshot, changes, snapshot

__all__ = [
    "EFFECT",
    "CountUsage",
    "DeclaredEffects",
    "EffectGate",
    "Events",
    "ExperienceNote",
    "ExperienceTool",
    "Generation",
    "PerRun",
    "PydanticAiAgent",
    "Read",
    "Reads",
    "RecordWorkspace",
    "Render",
    "RunNote",
    "Snapshot",
    "ToolNote",
    "ToolOptions",
    "as_return",
    "call_tool",
    "changes",
    "decide",
    "definition_action",
    "from_return",
    "instrumentation",
    "judge",
    "latest_read",
    "offered_tools",
    "prompt_text",
    "reading_agent",
    "run_context",
    "snapshot",
    "tool_effect",
    "toolset",
    "traced_events",
]
