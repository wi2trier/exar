"""Experience-grounded agentic reasoning for any agent framework.

exar provides the protocols and building blocks of agentic applications after the EXAR architecture:
memories, reasoning agents of any framework, orchestrators from workflows to BPMN processes,
OpenTelemetry traces of every run, and case-based experience that improves future runs.

`import exar` exposes the public submodules on first access, such as `exar.ingest.executors` and `exar.tools.files`.

Core modules, depending only on pydantic and OpenTelemetry, with `typing` and `errors` on the standard library only:

- `typing`: The protocols `Agent`, `Policy`, `Memory`, `Experience`, `Parser`, and `Chunker`,
  and the records they exchange: traces of OpenTelemetry spans, run configs, usage, actions, assessments, and the hits and changes of memories.
- `otel`: Capturing the OpenTelemetry spans of runs, the typed GenAI accessors of their spans, and the usage of their model calls,
  composing with the tracer provider of the host.
- `agents`: Running agents on tasks under a run config of a policy and limits, recording every nested invocation into a trace, and `Workflow`, the agent that invokes others.
- `errors`: Refused actions, conflicting writes, missing extras, and failed agents.
- `helpers`: Names and effects, async calls and bounded concurrency on anyio, and durable writes.
- `schema`: Serialized forms and JSON Schemas of configurable classes, described by their docstrings.
- `tools`: Conventions for tools as plain async functions, their neutral results and descriptions,
  and with `exar.tools.files` configurable tools over the files below mounts, none of which needs an agent framework.
- `subprocess`: The subprocess runner with process limits.
- `policy`: Policies that allow, refuse, or ask for approval of actions.
- `memory`: Memories over entries in process and files, with tools for language models.
- `workflows`: Workflow recipes such as chaining, routing, and the 4R cycle.
- `experience`: The CBR cycle over past runs of any agent (Meta-CBR): retrieve, reuse, revise, and retain,
  whose storage of runs needs the `cbrkit` extra and whose reuse of processes needs the `bpmn` extra.
- `spec`: Applications described as data in a JSON file and built into objects by name.

Integrations, which need extras, so `import exar` never loads an optional dependency:

- `exar.cbrkit`: Case-based reasoning by cbrkit, memories over its storages and its retrieval metrics, needs the `cbrkit` extra.
- `exar.bpmn`: BPMN processes as agents, over the process graphs of cbrkit run by pydantic-graph, needs the `bpmn` extra.
- `exar.pydantic_ai`: Runs of natively configured pydantic-ai agents as exar agents, their instrumentation,
  an effect gate, toolsets, serving them over MCP, and guards, needs the `pydantic-ai` extra.
- `exar.claude_agent_sdk`: Natively configured Claude Agent SDK clients as exar agents, tools, and permissions,
  needs the `claude-agent-sdk` extra.
- `exar.mcp`: Serving tools over MCP, needs the `mcp` extra.
- `exar.a2a`: Serving and calling agents over A2A, needs the `a2a` extra.
- `exar.eval`: pydantic-evals evaluators and assessments of traces, learning curves, optimization, and exports,
  needs the `eval` extra.
- `exar.ingest`: Parsing, chunking, and syncing documents, each backend needs the extra of its name.
"""

from typing import TYPE_CHECKING

from ._lazy import EXTRAS

if TYPE_CHECKING:
    from . import (
        a2a,
        agents,
        bpmn,
        cbrkit,
        claude_agent_sdk,
        errors,
        eval,
        experience,
        helpers,
        ingest,
        mcp,
        memory,
        otel,
        policy,
        pydantic_ai,
        schema,
        spec,
        subprocess,
        text,
        tools,
        typing,
        workflows,
    )

__all__ = [
    "a2a",
    "agents",
    "bpmn",
    "cbrkit",
    "claude_agent_sdk",
    "errors",
    "eval",
    "experience",
    "helpers",
    "ingest",
    "mcp",
    "memory",
    "otel",
    "policy",
    "pydantic_ai",
    "schema",
    "spec",
    "subprocess",
    "text",
    "tools",
    "typing",
    "workflows",
]

if not TYPE_CHECKING:
    __getattr__ = EXTRAS.lazy(__name__, submodules=__all__)
