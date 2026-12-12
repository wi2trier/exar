"""Rule-based orchestration by BPMN processes, run as pydantic-graph graphs, needs the `bpmn` extra.

A `BpmnProcess` is an agent that executes a BPMN graph over a typed state,
which `parse_process` reads, `validate` checks beforehand, and `substitute_agents` adapts to other agents.
It compiles the process into a graph of pydantic-graph once, which runs its parallel branches concurrently.
Its tasks invoke agents by name, the `agent` attribute of a task or else its name (`agent_of`),
and exclusive gateways route by conditions that simpleeval evaluates over the state.

The state is a frozen pydantic model or dataclass `S` shared by all tokens of a run,
like the process variables of BPMN engines, so a `BpmnProcess[S]` is an `exar.typing.Agent[S, S]`.
Tasks get the state as their task, and every result updates it by the rule of `BpmnProcess`,
validated against `S`, while parallel branches apply their updates as they finish.

Supported are one plain start event per process and subprocess, plain, terminate, and error end events,
ordinary agent tasks, timer intermediate catch events, embedded subprocesses over the same state,
and exclusive and parallel gateways, in structured processes whose joins pydantic-graph can pair with a fork.
Terminate end events end their process or subprocess, and error end events end the run with an `exar.errors.AgentError`.
Other executable constructs are validation errors.
Every run records its process as BPMN XML on the span of its invocation under `PROCESS`,
so the trace of a run keeps the process that experience reuses, see `exar.experience.Process`,
and the spans of its nodes and gateway decisions record their ids under `NODE` and `FLOWS`.

Modules:
- `_conditions`: The conditions of sequence flows, evaluated by simpleeval.
- `_elements`: The supported elements, the agents that tasks call, and the index of the process that runs.
- `_graph`: The compilation of a process into a pydantic-graph graph, its state, its dependencies, and the span attributes of its nodes.
- `_run`: `BpmnProcess`, `PROCESS`, and `PROCESS_ID`.
- `_validate`: The check of a process before it runs, on top of its structural checks and its compilation.
"""

from ._elements import agent_of, called_agents, parse_process, substitute_agents
from ._graph import FLOWS, NODE
from ._run import PROCESS, PROCESS_ID, BpmnProcess, recorded
from ._validate import validate

__all__ = [
    "FLOWS",
    "NODE",
    "PROCESS",
    "PROCESS_ID",
    "BpmnProcess",
    "agent_of",
    "called_agents",
    "parse_process",
    "recorded",
    "substitute_agents",
    "validate",
]
