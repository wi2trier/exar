"""An application described as plain data in a JSON file and built into objects by name.

A `Spec` covers the parts exar owns: a policy, memories, tools, limits,
and workflows (`exar.workflows.WORKFLOWS`, including BPMN processes by file as `exar.workflows.Bpmn`, and `exar.experience.CYCLES`)
over agents, experiences, and other workflows, which they name.
The workflows are the dataclasses of Python code themselves, whose agent fields are names that validation resolves
from the context that `load` provides, so a spec holds workflows over the agents of the host, built in dependency order.
A `case_base` tool (`exar.tools.case_base.CaseBase`) references the sidecar of a cbrkit case base, the specification of cbrkit, and exposes its `cbrkit.system.System` as tools (`exar.cbrkit.case_base_tools`),
and both files follow the same format: JSON with a `version`, an optional `$schema`, and classes named by their `kind`.
Agents are configured natively in their frameworks and passed to `load` by name, never named by the file.
`Spec.model_json_schema()` is the JSON Schema of the file, and `load` reads it.
The tools are a list of `exar.tools.TOOLS`, and importing this module needs no extra.
A tool that needs another extra, `cbrkit`, `http`, `sql`, or `web`, raises `exar.errors.MissingExtra` naming it when it is built,
as do processes without the `bpmn` extra, so a spec only needs the extras of what it lists.
The engines, clients, and sessions that tools name are the host's and `load` binds them by name.
Plain Python construction of the objects stays the primary way to compose an application, see the README.

Examples:
    >>> from exar.agents import run_sync
    >>> async def add(x: int) -> int:
    ...     return x + 1
    >>> async def double(x: int) -> int:
    ...     return 2 * x
    >>> spec = Spec.model_validate(
    ...     {
    ...         "policy": {"kind": "effect", "execute": "allow"},
    ...         "workflows": {"pipeline": {"kind": "chain", "agents": ["add", "double"]}},
    ...         "max_depth": 2,
    ...     },
    ...     context={"agents": {"add": add, "double": double}},
    ... )
    >>> app = build(spec)
    >>> run_sync(app.workflows["pipeline"], 1, app.config).output
    4
"""

from collections import defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from copy import replace
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol

from pydantic import (
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    ValidationInfo,
    ValidatorFunctionWrapHandler,
    WrapValidator,
)

from .agents import Workflow
from .errors import UnknownName
from .experience import CYCLES
from .memory import AnyMemory
from .policy import AnyPolicy, Effect
from .schema import Model
from .tools import TOOLS, ToolConfig
from .tools.sql import Engine, HostEngine
from .tools.web import Client, HostClient
from .tools.web.session import HostSession, WebSession
from .typing import Agent, Experience, Memory, RunConfig, Tool
from .workflows import WORKFLOWS, Bpmn

__all__ = ["App", "Spec", "build", "load"]


class _Tools(Protocol):
    """A configured tool class, which offers one or more tools."""

    def tools(self) -> Sequence[Tool]: ...


_WORKFLOWS = WORKFLOWS | CYCLES
"""The workflows of a spec, which refer to agents, experiences, and other workflows by name."""

_WORKFLOW = TypeAdapter[Workflow[Any, Any]](Annotated[Workflow[Any, Any], _WORKFLOWS])


def _awaits(error: ValueError) -> set[str]:
    """Names missing during validation, including those wrapped by Pydantic."""
    if isinstance(error, ValidationError):
        return {
            name
            for detail in error.errors()
            if isinstance(cause := detail.get("ctx", {}).get("error"), UnknownName)
            for name in cause.names
        }

    return set(error.names) if isinstance(error, UnknownName) else set()


def _in_order(
    workflows: object, handler: ValidatorFunctionWrapHandler, info: ValidationInfo
) -> Mapping[str, Agent[Any, Any]]:
    """Validates the workflows in dependency order: a workflow whose names are not known yet waits for the ones that are built.

    The names resolve from the agents of the context and the workflows built before,
    and each workflow is named by its key, so serialized forms of the workflows that hold it refer to it by that name.
    """
    if not isinstance(workflows, Mapping):
        return handler(workflows)

    context: dict[str, Any] = dict(info.context or {})
    agents: dict[str, Agent[Any, Any]] = dict(context.get("agents", {}))
    context["agents"] = agents

    if duplicates := sorted(agents.keys() & workflows.keys()):
        raise ValueError(f"Names used more than once: {', '.join(duplicates)}")

    ready = deque(workflows)
    waiting: dict[str, list[str]] = defaultdict(list)
    blocked: dict[str, tuple[set[str], ValueError]] = {}

    while ready:
        name = ready.popleft()

        try:
            workflow = replace(
                _WORKFLOW.validate_python(workflows[name], context=context), name=name
            )

            if isinstance(workflow, Bpmn):
                workflow = replace(workflow, agents=dict(agents))
                workflow.check(workflows.keys())
        except ValueError as error:
            if not (missing := _awaits(error)):
                raise

            blocked[name] = missing, error

            for dependency in missing:
                waiting[dependency].append(name)

            continue

        agents[name] = workflow

        for dependent in waiting.pop(name, ()):
            missing, _ = blocked[dependent]
            missing.remove(name)

            if not missing:
                del blocked[dependent]
                ready.append(dependent)

    if blocked:
        raise ValueError(
            "Workflows refer to unknown names or form a cycle: "
            + "; ".join(f"{name}: {error}" for name, (_, error) in blocked.items())
        )

    return handler({name: agents[name] for name in workflows})


class Spec(Model):
    """An application described as data.

    Args:
        version: Version of the spec format, which exar reads it by.
        schema_ref: URI of the JSON Schema that editors validate the spec with,
            stored as `$schema` and kept as given.
        policy: Checks the agent invocations of a run, a configurable one or any `exar.typing.Policy` of Python code.
        memories: Memories by name, which the host hands to its agents, such as by `exar.memory.memory_tools`.
        tools: The tools, which `build` turns into functions.
        max_depth: Deepest nesting of agent invocations of a run, see `exar.typing.RunConfig`.
        max_cost: Total cost in US dollars of the model calls of a run, see `exar.typing.RunConfig`.
        workflows: Workflows by name, which refer to agents, experiences, and other workflows by name,
            and which validation needs the agents and experiences of the host in its context for, see `load`.
    """

    model_config = ConfigDict(serialize_by_alias=True)

    version: Literal[1] = 1
    schema_ref: str | None = Field(
        default=None, alias="$schema", exclude_if=lambda value: value is None
    )
    policy: AnyPolicy = Field(default_factory=Effect)
    memories: Mapping[str, AnyMemory] = {}
    tools: Sequence[Annotated[ToolConfig[Any] | _Tools, TOOLS]] = ()
    max_depth: int = 5
    max_cost: Decimal | None = None
    workflows: Annotated[
        Mapping[str, Annotated[Workflow[Any, Any], _WORKFLOWS]],
        WrapValidator(_in_order),
    ] = {}


@dataclass(slots=True, frozen=True, kw_only=True)
class App:
    """The objects of a built `Spec`.

    Args:
        config: The policy and limits of a run, which the host also passes to the surfaces it serves,
            and completes with its approver, such as by `copy.replace`.
        memories: Memories by name.
        tools: The functions of the tools, in order.
        workflows: The agents of the workflows by name, bound to the agents and experiences of the host.
    """

    config: RunConfig
    memories: Mapping[str, Memory[Any, Any]]
    tools: tuple[Tool, ...]
    workflows: Mapping[str, Agent[Any, Any]]


def load(
    path: Path,
    /,
    *,
    agents: Mapping[str, Agent[Any, Any]] | None = None,
    experiences: Mapping[str, Experience[Any, Any, Any]] | None = None,
    engines: Mapping[str, Callable[[], Engine]] | None = None,
    clients: Mapping[str, Callable[[], Client]] | None = None,
    sessions: Mapping[str, Callable[[], WebSession]] | None = None,
) -> Spec:
    """Reads a spec from a JSON file over what the host owns.

    The workflows are built in dependency order over the agents and experiences,
    and the tools name engines, clients, and sessions, which this binds to the functions of the host by name,
    a tool fails when it is used with `exar.errors.Unbound` if its mapping is not given.

    Args:
        path: The file.
        agents: The agents the workflows name.
        experiences: The experiences the workflows name.
        engines: Database engines for the `engine` of `Sql` tools.
        clients: HTTP clients for the `client` of `OpenApi`, `WebFetch`, and `WebSearch` tools.
        sessions: Web sessions for the `session` of `WebFetch` and `WebSearch` tools.

    Raises:
        pydantic.ValidationError: If the file is no valid spec, a workflow names an unknown agent or experience,
            workflows form a cycle, or a name is used more than once.
        exar.errors.Unbound: If a tool names an engine, client, or session that a given mapping lacks.
    """
    hosted = {HostEngine: engines, HostClient: clients, HostSession: sessions}
    context = {
        "agents": agents or {},
        "experiences": experiences or {},
        **{cls: funcs for cls, funcs in hosted.items() if funcs is not None},
    }

    return Spec.model_validate_json(path.read_bytes(), context=context)


def build(spec: Spec, /) -> App:
    """Builds the objects of a spec: its config, memories, the tools of its configured classes, and workflows."""
    return App(
        config=RunConfig(
            policy=spec.policy, max_depth=spec.max_depth, max_cost=spec.max_cost
        ),
        memories=spec.memories,
        tools=tuple(
            built
            for tool in spec.tools
            for built in (
                (tool.tool(),) if isinstance(tool, ToolConfig) else tool.tools()
            )
        ),
        workflows=spec.workflows,
    )
