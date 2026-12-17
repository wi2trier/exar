"""Protocols of the components of an agentic application and the records they exchange, every protocol replaceable by a custom implementation.

The module imports no framework or backend, so the contracts bind no implementation.
The records are frozen dataclasses, which pydantic validates and serializes at the boundaries,
and their fields are typed as `Mapping`, `Sequence`, and tuples, so nothing here mutates them.

Records:

- `Span`, `Trace`, `Failed`: One run as a tree of OpenTelemetry spans, following their stable data model,
  whose GenAI payload `exar.otel` reads, such as `exar.otel.usage`, and the output of a run that raised.
- `Usage`, `RunConfig`: What a run consumed and how a host runs agents, with the bounds of a run.
- `Action`, `Effect`, `Decision`: What an agent is about to do, what it changes, and whether it may.
- `ToolSpec`, `ToolResult`, `File`: A tool described by data for any framework, and the result of a tool as text, data, and files.
- `Assessment`, `Verdict`, `Evaluation`: A run with the assessment that experience learns from and the results of its evaluators.
- `Hit`, `Edit`, `Add`, `Update`, `Remove`, `Change`, `Rule`: What a search of a memory finds and the writes to it, each a `Change` with its reason and provenance.
- `Question`: A question about a text, which a `Decide` answers with a typed decision and a `Judge` with the probability of yes.
- `Parsed`, `Asset`, `Chunk`: What ingestion produces, the Markdown of a file with its images and the passages of a document.

Protocols:

- `Agent`: Language model agents, deterministic functions, workflows, and BPMN processes alike.
- `Decide`, `Judge`: The agents that answer a `Question` with a typed decision or the probability of yes, such as decision models.
- `Policy`: Allows, refuses, or asks for approval of tool calls and agent invocations.
- `Memory` searches and reads knowledge. `WritableMemory` can also edit it.
- `Experience`, `Maintainable`: Retrieves, retains, and forgets assessed runs, the case base of the CBR cycle of `exar.experience.CbrCycle`, and the capability to maintain it.
- `Approve`: Asks for approval of an action that a policy asks about.
- `Tool`: A tool as a plain typed function, or a `ToolSpec` where its schema is data.
- `Redact`: Rewrites a span before it joins a trace.
- `Measure`: Similarity of a text to a query, which memories without an index score their entries by.
- `Solution`, `Adaptation`, `Hints`: What runs reuse, how it is adapted, and how it is rendered, see `exar.experience`.
- `Parser`, `Chunker`, `Preparable` and their synchronous twins `SyncParser`, `SyncChunker`, `SyncPreparable`: Ingestion components, see `exar.ingest`.

The protocols of components with effects, such as models, tools, approvals, and storages, are coroutine functions that callers await,
and pure ones, such as `Policy`, `Redact`, and `Measure`, are plain functions.
A pure function that must not block the event loop runs with `exar.helpers.to_thread`.

The protocols bind no library, so any backend implements them,
such as cbrkit (`exar.cbrkit`) or a case-based reasoning service behind a REST API.
"""

from collections.abc import (
    Awaitable,
    Callable,
    Collection,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field, fields
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from typing import (
    Any,
    Generic,
    Literal,
    Protocol,
    Self,
    SupportsFloat,
    TypeVar,
    runtime_checkable,
)

from ._shared.changes import Add, Change, Edit, JsonEntry, Remove, Rule, Update

__all__ = [
    "Action",
    "ActionKind",
    "Adaptation",
    "Add",
    "Agent",
    "Approve",
    "Assessment",
    "Asset",
    "AssetRole",
    "BBox",
    "Change",
    "Chunk",
    "Chunker",
    "Decide",
    "Decision",
    "Edit",
    "Effect",
    "Evaluation",
    "Experience",
    "Failed",
    "File",
    "Hints",
    "Hit",
    "JsonEntry",
    "Judge",
    "Maintainable",
    "Measure",
    "Memory",
    "Operation",
    "Parsed",
    "Parser",
    "Policy",
    "Preparable",
    "Question",
    "Redact",
    "Remove",
    "Rule",
    "RunConfig",
    "Solution",
    "Span",
    "SpanStatus",
    "SyncChunker",
    "SyncParser",
    "SyncPreparable",
    "Tool",
    "ToolResult",
    "ToolSpec",
    "Trace",
    "Update",
    "Usage",
    "Verdict",
    "WritableMemory",
]

# Explicit covariant parameters, since PEP 695 cannot declare variance and both type checkers infer
# frozen dataclasses as invariant from Python 3.13 on, whose synthesized `__replace__` takes the fields.
I_co = TypeVar("I_co", covariant=True)
O_co = TypeVar("O_co", covariant=True)

type ActionKind = Literal["tool", "agent"]
"""A tool call or an agent invocation."""

type Effect = Literal["read", "write", "execute"]
"""What an action changes: nothing, a memory, or the environment outside the application."""

type Decision = Literal["allow", "ask", "deny"]
"""Whether an action runs, needs approval first, or is refused."""

type SpanStatus = Literal["unset", "ok", "error"]
"""The outcome recorded on a trace span."""

type Operation = Literal["invoke_agent", "invoke_workflow"]
"""Whether an invocation is recorded as an agent or as a workflow, by the GenAI conventions of OpenTelemetry."""


@dataclass(slots=True, frozen=True, kw_only=True)
class Span:
    """A finished OpenTelemetry span with the spans below it.

    Args:
        name: Name of the span.
        scope: Name of the instrumentation scope that created it, such as `exar` or `pydantic-ai`.
        span_id: Id of the span as hex.
        parent_id: Id of the parent span as hex, None for a root.
        start: When it started.
        end: When it ended.
        status: Its status code.
        error: The description of an error status.
        attributes: Its attributes.
        children: The spans below it in order of their start.
    """

    name: str
    scope: str = ""
    span_id: str
    parent_id: str | None = None
    start: datetime
    end: datetime
    status: SpanStatus = "unset"
    error: str | None = None
    attributes: Mapping[str, JsonEntry] = field(default_factory=dict)
    children: tuple[Span, ...] = ()

    def walk(self) -> Iterator[Span]:
        """The span and every span below it, depth first in order."""
        yield self

        for child in self.children:
            yield from child.walk()


@dataclass(slots=True, frozen=True, kw_only=True)
class Trace(Generic[I_co, O_co]):  # noqa: UP046
    """The record of one run of an agent on a task.

    Args:
        task: The task.
        output: The output of the agent, `Failed` if it raised.
        root: The span of the invocation of the agent with every span below it.
        id: Id of the OpenTelemetry trace as hex.
    """

    task: I_co
    output: O_co
    root: Span
    id: str

    def walk(self) -> Iterator[Span]:
        """Every span of the run, depth first in order."""
        return self.root.walk()


@dataclass(slots=True, frozen=True, kw_only=True)
class Failed:
    """The output of a run that raised, so a failed run is a `Trace[I, Failed]` and consumers `match` on the output.

    Args:
        error: The message of the error, or the name of its type if it has none.
    """

    error: str

    @classmethod
    def of(cls, error: BaseException, /) -> Self:
        """The failure that an error caused.

        Examples:
            >>> Failed.of(ValueError("No route")), Failed.of(TimeoutError())
            (Failed(error='No route'), Failed(error='TimeoutError'))
        """
        return cls(error=str(error) or type(error).__name__)


@dataclass(slots=True, frozen=True, kw_only=True)
class Usage:
    """Resources consumed, by the `gen_ai.usage.*` attributes of the GenAI conventions.

    The cost adds up the priced model calls, as pydantic-ai adds it up,
    so a call of unknown cost adds nothing to it, and it is `None` while no call is priced,
    which keeps an unknown cost distinct from a free one.
    Reading and writing the attributes is up to `exar.otel`, by the `attribute` metadata of the counting fields.

    Args:
        input_tokens: `input_tokens`, including the cached tokens.
        output_tokens: `output_tokens`.
        cache_read_input_tokens: `cache_read.input_tokens`.
        cache_write_input_tokens: `cache_write.input_tokens`, or `cache_creation.input_tokens` as pydantic-ai writes it.
        reasoning_output_tokens: `reasoning.output_tokens`.
        requests: Model calls.
        cost: Price in US dollars of the priced model calls, `None` if none is priced.

    Examples:
        >>> Usage(input_tokens=3, requests=1, cost=Decimal("0.5")) + Usage(input_tokens=2, requests=1)
        Usage(input_tokens=5, output_tokens=0, cache_read_input_tokens=0, cache_write_input_tokens=0, reasoning_output_tokens=0, requests=2, cost=Decimal('0.5'))
        >>> (Usage(requests=1) + Usage(requests=1)).cost is None
        True
    """

    input_tokens: int = field(default=0, metadata={"attribute": "input_tokens"})
    output_tokens: int = field(default=0, metadata={"attribute": "output_tokens"})
    cache_read_input_tokens: int = field(
        default=0, metadata={"attribute": "cache_read.input_tokens"}
    )
    cache_write_input_tokens: int = field(
        default=0, metadata={"attribute": "cache_write.input_tokens"}
    )
    reasoning_output_tokens: int = field(
        default=0, metadata={"attribute": "reasoning.output_tokens"}
    )
    requests: int = field(default=0, metadata={"attribute": "requests"})
    cost: Decimal | None = None

    def __add__(self, other: Usage, /) -> Usage:
        counts = {
            item.name: getattr(self, item.name) + getattr(other, item.name)
            for item in fields(self)
            if item.name != "cost"
        }
        costs = [cost for cost in (self.cost, other.cost) if cost is not None]

        return Usage(**counts, cost=sum(costs, Decimal(0)) if costs else None)


@dataclass(slots=True, frozen=True, kw_only=True)
class Action:
    """Something an agent is about to do, which a policy allows, refuses, or sends for approval.

    Args:
        kind: Calling a tool or invoking an agent.
        name: Name of the tool or the agent.
        effect: What the action changes, `"execute"` where it is unknown, see `exar.helpers.effect_of`.
        target: Key or path the action writes to, if any.
        depth: Nesting depth of the agent invocation the action happens in, 0 for the root agent.
        details: What an approver needs to judge the action as JSON,
            such as the arguments of a tool call or the task of an agent.
        metadata: What the tool declares about itself, such as its effect, for policies that decide by more.
    """

    kind: ActionKind
    name: str
    effect: Effect
    target: str | None = None
    depth: int = 0
    details: JsonEntry = None
    metadata: Mapping[str, JsonEntry] = field(default_factory=dict)


@dataclass(slots=True, frozen=True, kw_only=True)
class Verdict:
    """The summary of an assessment of a run.

    Args:
        score: Quality from 0 for a failure to 1 for a perfect result.
        passed: Whether the run is good enough to be kept as experience.
        reason: Why, for people and for language models that learn from it.
    """

    score: float
    passed: bool
    reason: str = ""


@dataclass(slots=True, frozen=True, kw_only=True)
class Evaluation:
    """The result of one evaluator of a run, such as of a pydantic-evals evaluator.

    Args:
        name: Name of the evaluator or of its result.
        value: A score, an assertion, or a label.
        reason: Why, if the evaluator says.
    """

    name: str
    value: bool | int | float | str
    reason: str | None = None


@dataclass(slots=True, frozen=True, kw_only=True)
class Assessment(Generic[I_co, O_co]):  # noqa: UP046
    """A run with its assessment, which experience learns from, built from the results of evaluators such as pydantic-evals ones by `exar.eval.evaluate`.

    It keeps the full trace, so measures and reuse extract the features they need from it,
    such as the output, the trajectory (`exar.experience.Trajectory.of`), or the process (`exar.experience.Process.of`).
    It is JSON through pydantic, `TypeAdapter(Assessment[I, O])`, if the tasks and outputs are,
    so it is what an experience stores and what a remote one sends.

    Args:
        trace: The run.
        verdict: Its assessment.
        evaluations: The results of the evaluators the verdict summarizes.
    """

    trace: Trace[I_co, O_co]
    verdict: Verdict
    evaluations: tuple[Evaluation, ...] = ()

    @property
    def scores(self) -> dict[str, float]:
        """The numeric evaluations by name."""
        return {
            evaluation.name: float(evaluation.value)
            for evaluation in self.evaluations
            if isinstance(evaluation.value, int | float)
            and not isinstance(evaluation.value, bool)
        }

    @property
    def assertions(self) -> dict[str, bool]:
        """The boolean evaluations by name."""
        return {
            evaluation.name: evaluation.value
            for evaluation in self.evaluations
            if isinstance(evaluation.value, bool)
        }


@dataclass(slots=True, frozen=True, kw_only=True)
class Hit[K, V]:
    """An entry that a search of a memory found.

    Args:
        key: Key of the entry.
        value: The entry.
        score: Relevance of the entry to the search, higher is better, comparable within one search only.
    """

    key: K
    value: V
    score: float


class Agent[I, O](Protocol):
    """Handles a task of type `I` with an output of type `O`, by a language model, a function, a workflow, or a process.

    Agents of frameworks are configured natively and wrapped thinly, such as by `exar.pydantic_ai.PydanticAiAgent`.
    An agent is a coroutine function, a pure function wraps with `exar.helpers.to_thread` or is a plain `async def`.

    `exar.agents.run` runs an agent on a task, and an agent runs other agents with `exar.agents.call`,
    so every nested invocation is recorded into the trace of the run.
    An agent returns its output only, what it consumed is recorded by the GenAI spans of its model calls,
    see `exar.otel`, so an agent that calls models without an instrumented framework should emit them itself.
    """

    async def __call__(self, task: I, /) -> O: ...


@dataclass(slots=True, frozen=True, kw_only=True)
class Question:
    """A question about a text.

    Args:
        instructions: The question, such as "Does the second passage refer back to the first one?".
        text: What the question is about.
    """

    instructions: str
    text: str


type Decide[T] = Agent[Question, T]
"""Answers a question with a decision of type `T`, such as a label to pick, a score on a rubric, or labels that apply.

A decision model fills such decisions fast and calibrated and a language model as structured output,
such as through `exar.pydantic_ai.decision.decide`, and any agent framework or function of the same signature is one too.
"""

type Judge = Decide[float]
"""Answers a yes/no question with the probability of yes, from 0 to 1, such as through `exar.pydantic_ai.decision.judge`."""


class Policy(Protocol):
    """Decides whether an action runs, needs approval first, or is refused."""

    def __call__(self, action: Action, /) -> Decision: ...


class Memory[K, V](Protocol):
    """Knowledge that agents search and read, such as files, a case base, or a vector database."""

    @property
    def key_type(self) -> type[K]:
        """The type of the keys, `int`, `str`, or `UUID`, which the tools of the memory parse the keys of requests into."""
        ...

    async def search(self, *queries: str, limit: int = 10) -> Sequence[Hit[K, V]]:
        """Finds the entries most relevant to the queries, the most relevant first.

        The rankings of several queries are fused by reciprocal rank fusion before the limit applies,
        so an entry that several of them find ranks higher.
        """
        ...

    async def read(self, keys: Collection[K], /) -> Mapping[K, V]:
        """Reads the entries of the keys, leaving out missing ones."""
        ...


@runtime_checkable
class WritableMemory[K, V](Memory[K, V], Protocol):
    """A memory that accepts changes with their reasons."""

    async def write(
        self,
        changes: Sequence[Edit[K, V]],
        /,
        *,
        expected: Mapping[K, V] | None = None,
    ) -> Sequence[Edit[K, V]]:
        """Applies changes as one mutation and returns them as applied, with the keys of added entries allocated.

        Args:
            changes: The changes.
            expected: The entries that the changes were planned on, which the memory must still hold,
                None if the changes depend on no entry.

        Raises:
            exar.errors.Conflict: If the memory holds other entries than the expected ones.
            exar.errors.Refused: If a policy refuses a change.
        """
        ...


class Experience[K, I, O](Protocol):
    """Assessed runs that agents retrieve for similar tasks, retain, and forget, such as `exar.experience.StorageExperience`.

    It is the case base of case-based reasoning over runs (Meta-CBR), see `exar.experience.CbrCycle`.
    A run that raised has the output `Failed`.
    An experience that can restore itself, such as by merging duplicate runs, is `Maintainable` as well.
    """

    async def retrieve(
        self, task: I, /, *, limit: int = 3, passed: bool = False
    ) -> Sequence[Hit[K, Assessment[I, O | Failed]]]:
        """The assessed runs of the tasks most similar to a task, the most similar first, only those that passed if `passed`."""
        ...

    async def retain(
        self, assessments: Sequence[Assessment[I, O | Failed]], /
    ) -> Sequence[Edit[K, Assessment[I, O | Failed]]]:
        """Stores assessed runs and returns the applied changes of the cases that store them, new or merged into."""
        ...

    async def forget(
        self, select: Callable[[Assessment[I, O | Failed]], bool], /, *, reason: str
    ) -> Sequence[Edit[K, Assessment[I, O | Failed]]]:
        """Removes the runs a predicate selects, such as the runs of a trace id or of a user, and returns the applied removals."""
        ...


@runtime_checkable
class Maintainable[K, I, O](Experience[K, I, O], Protocol):
    """Experience that maintains itself outside the cycle, such as merging duplicate runs, which `exar.experience.CbrCycle` runs on demand."""

    async def maintain(
        self, *, dry_run: bool = False
    ) -> Sequence[Edit[K, Assessment[I, O | Failed]]]:
        """Restores the experience and returns the applied changes, only the planned ones in a dry run."""
        ...


class Approve(Protocol):
    """Asks for approval of an action, such as a person reviewing a write, and returns whether it was given."""

    async def __call__(self, action: Action, /) -> bool: ...


class Tool[R = object](Protocol):
    """A tool, a typed coroutine function or a `ToolSpec`, whose input schema is data, returning an `R`.

    A function is named by `exar.helpers.get_name` and described by its docstring,
    its signature is the input schema, and its `effect` attribute tells what it changes (`exar.helpers.effect_of`).
    A tool returns any value, which the model reads as text, or a `ToolResult` that sets what each consumer receives.
    """

    def __call__(self, *args: Any, **kwargs: Any) -> Awaitable[R]: ...


@dataclass(slots=True, frozen=True, kw_only=True)
class File:
    """A file that a tool returns, such as an image or a document for a model that reads them.

    Args:
        name: Name of the file, such as its path or a key, which tells several apart.
        media_type: Its media type.
        data: Its bytes.
    """

    name: str
    media_type: str
    data: bytes


@dataclass(slots=True, frozen=True, kw_only=True)
class ToolResult[T = object]:
    """The result of a tool on its channels: text for the model, typed data for programs and clients, and files.

    A tool may return any value instead, which the model reads as it is, a string as it is and anything else as JSON,
    and whose data is the value itself, see `exar.tools.as_result`.
    The type parameter names the type of the data, which frameworks publish as the return schema.

    Args:
        data: The typed data for programs and the client.
        text: What the model reads first.
        files: What the model reads after the text.
    """

    data: T
    text: str
    files: tuple[File, ...] = ()


@dataclass(slots=True, frozen=True, kw_only=True)
class ToolSpec:
    """A tool described by data, the one form every framework integration serves, made from any tool by `exar.tools.to_spec`.

    It is a `Tool` itself: calling it calls `call`.

    Args:
        name: Name of the tool.
        description: What the tool does, for the model.
        schema: JSON schema of the arguments, an object.
        effect: What calling it changes.
        call: The tool, called with the arguments as keywords, that raises `exar.errors.Retry` for input the model can fix.
    """

    name: str
    description: str
    schema: Mapping[str, JsonEntry]
    effect: Effect
    call: Callable[..., Awaitable[object]]

    async def __call__(self, **arguments: object) -> object:
        """Calls the tool with the arguments as keywords."""
        return await self.call(**arguments)


class Redact(Protocol):
    """Rewrites a span record before it joins a trace, such as to drop or mask message content."""

    def __call__(self, span: Span, /) -> Span: ...


class Measure(Protocol):
    """Similarity of a text to a query from 0 to 1, such as `exar.memory.word_coverage` or a pair measure of cbrkit.

    The detailed similarities of cbrkit convert with `float`.
    """

    def __call__(self, text: str, query: str, /) -> SupportsFloat: ...


@dataclass(slots=True, frozen=True, kw_only=True)
class RunConfig:
    """How a host runs agents: what it allows, who approves, and the bounds of a run.

    Args:
        policy: Checks the invocations of agents and, through framework adapters, the tool calls,
            required so that a host never runs without one, `exar.policy.allow_all` allows everything.
        approve: Answers the actions the policy asks about, which are refused without it.
        max_depth: Deepest nesting of agent invocations, 1 for the agents the root agent invokes.
        max_cost: Total `Usage.cost` of the model calls of the run, as `exar.agents.spend` counts them,
            beyond which no further agent is invoked.
            It counts only the calls pydantic-ai or the span prices, so it never refuses a model without a price,
            such as a self-hosted one, which `max_depth` and the limits of the framework bound instead.
        redact: Rewrites every span record before it joins a trace of the run, see `exar.otel`.
    """

    policy: Policy
    approve: Approve | None = None
    max_depth: int = 5
    max_cost: Decimal | None = None
    redact: Redact | None = None


class Solution(Protocol):
    """A reusable solution that refers to agents and tools by name, which adaptations substitute."""

    @property
    def references(self) -> Collection[str]:
        """Names of the agents and tools it refers to."""
        ...

    def rename(self, names: Mapping[str, str], /) -> Self:
        """The solution with the references renamed by their old names."""
        ...


class Adaptation[I, S: Solution](Protocol):
    """Adapts the solution of a past run to a new task of type `I`, such as `exar.experience.Substitute` or a cbrkit adaptation in an `exar.cbrkit.Adapt`.

    It returns a solution of the type `S` it was given, so an adaptation by a remote service rebuilds it, such as by `type(solution)`.
    """

    async def __call__(self, solution: S, past: I, task: I, /) -> S:
        """The solution of the run of the past task adapted to the new task."""
        ...


class Hints[I, O](Protocol):
    """Renders retrieved runs for a new task as text for a language model, empty without anything to say.

    The full traces never go into the prompt, only what a hint renders from them,
    such as the outputs as few-shot examples (`exar.experience.Examples`) or the trajectories (`exar.experience.Trajectories`).
    """

    async def __call__(
        self, runs: Sequence[Assessment[I, O | Failed]], task: I, /
    ) -> str:
        """The hints of the runs for the task."""
        ...


class AssetRole(StrEnum):
    """What an extracted image is for, mapped by each backend from its own labels."""

    DECORATIVE = "decorative"
    """Icons, logos, signatures, stamps, and page chrome, rarely worth describing."""

    INFORMATIVE = "informative"
    """Charts, diagrams, photographs, screenshots, and maps, usually worth describing."""

    UNKNOWN = "unknown"
    """The backend has no signal for the image."""


@dataclass(slots=True, frozen=True, kw_only=True)
class BBox:
    """Bounding box of an image on its page, normalized to `[0, 1]` from the top left corner."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float


@dataclass(slots=True, frozen=True, kw_only=True)
class Asset:
    """An image extracted from a source file.

    Args:
        data: The encoded image.
        role: What the image is for, if the backend knows.
        bbox: Where it lies on its page, if the backend knows.
        page: The 1-based page it lies on, if the backend knows.
        caption: Its caption in the source, or a description added later.
    """

    data: bytes
    role: AssetRole = AssetRole.UNKNOWN
    bbox: BBox | None = None
    page: int | None = None
    caption: str | None = None


@dataclass(slots=True, frozen=True, kw_only=True)
class Parsed:
    """The Markdown of a source file and the images it references.

    Args:
        markdown: The content of the source as Markdown.
        assets: The extracted images by the relative path the Markdown references them with.
        encoding: The encoding the source was decoded from, if it was not UTF-8.
    """

    markdown: str
    assets: Mapping[str, Asset] = field(default_factory=dict)
    encoding: str | None = None


@dataclass(slots=True, frozen=True, kw_only=True)
class Chunk:
    """A passage of a document, its text the span of the document between a prefix and a suffix.

    The prefix and the suffix are context the chunker adds, so the text is `prefix + document[start:end] + suffix`.

    Args:
        text: The passage.
        start: Offset of its first character in the document.
        end: Offset after its last character in the document.
        tokens: Its length in tokens of the chunker.
        start_line: The 1-based line of the document its first character lies on.
        end_line: The 1-based line of the document its last character lies on.
        hierarchy: The titles of the parts of the document it lies in, outermost first, such as the headings of its sections,
            where the chunker knows them.
        prefix: What its text starts with before its span, such as the headings above it or the header of its table.
        suffix: What its text ends with after its span, such as the start of the next chunk as overlap.
    """

    text: str
    start: int
    end: int
    tokens: int
    start_line: int = 0
    end_line: int = 0
    hierarchy: tuple[str, ...] = ()
    prefix: str = ""
    suffix: str = ""


class Parser(Protocol):
    """Parses a source file into Markdown, such as synchronously in an executor of `exar.ingest.host.Offloaded`.

    Raises:
        ValueError: If the file cannot be parsed.
    """

    async def __call__(self, source: Path, /) -> Parsed: ...


class SyncParser(Protocol):
    """A `Parser` that parses synchronously, which synchronous wrappers such as `exar.ingest.parsers.WithMacros` hold and `exar.ingest.host.Offloaded` runs in an executor."""

    def __call__(self, source: Path, /) -> Parsed: ...


class Chunker(Protocol):
    """Splits a document into chunks in order of their position, such as a language model."""

    async def __call__(self, text: str, /) -> Sequence[Chunk]: ...


class SyncChunker(Protocol):
    """A `Chunker` that chunks synchronously, such as those of `exar.ingest`, which `exar.ingest.host.Offloaded` runs in an executor."""

    def __call__(self, text: str, /) -> Sequence[Chunk]: ...


@runtime_checkable
class Preparable(Protocol):
    """A component that loads ahead of its first call every model that call would download, so a host can fetch them and then run offline.

    Optional, see `exar.ingest.host.prepare`.
    """

    async def prepare(self) -> None:
        """Loads every model the first call would download."""
        ...


@runtime_checkable
class SyncPreparable(Protocol):
    """A `Preparable` that prepares synchronously, such as the components of `exar.ingest` that `exar.ingest.host.Offloaded` runs in an executor."""

    def prepare(self) -> None:
        """Loads every model the first call would download."""
        ...
