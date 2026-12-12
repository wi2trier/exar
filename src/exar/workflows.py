"""Workflow recipes as agents that hold other agents, so they nest and mix with agents of any framework.

The names follow the patterns of Anthropic's "Building effective agents":
prompt chaining (`Chain`), routing (`Route`), parallelization (`Parallel`),
evaluator-optimizer (`EvaluateOptimize`), and the augmented language model (`Rag`).
The case-based reasoning cycle over runs, `exar.experience.CbrCycle`, `exar.experience.ProcessReuse`,
and `exar.bpmn.BpmnProcess` are workflows as well.
The orchestrator-workers pattern is a language model agent that delegates to subagents,
configured natively in its framework, such as with the `SubAgents` of pydantic-ai-harness.
Every workflow derives from `exar.agents.Workflow`, invokes its agents with `exar.agents.call`, so each invocation is checked and traced,
and is traced as an `invoke_workflow` span itself.
The effect of a workflow is what it changes itself, while each agent it invokes is checked on its own:
`"read"` for a workflow that only invokes agents, `"write"` for one that retains experience, such as `CbrCycle`.

A workflow holds its agents directly or bound to their registry keys.
Its dataclass is serializable data as well, which names the agents (`exar.schema.Ref`),
so a spec (`exar.spec`) declares a workflow over agents that validation resolves by name from its context.
`Bpmn` runs a BPMN process read from a file as a workflow,
and `WORKFLOWS` is the family of the workflows of this module, which a spec offers with `exar.experience.CYCLES`.

Examples:
    >>> from exar.agents import run_sync
    >>> from exar.policy import allow_all
    >>> from exar.typing import RunConfig
    >>> async def add(x: int) -> int:
    ...     return x + 1
    >>> async def double(x: int) -> int:
    ...     return 2 * x
    >>> run_sync(Chain(agents=[add, double]), 1, RunConfig(policy=allow_all)).output
    4
    >>> from pydantic import TypeAdapter
    >>> chain = TypeAdapter(Chain).validate_python({"agents": ["add", "double"]}, context={"agents": {"add": add, "double": double}})
    >>> run_sync(chain, 1, RunConfig(policy=allow_all)).output
    4
"""

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, TypedDict, override

import anyio.to_thread

from ._lazy import EXTRAS
from ._shared.aio import gather
from .agents import Workflow, call
from .errors import ProcessError, UnknownName
from .schema import Bound, Derived, Family, PythonOnly, Ref, serializable
from .typing import Agent, Verdict

__all__ = [
    "WORKFLOWS",
    "Bpmn",
    "Chain",
    "EvaluateOptimize",
    "Named",
    "Parallel",
    "Rag",
    "Route",
]

type Named[I, O] = Annotated[Bound[Agent[I, O]], Ref("agents")]
"""An agent of Python code, which serialized forms name."""


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Chain[I, O](Workflow[I, O]):
    """Prompt chaining: runs agents in sequence, each on the output of the one before.

    The types of the agents in between are not checked, only the task of the first and the output of the last.

    Args:
        agents: The agents in order.
    """

    agents: Sequence[Named[Any, Any]]

    @override
    async def __call__(self, task: I, /) -> O:
        output: Any = task

        for agent in self.agents:
            output = await call(agent, output)

        return output


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Route[I, O](Workflow[I, O]):
    """Routing: a classifier agent picks the label of the agent that handles the task.

    Args:
        classifier: The agent that returns a label for the task.
        routes: The handling agents by label.
    """

    classifier: Named[I, str]
    routes: Mapping[str, Named[I, O]]

    @override
    async def __call__(self, task: I, /) -> O:
        label = await call(self.classifier, task)

        if (agent := self.routes.get(label)) is None:
            raise ValueError(f"No route for label {label!r}")

        return await call(agent, task)


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Parallel[I, O](Workflow[I, list[O]]):
    """Parallelization: runs agents concurrently on the task, by sections or for votes.

    Chain it with an agent that merges the list of outputs.

    Args:
        agents: The agents to run.
    """

    agents: Sequence[Named[I, O]]

    @override
    async def __call__(self, task: I, /) -> list[O]:
        # The first failure cancels the siblings and surfaces as itself.
        return await gather(lambda agent: call(agent, task), self.agents)


@dataclass(slots=True, frozen=True, kw_only=True)
class Attempt[I, O]:
    """An output for a task, with its verdict once evaluated.

    Args:
        task: The task.
        output: Output of the generator.
        verdict: Assessment of the output by the evaluator.
    """

    task: I
    output: O
    verdict: Verdict | None = None


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class EvaluateOptimize[I, O](Workflow[I, O]):
    """Evaluator-optimizer: a generator revises its output until an evaluator passes it.

    The generator gets the task first and the evaluated `Attempt` afterwards,
    the evaluator gets the `Attempt` without verdict and returns an `exar.typing.Verdict`.

    Args:
        generator: The generating agent.
        evaluator: The evaluating agent.
        max_rounds: Most generations, after which the best scored output is returned.
    """

    generator: Named[I | Attempt[I, O], O]
    evaluator: Named[Attempt[I, O], Verdict]
    max_rounds: int = 3

    def __post_init__(self) -> None:
        if self.max_rounds < 1:
            raise ValueError(f"max_rounds must be at least 1, got {self.max_rounds}")

    @override
    async def __call__(self, task: I, /) -> O:
        generator, evaluator = self.generator, self.evaluator
        attempts: list[Attempt[I, O]] = []
        draft: I | Attempt[I, O] = task

        for _ in range(self.max_rounds):
            output = await call(generator, draft)
            verdict = await call(evaluator, Attempt(task=task, output=output))
            draft = Attempt(task=task, output=output, verdict=verdict)
            attempts.append(draft)

            if verdict.passed:
                break

        best = max(
            attempts,
            key=lambda attempt: attempt.verdict.score if attempt.verdict else 0.0,
        )

        return best.output


class Grounded[Q, C](TypedDict):
    """The task of the generator of `Rag`: the query and the context retrieved for it."""

    query: Q
    context: C


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Rag[Q, C, O](Workflow[Q, O]):
    """Retrieval-augmented generation: grounds a generator in what a retriever finds.

    Args:
        retrieve: The agent that retrieves context for the query.
        generate: The agent that answers the `Grounded` query.
    """

    retrieve: Named[Q, C]
    generate: Named[Grounded[Q, C], O]

    @override
    async def __call__(self, task: Q, /) -> O:
        context = await call(self.retrieve, task)

        return await call(self.generate, {"query": task, "context": context})


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Bpmn(Workflow[Any, Any]):
    """A BPMN process read from a file, see `exar.bpmn.BpmnProcess`, whose defaults apply to the fields left out.

    Its tasks invoke the agents and workflows of the spec by name, which validation of the spec fills in,
    and running it needs the `bpmn` extra.
    The spec validates the process without a state type, which only Python code gives,
    so the names of its conditions are checked against the fields of the state when the process runs.
    It reads and compiles the file on every run, which takes about a millisecond, so it holds no state and follows changes of the file.

    Args:
        file: The BPMN file, a relative path resolves against the working directory.
        process: The id of the process of the file to run, which may be left out if it has only one.
        outputs: The fields of the state that plain results update, by the id of the task.
        state: The type of the state, a pydantic model or dataclass, by default the type of the task of a run.
        functions: The functions of conditions besides the default ones of simpleeval.
        agents: The agents its tasks invoke by name, which the spec fills in.
    """

    file: Path
    process: str | None = None
    outputs: Mapping[str, str] = field(default_factory=dict)
    state: PythonOnly[type | None] = None
    functions: PythonOnly[Mapping[str, Callable[..., object]]] = field(
        default_factory=dict
    )
    agents: Derived[Mapping[str, Agent[Any, Any]]] = field(default_factory=dict)

    def check(self, pending: Collection[str] = (), /) -> None:
        """Validates the process of the file over the agents, which a call does for a state type.

        Args:
            pending: Names of agents that are not available yet, such as workflows of a spec that are not built yet.

        Raises:
            exar.errors.UnknownName: If a task calls an agent of `pending`.
            exar.errors.ProcessError: If the process has problems, see `exar.bpmn.validate`.
            exar.errors.MissingExtra: Without the `bpmn` extra.
        """
        with EXTRAS.hint("The processes of a spec", "bpmn"):
            from .bpmn import called_agents, parse_process, validate

        graph = parse_process(self.file.read_bytes())

        if waiting := sorted(
            called_agents(graph, self.process) & set(pending) - self.agents.keys()
        ):
            raise UnknownName(f"Tasks call the agents {', '.join(waiting)}", waiting)

        if problems := validate(
            graph,
            self.agents,
            self.functions,
            state=self.state,
            process=self.process,
            outputs=self.outputs,
        ):
            raise ProcessError(problems)

    def _compile(self, state: type, /) -> Agent[Any, Any]:
        """The process of the file over the agents for a state type, which `__call__` compiles on every call, as that takes about a millisecond and the file may change.

        Raises:
            exar.errors.ProcessError: If an agent of a task is missing or the process has problems, see `exar.bpmn.validate`.
            exar.errors.MissingExtra: Without the `bpmn` extra.
        """
        with EXTRAS.hint("The processes of a spec", "bpmn"):
            from .bpmn import BpmnProcess, parse_process

        return BpmnProcess(
            graph=parse_process(self.file.read_bytes()),
            state=state,
            process=self.process,
            agents=self.agents,
            functions=self.functions,
            outputs=self.outputs,
        )

    @override
    async def __call__(self, task: Any, /) -> Any:
        agent = await anyio.to_thread.run_sync(self._compile, self.state or type(task))

        return await agent(task)


WORKFLOWS = Family("workflow", (Chain, Parallel, Route, EvaluateOptimize, Rag, Bpmn))
"""The workflows of this module, which a spec offers with `exar.experience.CYCLES`."""
