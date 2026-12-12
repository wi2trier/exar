"""Reusing retrieved runs: hints for language model agents and the CBR cycle over runs, see `ProcessReuse` for processes."""

from collections.abc import Callable, Iterator, Sequence
from copy import replace
from dataclasses import dataclass, field
from itertools import count
from typing import Annotated, Any, ClassVar, override

from pydantic import Field

from .._shared.aio import gather
from ..agents import Invocation, Workflow, call, invocation
from ..errors import Refused
from ..helpers import get_name
from ..schema import (
    Bound,
    Derived,
    Family,
    Open,
    PythonOnly,
    Ref,
    resolve,
    serializable,
)
from ..text import render_example, tagged
from ..typing import (
    Adaptation,
    Assessment,
    Effect,
    Experience,
    Failed,
    Hints,
    Maintainable,
    Trace,
    Verdict,
)
from ..workflows import Named
from ._solutions import FileChanges, Trajectory

__all__ = [
    "CYCLES",
    "HINTS",
    "CbrCycle",
    "Examples",
    "Files",
    "Trajectories",
    "recall",
]


async def recall[I, O](
    experience: Experience[Any, I, O], hints: Hints[I, O], task: I, /, *, limit: int = 3
) -> str:
    """The hints of the runs of the tasks most similar to a task, empty without anything to say.

    Examples:
        >>> import asyncio
        >>> from cbrkit.indexable import InMemory
        >>> from cbrkit.sim.strings import WordCoverage
        >>> from exar.agents import run_sync
        >>> from exar.experience import StorageExperience
        >>> from exar.policy import allow_all
        >>> from exar.typing import Assessment, RunConfig, Verdict
        >>> cases = StorageExperience[int, str, str].of(InMemory(key_type=int), WordCoverage())
        >>> async def solve(task: str) -> str:
        ...     return "4"
        >>> trace = run_sync(solve, "2 + 2", RunConfig(policy=allow_all))
        >>> _ = asyncio.run(cases.retain([Assessment(trace=trace, verdict=Verdict(score=1.0, passed=True))]))
        >>> print(asyncio.run(recall(cases, Examples(), "2 + 3")).splitlines()[0])
        Past runs of similar tasks that passed, follow their approach:
    """
    hits = await experience.retrieve(task, limit=limit)

    return await hints([hit.value for hit in hits], task)


def _sections(
    runs: Sequence[Assessment[Any, Any]], rendered: Sequence[str], what: str
) -> str:
    """Rendered runs under a heading for those that passed and one for the failed ones."""
    titles = {
        True: f"Past runs of similar tasks that passed, follow their {what}:",
        False: "Past runs of similar tasks that failed, avoid their mistakes:",
    }
    sections = {passed: [title] for passed, title in titles.items()}

    for run, text in zip(runs, rendered, strict=True):
        sections[run.verdict.passed].append(text)

    return "\n\n".join(
        "\n\n".join(texts) for texts in sections.values() if len(texts) > 1
    )


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Examples:
    """Renders the tasks and outputs of retrieved runs as few-shot examples with their verdicts.

    Examples:
        >>> import asyncio
        >>> from exar.agents import run_sync
        >>> from exar.policy import allow_all
        >>> from exar.typing import Assessment, RunConfig, Verdict
        >>> async def solve(task: str) -> str:
        ...     return "5"
        >>> trace = run_sync(solve, "2 + 2", RunConfig(policy=allow_all))
        >>> failed = Assessment(trace=trace, verdict=Verdict(score=0.0, passed=False, reason="Wrong sum"))
        >>> print(asyncio.run(Examples()([failed], "2 + 3")))
        Past runs of similar tasks that failed, avoid their mistakes:
        <BLANKLINE>
        <example>
        <task>
        2 + 2
        </task>
        <output>
        5
        </output>
        <verdict score="0" passed="false">
        Wrong sum
        </verdict>
        </example>
    """

    async def __call__(
        self, runs: Sequence[Assessment[Any, Any]], task: object, /
    ) -> str:
        return _sections(
            runs,
            [render_example(r.trace.task, r.trace.output, r.verdict) for r in runs],
            "approach",
        )


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Trajectories:
    """Renders the trajectories of retrieved runs: which agents and tools in what order succeeded or failed.

    The trajectories of passed runs are adapted to the new task first.

    Args:
        adaptation: Adapts a trajectory, such as `Substitute` or a cbrkit adaptation in an `exar.cbrkit.Adapt`.

    Examples:
        >>> import asyncio
        >>> from exar.agents import call, run_sync
        >>> from exar.policy import allow_all
        >>> from exar.typing import Assessment, RunConfig, Verdict
        >>> async def upper(text: str) -> str:
        ...     return text.upper()
        >>> async def lead(task: str) -> str:
        ...     return await call(upper, task, name="writer")
        >>> passed = Assessment(trace=run_sync(lead, "hi", RunConfig(policy=allow_all)), verdict=Verdict(score=1.0, passed=True))
        >>> print(asyncio.run(Trajectories()([passed], "hello")))
        Past runs of similar tasks that passed, follow their trajectories:
        <BLANKLINE>
        <run>
        <task>
        hi
        </task>
        <trajectory>
        1. agent writer
        </trajectory>
        </run>
    """

    adaptation: PythonOnly[Adaptation[Any, Trajectory] | None] = None

    async def __call__(
        self, runs: Sequence[Assessment[Any, Any]], task: object, /
    ) -> str:
        async def adapt(run: Assessment[Any, Any]) -> Trajectory:
            trajectory = Trajectory.of(run.trace)

            if run.verdict.passed and self.adaptation is not None:
                return await self.adaptation(trajectory, run.trace.task, task)

            return trajectory

        trajectories = await gather(adapt, runs)
        rendered = [
            "\n".join(
                (
                    "<run>",
                    tagged("task", run.trace.task),
                    tagged("trajectory", trajectory.render()),
                    "</run>",
                )
            )
            for run, trajectory in zip(runs, trajectories, strict=True)
        ]

        return _sections(runs, rendered, "trajectories")


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Files:
    """Renders the files that retrieved runs changed in their workspace, such as the scripts they wrote and ran.

    The files are those `exar.pydantic_ai.RecordWorkspace` recorded (`FileChanges`),
    so a passed run offers its scripts for reuse and a failed one shows what to avoid.
    """

    async def __call__(
        self, runs: Sequence[Assessment[Any, Any]], task: object, /
    ) -> str:
        def render(run: Assessment[Any, Any]) -> str:
            changes = FileChanges.of(run.trace)
            files = () if changes is None or not changes.files else (changes.render(),)

            return "\n".join(
                ("<run>", tagged("task", run.trace.task), *files, "</run>")
            )

        return _sections(runs, [render(run) for run in runs], "files")


HINTS = Family("hints", (Examples, Trajectories, Files))
"""The hints of a spec, which `CbrCycle` renders the retrieved runs with."""


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class CbrCycle[I, O](Workflow[I, O]):
    """The case-based reasoning cycle over the runs of an agent (Meta-CBR), declarative and serializable.

    Retrieve: the runs of the most similar tasks are retrieved from the experience and rendered as hints.
    Reuse: the reuse agent solves the task with the hints, which `augment` adds to the task.
    Revise: the revise agent assesses the trace of the run, such as `exar.eval.Evaluate`.
    Retain: the assessed run is retained in the experience, as a negative case if it failed.
    A run whose reuse agent raised is retained as a negative case too, with the output `exar.typing.Failed` and without being revised,
    and the error then propagates.
    Maintenance of the experience, such as merging duplicate runs, is explicit and off by default:
    with `maintain_every` the cycle maintains it after every n-th retained run, which needs an `exar.typing.Maintainable` experience.
    Agents of frameworks may take the hints natively instead,
    such as by the capability `exar.pydantic_ai.ExperienceNote`, so `augment` is left out.
    With a `ProcessReuse` as reuse agent, it reuses processes: retrieve, adapt, validate, run, revise, and retain.
    It writes the experience, so its effect is `"write"`, while the agents it invokes are checked on their own.
    The experience and the agents are objects of Python code, which a spec names.

    Args:
        experience: The experience, such as an `exar.experience.StorageExperience`.
        reuse: The agent that solves the task,
        revise: The agent that assesses the trace of the run,
        hints: Renders the retrieved runs, any `exar.typing.Hints` in Python code.
        augment: Adds the hints to the task, such as `lambda task, hints: f"{hints} {task}"` for text tasks, nothing is retrieved without it.
        limit: Most retrieved runs.
        maintain_every: Maintains the experience after every n-th retained run, never if None.
        retained: Counts the runs it retained from 1, a collaborator that cycles made from one another by `dataclasses.replace` share.

    Examples:
        >>> from cbrkit.indexable import InMemory
        >>> from cbrkit.sim.strings import WordCoverage
        >>> from exar.agents import run_sync
        >>> from exar.policy import allow_all
        >>> from exar.experience import StorageExperience
        >>> from exar.typing import Assessment, RunConfig, Verdict
        >>> async def solve(task: str) -> str:
        ...     return "4"
        >>> async def check(trace):
        ...     return Assessment(trace=trace, verdict=Verdict(score=1.0, passed=trace.output == "4"))
        >>> cases = StorageExperience[int, str, str].of(InMemory(key_type=int), WordCoverage())
        >>> cycle = CbrCycle[str, str](
        ...     experience=cases, reuse=solve, revise=check,
        ...     augment=lambda task, hints: f"{hints} {task}"
        ... )
        >>> from exar.otel import agents
        >>> first, second = (run_sync(cycle, "Add 2 and 2", RunConfig(policy=allow_all)) for _ in range(2))
        >>> first.output, agents(second.root)
        ('4', ('CbrCycle', 'solve', 'check'))
    """

    effect: ClassVar[Effect] = "write"
    experience: Annotated[Bound[Experience[Any, I, O]], Ref("experiences")]
    reuse: Named[I, O]
    revise: Named[Trace[I, O], Assessment[I, O]]
    hints: Annotated[Hints[I, O], Open(HINTS)] = field(default_factory=Examples)
    augment: PythonOnly[Callable[[I, str], I] | None] = None
    limit: int = 3
    maintain_every: Annotated[int, Field(ge=1)] | None = None
    retained: Derived[Iterator[int]] = field(
        default_factory=lambda: count(1), repr=False, compare=False
    )

    def __post_init__(self) -> None:
        experience = resolve(self.experience)

        if self.maintain_every is not None and not isinstance(experience, Maintainable):
            raise ValueError(
                f"{get_name(experience)} cannot be maintained, but maintain_every is set"
            )

    async def _retain(self, assessment: Assessment[I, O | Failed], /) -> None:
        experience = resolve(self.experience)
        await experience.retain([assessment])

        if (
            self.maintain_every is not None
            and isinstance(experience, Maintainable)
            and not next(self.retained) % self.maintain_every
        ):
            await experience.maintain()

    @override
    async def __call__(self, task: I, /) -> O:
        content = task

        if self.augment is not None and (
            text := await recall(
                resolve(self.experience), self.hints, task, limit=self.limit
            )
        ):
            content = self.augment(task, text)

        reuse = resolve(self.reuse)
        reused: Invocation[I, O] | None = None

        try:
            async with invocation(reuse, content, record=True) as reused:
                reused.output = await reuse(content)
        except Refused:
            raise
        except Exception:
            # A failed run is retained as a negative case, with the output `Failed`.
            if reused is not None and (failed := reused.failed) is not None:
                await self._retain(
                    Assessment(
                        trace=replace(failed, task=task),
                        verdict=Verdict(score=0.0, passed=False),
                    )
                )

            raise

        trace = replace(reused.trace, task=task)
        await self._retain(await call(self.revise, trace))

        return trace.output


CYCLES = Family("workflow", (CbrCycle,))
"""The workflows of experience, which a spec offers with `exar.workflows.WORKFLOWS`."""
