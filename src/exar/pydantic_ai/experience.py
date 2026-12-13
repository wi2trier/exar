"""Experience of past runs for pydantic-ai agents, injected natively by a capability.

`ExperienceNote` reports the hints of past runs of similar tasks once per run, `ExperienceTool` lets the model retrieve them on demand.

Prompts render as text wherever exar renders a task, see `.content`.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, override

from opentelemetry.util.genai.types import TextPart
from pydantic import JsonValue
from pydantic_ai import FunctionToolset, RunContext, UserContent
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import post_compaction_window
from pydantic_ai.models import ModelRequestContext

from exar._tooling import effect
from exar.experience import Examples, recall
from exar.text import genai_parts
from exar.typing import Experience, Hints

from .notes import Read, enqueue_reads
from .state import PerRun
from .tools import toolset

__all__ = ["ExperienceNote", "ExperienceTool", "prompt_text"]

_TOOL = "retrieve_experience"


def prompt_text(prompt: str | Sequence[UserContent], /) -> str | None:
    """The text of a prompt, its text parts joined by blank lines, None without any.

    Examples:
        >>> from pydantic_ai import ImageUrl
        >>> prompt_text("Describe it")
        'Describe it'
        >>> prompt_text(["Describe", ImageUrl("https://example.com/cat.png"), "the cat"])
        'Describe\\n\\nthe cat'
        >>> prompt_text([ImageUrl("https://example.com/cat.png")]) is None
        True
    """
    texts = [
        part.content for part in genai_parts(prompt) or () if isinstance(part, TextPart)
    ]

    return "\n\n".join(texts) if texts else None


@dataclass(kw_only=True)
class _Recall[I, O]:
    """What both capabilities retrieve the hints of past runs by."""

    experience: Experience[Any, I, O]
    task: Callable[[str | Sequence[UserContent]], I | None]
    hints: Hints[I, O] = field(default_factory=Examples)
    limit: int = 3

    async def recall(self, prompt: str | Sequence[UserContent]) -> str:
        """The hints of the runs most similar to the task of a prompt, empty without a task or without hints."""
        task = self.task(prompt)

        if task is None:
            return ""

        return await recall(self.experience, self.hints, task, limit=self.limit)


@dataclass(kw_only=True)
class ExperienceNote[D, I, O](PerRun[D, tuple[Read, ...]], _Recall[I, O]):
    """Gives a pydantic-ai agent the hints of past runs of similar tasks as a note of the run, see `exar.experience`.

    `task` projects a prompt onto a task of the experience, such as the text of a multimodal prompt (`prompt_text`).
    The runs most similar to the task of the prompt of a run are retrieved once when it starts
    and their hints are reported as a call of `retrieve_experience` with its result, like an `exar.pydantic_ai.notes.ToolNote`,
    nothing for prompts without a task or without hints.
    They are data written by past runs rather than instructions with the authority of the operator,
    and a later prompt appends its own hints instead of rewriting the cached prefix.
    The full traces never reach the model, only what `hints` renders, such as `exar.experience.Trajectories`.
    Revising and retaining the runs is up to the host, such as an `exar.experience.CbrCycle` around the wrapped agent.

    Args:
        experience: The experience of runs of tasks.
        task: Projects a prompt onto a task of the experience, None to skip retrieval.
        hints: Renders the retrieved runs.
        limit: Most retrieved runs.
        metadata: Metadata of the reported messages, such as a key a transcript hides them by.

    Examples:
        >>> import asyncio
        >>> from cbrkit.indexable import InMemory
        >>> from cbrkit.sim.strings import WordCoverage
        >>> from pydantic_ai import Agent, ImageUrl
        >>> from pydantic_ai.models.test import TestModel
        >>> from exar.agents import run_sync
        >>> from exar.typing import RunConfig
        >>> from exar.policy import allow_all
        >>> from exar.experience import StorageExperience
        >>> from exar.typing import Assessment, Verdict
        >>> from exar.pydantic_ai.notes import latest_read
        >>> cases = StorageExperience[int, str, str].of(InMemory(key_type=int), WordCoverage())
        >>> async def solve(task: str) -> str:
        ...     return "4"
        >>> trace = run_sync(solve, "Add 2 and 2", RunConfig(policy=allow_all))
        >>> _ = asyncio.run(cases.retain([Assessment(trace=trace, verdict=Verdict(score=1, passed=True))]))
        >>> agent = Agent(TestModel(), capabilities=[ExperienceNote(experience=cases, task=prompt_text)])
        >>> result = asyncio.run(agent.run(["Add 2 and 3", ImageUrl("https://example.com/sum.png")]))
        >>> print(latest_read(result.all_messages(), "retrieve_experience"))
        Past runs of similar tasks that passed, follow their approach:
        ...
    """

    metadata: Mapping[str, JsonValue] | None = None

    @override
    async def begin(self, ctx: RunContext[D]) -> tuple[Read, ...]:
        """Retrieves the hints for the prompt of the run."""
        if ctx.prompt is None or not (hints := await self.recall(ctx.prompt)):
            return ()

        return (Read(tool=_TOOL, content=hints),)

    @override
    async def before_model_request(
        self, ctx: RunContext[D], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        """Reports the hints of the run unless its compaction window shows them already."""
        if self.state:
            enqueue_reads(
                ctx, post_compaction_window(ctx.messages), self.state, self.metadata
            )

        return request_context


@dataclass(kw_only=True)
class ExperienceTool[D, I, O](AbstractCapability[D], _Recall[I, O]):
    """Lets a pydantic-ai agent retrieve the hints of past runs of similar tasks with a tool, see `ExperienceNote` for reporting them.

    The model retrieves them on demand with the tool `retrieve_experience` for a task it describes as text,
    which `task` projects onto a task of the experience.

    Args:
        experience: The experience of runs of tasks.
        task: Projects the text task of the tool onto a task of the experience, None to skip retrieval.
        hints: Renders the retrieved runs.
        limit: Most retrieved runs.
    """

    @override
    def get_toolset(self) -> FunctionToolset[D] | None:
        """The tool `retrieve_experience`."""

        @effect("read")
        async def retrieve_experience(task: str) -> str:
            """Retrieves how past runs of tasks similar to a task went, to follow what worked and avoid what failed.

            Args:
                task: The task to retrieve similar past runs of.
            """
            return await self.recall(task) or "No similar past runs."

        return toolset([retrieve_experience])
