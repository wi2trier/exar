"""Experience of past runs as cases (Meta-CBR): retrieve, reuse, revise, and retain the runs of any agent.

The protocol `exar.typing.Experience` retrieves, retains, and forgets assessed runs (`exar.typing.Assessment`),
the full `exar.typing.Trace` with its verdict and evaluations, whose output is `exar.typing.Failed` for a run that raised.
`CbrCycle` runs the cycle declaratively over any experience:
it retrieves runs as hints, reuses them in an agent, revises the run by an assessing agent, and retains it.
What a run reuses is domain dependent:

- `Examples`: The outputs as few-shot examples for language model agents.
- `Trajectories`: The trajectories (`Trajectory`), which agents and tools in what order succeeded or failed.
- `Files`: The files the runs changed in their workspace (`FileChanges`), such as their scripts,
  which `exar.pydantic_ai.workspace.RecordWorkspace` records.
- `ProcessReuse`: The processes as executable plans (`Process`), run as `exar.bpmn.BpmnProcess`,
  retrieved by their tasks, or by their tasks and processes together with `by_process`.

`recall` retrieves the runs of the most similar tasks and renders them as hints, as `CbrCycle`, `exar.pydantic_ai.experience.ExperienceNote`, and `exar.pydantic_ai.experience.ExperienceTool` do.

An `exar.typing.Adaptation` fits trajectories and processes to the new task:
`Substitute` replaces agents and tools the deployment lacks by the most similar available ones, deterministically,
and a `cbrkit.adapt.llm.Rewrite` with the instructions `REWRITE` in an `exar.cbrkit.Adapt` lets a language model adapt them.
`exar.pydantic_ai.experience.ExperienceNote` and `ExperienceTool` give the hints to pydantic-ai agents natively.

With the `cbrkit` extra, `StorageExperience` is a thin adapter over a `cbrkit.system.System` whose cases are the runs:
a case is a split `cbrkit.typing.Case` whose problem is the task of a run and whose solution is the `exar.typing.Assessment`,
retrieved by the retriever of the system, a measure over tasks by default, failed runs as negative cases that rank lower,
retained by its `cbrkit.retain.Retainer`, and maintained by its `cbrkit.maintain.Maintainer`,
both partitioned `by_verdict` so a failed run never replaces or removes a passed one of the same task.
A system whose retriever searches the storage itself reads only the cases of its hits.
Tasks and outputs have to be JSON through pydantic to persist the cases, such as in a `cbrkit.io.TypedStorage`.
`CbrCycle` maintains the experience after every n-th retained run if asked to (`maintain_every`), never by default.
`Process` and `ProcessReuse` need the `bpmn` extra, since processes are cbrkit graphs that run as pydantic-graph graphs.
Privacy stays upstream, traces are redacted when they are captured (`exar.typing.RunConfig.redact`),
and `StorageExperience.forget` and `StorageExperience.maintain` delete and maintain cases.

Modules:
- `_solutions`: `Trajectory`, `Step`, `FileChanges`, `ChangedFile`, and `CHANGES`.
- `_adapt`: `Substitute` and `REWRITE`.
- `_reuse`: `Examples`, `Trajectories`, `Files`, `CbrCycle` and its family `CYCLES`, and `recall`.
- `_cases`: `StorageExperience` and `by_verdict`, needs the `cbrkit` extra.
- `_process`: `Process`, `ProcessReuse`, `by_process`, and `Described`, needs the `bpmn` extra.
"""

from typing import TYPE_CHECKING

from .._lazy import EXTRAS
from ._adapt import REWRITE, Substitute
from ._reuse import CYCLES, HINTS, CbrCycle, Examples, Files, Trajectories, recall
from ._solutions import CHANGES, ChangedFile, FileChanges, Step, Trajectory

if TYPE_CHECKING:
    from ._cases import StorageExperience, by_verdict
    from ._process import Described, Process, ProcessReuse, by_process

__all__ = [
    "CHANGES",
    "CYCLES",
    "HINTS",
    "REWRITE",
    "CbrCycle",
    "ChangedFile",
    "Described",
    "Examples",
    "FileChanges",
    "Files",
    "Process",
    "ProcessReuse",
    "Step",
    "StorageExperience",
    "Substitute",
    "Trajectories",
    "Trajectory",
    "by_process",
    "by_verdict",
    "recall",
]

if not TYPE_CHECKING:
    __getattr__ = EXTRAS.lazy(
        __name__,
        {
            "StorageExperience": "._cases",
            "by_verdict": "._cases",
            "Described": "._process",
            "Process": "._process",
            "ProcessReuse": "._process",
            "by_process": "._process",
        },
    )
