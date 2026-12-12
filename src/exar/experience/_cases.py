"""Assessed runs as cases of a cbrkit system, the experience that retrieves, retains, maintains, and forgets them."""

from collections.abc import Callable, Sequence
from copy import replace
from dataclasses import dataclass
from typing import Self

from cbrkit.maintain import Maintainer
from cbrkit.retain import Retainer
from cbrkit.retrieve import Retriever
from cbrkit.system import Outcome, System
from cbrkit.typing import Batch, Case, CbrFunc, Float, SimFunc, Storage

from ..cbrkit.convert import from_changes, translated
from ..memory import top_hits
from ..typing import Assessment, Edit, Failed, Hit

__all__ = ["StorageExperience", "by_verdict"]

type _Run[I, O] = Assessment[I, O | Failed]
"""A run of experience, whose output is `Failed` if it raised."""

type _Case[I, O] = Case[I, _Run[I, O]]
"""A case of experience, whose problem is the task of a run and whose solution is the run."""


def _run[I, O](case: _Case[I, O]) -> _Run[I, O]:
    if case.solution is None:
        raise ValueError("A case of experience has no run")

    return case.solution


def by_verdict[I, O](case: _Case[I, O]) -> bool:
    """The group of a case of experience, whether its run passed.

    It is the `partition` of a `cbrkit.retain.Retainer` and a `cbrkit.maintain.Maintainer`
    that keeps the runs that passed and those that failed on the same task apart,
    so a failed run never replaces or removes a passed one.
    """
    return _run(case).verdict.passed


def _changes[K, I, O](outcome: Outcome[K, _Case[I, O]]) -> list[Edit[K, _Run[I, O]]]:
    return [] if outcome.changes is None else from_changes(outcome.changes.items, _run)


@dataclass(slots=True, frozen=True, kw_only=True)
class StorageExperience[K, I, O]:
    """Assessed runs as the cases of a `cbrkit.system.System`, the first-party `exar.typing.Experience`.

    A case is a `cbrkit.typing.Case` whose problem is the task of a run and whose solution is the `exar.typing.Assessment`,
    whose output is `exar.typing.Failed` if the run failed with an error.
    The system retrieves the runs of the most similar tasks and retains runs as one mutation of its storage,
    and maintains the cases, so this is a thin adapter that adds what experience needs:
    failed runs are negative cases whose similarity is reduced by `penalty`,
    and passed and failed runs stay apart, which `by_verdict` as the `partition` of the retainer and the maintainer does.
    Describe tasks for the measure with `cbrkit.sim.Transpose`, such as the draft of a state.
    A system that searches its storage itself, such as with a `cbrkit.indexable.PgvectorRetriever`,
    reads only the cases of its hits.

    Args:
        system: The system of the cases, built by `of` for a measure,
            or from its fields with a `cbrkit.retain.Retainer` and a `cbrkit.maintain.Maintainer` partitioned `by_verdict`.
        penalty: Factor of the similarity of failed runs.

    Examples:
        >>> import asyncio
        >>> from cbrkit.indexable import InMemory
        >>> from cbrkit.sim.strings import WordCoverage
        >>> from exar.agents import run_sync
        >>> from exar.typing import Assessment, RunConfig, Verdict
        >>> from exar.policy import allow_all
        >>> cases = StorageExperience[int, str, str].of(InMemory(key_type=int), WordCoverage())
        >>> async def answer(task: str) -> str:
        ...     return "4" if task.endswith("2") else "6"
        >>> for task, output in [("Add 2 and 2", "4"), ("Add 2 and 3", "6")]:
        ...     trace = run_sync(answer, task, RunConfig(policy=allow_all))
        ...     verdict = Verdict(score=float(output == "4"), passed=output == "4")
        ...     changes = asyncio.run(cases.retain([Assessment(trace=trace, verdict=verdict)]))
        >>> [(change.op, change.key, change.rule) for change in changes]
        [('add', 1, 'solution')]
        >>> [(hit.value.trace.output, hit.score) for hit in asyncio.run(cases.retrieve("Add 2 and 3"))]
        [('4', 0.75), ('6', 0.5)]
    """

    system: System[K, _Case[I, O]]
    penalty: float = 0.5

    @classmethod
    def of[S: Float](
        cls,
        storage: Storage[K, _Case[I, O]],
        measure: SimFunc[I, float],
        /,
        *,
        retriever: CbrFunc[K, _Case[I, O], S] | None = None,
        retainer: Retainer[K, _Case[I, O]] | None = None,
        maintainer: Maintainer[K, _Case[I, O]] | None = None,
        penalty: float = 0.5,
        searches_storage: bool = False,
    ) -> Self:
        """The experience of the runs in a storage, whose tasks a measure compares.

        Args:
            storage: The cases, such as a `cbrkit.indexable.InMemory` or a `cbrkit.io.TypedStorage` over a `cbrkit.io.FileStorage`.
            measure: Similarity of the task of a case to a new task, any measure of `cbrkit.sim`.
            retriever: A `cbrkit.retrieve.Retriever` over all cases by default.
                Other retrievers, such as a storage retriever of `cbrkit.indexable`, supply a bounded set of candidates.
            retainer: How runs are retained, such as with a `duplicate` threshold and a `merge`,
                one that adds every run if None, partitioned `by_verdict` unless it has a partition.
            maintainer: How `maintain` restores the cases, partitioned `by_verdict` unless it has a partition, none if None.
            penalty: Factor of the similarity of failed runs.
            searches_storage: Whether a retriever that wraps a storage retriever, such as a `cbrkit.retrieve.Fuse` of them,
                searches the storage itself, see `cbrkit.system.System`.
        """
        retainer = retainer or Retainer[K, _Case[I, O]]()

        return cls(
            system=System(
                storage=storage,
                retriever=retriever or Retriever(measure=measure),
                searches_storage=searches_storage,
                retainer=replace(retainer, partition=retainer.partition or by_verdict),
                maintainer=None
                if maintainer is None
                else replace(maintainer, partition=maintainer.partition or by_verdict),
            ),
            penalty=penalty,
        )

    async def retrieve(
        self, task: I, /, *, limit: int = 3, passed: bool = False
    ) -> list[Hit[K, _Run[I, O]]]:
        """The `limit` runs of the tasks most similar to a task, failed ones with their similarity reduced by `penalty`.

        A `Retriever` scores all cases before the verdict filter, penalty and system limit apply.
        For other retrievers the system requests `max_limit` candidates.
        Only the cases the retriever returns can be reranked.

        Raises:
            ValueError: If the limit is negative.
        """
        if limit < 0:
            raise ValueError(f"limit must not be negative, got {limit}")

        if not limit:
            return []

        query: _Case[I, O] = Case(problem=task)
        retriever = self.system.retriever
        maximum = self.system.limits.max_limit

        with translated():
            if isinstance(retriever, Retriever) and not self.system.searches_storage:
                stored = await self.system.storage.get_index()
                [(cases, similarities)] = await replace(retriever, limit=None)(
                    [Batch(stored, query)]
                )
            else:
                outcome = await self.system.retrieve(query, limit=maximum)
                cases = {hit.key: hit.value for hit in outcome.hits}
                similarities = {hit.key: hit.score for hit in outcome.hits}

        runs: dict[K, _Run[I, O]] = {}
        scores: dict[K, float] = {}

        for key, score in similarities.items():
            run = _run(cases[key])

            if passed and not run.verdict.passed:
                continue

            runs[key] = run
            scores[key] = float(score) * (1.0 if run.verdict.passed else self.penalty)

        return top_hits(scores, runs, min(limit, maximum))

    async def retain(
        self, assessments: Sequence[_Run[I, O]], /
    ) -> list[Edit[K, _Run[I, O]]]:
        """Stores assessed runs, as positive cases if they passed and as negative cases otherwise.

        The retainer of the system plans all runs at once, so a run that duplicates an earlier one is merged into it,
        and the changes are one mutation of the storage, so a failure stores none of them.
        The limits of the system bound the number of runs and may enforce a dry run, see `cbrkit.system.System.retain_batches`.

        Returns:
            The applied changes of the cases that store the runs, new or merged into, none without a retainer,
            only the planned ones if the limits enforce a dry run.
        """
        batches = [
            Batch(
                {0: Case(problem=assessment.trace.task, solution=assessment)},
                Case(problem=assessment.trace.task),
            )
            for assessment in assessments
        ]

        with translated():
            return _changes(await self.system.retain_batches(batches))

    async def maintain(self, *, dry_run: bool = False) -> list[Edit[K, _Run[I, O]]]:
        """Restores the cases with the maintainer of the system, such as merging duplicate runs, nothing without one.

        Returns:
            The applied changes, only the planned ones in a dry run.
        """
        with translated():
            return _changes(await self.system.maintain(dry_run=dry_run))

    async def forget(
        self, select: Callable[[_Run[I, O]], bool], /, *, reason: str
    ) -> list[Edit[K, _Run[I, O]]]:
        """Removes the runs a predicate selects, such as the runs of a trace id or of a user.

        Returns:
            The applied changes, only the planned ones if the limits of the system enforce a dry run.

        Examples:
            >>> import asyncio
            >>> from cbrkit.indexable import InMemory
            >>> from cbrkit.sim.strings import WordCoverage
            >>> from exar.agents import run_sync
            >>> from exar.typing import Assessment, RunConfig, Verdict
            >>> from exar.policy import allow_all
            >>> async def upper(text: str) -> str:
            ...     return text.upper()
            >>> trace = run_sync(upper, "hi", RunConfig(policy=allow_all))
            >>> cases = StorageExperience[int, str, str].of(InMemory(key_type=int), WordCoverage())
            >>> _ = asyncio.run(cases.retain([Assessment(trace=trace, verdict=Verdict(score=1, passed=True))]))
            >>> changes = asyncio.run(cases.forget(lambda run: run.trace.id == trace.id, reason="Requested"))
            >>> [(change.op, change.key) for change in changes], dict(asyncio.run(cases.system.storage.get_index()))
            ([('remove', 0)], {})
        """
        with translated():
            return _changes(
                await self.system.forget(lambda case: select(_run(case)), reason)
            )
