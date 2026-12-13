"""A cbrkit system as exar tools."""

import inspect
from collections.abc import Awaitable, Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from types import GenericAlias
from typing import Any, Protocol, cast

import cbrkit.errors
from cbrkit.model import Changes
from cbrkit.spec import Config, Models
from cbrkit.system import (
    OPERATIONS,
    Definition,
    Description,
    Operation,
    OperationResult,
    Outcome,
    System,
    operations,
    plain,
    tool_signature,
)
from pydantic import BaseModel, ValidationError

from .._lazy import EXTRAS
from .._shared.docstrings import with_signature
from .._tooling import as_tool
from ..agents import policy_decision
from ..errors import Retry
from ..memory import authorize_changes
from ..typing import ToolResult
from ._render import changes_text, description_text, hits_text
from .convert import from_changes, translated

__all__ = ["CaseBaseTool", "Commit", "Resolved", "case_base_tools", "traced_models"]

type _Result[K, V] = ToolResult[OperationResult[K, V]]
type CaseBaseTool[V, K = int | str] = Callable[..., Awaitable[_Result[K, V]]]
"""The tool of an operation of a case base, whose data is the outcome, or the description for `describe`.

It is a coroutine function as made by `exar.tools.as_tool`, so it is a `Tool` that `as_tool` accepts again under another name.
"""


class Commit[V, K = int | str](Protocol):
    """Applies the changes that a retain, maintenance, or cycle run planned, in place of the storage of the system, and reports what became of them.

    It sees all planned changes at once, each with its rule and reason, so it may ask a person to approve them as a whole, such as by writing a file changeset.
    It raises `exar.errors.Refused` or `exar.errors.Retry` for changes it does not apply, so nothing is written.
    """

    def __call__(self, changes: Changes[K, V], /) -> Awaitable[str]: ...


@dataclass(slots=True, frozen=True, kw_only=True)
class Resolved[V, K = int | str]:
    """A system together with how its planned changes are applied.

    Args:
        system: The system that runs the operations.
        commit: Applies the changes of its write operations instead of the storage of the system, which they leave untouched.
            Their tools then plan with a dry run and return the planned changes with their rules and reasons followed by the report of the commit,
            unless they are called with `dry_run`, or the limits of the system enforce one.
            Without it, the operations write the storage of the system.
    """

    system: System[K, V]
    commit: Commit[V, K] | None = None


type _Source[K, V] = System[K, V] | Resolved[V, K]
type _Resolver[A, K, V] = Callable[[A], Awaitable[_Source[K, V]]]


def traced_models(config: Config, /) -> Models:
    """The language models of the providers section of a configuration as traced generations of `exar.pydantic_ai.generation.Generation`.

    Binding them to a system, such as by `cbrkit.system.System.from_path`, traces the language model calls of its measures and adaptations
    as invocations of the run that calls its tools, so policies see them and they count toward its maximal cost.

    Raises:
        exar.errors.MissingExtra: If the config names language models and the `pydantic-ai` extra is missing.

    Examples:
        >>> from cbrkit.io import Source
        >>> from cbrkit.spec import infer
        >>> traced_models(infer({0: {"price": 1.0}}, Source(format="json")))
        {}
    """
    if not config.providers.models:
        return {}

    with EXTRAS.hint("traced_models", "pydantic-ai"):
        from ..pydantic_ai.generation import Generation

    return {
        name: Generation(model=model, name=name)
        for name, model in config.providers.models.items()
    }


@contextmanager
def _retried() -> Generator[None]:
    """Raises what cbrkit refuses as a `Retry` the model can fix, and its other errors as those of exar, see `translated`."""
    with translated():
        try:
            yield
        except cbrkit.errors.Conflict:
            raise
        except cbrkit.errors.Error as error:
            raise Retry(str(error)) from error


def _held[K, V](changes: Changes[K, V], dry_run: bool, enforced: bool) -> str | None:
    """Why nothing is written if the call asked for a dry run, the limits enforce one, or there are no changes, else None."""
    if enforced or not changes.items:
        return "Nothing was written."

    if dry_run:
        return (
            "Nothing was written. Call again with dry_run=false to make these changes."
        )

    return None


async def _committed[K, V](
    operation: Operation[K, V], commit: Commit[V, K], request: BaseModel, dry_run: bool
) -> tuple[OperationResult[K, V], str | None]:
    """Plans the operation as a dry run, then hands all its changes to the commit unless there is nothing to write.

    Returns:
        The planned outcome and a note on whether the changes were written.
    """
    planned = await operation.run(request.model_copy(update={"dry_run": True}))

    if not isinstance(planned, Outcome):
        return planned, None

    # Only writes reach a commit. Revision alone uses positional keys.
    changes = cast(Changes[K, V] | None, planned.changes)

    if changes is None:
        return planned, "Nothing was written."

    if held := _held(changes, dry_run, operation.system.limits.dry_run):
        return planned, held

    return planned, await commit(changes)


async def _reviewed[K, V](
    name: str, operation: Operation[K, V], request: BaseModel, dry_run: bool
) -> tuple[Outcome[K, V], str | None]:
    """Plans the operation, then applies exactly the planned changes after the policy and approver of the run decided on every change.

    Returns:
        The outcome and a note on whether the changes were written, if the outcome is that of the plan.

    Raises:
        Retry: If the case base changed while the changes were reviewed, so the model plans them again.
    """
    plan = await operation.plan(request)

    if held := _held(plan.changes, dry_run, operation.system.limits.dry_run):
        return Outcome(changes=plan.changes), held

    await authorize_changes(from_changes(plan.changes.items), policy_decision, name)

    try:
        return await operation.system.apply(plan), None
    except cbrkit.errors.Conflict as error:
        raise Retry(
            "The case base changed while its changes were reviewed, call again to plan them anew"
        ) from error


async def _text[K, V](
    operation: Operation[K, V],
    query: BaseModel | V | None,
    result: OperationResult[K, V],
    note: str | None,
) -> str:
    """The result as text for the model, the cases it ranks by the query with why they match, the case base, and the changes it makes."""
    match result:
        case Description():
            return description_text(result)
        case Outcome(hits=hits, changes=changes):
            lines: list[str] = []

            if operation.definition.hits:
                value = plain(query)
                records = value if isinstance(value, Mapping) else None
                attributes = (
                    (await operation.system.describe()).attributes
                    if hits and operation.definition.ranks and records
                    else ()
                )
                lines.append(hits_text(hits, records, attributes))

            if changes is not None:
                lines.extend(changes_text(changes))

            if note is not None:
                lines.append(note)

            return "\n".join(lines)


async def _apply[K, V](
    name: str,
    operation: Operation[K, V],
    commit: Commit[V, K] | None,
    request: BaseModel,
    *,
    reviewed: bool,
) -> _Result[K, V]:
    """Runs the operation, its writes applied by the commit, else reviewed or gated as one call, and tells its result in text."""
    fields = dict(request)
    note = None

    if operation.definition.writes and commit is not None:
        result, note = await _committed(operation, commit, request, fields["dry_run"])
    elif operation.definition.writes and reviewed and operation.definition.reviewed:
        result, note = await _reviewed(name, operation, request, fields["dry_run"])
    else:
        result = await operation.run(request)

    return ToolResult(
        data=result, text=await _text(operation, fields.get("query"), result, note)
    )


def _argument[A, K, V](resolve: _Resolver[A, K, V]) -> inspect.Parameter:
    """The one parameter of a resolver, which every tool takes first."""
    parameters = list(inspect.signature(resolve, eval_str=True).parameters.values())

    if len(parameters) != 1:
        raise ValueError(
            "A resolver takes one argument, the one that names the case base"
        )

    return parameters[0].replace(
        kind=inspect.Parameter.POSITIONAL_OR_KEYWORD, default=inspect.Parameter.empty
    )


def _tool[A, K, V](
    source: Operation[K, V] | Definition,
    system: Resolved[V, K] | _Resolver[A, K, V],
    first: inspect.Parameter | None,
    *,
    prefix: str,
    reviewed: bool,
    dry_run: bool,
) -> CaseBaseTool[V, K]:
    """Run a bound operation or resolve its system from the first argument."""
    name = f"{prefix}{source.name}"
    writes = source.writes if isinstance(source, Definition) else not source.read_only
    signature = tool_signature(source, first=first, explain=True, dry_run=dry_run)
    signature = signature.replace(
        return_annotation=GenericAlias(ToolResult, (signature.return_annotation,))
    )

    async def tool(*args: Any, **kwargs: Any) -> _Result[K, V]:
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()

        if isinstance(system, Resolved):
            resolved = system
        else:
            assert first is not None
            found = await system(bound.arguments.pop(first.name))
            resolved = found if isinstance(found, Resolved) else Resolved(system=found)

        with _retried():
            operation = (
                source
                if isinstance(source, Operation)
                else source.bind(resolved.system)
            )

            try:
                request = operation.request.model_validate(bound.arguments)
            except ValidationError as error:
                details = error.errors(
                    include_url=False, include_input=False, include_context=False
                )[:3]
                raise Retry(
                    f"The arguments do not fit the case base. {details}"
                ) from error

            return await _apply(
                name, operation, resolved.commit, request, reviewed=reviewed
            )

    return as_tool(
        with_signature(tool, signature),
        name=name,
        effect="write" if writes else "read",
        description=source.description,
    )


def case_base_tools[A, K, V](
    system: _Source[K, V] | _Resolver[A, K, V],
    /,
    *,
    prefix: str = "",
    reviewed: bool = False,
    dry_run: bool = False,
) -> dict[str, CaseBaseTool[V, K]]:
    """The operations of a cbrkit system as tools by operation name, one per phase it has and `describe`, typed with the models of its cases.

    Every tool returns an `exar.typing.ToolResult` with the typed `cbrkit.system.Outcome` or `cbrkit.system.Description` as data
    and text for the model: the cases ranked by similarity with the similarity of every queried attribute or the mapping of the query's graph,
    notes on what in the query no case can match, the attributes of the case base, or the planned changes with their reasons.
    The `explain` argument defaults to true so that text shows why cases match.

    The system is fixed, or found on every call by a resolver, a typed async function of one argument,
    such as the path or name of a case base, that returns its `cbrkit.system.System` or a `Resolved`.
    Every tool then takes that argument first, with the type and description of the parameter of the resolver, and the cases as JSON objects,
    which the models of the cases of the resolved system validate, so a host that keeps many case bases
    loads, caches, and limits them in the resolver.
    As the system is unknown before a call, every operation is offered, and one that the resolved system does not enable,
    because it lacks the phase or its storage cannot be written, is refused.

    The operations that write the case base, `retain` and `maintain`, and the `cycle` that retains, have the effect `"write"`,
    unless the limits of the system enforce a dry run, so policies ask before they run.
    Maintenance may remove cases, so ask about it as about any write, or review it:
    with `reviewed`, `retain` and `maintain` plan first and ask the policy and approver of the run about every planned change,
    such as an addition, a merge, or a removal with its reason and the key it targets, before they apply exactly these changes,
    raising `exar.errors.Retry` if the case base changed in the meantime,
    which the `cycle` cannot do without running its phases twice, so it is left out.
    A host that applies the changes elsewhere than to the storage of the system, such as to the files it was loaded from,
    returns a `Resolved` with a `Commit`, which decides on all planned changes together instead.
    A system needs a configuration, see `cbrkit.system.System.specification`.

    Args:
        system: The system, such as `cbrkit.system.System.from_path` or `cbrkit.system.System.from_loaded`,
            whose language models are those of `traced_models` if they are to be traced, or the resolver of one.
        prefix: Prepended to the names of the operations, so that several case bases tell their tools apart.
        reviewed: Whether to review the changes of `retain` and `maintain` before they are applied, unless there is a commit.
        dry_run: The default of the argument `dry_run` of the operations that write, so a model plans before it writes.

    Raises:
        ValueError: If a resolver takes other than one argument.

    Examples:
        >>> from cbrkit.system import System, load
        >>> from exar.helpers import effect_of
        >>> system = System.from_loaded(load({"cases.json": b'[{"price": 1.0}, {"price": 2.0}]'}))
        >>> [(tool.__name__, effect_of(tool)) for tool in case_base_tools(system, prefix="cars_").values()]
        [('cars_describe', 'read'), ('cars_retrieve', 'read'), ('cars_reuse', 'read'), ('cars_retain', 'write'), ('cars_cycle', 'write')]
        >>> async def resolve(name: str) -> System[int, dict[str, float]]:
        ...     return system
        >>> list(case_base_tools(resolve, reviewed=True))
        ['describe', 'retrieve', 'reuse', 'revise', 'retain', 'maintain']
    """
    if isinstance(system, System):
        system = Resolved(system=system)

    if isinstance(system, Resolved):
        sources = operations(system.system)
        first = None
        reviewed = reviewed and system.commit is None
    else:
        sources = OPERATIONS
        first = _argument(system)

    tools: dict[str, CaseBaseTool[V, K]] = {}

    for source in sources:
        definition = source.definition if isinstance(source, Operation) else source

        if reviewed and definition.writes and not definition.reviewed:
            continue

        tools[source.name] = _tool(
            source, system, first, prefix=prefix, reviewed=reviewed, dry_run=dry_run
        )

    return tools
