"""A cbrkit system as exar tools."""

import inspect
from collections.abc import Awaitable, Callable, Generator, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from types import GenericAlias, MappingProxyType
from typing import Any, Protocol

import cbrkit.errors
from cbrkit.model import Changes
from cbrkit.spec import Config, Models
from cbrkit.system import (
    OPERATIONS,
    Definition,
    Description,
    Operation,
    Outcome,
    System,
    operations,
    plain,
)
from pydantic import BaseModel, JsonValue, ValidationError

from .._lazy import EXTRAS
from .._shared.docstrings import with_signature
from .._tooling import as_tool
from ..agents import policy_decision
from ..errors import Retry
from ..memory import authorize_changes
from ..typing import Effect, ToolResult
from ._render import changes_text, description_text, hits_text
from .convert import from_changes, translated

__all__ = ["CaseBaseTool", "Commit", "Resolved", "case_base_tools", "traced_models"]

_DEFAULTS = MappingProxyType({"explain": True})
"""The defaults that differ from those of `System`, so the text shows why cases match without a model asking for it."""

_VALUES = MappingProxyType(
    {
        "query": dict[str, JsonValue],
        "solutions": list[dict[str, JsonValue]],
        "key": str | int,
        "uses": dict[str, int],
    }
)
"""The types of the cases and keys of a request before the system that runs it is known, which its operations then parse the keys into the key type of the system."""

type CaseBaseTool[V] = Callable[
    ..., Awaitable[ToolResult[Outcome[Any, V] | Description]]
]
"""The tool of an operation of a case base, whose data is the outcome, or the description for `describe`.

It is a coroutine function as made by `exar.tools.as_tool`, so it is a `Tool` that `as_tool` accepts again under another name.
"""


class Commit[V](Protocol):
    """Applies the changes that a retain, maintenance, or cycle run planned, in place of the storage of the system, and reports what became of them.

    It sees all planned changes at once, each with its rule and reason, so it may ask a person to approve them as a whole, such as by writing a file changeset.
    It raises `exar.errors.Refused` or `exar.errors.Retry` for changes it does not apply, so nothing is written.
    """

    def __call__(self, changes: Changes[Any, V], /) -> Awaitable[str]: ...


@dataclass(slots=True, frozen=True, kw_only=True)
class Resolved[V]:
    """A system together with how its planned changes are applied.

    Args:
        system: The system that runs the operations.
        commit: Applies the changes of its write operations instead of the storage of the system, which they leave untouched.
            Their tools then plan with a dry run and return the planned changes with their rules and reasons followed by the report of the commit,
            unless they are called with `dry_run`, or the limits of the system enforce one.
            Without it, the operations write the storage of the system.
    """

    system: System[Any, V]
    commit: Commit[V] | None = None


@dataclass(slots=True, frozen=True, kw_only=True)
class _Options:
    """How the tools write: whether they review the changes before they apply them, and the default of their argument `dry_run`."""

    reviewed: bool
    dry_run: bool


def traced_models(config: Config, /) -> Models:
    """The language models of the providers section of a configuration as traced generations of `exar.pydantic_ai.Generation`.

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
        from ..pydantic_ai import Generation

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


def _held(
    changes: Changes[Any, Any] | None, dry_run: bool, system: System[Any, Any]
) -> str | None:
    """Why nothing is written if the call asked for a dry run, the limits enforce one, or there are no changes, else None."""
    items = changes.items if changes is not None else ()
    enforced = system.limits.dry_run

    if not (dry_run or enforced or not items):
        return None

    return (
        "Nothing was written. Call again with dry_run=false to make these changes."
        if dry_run and items and not enforced
        else "Nothing was written."
    )


async def _committed[V](
    operation: Operation, commit: Commit[V], request: BaseModel, dry_run: bool
) -> tuple[Outcome[Any, V] | Description, str | None]:
    """Plans the operation as a dry run, then hands all its changes to the commit unless there is nothing to write.

    Returns:
        The planned outcome and a note on whether the changes were written.
    """
    planned = await operation.run({**dict(request), "dry_run": True})

    if not isinstance(planned, Outcome):
        return planned, None

    held = _held(planned.changes, dry_run, operation.system)

    if held is not None or planned.changes is None:
        return planned, held

    return planned, await commit(planned.changes)


async def _reviewed(
    name: str, operation: Operation, request: BaseModel, dry_run: bool
) -> tuple[Outcome[Any, Any], str | None]:
    """Plans the operation, then applies exactly the planned changes after the policy and approver of the run decided on every change.

    Returns:
        The outcome and a note on whether the changes were written, if the outcome is that of the plan.

    Raises:
        Retry: If the case base changed while the changes were reviewed, so the model plans them again.
    """
    plan = await operation.plan(request)
    changes = plan.outcome.changes
    held = _held(changes, dry_run, operation.system)

    if held is not None or changes is None:
        return plan.outcome, held

    await authorize_changes(from_changes(changes.items), policy_decision, name)

    try:
        return await operation.system.apply(plan), None
    except cbrkit.errors.Conflict as error:
        raise Retry(
            "The case base changed while its changes were reviewed, call again to plan them anew"
        ) from error


async def _text(
    operation: Operation,
    query: Any,
    result: Outcome[Any, Any] | Description,
    note: str | None,
) -> str:
    """The result as text for the model, the cases it ranks by the query with why they match, the case base, and the changes it makes."""
    match result:
        case Description():
            return description_text(result)
        case Outcome(hits=hits, changes=changes):
            lines: list[str] = []

            if operation.definition.hits:
                query = plain(query)
                records = query if isinstance(query, Mapping) else None
                attributes = (
                    (await operation.system.describe()).attributes
                    if operation.definition.ranks and records
                    else ()
                )
                lines.append(hits_text(hits, records, attributes))

            if changes is not None:
                lines.extend(changes_text(changes, planned=not changes.applied))

            if note is not None:
                lines.append(note)

            return "\n".join(lines)


async def _apply[V](
    name: str,
    operation: Operation,
    commit: Commit[V] | None,
    request: BaseModel,
    *,
    reviewed: bool,
) -> ToolResult[Outcome[Any, V] | Description]:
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


def _signature(
    parameters: Iterable[inspect.Parameter], returns: Any, dry_run: bool
) -> inspect.Signature:
    """The parameters with the given default of `dry_run` and the defaults of `_DEFAULTS`, and the return annotation."""
    defaults = {"dry_run": dry_run, **_DEFAULTS}

    return inspect.Signature(
        [
            parameter.replace(default=defaults[parameter.name])
            if parameter.name in defaults
            else parameter
            for parameter in parameters
        ],
        return_annotation=returns,
    )


def _argument[A, V](
    resolve: Callable[[A], Awaitable[System[Any, V] | Resolved[V]]],
) -> inspect.Parameter:
    """The one parameter of a resolver, which every tool takes first."""
    parameters = list(inspect.signature(resolve, eval_str=True).parameters.values())

    if len(parameters) != 1:
        raise ValueError(
            "A resolver takes one argument, the one that names the case base"
        )

    return parameters[0].replace(
        kind=inspect.Parameter.POSITIONAL_OR_KEYWORD, default=inspect.Parameter.empty
    )


def _tool[V](
    name: str,
    description: str,
    parameters: Iterable[inspect.Parameter],
    returns: Any,
    effect: Effect,
    resolve: Callable[[dict[str, Any]], Awaitable[tuple[Operation, Commit[V] | None]]],
    options: _Options,
) -> CaseBaseTool[V]:
    """The tool of an operation, whose schema is the signature, that runs it on the system that `resolve` finds for the arguments of a call, which it takes its own out of.

    The cases of the arguments are validated as those of that system, so a resolver that finds a system per call can take plain JSON objects.
    """
    signature = _signature(parameters, returns, options.dry_run)

    async def tool(
        *args: Any, **kwargs: Any
    ) -> ToolResult[Outcome[Any, V] | Description]:
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        arguments = dict(bound.arguments)
        operation, commit = await resolve(arguments)

        with _retried():
            try:
                request = operation.request.model_validate(arguments)
            except ValidationError as error:
                details = error.errors(
                    include_url=False, include_input=False, include_context=False
                )[:3]
                raise Retry(
                    f"The arguments do not fit the case base. {details}"
                ) from error

            return await _apply(
                name, operation, commit, request, reviewed=options.reviewed
            )

    return as_tool(
        with_signature(tool, signature),
        name=name,
        effect=effect,
        description=description,
    )


def _fixed[V](
    operation: Operation, resolved: Resolved[V], name: str, options: _Options
) -> CaseBaseTool[V]:
    """The tool of an operation of one system, typed with the models of its cases."""

    async def resolve(arguments: dict[str, Any]) -> tuple[Operation, Commit[V] | None]:
        return operation, resolved.commit

    return _tool(
        name,
        operation.description,
        operation.signature.parameters.values(),
        GenericAlias(ToolResult, (operation.returns,)),
        "read" if operation.read_only else "write",
        resolve,
        options,
    )


def _resolving[A, V](
    resolve: Callable[[A], Awaitable[System[Any, V] | Resolved[V]]],
    argument: inspect.Parameter,
    definition: Definition,
    name: str,
    options: _Options,
) -> CaseBaseTool[V]:
    """The tool of an operation of the system that the resolver finds for its first argument on every call, whose cases are plain JSON objects until then."""

    async def find(arguments: dict[str, Any]) -> tuple[Operation, Commit[V] | None]:
        found = await resolve(arguments.pop(argument.name))
        resolved = found if isinstance(found, Resolved) else Resolved(system=found)

        with _retried():
            return definition.bind(resolved.system), resolved.commit

    data = Outcome[int | str, JsonValue] if definition.outcome else definition.returns

    return _tool(
        name,
        definition.description,
        [argument, *definition.parameters(_VALUES)],
        GenericAlias(ToolResult, (data,)),
        "write" if definition.writes else "read",
        find,
        options,
    )


def _unreviewable(definition: Definition, reviewed: bool) -> bool:
    """Whether a reviewing host leaves the operation out, which writes without a plan that it could review first."""
    return reviewed and definition.writes and not definition.reviewed


def case_base_tools[A, V](
    system: System[Any, V]
    | Resolved[V]
    | Callable[[A], Awaitable[System[Any, V] | Resolved[V]]],
    /,
    *,
    prefix: str = "",
    reviewed: bool = False,
    dry_run: bool = False,
) -> dict[str, CaseBaseTool[V]]:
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
    options = _Options(reviewed=reviewed, dry_run=dry_run)

    if isinstance(system, System | Resolved):
        resolved = system if isinstance(system, Resolved) else Resolved(system=system)
        skipped = resolved.commit is None

        return {
            operation.name: _fixed(
                operation, resolved, f"{prefix}{operation.name}", options
            )
            for operation in operations(resolved.system)
            if not (skipped and _unreviewable(operation.definition, reviewed))
        }

    argument = _argument(system)

    return {
        definition.name: _resolving(
            system, argument, definition, f"{prefix}{definition.name}", options
        )
        for definition in OPERATIONS
        if not _unreviewable(definition, reviewed)
    }
