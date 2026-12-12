"""Results of tools that serve a list argument item by item, as `exar.typing.ToolResult`s of text and typed data.

`serve_batch` runs a tool on every distinct item, hands each item its `BatchShare` of the call's budgets,
and presents the results side by side, a failed item as its `ItemFailure`.
"""

from collections.abc import Awaitable, Callable, Hashable, Iterable
from dataclasses import dataclass
from typing import Literal

from pydantic import Field
from pydantic.fields import FieldInfo

from .._shared.aio import gather
from ..errors import Retry
from ..text import os_reason
from ..typing import ToolResult

__all__ = [
    "BatchData",
    "BatchShare",
    "ItemFailure",
    "batch_field",
    "serve_batch",
]


@dataclass(slots=True, frozen=True, kw_only=True)
class ItemFailure:
    """An item of a batch that failed, standing at its position among the results.

    Args:
        item: Key of the item.
        reason: Why it failed, for the model to fix its input.
        kind: Tells a failure from a result when serialized.
    """

    item: str
    reason: str
    kind: Literal["failure"] = "failure"


type BatchData[R] = tuple[R | ItemFailure, ...]
"""One entry per distinct requested item, in request order, as the client receives the results of a batch."""


def batch_field(description: str, *, max_items: int | None = None) -> FieldInfo:
    """The `Field` of a list argument: `Annotated[list[X], batch_field(...)]`.

    A one-item list is how a single item is asked for, so there is no separate scalar variant of the argument and no empty list to answer.
    The list is uncapped unless `max_items` is given,
    since a `exar.tools.ToolConfig` caps the list arguments of its tool by its own `max_items`, while a plain function tool passes its cap here.
    """
    return Field(description=description, min_length=1, max_length=max_items)


@dataclass(slots=True, frozen=True, kw_only=True)
class BatchShare:
    """Which item of how many a batch runner is serving.

    A batch spends one call's budgets, so each item takes its share of them rather than the whole:
    `of` splits any per-call budget evenly, the remainder going to the first items.
    """

    index: int
    count: int

    def of(self, total: int) -> int:
        """This item's share of `total`.

        Examples:
            >>> [BatchShare(index=i, count=3).of(10) for i in range(3)]
            [4, 3, 3]
        """
        base, extra = divmod(total, self.count)

        return base + (self.index < extra)


async def serve_batch[I, R](
    items: Iterable[I],
    run: Callable[[I, BatchShare], Awaitable[ToolResult[R]]],
    *,
    key: Callable[[I], str],
    concurrency: int = 1,
    identity: Callable[[R], Hashable] | None = None,
    shares: Callable[[I], bool] | None = None,
) -> ToolResult[BatchData[R]]:
    """Serves every distinct item and presents the results side by side, so a list argument fails item by item.

    Items are deduplicated by key, keeping the first, and served at most `concurrency` at a time.
    Each item is handed its `BatchShare` to split the call's budgets with,
    among the items `shares` picks when given, the others being handed them whole.
    A `Retry` of an item becomes its `ItemFailure`, and so does an `OSError`, such as a file that vanished meanwhile,
    by its reason alone, which names no host path.
    `identity` names what makes two results the same, for items that only turn out to be
    duplicates once served, such as two URLs redirecting to one page.
    Each item is rendered under its key and the files are concatenated in order.

    Raises:
        exar.errors.Retry: If every item failed.

    Examples:
        >>> import anyio
        >>> async def double(item: int, share: BatchShare) -> ToolResult[int]:
        ...     if item < 0:
        ...         raise Retry("negative")
        ...     return ToolResult(data=2 * item, text=str(2 * item))
        >>> result = anyio.run(lambda: serve_batch([1, -1, 1], double, key=str))
        >>> result.data
        (2, ItemFailure(item='-1', reason='negative', kind='failure'))
        >>> print(result.text)
        ==> 1 <==
        2
        <BLANKLINE>
        ==> -1 <==
        failed: negative
    """
    unique: dict[str, I] = {}

    for item in items:
        unique.setdefault(key(item), item)

    sharing = [name for name, item in unique.items() if shares is None or shares(item)]
    split = {
        name: BatchShare(index=index, count=len(sharing))
        for index, name in enumerate(sharing)
    }

    async def attempt(name: str) -> ToolResult[R] | ItemFailure:
        try:
            return await run(
                unique[name], split.get(name, BatchShare(index=0, count=1))
            )
        except Retry as error:
            return ItemFailure(item=name, reason=str(error))
        except OSError as error:
            return ItemFailure(item=name, reason=os_reason(error))

    outcomes = await gather(attempt, unique, limit=concurrency)
    failures = [outcome for outcome in outcomes if isinstance(outcome, ItemFailure)]

    if failures and len(failures) == len(outcomes):
        reasons = [f"{failure.item}: {failure.reason}" for failure in failures]

        raise Retry(
            reasons[0]
            if len(reasons) == 1
            else "Every item failed:\n" + "\n".join(f"- {reason}" for reason in reasons)
        )

    batch = dict(zip(unique, outcomes, strict=True))
    seen: dict[Hashable, str] = {}

    for name, outcome in batch.items():
        if isinstance(outcome, ToolResult) and identity is not None:
            first = seen.setdefault(identity(outcome.data), name)

            if first != name:
                batch[name] = ItemFailure(item=name, reason=f"same result as {first}")

    return ToolResult(
        data=tuple(
            outcome if isinstance(outcome, ItemFailure) else outcome.data
            for outcome in batch.values()
        ),
        text="\n\n".join(
            f"==> {name} <==\nfailed: {outcome.reason}"
            if isinstance(outcome, ItemFailure)
            else f"==> {name} <==\n{outcome.text}"
            for name, outcome in batch.items()
        ),
        files=tuple(
            file
            for outcome in batch.values()
            if isinstance(outcome, ToolResult)
            for file in outcome.files
        ),
    )
