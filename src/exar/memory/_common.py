"""Helpers shared by the memories: digests, the default measure, the ranking and fusion of searches, and the authorization of writes."""

import hashlib
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from heapq import nlargest

from .._shared.aio import to_thread
from .._shared.fusion import RRF_K, reciprocal_rank_fusion
from .._tooling import tool_action
from ..agents import approval
from ..policy import authorize
from ..typing import Action, Decision, Edit, Hit, Measure

__all__ = ["RRF_K", "digest", "fuse", "top_hits", "word_coverage"]

_WORDS = re.compile(r"\w+")


def digest(text: str) -> str:
    """The SHA-256 hex digest of a text, which marks what an index holds.

    Examples:
        >>> digest("hello world")
        'b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9'
    """
    return hashlib.sha256(text.encode()).hexdigest()


def word_coverage(text: str, query: str, /) -> float:
    """Share of the distinct words of the query that the text contains, ignoring case.

    It is asymmetric: a long text that contains every word of a short query is fully similar to it.

    Examples:
        >>> word_coverage("The cat sat on the mat", "Cat dog")
        0.5
        >>> word_coverage("anything", "")
        0.0
    """
    words = set(_WORDS.findall(query.casefold()))

    if not words:
        return 0.0

    return len(words & set(_WORDS.findall(text.casefold()))) / len(words)


def top_hits[K, V](
    scores: Mapping[K, float], values: Mapping[K, V], limit: int | None
) -> list[Hit[K, V]]:
    """The entries of the highest scores as hits, ties in mapping order, all if `limit` is None, for memories of your own.

    Examples:
        >>> [hit.key for hit in top_hits({"a": 0.5, "b": 0.9}, {"a": 1, "b": 2}, 1)]
        ['b']
    """
    ranked = (
        sorted(scores, key=scores.__getitem__, reverse=True)
        if limit is None
        else nlargest(limit, scores, key=scores.__getitem__)
    )

    return [Hit(key=key, value=values[key], score=scores[key]) for key in ranked]


def fuse[K, V](
    rankings: Iterable[Sequence[Hit[K, V]]],
    /,
    *,
    weights: Sequence[float] | None = None,
    limit: int,
    k: int = RRF_K,
) -> list[Hit[K, V]]:
    """Fuses rankings by weighted reciprocal rank fusion, an entry scores the sum of `weight / (k + rank)`.

    Ranks stay comparable when scores are not, such as across several queries or memories,
    so a memory of your own fuses the rankings of the several queries of its `search` with it.

    Examples:
        >>> fused = fuse(
        ...     [
        ...         [Hit(key="a", value=1, score=0.9), Hit(key="b", value=2, score=0.1)],
        ...         [Hit(key="b", value=2, score=0.8), Hit(key="c", value=3, score=0.5)],
        ...     ],
        ...     limit=2,
        ... )
        >>> [hit.key for hit in fused]
        ['b', 'a']
    """
    rankings = list(rankings)
    values = {hit.key: hit.value for ranking in rankings for hit in ranking}
    scores = reciprocal_rank_fusion(
        ([hit.key for hit in ranking] for ranking in rankings), weights, k
    )

    return top_hits(scores, values, limit)


def _rank[K, V](
    cases: Mapping[K, V],
    queries: Sequence[str],
    text: Callable[[V], str],
    measure: Measure,
    limit: int,
) -> list[Hit[K, V]]:
    texts = {key: text(value) for key, value in cases.items()}
    rankings = [
        top_hits(
            {key: float(measure(value, query)) for key, value in texts.items()},
            cases,
            limit if len(queries) == 1 else None,
        )
        for query in queries
    ]

    return rankings[0] if len(rankings) == 1 else fuse(rankings, limit=limit)


async def search_entries[K, V](
    cases: Mapping[K, V],
    queries: Sequence[str],
    text: Callable[[V], str],
    measure: Measure,
    limit: int,
) -> list[Hit[K, V]]:
    """The entries whose text the measure scores highest for the queries, in a worker thread.

    The rankings of several queries are fused by reciprocal rank fusion, see `fuse`.
    """
    return await to_thread(_rank, cases, queries, text, measure, limit)


async def authorize_changes[K, V](
    changes: Sequence[Edit[K, V]],
    decision_of: Callable[[Action], Decision],
    name: str,
    targets: Sequence[str] | None = None,
) -> None:
    """Lets every change pass if its decision allows it or asks and the approver of the run approves it.

    Each change is an action of kind `"tool"` named after the memory with effect `"write"`, its key as target, or the matching one of `targets` if given,
    and its operation, reason, rule, similarity, and related keys as details,
    and outside a run nothing that is asked about passes, see `exar.agents.approval`.

    Raises:
        exar.errors.Refused: If a change does not pass.
    """
    for change, target in zip(
        changes,
        targets or [None if c.key is None else str(c.key) for c in changes],
        strict=True,
    ):
        action = tool_action(
            name,
            "write",
            {
                "op": change.op,
                "reason": change.reason,
                "rule": change.rule,
                "score": change.score,
                "related": change.related,
            },
            target=target,
        )
        await authorize(decision_of(action), action, approval)
