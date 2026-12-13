"""The results of the operations of a cbrkit system as text for a model: a ranking with why every case matched, the case base, and planned changes."""

from collections.abc import Iterator, Mapping, Sequence
from itertools import chain
from typing import Any

from cbrkit.helpers import format_number
from cbrkit.model import Changes, Hit
from cbrkit.model.graph import Graph
from cbrkit.spec import blank
from cbrkit.system import Attribute, Description
from cbrkit.typing import Explanation, JsonEntry
from pydantic import BaseModel, JsonValue, RootModel
from pydantic_core import to_json, to_jsonable_python

from ..text import markdown_cell, markdown_table, plural, truncate_line

__all__ = ["changes_text", "description_text", "hits_text"]

_VALUE_CHARS = 80

type _Hits[K, V] = Sequence[Hit[K, V] | Hit[int, V]]


def _cell(value: Any) -> str:
    """A value as a table cell, text as is and anything else as compact JSON.

    Examples:
        >>> _cell("a|b"), _cell(12808.8), _cell(None), _cell([1, 2])
        ('a\\\\|b', '12808.8', '', '[1,2]')
    """
    match value:
        case None:
            text = ""
        case bool():
            text = "true" if value else "false"
        case int() | float():
            text = format_number(value)
        case str():
            text = value
        case _:
            text = to_json(value, fallback=str).decode()

    return markdown_cell(truncate_line(text, _VALUE_CHARS))


def _measure(measure: Mapping[str, JsonEntry]) -> str:
    """A measure as its kind and its parameters, a nested measure by its kind.

    Examples:
        >>> _measure({"kind": "linear", "max_distance": 12808.8, "min_distance": 0.0, "cutoff": None})
        'linear max_distance=12808.8 min_distance=0'
    """
    params = [
        f"{name}={value['kind'] if isinstance(value, Mapping) and 'kind' in value else _cell(value)}"
        for name, value in measure.items()
        if name != "kind" and value is not None and value != {} and value != []
    ]

    return " ".join([str(measure.get("kind", "")), *params])


def _values(attribute: Attribute) -> str:
    """The values that the cases hold for an attribute, or their range."""
    if attribute.values is not None:
        return ", ".join(map(_cell, attribute.values))

    if attribute.bounds is not None:
        low, high = attribute.bounds

        return f"{_cell(low)} to {_cell(high)}"

    return ""


def description_text(description: Description) -> str:
    """The case base as its attributes with their measures, weights, values, and decisions, and how to query it."""
    kind = "graphs" if description.graphs else "records"
    count = "" if description.count is None else f"{description.count} "
    query = (
        "Query by an inline graph {nodes: {key: value}, edges: {key: {source, target, value}}} "
        "or by the key of one of its cases."
        if description.graphs
        else "Query by a partial record of these attributes, left out and blank ones do not count, "
        "or by the key of one of its cases."
    )

    return "\n".join(
        [
            f"{count}{kind} compared by {description.measure}, at most {description.limit} per query.",
            markdown_table(
                [
                    "element" if description.graphs else "attribute",
                    "measure",
                    "weight",
                    "values",
                    "decision",
                ],
                (
                    [
                        markdown_cell(attribute.name),
                        _measure(attribute.measure),
                        _cell(attribute.weight),
                        _values(attribute),
                        markdown_cell(attribute.decision),
                    ]
                    for attribute in description.attributes
                ),
            ),
            query,
        ]
    )


def _graph_lines(explanation: Explanation | None) -> list[str]:
    graph = explanation.graph if explanation else None

    if graph is None:
        return []

    lines = [
        (
            f"  nodes {graph.node_coverage:.0%} and edges {graph.edge_coverage:.0%} "
            f"of the query mapped{'' if graph.exact else ', approximately'}"
        ),
        *(
            f"  node {node.query} -> {node.case}: {node.similarity:.2f}"
            for node in graph.nodes
        ),
    ]

    if graph.unmapped_nodes:
        lines.append(f"  unmapped nodes: {', '.join(map(str, graph.unmapped_nodes))}")

    return lines


def _graphs[K, V](hits: _Hits[K, V]) -> str:
    return "\n\n".join(
        "\n".join(
            [
                f"[{index}] {hit.key}: {float(hit.score):.2f}",
                *_graph_lines(hit.explanation),
            ]
        )
        for index, hit in enumerate(hits, 1)
    )


def _is_graph(value: Any) -> bool:
    """Graph models wrap their case as the root."""
    return isinstance(value.root if isinstance(value, RootModel) else value, Graph)


def _record(value: Any) -> JsonValue:
    """A case as JSON, a model without the attributes that were never set."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json", exclude_unset=True)

    return to_jsonable_python(value)


def _records[K, V](hits: _Hits[K, V], query: Mapping[str, Any]) -> str:
    cases = [_record(hit.value) for hit in hits]
    records = [case for case in cases if isinstance(case, dict)]

    if len(records) != len(cases):
        return markdown_table(
            ["#", "key", "score", "case"],
            (
                [str(index), _cell(hit.key), f"{float(hit.score):.2f}", _cell(case)]
                for index, (hit, case) in enumerate(zip(hits, cases), 1)
            ),
        )

    if not query:
        query = {
            name: attribute.query
            for hit in hits
            if hit.explanation
            for name, attribute in hit.explanation.attributes.items()
        }

    columns = list(
        dict.fromkeys(chain(query, (name for row in records for name in row)))
    )
    lines = (
        [["", "query", "", *(_cell(query.get(name)) for name in columns)]]
        if query
        else []
    )

    for index, (hit, record) in enumerate(zip(hits, records), 1):
        attributes = hit.explanation.attributes if hit.explanation else {}
        cells = [
            f"{_cell(record.get(name))} ({attributes[name].similarity:.2f})"
            if name in attributes and name in query
            else _cell(record.get(name))
            for name in columns
        ]
        lines.append([str(index), _cell(hit.key), f"{float(hit.score):.2f}", *cells])

    return markdown_table(["#", "key", "score", *columns], lines)


def _folded(value: str) -> str:
    return " ".join(value.split()).casefold()


def _notes(query: Mapping[str, Any], attributes: Sequence[Attribute]) -> Iterator[str]:
    """Why a query attribute matches no case well: a category the records lack, or a number beyond their range.

    Scores alone cannot tell such a query from one whose cases are merely far away.
    """
    described = {attribute.name: attribute for attribute in attributes}

    for name, value in query.items():
        attribute = described.get(name)

        if attribute is None or blank(value):
            continue

        if isinstance(value, str) and attribute.values is not None:
            folded = _folded(value)

            if all(_folded(str(item)) != folded for item in attribute.values):
                yield f"{name} {_cell(value)} is none of its values ({_values(attribute)}), so no case matches it."

        match attribute.bounds:
            case (int() | float() as low, int() | float() as high) if (
                isinstance(value, int | float) and not low <= value <= high
            ):
                bound = (
                    f"below the smallest value {_cell(low)}"
                    if value < low
                    else f"above the largest value {_cell(high)}"
                )
                yield f"{name} {_cell(value)} is {bound} of the records."
            case _:
                pass


def hits_text[K, V](
    hits: _Hits[K, V],
    query: Mapping[str, Any] | None = None,
    attributes: Sequence[Attribute] = (),
) -> str:
    """The cases by descending similarity, each with its value and the similarity of every queried attribute, or for graphs the mapping of the query's nodes.

    Args:
        hits: The cases, with their explanations if the call asked for them.
        query: The record that the cases were ranked by.
        attributes: The attributes of the case base, whose values and ranges note what no case can match in the query.
    """
    if not hits:
        return "(no cases)"

    if all(float(hit.score) == 0 for hit in hits):
        ranking = "No case shares anything with the query, every one scores 0, so no ranking is shown."
    elif _is_graph(hits[0].value):
        ranking = _graphs(hits)
    else:
        ranking = _records(hits, query or {})

    return "\n".join(
        [ranking, *(f"Note: {note}" for note in _notes(query or {}, attributes))]
    )


def changes_text[K, V](changes: Changes[K, V] | Changes[int, V]) -> list[str]:
    """The number of changes and one line per change with its operation, key, rule, similarity, related keys, and reason."""
    count = len(changes.items)
    status = "applied" if changes.applied else "planned"
    lines = [f"{count} {status} {plural(count, 'change')}."]

    for change in changes.items:
        notes = [
            *([change.rule] if change.rule is not None else []),
            *([f"similarity {change.score:.2f}"] if change.score is not None else []),
            *(
                [f"related {', '.join(map(str, change.related))}"]
                if change.related
                else []
            ),
        ]
        head = change.op if change.key is None else f"{change.op} {change.key}"
        lines.append(f"- {head} ({', '.join(notes)}): {change.reason}")

    return lines
