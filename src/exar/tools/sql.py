"""Tools that explore a SQL database, read its rows by a typed selection, and run the statements of the host, configured as a serializable class.

`Sql` is a keyword-only dataclass like the tools of `exar.tools.files`, whose `tools` returns its functions.
The model never writes SQL: it lists and describes the allowed `tables` and reads them through `select`,
whose table, columns, and filters SQLAlchemy compiles against the reflected table with every value bound,
and it calls the `statements` the host wrote, one tool each, passing their bound parameters alone.
A selection and a statement of effect `"read"` run in a read-only transaction with a statement timeout,
and a statement of effect `"write"` commits, so policies ask before it runs.
The engine is not serialized but bound by name (`HostEngine`), so the host owns the URL with its credentials and the pool.
It needs the `sql` extra only when the tools are built or called, and supports PostgreSQL and SQLite, and MySQL and MariaDB for reads alone.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Annotated

from pydantic import Field, JsonValue, TypeAdapter, ValidationError

from .._lazy import EXTRAS
from .._tooling import as_tool
from ..errors import Retry
from ..schema import Family, serializable
from ..text import first_line
from ..typing import Tool, ToolResult, ToolSpec
from ._describe import checked_spec
from ._host import Engine, HostEngine
from ._sql_model import (
    PARAM_TYPES,
    Aggregate,
    Filter,
    Order,
    ParamType,
    Rows,
    Selection,
    Statement,
)

__all__ = [
    "TOOLS",
    "Aggregate",
    "Engine",
    "Filter",
    "HostEngine",
    "Order",
    "ParamType",
    "Rows",
    "Selection",
    "Sql",
    "Statement",
]

_EXPLORING = ("tables", "describe", "select")


TableArg = Annotated[str, Field(description="A table or view the tables tool lists.")]
ColumnsArg = Annotated[
    list[str] | None,
    Field(
        description="The columns to return, all when neither these nor aggregates are given."
    ),
]
FiltersArg = Annotated[
    list[Filter] | None, Field(description="Conditions every returned row meets.")
]
GroupByArg = Annotated[
    list[str] | None,
    Field(
        description="The columns to group by, which must include every returned column besides aggregates."
    ),
]
AggregatesArg = Annotated[
    list[Aggregate] | None, Field(description="Aggregates to return, per group.")
]
OrderByArg = Annotated[
    list[Order] | None, Field(description="What to sort by, first to last.")
]
LimitArg = Annotated[
    int | None, Field(ge=1, description="The most rows to return, capped by the tool.")
]


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Sql:
    """Lists, describes, and selects from the allowed tables of a database, and runs the statements of the host.

    Args:
        engine: The engine that connects, bound by the host.
        prefix: What to put before the names of the tools, such as the database they serve.
        tables: The tables and views the model may describe and select from, no exploring tools when empty.
        statements: The statements the model may run by their names, which follow `prefix` in the names of their tools.
        max_rows: Rows a selection or a statement returns, the rest is reported as cut.
        max_cell_chars: Characters of a cell before it is clipped.
        timeout_seconds: Bound of a statement, enforced by the database.
        notes: What to add to the description of the select tool, such as the meaning of the data.
    """

    engine: HostEngine
    prefix: str = ""
    tables: tuple[str, ...] = ()
    statements: Mapping[str, Statement] = field(default_factory=dict)
    max_rows: int = 100
    max_cell_chars: int = 200
    timeout_seconds: float = 20.0
    notes: str = ""

    def instructions(self) -> str:
        """What to tell the model about the tools, naming them after `prefix`."""
        lines: list[str] = []

        if self.tables:
            lines.append(
                f"List its tables with {self.prefix}tables, describe one with {self.prefix}describe,"
                f" and read rows with {self.prefix}select."
            )

        if self.statements:
            named = "\n".join(
                f"- {self.prefix}{name}: {first_line(statement.description)}"
                for name, statement in self.statements.items()
            )
            lines.append(f"It offers the statements\n{named}")

        return "\n".join(lines)

    def tools(self) -> list[Tool]:
        """The tools that list, describe, and select from the tables, if any, and one per statement.

        Raises:
            exar.errors.MissingExtra: If the `sql` extra is missing.
            exar.errors.Unbound: If no engine is bound to its name.
            TypeError: If the bound function returns something else than a `sqlalchemy.Engine`.
            ValueError: If the dialect of the engine has no usable driver or, as MySQL and MariaDB, none for a write statement,
                there are neither tables nor statements,
                or a statement has an unusable name or parameters that differ from those of its text.
        """
        with EXTRAS.hint("Sql", "sql"):
            from ._sql import check, check_statement

        check(
            self.engine,
            writes=any(
                statement.effect == "write" for statement in self.statements.values()
            ),
        )

        if not self.tables and not self.statements:
            raise ValueError("A database needs tables or statements")

        for name, statement in self.statements.items():
            if not name.isidentifier() or name in _EXPLORING:
                raise ValueError(
                    f"The statement name {name!r} is no identifier or names an exploring tool"
                )

            check_statement(name, statement)

        exploring: list[Tool] = (
            [
                as_tool(self.list_tables, name=f"{self.prefix}tables", effect="read"),
                as_tool(self.describe, name=f"{self.prefix}describe", effect="read"),
                as_tool(
                    self.select,
                    name=f"{self.prefix}select",
                    effect="read",
                    notes=self.notes,
                ),
            ]
            if self.tables
            else []
        )

        return [
            *exploring,
            *(
                self._statement_tool(name, statement)
                for name, statement in self.statements.items()
            ),
        ]

    def _statement_tool(self, name: str, statement: Statement) -> ToolSpec:
        adapters = {
            param: TypeAdapter(PARAM_TYPES[kind])
            for param, kind in statement.params.items()
        }

        async def call(**arguments: JsonValue) -> ToolResult[Rows]:
            try:
                values = {
                    param: adapter.validate_python(arguments[param])
                    for param, adapter in adapters.items()
                }
            except ValidationError as error:
                raise Retry(str(error)) from error

            with EXTRAS.hint("Sql", "sql"):
                from ._sql import run_statement

            return await run_statement(
                self.engine,
                self.timeout_seconds,
                statement,
                values,
                self.max_rows,
                self.max_cell_chars,
            )

        return checked_spec(
            name=f"{self.prefix}{name}",
            description=statement.description,
            schema={
                "type": "object",
                "properties": {
                    param: adapter.json_schema() for param, adapter in adapters.items()
                },
                "required": list(adapters),
                "additionalProperties": False,
            },
            effect=statement.effect,
            call=call,
        )

    async def list_tables(self) -> str:
        """List the tables and views of the database."""
        with EXTRAS.hint("Sql", "sql"):
            from ._sql import list_tables

        return await list_tables(self.engine, self.timeout_seconds, self.tables)

    async def describe(self, table: TableArg) -> str:
        """Describe a table with its columns, their types, its primary key, and its foreign keys."""
        with EXTRAS.hint("Sql", "sql"):
            from ._sql import describe

        return await describe(self.engine, self.timeout_seconds, self.tables, table)

    async def select(
        self,
        table: TableArg,
        columns: ColumnsArg = None,
        filters: FiltersArg = None,
        group_by: GroupByArg = None,
        aggregates: AggregatesArg = None,
        order_by: OrderByArg = None,
        limit: LimitArg = None,
    ) -> ToolResult[Rows]:
        """Read the rows of a table as a Markdown table, filtered, grouped, aggregated, and sorted.

        Select the columns and filter or aggregate, since the result is cut after a number of rows.
        """
        selection = Selection(
            table=table,
            columns=tuple(columns or ()),
            filters=tuple(filters or ()),
            group_by=tuple(group_by or ()),
            aggregates=tuple(aggregates or ()),
            order_by=tuple(order_by or ()),
            limit=min(limit or self.max_rows, self.max_rows),
        )

        with EXTRAS.hint("Sql", "sql"):
            from ._sql import select

        return await select(
            self.engine,
            self.timeout_seconds,
            self.tables,
            selection,
            self.max_cell_chars,
        )


TOOLS = Family("tool", (Sql,))
