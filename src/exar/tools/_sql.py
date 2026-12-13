"""The selections and statements of `Sql` over SQLAlchemy, which is imported only when the tools are built or called."""

import logging
import sqlite3
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from types import MappingProxyType
from typing import Any, Literal

import anyio.to_thread
import sqlalchemy as sa
from pydantic import TypeAdapter, ValidationError
from sqlalchemy.dialects.mysql.base import MySQLDialect
from sqlalchemy.exc import NoSuchTableError, SQLAlchemyError
from sqlalchemy.schema import CreateTable
from sqlalchemy.sql import operators
from sqlalchemy.sql.operators import OperatorType

from .._shared.aio import shielded
from ..errors import Retry
from ..text import markdown_cell, markdown_table, truncate_line
from ..typing import ToolResult
from ._host import HostEngine
from ._sql_model import Aggregate, Filter, ParamValue, Rows, Selection, Statement

logger = logging.getLogger(__name__)

_OPERATORS: Mapping[str, OperatorType] = MappingProxyType(
    {
        "=": operators.eq,
        "!=": operators.ne,
        "<": operators.lt,
        "<=": operators.le,
        ">": operators.gt,
        ">=": operators.ge,
        "in": operators.in_op,
        "like": operators.like_op,
        "is_null": operators.is_,
        "not_null": operators.is_not,
    }
)
"""The SQLAlchemy operator of each operator of a `Filter`."""


def _limit_sqlite(
    conn: sa.Connection, timeout_seconds: float, *, read_only: bool
) -> Callable[[], None]:
    """Aborts the statements of a SQLite connection after the timeout and makes it read-only if asked, returns what undoes both."""
    raw = conn.connection.driver_connection

    if not isinstance(raw, sqlite3.Connection):
        raise TypeError("Only the sqlite3 driver is supported here")

    deadline = time.monotonic() + timeout_seconds
    raw.set_progress_handler(lambda: time.monotonic() > deadline, 1000)

    previous = conn.exec_driver_sql("PRAGMA query_only").scalar_one()

    if read_only:
        _ = conn.exec_driver_sql("PRAGMA query_only = ON")

    def undo() -> None:
        raw.set_progress_handler(None, 0)

        if read_only:
            _ = conn.exec_driver_sql(f"PRAGMA query_only = {int(previous)}")

    return undo


def _limit_session(
    conn: sa.Connection,
    variable: Literal["max_statement_time", "max_execution_time"],
    value: float,
) -> Callable[[], None]:
    """Sets a session variable of a MySQL or MariaDB connection, returns what restores its value for the next user of the pooled connection."""
    previous = conn.exec_driver_sql(f"SELECT @@SESSION.{variable}").scalar_one()
    statement = sa.text(f"SET SESSION {variable} = :value")
    _ = conn.execute(statement, {"value": value})

    def restore() -> None:
        _ = conn.execute(statement, {"value": previous})

    return restore


def _restoring(conn: sa.Connection, restore: Callable[[], None]) -> Callable[[], None]:
    """`restore` that never raises, so it cannot replace the error of the statement it follows.

    A connection that cannot be restored is invalidated, so the pool never hands it out with the changed settings.
    """

    def safely() -> None:
        try:
            restore()
        except Exception:
            logger.warning(
                "Dropping a connection whose session settings were not restored",
                exc_info=True,
            )
            conn.invalidate()

    return safely


def _refuse_writes(dialect: str) -> None:
    """Refuses a write on MySQL and MariaDB, whose timeout bounds a read alone, so a write could run unbounded.

    Raises:
        ValueError: If the dialect is MySQL or MariaDB.
    """
    if dialect in ("mysql", "mariadb"):
        raise ValueError(
            f"The {dialect} dialect has no timeout for writes, so its statements must be reads"
        )


@contextmanager
def _connection(
    engine: sa.Engine, timeout_seconds: float, *, write: bool
) -> Generator[sa.Connection]:
    """A connection in a transaction with a statement timeout, read-only unless it may `write`, rolled back unless committed.

    PostgreSQL bounds every statement on the server, MySQL and MariaDB their reads alone, and SQLite aborts the statements itself.

    Raises:
        ValueError: If the dialect has no read-only mode here, or a write is for MySQL or MariaDB.
        TypeError: If a SQLite connection is not driven by `sqlite3`.
    """
    if write:
        _refuse_writes(engine.dialect.name)

    millis = int(timeout_seconds * 1000)

    with engine.connect() as conn, ExitStack() as undo:
        match engine.dialect.name:
            case "postgresql":
                if not write:
                    _ = conn.exec_driver_sql("SET TRANSACTION READ ONLY")

                _ = conn.exec_driver_sql(f"SET LOCAL statement_timeout = {millis}")
            case "mysql" | "mariadb":
                _ = conn.exec_driver_sql("SET TRANSACTION READ ONLY")

                if (
                    isinstance(engine.dialect, MySQLDialect)
                    and engine.dialect.is_mariadb
                ):
                    restore = _limit_session(
                        conn, "max_statement_time", timeout_seconds
                    )
                else:
                    restore = _limit_session(conn, "max_execution_time", millis)

                undo.callback(_restoring(conn, restore))
            case "sqlite":
                restore = _limit_sqlite(conn, timeout_seconds, read_only=not write)
                undo.callback(_restoring(conn, restore))
            case dialect:
                raise ValueError(f"The {dialect} dialect is not supported")

        try:
            yield conn
        finally:
            conn.rollback()


def _markdown(
    columns: Sequence[str], rows: Sequence[Sequence[object]], clip: int
) -> str:
    def cell(value: object) -> str:
        return markdown_cell(None if value is None else truncate_line(str(value), clip))

    return markdown_table(columns, (map(cell, row) for row in rows), compact=True)


def _rows(
    result: sa.CursorResult[*tuple[object, ...]], max_rows: int, clip: int
) -> ToolResult[Rows]:
    """The rows of a result cut after `max_rows`, for the model as a Markdown table, or the count of rows a statement changed."""
    if not result.returns_rows:
        return ToolResult(
            data=Rows(affected=result.rowcount),
            text=f"({result.rowcount} rows affected)",
        )

    fetched = result.fetchmany(max_rows + 1)
    rows = Rows(
        columns=tuple(result.keys()),
        rows=tuple(tuple(row) for row in fetched[:max_rows]),
        truncated=len(fetched) > max_rows,
    )
    cut = (
        f"\n\n(cut at {max_rows} rows, narrow the selection)" if rows.truncated else ""
    )

    return ToolResult(data=rows, text=_markdown(rows.columns, rows.rows, clip) + cut)


def _sqlalchemy(engine: HostEngine) -> sa.Engine:
    """The engine the host bound.

    Raises:
        exar.errors.Unbound: If no function is bound to the name.
        TypeError: If the bound function returns something else than a `sqlalchemy.Engine`.
    """
    bound = engine()

    if not isinstance(bound, sa.Engine):
        raise TypeError(f"Engine {engine.name!r} is not a sqlalchemy.Engine")

    return bound


def check(engine: HostEngine, *, writes: bool) -> None:
    """Checks that the driver of the dialect of the engine is installed and that it can run the writes the host declares.

    Raises:
        ValueError: If the dialect has no usable driver or no timeout for `writes`.
    """
    dialect = _sqlalchemy(engine).dialect

    if writes:
        _refuse_writes(dialect.name)

    try:
        _ = dialect.import_dbapi()
    except ImportError as error:
        raise ValueError(
            f"The {dialect.name} dialect has no usable driver: {error}"
        ) from error


def check_statement(name: str, statement: Statement) -> None:
    """Checks that the declared parameters of a statement are exactly those its text binds.

    Raises:
        ValueError: If they differ.
    """
    bound = set(sa.text(statement.sql).compile().params)

    if bound != statement.params.keys():
        raise ValueError(
            f"The statement {name!r} binds {sorted(bound)} but declares the parameters {sorted(statement.params)}"
        )


async def _run[R](
    engine: HostEngine,
    timeout_seconds: float,
    work: Callable[[sa.Connection], R],
    *,
    write: bool = False,
) -> R:
    """Runs blocking work in a thread on a connection that commits if it may `write`, turning database errors into `Retry`."""

    def blocking() -> R:
        with _connection(_sqlalchemy(engine), timeout_seconds, write=write) as conn:
            done = work(conn)

            if write:
                conn.commit()

            return done

    running = anyio.to_thread.run_sync(blocking)

    # a write returns once it committed or rolled back, even if the caller is cancelled
    try:
        return await (shielded(running) if write else running)
    except SQLAlchemyError as error:
        raise Retry(str(getattr(error, "orig", None) or error)) from error


def _reflect(
    tables: tuple[str, ...], conn: sa.Connection, name: str, *, resolve_fks: bool
) -> sa.Table:
    """The allowed table or view *name* as the database describes it, with the tables its foreign keys refer to if `resolve_fks`."""
    unknown = Retry(f"unknown table {name!r}, list the tables first.")

    if name not in tables:
        raise unknown

    try:
        return sa.Table(
            name, sa.MetaData(), autoload_with=conn, resolve_fks=resolve_fks
        )
    except NoSuchTableError as error:
        raise unknown from error


async def list_tables(
    engine: HostEngine, timeout_seconds: float, tables: tuple[str, ...]
) -> str:
    """The sorted names of the allowed tables and views that exist."""

    def work(conn: sa.Connection) -> list[str]:
        inspector = sa.inspect(conn)
        existing = {*inspector.get_table_names(), *inspector.get_view_names()}

        return sorted(existing.intersection(tables))

    return "\n".join(await _run(engine, timeout_seconds, work)) or "(no tables)"


async def describe(
    engine: HostEngine, timeout_seconds: float, tables: tuple[str, ...], table: str
) -> str:
    """The DDL of an allowed table or view in the dialect of the database, with its columns, primary key, and foreign keys to allowed tables."""

    def work(conn: sa.Connection) -> str:
        reflected = _reflect(tables, conn, table, resolve_fks=True)

        # a foreign key would name a table and column the model may not see
        for key in list(reflected.foreign_key_constraints):
            if key.referred_table.name not in tables:
                reflected.constraints.discard(key)

        return str(CreateTable(reflected).compile(conn)).strip()

    return await _run(engine, timeout_seconds, work)


def _column(table: sa.Table, name: str) -> sa.Column[object]:
    try:
        return table.columns[name]
    except KeyError:
        raise Retry(
            f"unknown column {name!r} of {table.name}, describe the table first."
        ) from None


def _value(column: sa.Column[object], value: object) -> object:
    """The value the model wrote for a column, a string parsed into the Python type of the column, such as a date."""
    if isinstance(value, list):
        return [_value(column, item) for item in value]

    try:
        kind = column.type.python_type
    except NotImplementedError:
        return value

    if not isinstance(value, str) or kind is str:
        return value

    try:
        return TypeAdapter(kind).validate_python(value)
    except ValidationError as error:
        raise Retry(
            f"{value!r} is no {kind.__name__} for the column {column.name!r}."
        ) from error


def _condition(table: sa.Table, condition: Filter) -> sa.ColumnElement[bool]:
    """The condition of a filter, whose misuse, such as a single value for `in`, SQLAlchemy refuses and `_run` retries."""
    column = _column(table, condition.column)
    value = (
        None
        if condition.op in ("is_null", "not_null")
        else _value(column, condition.value)
    )

    return column.operate(_OPERATORS[condition.op], value)


def _aggregate(table: sa.Table, aggregate: Aggregate) -> sa.Label[object]:
    function = getattr(sa.func, aggregate.function)
    arguments = () if aggregate.column is None else (_column(table, aggregate.column),)

    return function(*arguments).label(aggregate.alias)


def build_select(table: sa.Table, selection: Selection) -> sa.Select[*tuple[Any, ...]]:
    """The statement of a selection, every name checked against the table and every value bound.

    Raises:
        Retry: If the selection names a column the table lacks or returns a column it does not group by.
        sqlalchemy.exc.ArgumentError: If a filter is misused, such as a single value for `in`.
    """
    columns = [_column(table, name) for name in selection.columns]
    groups = [_column(table, name) for name in selection.group_by]
    aggregates = [_aggregate(table, aggregate) for aggregate in selection.aggregates]
    aliases = {label.name: label for label in aggregates}

    if len(aliases) < len(aggregates):
        raise Retry("the aliases of the aggregates must differ.")

    if (aggregates or groups) and (
        ungrouped := [
            column.name for column in columns if column.name not in selection.group_by
        ]
    ):
        raise Retry(
            f"group by the returned columns {', '.join(ungrouped)} or aggregate them."
        )

    def order(name: str) -> sa.ColumnElement[object]:
        return aliases[name] if name in aliases else _column(table, name)

    return (
        sa.select(
            *(columns or (groups if groups or aggregates else table.columns)),
            *aggregates,
        )
        .select_from(table)
        .where(*(_condition(table, condition) for condition in selection.filters))
        .group_by(*groups)
        .order_by(
            *(
                order(item.column).desc() if item.descending else order(item.column)
                for item in selection.order_by
            )
        )
        .limit(selection.limit + 1)
    )


async def select(
    engine: HostEngine,
    timeout_seconds: float,
    tables: tuple[str, ...],
    selection: Selection,
    max_cell_chars: int,
) -> ToolResult[Rows]:
    """The rows of a selection, cut after its limit."""

    def work(conn: sa.Connection) -> ToolResult[Rows]:
        table = _reflect(tables, conn, selection.table, resolve_fks=False)
        statement = build_select(table, selection)

        return _rows(conn.execute(statement), selection.limit, max_cell_chars)

    return await _run(engine, timeout_seconds, work)


async def run_statement(
    engine: HostEngine,
    timeout_seconds: float,
    statement: Statement,
    values: Mapping[str, ParamValue],
    max_rows: int,
    max_cell_chars: int,
) -> ToolResult[Rows]:
    """The rows a statement returns, or the count of rows it changed, committed if it writes."""

    def work(conn: sa.Connection) -> ToolResult[Rows]:
        return _rows(
            conn.execute(sa.text(statement.sql), values),
            max_rows,
            max_cell_chars,
        )

    return await _run(engine, timeout_seconds, work, write=statement.effect == "write")
