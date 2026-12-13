"""`Table`, which runs DuckDB SQL over the tables below mounts, loaded and typed by Polars, which it imports when it is built or called."""

from concurrent.futures import Executor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, ClassVar

import anyio.to_thread
from pydantic import Field

from ..._lazy import EXTRAS
from ..._shared.aio import gather
from ..._tooling import ToolConfig
from ...errors import Retry
from ...memory.mounts import Mount, Mounts, current
from ...schema import Derived, PythonOnly, serializable
from ...typing import Effect, ToolResult
from ..batch import BatchData, BatchShare, batch_field, serve_batch
from ..common import (
    MAX_DOCUMENT_CHARS,
    FullLinesArg,
    Hint,
    WorkerLimiter,
    no_hint,
    resolve_file_or_retry,
)
from ..formats import TABULAR_SUFFIXES
from .result import RELATION, TableResult

__all__ = [
    "Table",
    "TableLimitArg",
]

_DEFAULT_LIMIT = 100

TableFilePathsArg = Annotated[
    list[str],
    batch_field(
        "Full workspace paths of the tables to query together. The first is "
        f"registered as '{RELATION}', the second '{RELATION}2', the third "
        f"'{RELATION}3', so a join reads "
        f'"FROM {RELATION} JOIN {RELATION}2 ON ...".'
    ),
]

TableQueriesArg = Annotated[
    list[str] | None,
    batch_field(
        f"DuckDB SQL SELECTs over the tables, the first named '{RELATION}', "
        f'e.g. "SELECT region, SUM(amount) AS total FROM {RELATION} '
        'GROUP BY region ORDER BY total DESC". Each runs on its own over the '
        "tables loaded once, so ask every question of them in one call. "
        "Supports the usual aggregates, WHERE, HAVING, ORDER BY, CTEs, window "
        "functions, joins, and `SHOW TABLES`. Rows have no set order without "
        "ORDER BY, and a long result is cut after its first rows, so add one "
        "whenever order or those first rows matter. DuckDB follows PostgreSQL, so "
        "write PostgreSQL spellings, and a refused function is named in the "
        "error with the names it may have meant. Omit the queries "
        "to get each table's columns, their types, the row count, and a few "
        "sample rows, which is the cheap first call. Numbers and dates are already "
        "typed as such, so cast only a column still shown as VARCHAR."
    ),
]

TableSheetArg = Annotated[
    str | None,
    Field(
        description=(
            "Worksheet to query in a spreadsheet that has more than one, "
            "applied to every spreadsheet given. Defaults to the first sheet; "
            "omit the queries to see them all."
        ),
    ),
]

TableSkipAboveHeaderArg = Annotated[
    int,
    Field(
        description=(
            "Rows to drop above the column names, counting the loaded header as "
            "the first, so the row after them names the columns. For a sheet "
            "whose names sit under a title or group row. Applied to every table "
            "given."
        ),
        ge=0,
    ),
]

TableSkipBelowHeaderArg = Annotated[
    int,
    Field(
        description=(
            "Rows to drop between the column names and the first data row, such "
            "as a units row. Applied to every table given."
        ),
        ge=0,
    ),
]

TableLimitArg = Annotated[
    int,
    Field(
        description=(
            f"Maximum query rows to return, capped by the tool. Defaults to {_DEFAULT_LIMIT}, "
            "increase it when the task needs more complete row-level data."
        ),
        ge=1,
    ),
]


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Table(ToolConfig[ToolResult[BatchData[TableResult]]]):
    """Queries spreadsheets, delimited files, and Parquet files below mounts with SQL, a tool of effect `"read"`.

    The query is run instead of reading a table line by line.
    Row and cell budgets bound the result, and every cut is named in the formatted output.
    The argument `limit` lifts the first up to `max_rows`, `full_lines` the second.
    The query picks the columns, so every one it selects is shown.
    A call without a query describes each table, with `preview_rows` sample rows.

    Args:
        mounts: The mounts of the tables, a sequence or a function of the run.
        preview_rows: Sample rows of a table that is described.
        max_rows: Most rows a query returns whatever its `limit`, since a join can return far more rows than its tables hold.
        max_cell_chars: Characters per cell before it is clipped in the text of the result.
        max_named_columns: Most columns a hint spells out before it is noise itself.
        max_document_chars: Most characters of a delimited file, which is decoded whole in any encoding, a larger one refused,
            and the bytes of a Parquet file or a spreadsheet at four per character.
        max_cells: Most cells of a table, which a Parquet file declares in its metadata before it is decoded,
            while a spreadsheet is checked once it is decoded, so a host that reads untrusted spreadsheets decodes them in a memory-limited worker.
            A nested column of a Parquet file is left out, since a single row of it may unpack to any number of values.
        max_columns: Most columns of a table, which typing them takes time quadratic in.
        max_unpacked_bytes: Most bytes the parts of a zipped spreadsheet, such as an xlsx, unpack to, a zip bomb refused.
        timeout_seconds: Bound of a query, after which DuckDB is interrupted.
        threads: Threads a query may use.
        memory_limit: Memory a query may use, in DuckDB's notation, past which it fails rather than spills.
        executor: Decodes spreadsheets on cache misses, in the calling thread if None.
            Use a memory-limited process pool for untrusted workbooks.
        hint: What to add to a refusal of a directory or a file of another format, a tool to use instead.
        limiter: Bounds the calls that load and query tables at once, four by default, and is shared between tools by passing it to each.

    Examples:
        >>> import asyncio, tempfile
        >>> from pathlib import Path
        >>> folder = Path(tempfile.mkdtemp())
        >>> _ = (folder / "a.csv").write_text("id,amount\\n1,5\\n2,7\\n")
        >>> from exar.memory import Mount
        >>> table = Table(mounts=[Mount(source=folder)])
        >>> print(asyncio.run(table.run(["a.csv"], ["SELECT SUM(amount) AS total FROM t"])).text)
        ==> SELECT SUM(amount) AS total FROM t <==
        t: a.csv
        | total |
        | --- |
        | 12 |
    """

    effect: ClassVar[Effect] = "read"
    extra: ClassVar[str | None] = "table"

    name: str = "query_table"
    mounts: Mounts
    preview_rows: int = 5
    max_rows: int = 100_000
    max_cell_chars: int = 200
    max_named_columns: int = 10
    max_document_chars: int = MAX_DOCUMENT_CHARS
    max_cells: int = 10_000_000
    max_columns: int = 1_000
    max_unpacked_bytes: int = 256_000_000
    timeout_seconds: float = 30.0
    threads: int = 4
    memory_limit: str = "1GB"
    executor: PythonOnly[Executor | None] = None
    hint: PythonOnly[Hint] = no_hint
    limiter: Derived[WorkerLimiter] = field(
        default_factory=WorkerLimiter, repr=False, compare=False
    )

    async def run(
        self,
        file_paths: TableFilePathsArg,
        queries: TableQueriesArg = None,
        sheet: TableSheetArg = None,
        skip_above_header: TableSkipAboveHeaderArg = 0,
        skip_below_header: TableSkipBelowHeaderArg = 0,
        limit: TableLimitArg = _DEFAULT_LIMIT,
        full_lines: FullLinesArg = False,
    ) -> ToolResult[BatchData[TableResult]]:
        """Query one or more spreadsheets or delimited documents with SQL.

        Runs DuckDB SQL SELECTs against the files and returns the resulting
        rows of each under its query.  The first file is registered as ``t``,
        the second ``t2``, and so on, so a join reads ``FROM t JOIN t2 ON
        ...``.  The files are loaded once for all the queries, so ask every
        question of them in one call.  Prefer this over reading a table
        document: filtering and aggregating in the query costs a fraction of
        the context that reading the rows would, and it cannot silently lose
        the trailing columns of a wide row the way a line read does.  Call it
        without queries first to learn each table's columns, their types, and
        the row count.

        The dialect is DuckDB SQL, which follows PostgreSQL: it covers the usual
        aggregates, WHERE, GROUP BY, HAVING, ORDER BY, CTEs, window functions,
        and joins, and a function it lacks is refused with the names it may
        have meant.  ``SHOW TABLES`` lists what is registered.

        A sheet whose column names sit under a title or group row, or above a
        units row, is read with ``skip_above_header`` and ``skip_below_header``,
        which the result suggests when the first rows look like that.
        """
        with EXTRAS.hint("Table", "table"):
            from ._table import QueryBatch
            from .frames import Budget, open_source

        async with self.limiter:
            mounts = current(self.mounts)
            resolved: list[tuple[str, Mount, str]] = []

            for path in file_paths:
                mount, local = resolve_file_or_retry(mounts, path, self.hint)

                if Path(path).suffix.lower() not in TABULAR_SUFFIXES:
                    raise Retry(
                        f"'{path}' is not a tabular file. Queryable formats: "
                        f"{', '.join(sorted(TABULAR_SUFFIXES))}.{self.hint('format', path)}"
                    )

                resolved.append((path, mount, local))

            budget = Budget(
                max_chars=self.max_document_chars,
                max_cells=self.max_cells,
                max_columns=self.max_columns,
                max_unpacked_bytes=self.max_unpacked_bytes,
            )
            # Polars releases the GIL, but the calls still block, so they stay off
            # the event loop, where the queries of one batch overlap.  The files
            # are loaded and retyped once, and every query runs against what they
            # turned out to be.
            sources = tuple(
                await gather(
                    lambda item: anyio.to_thread.run_sync(
                        open_source,
                        *item,
                        sheet,
                        skip_above_header,
                        skip_below_header,
                        budget,
                        self.executor,
                    ),
                    resolved,
                )
            )

            # Every query reads the same frames, collected once for the call.
            frames = await anyio.to_thread.run_sync(
                lambda: [source.frame.collect() for source in sources]
            )

            batch = QueryBatch(
                frames=frames,
                sources=sources,
                limit=self.preview_rows
                if queries is None
                else min(limit, self.max_rows),
                max_cell_chars=self.max_cell_chars,
                full_lines=full_lines,
                max_named_columns=self.max_named_columns,
                timeout_seconds=self.timeout_seconds,
                threads=self.threads,
                memory_limit=self.memory_limit,
            )

            async def describe(
                index: int, _share: BatchShare
            ) -> ToolResult[TableResult]:
                return await batch.execute(None, index)

            async def run(query: str, _share: BatchShare) -> ToolResult[TableResult]:
                return await batch.execute(query)

            if queries is None:
                return await serve_batch(
                    range(len(sources)),
                    describe,
                    key=lambda index: sources[index].file_path,
                    concurrency=self.concurrency,
                )

            return await serve_batch(
                queries, run, key=str, concurrency=self.concurrency
            )
