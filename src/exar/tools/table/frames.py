"""Loads files as typed frames, which types what a file stores as text and guesses the header rows of a sheet."""

from collections import Counter, OrderedDict
from collections.abc import Callable, Hashable, Mapping, Sequence
from copy import replace
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from threading import Lock

import polars as pl
import polars.selectors as cs

from ..._shared.bounded import zip_size
from ...errors import Retry
from ...memory.mounts import Mount
from ..common import check_read_budget, read_bytes_or_retry, read_text_or_retry
from ..formats import DELIMITERS
from .result import HeaderGuess, QueriedTable, TextColumn

__all__ = ["Budget", "Source", "open_source", "polars_message"]

_LEADING_ZERO = r"^[+-]?0\d"
"""Zero-padded digits are an identifier (a zip code, an EAN), not a number."""

_DATETIME = r"^\d{4}-\d{1,2}-\d{1,2}[ T]\d"
"""The shape of a timestamp, which keeps looser text from parsing as one."""

_OFFSET = r"(?:[Zz]|[+-]\d{2}(?::?\d{2})?)$"
"""The end of a timestamp that names its UTC offset."""

_INTEGER = r"^-?\d+$"
_DECIMAL = r"^-?\d*\.?\d+$"
"""Plain digits only, since a sign, an exponent, `inf`, or `nan` marks an identifier or a code."""

_EXACT_DIGITS = 15
"""Digits a float holds exactly, past which a value would reach a query rounded."""

_UNPARSED_SAMPLE = 3
"""Distinct unparsable values named per column, enough to say what they are."""

_UNNAMED_EXCEL = "__UNNAMED__"
"""How Polars names a spreadsheet column whose header cell is blank, with the column index appended."""

_CACHED_BYTES = 512 * 2**20
"""Memory that the loaded files kept for the next call may hold together."""

_HEADER_SCAN = 10
"""Leading rows a header guess may span, past which they are data gone odd."""


def polars_message(exc: pl.exceptions.PolarsError) -> str:
    """Polars' message as a sentence, without the plan dump nothing acts on.

    >>> polars_message(pl.exceptions.SQLInterfaceError(
    ...     "unsupported function 'instr'\\n\\nResolved plan until failure:\\n\\nDF"
    ... ))
    "unsupported function 'instr'."
    """
    text = str(exc).partition("Resolved plan until failure:")[0].rstrip()

    return text if text.endswith((".", "?", "!")) else f"{text}."


@dataclass(slots=True, frozen=True)
class _Coercion:
    """A dtype a text column takes on when every one of its values is one."""

    dtype: pl.DataType
    sql: str
    """The name of the dtype as DuckDB, which runs the queries, spells it."""

    convert: Callable[[pl.Expr], pl.Expr]
    numeric: bool = False
    """Whether one zero-padded value rules this dtype out for the column."""

    def matches(self, text: pl.Expr) -> pl.Expr:
        """Whether a value becomes this dtype, tested without ever raising."""
        return self.convert(text).is_not_null()


def _numeric(dtype: pl.DataType, sql: str, shape: str) -> _Coercion:
    """Build the coercion to *dtype*, which only plain digits of *shape* take."""

    def convert(text: pl.Expr) -> pl.Expr:
        exact = text.str.count_matches(r"\d") <= _EXACT_DIGITS

        return pl.when(
            text.str.contains(shape) & (exact if dtype.is_float() else True)
        ).then(text.cast(dtype, strict=False))

    return _Coercion(dtype, sql, convert, numeric=True)


def _datetime(*, aware: bool) -> _Coercion:
    """Build the coercion to a timestamp, in UTC when the values name an offset and naive when none does."""

    def convert(text: pl.Expr) -> pl.Expr:
        named = text.str.contains(_OFFSET)
        parsed = text.str.to_datetime(time_zone="UTC", strict=False)

        return pl.when(
            text.str.contains(_DATETIME) & (named if aware else ~named)
        ).then(parsed if aware else parsed.dt.replace_time_zone(None))

    return _Coercion(
        pl.Datetime(time_zone="UTC" if aware else None),
        "TIMESTAMP WITH TIME ZONE" if aware else "TIMESTAMP",
        convert,
    )


def _boolean(text: pl.Expr) -> pl.Expr:
    """Parse the two boolean literals Polars infers from delimited files."""
    return text.str.to_lowercase().replace_strict(
        {"true": True, "false": False}, default=None, return_dtype=pl.Boolean
    )


_COERCIONS = (
    # Integers wider than an Int64 stay text, an identifier rather than a number,
    # since the float that would hold them rounds them.
    _numeric(pl.Int64(), "BIGINT", _INTEGER),
    _numeric(pl.Float64(), "DOUBLE", _DECIMAL),
    # An explicit format rejects an impossible day that a shape test would
    # wave through, and still reads a single-digit month.
    _Coercion(
        pl.Date(), "DATE", lambda text: text.str.to_date("%Y-%m-%d", strict=False)
    ),
    _datetime(aware=False),
    _datetime(aware=True),
    _Coercion(pl.Boolean(), "BOOLEAN", _boolean),
)
"""Tried in order, so the narrowest dtype that fits every value wins."""


def _text(name: str) -> pl.Expr:
    """Address a text column with its surrounding whitespace dropped."""
    return cs.by_name(name).str.strip_chars()


def _filled(text: pl.Expr) -> pl.Expr:
    """Whether a text cell holds a value, as an empty one reads as missing."""
    return text.is_not_null() & text.ne("")


def _label(cell: str | None) -> str | None:
    """A cell as a column name, ``None`` for a blank one.

    >>> _label("  Menge "), _label(" "), _label(None)
    ('Menge', None, None)
    """
    return (cell or "").strip() or None


@dataclass(slots=True, frozen=True, kw_only=True)
class Budget:
    """What a file may hold to be loaded, the fields of `exar.tools.table.Table` of the same names."""

    max_chars: int
    max_cells: int
    max_columns: int
    max_unpacked_bytes: int


@dataclass(slots=True, frozen=True, kw_only=True)
class Source:
    """A loaded table, with what the loading discovered about it."""

    frame: pl.LazyFrame
    labels: tuple[str | None, ...]
    """Each column's name, None where its header cell was blank."""

    file_path: str = ""
    sheet: str | None = None
    sheets: tuple[str, ...] = ()
    encoding: str | None = None
    text_columns: tuple[TextColumn, ...] = ()
    """Text columns whose values parse as another type, a mixed one still text and one a query has to cast."""

    report_complete: bool = True
    """Whether losslessly converted text columns should be reported."""

    skip_above_header: int = 0
    skip_below_header: int = 0
    """The header rows the frame was loaded with, which a guess counts from."""

    header_guess: HeaderGuess | None = None
    nested: tuple[str, ...] = ()
    """The nested columns of a parquet file, which the frame leaves out."""

    size: int = 0
    """Bytes the loaded file holds in memory, the packed ones of a lazy scan."""

    @property
    def columns(self) -> tuple[str, ...]:
        """Every column name, as the loaded frame declares them."""
        return tuple(self.frame.collect_schema().names())

    def queried(self, name: str) -> QueriedTable:
        """Describe this table as the result reports it, under its SQL name."""
        return QueriedTable(
            name=name,
            file_path=self.file_path,
            sheet=self.sheet,
            sheets=self.sheets,
            encoding=self.encoding,
            text_columns=self.text_columns,
            header_guess=self.header_guess,
            nested=self.nested,
        )


def _column_counts(name: str) -> pl.Expr:
    """The value counts one text column is judged by, as a struct of its own named by the column.

    Its fields are `total`, `padded` for the zero-padded values, and the values each coercion parses by its SQL dtype.
    """
    text = _text(name)
    filled = _filled(text)

    return pl.struct(
        [
            filled.sum().alias("total"),
            (filled & text.str.contains(_LEADING_ZERO)).sum().alias("padded"),
            *(
                (filled & coercion.matches(text)).sum().alias(coercion.sql)
                for coercion in _COERCIONS
            ),
        ]
    ).alias(name)


def _lead(name: str, coercion: _Coercion) -> pl.Expr:
    """Rows above a column's first parsing value, if every other value sits there.

    Null for a column with an unparsed value further down, which is mixed data
    rather than header rows spilled into it.
    """
    text = _text(name)
    filled = _filled(text)
    parses = filled & coercion.matches(text)
    unparsed = filled & ~parses
    # Not `arg_max`, whose pick among ties is unspecified and is the last one
    # on the streaming engine once it splits the column across threads.
    first = pl.int_range(pl.len()).filter(parses).min()

    # The first parsing row is not unparsed itself, so the running count there
    # is every unparsed value above it.
    return pl.when(unparsed.cum_sum().get(first) == unparsed.sum()).then(first)


@dataclass(slots=True, frozen=True, kw_only=True)
class _Leading:
    """What the first rows of a table say about where its header ends."""

    leads: tuple[int | None, ...] = ()
    """Each mixed column's `_lead`."""

    rows: tuple[tuple[str | None, ...], ...] = ()
    """The first rows as text, as far as a header guess may reach."""


def _with_unparsed(
    frame: pl.LazyFrame, typed: Sequence[tuple[TextColumn, _Coercion]]
) -> tuple[tuple[tuple[TextColumn, _Coercion], ...], _Leading]:
    """Attach a sample of the values each mixed column could not parse.

    One collect for all of them rather than one apiece, and only for the
    columns that fell short: a column every value parsed in has nothing to
    sample.  Sorted so the same file always names the same values.  What a
    header guess reads of the first rows rides the same collect.
    """
    mixed = [pair for pair in typed if not pair[0].complete]

    if not mixed:
        return tuple(typed), _Leading()

    # One column per frame, aliased so the filter and the read address it by a
    # name no source column can shadow.
    sample = "value"
    value = pl.col(sample)
    leads, head, *sampled = pl.collect_all(
        [
            frame.select(
                _lead(column.name, coercion).alias(str(index))
                for index, (column, coercion) in enumerate(mixed)
            ),
            frame.head(_HEADER_SCAN).select(pl.all().cast(pl.String)),
            *(
                frame.select(_text(column.name).alias(sample))
                .filter(_filled(value) & ~coercion.matches(value))
                .unique()
                .sort(sample)
                .head(_UNPARSED_SAMPLE)
                for column, coercion in mixed
            ),
        ]
    )
    values = {
        column.name: tuple(collected[sample].to_list())
        for (column, _), collected in zip(mixed, sampled, strict=True)
    }

    return tuple(
        (replace(column, unparsed=values.get(column.name, ())), coercion)
        for column, coercion in typed
    ), _Leading(leads=leads.row(0), rows=tuple(head.rows()))


def _header_guess(source: Source, leading: _Leading) -> HeaderGuess | None:
    """Guess the header rows when the unparsed values crowd the first rows.

    Taken only when most mixed columns agree, at the lead they share most,
    since one sparse column starts its values late and one odd cell is not a
    header.  The names are the row among the leading ones, the loaded header
    included, that fills the most cells, the first of equals: a title or group
    row fills fewer, and a units row repeats the names' gaps.
    """
    counts = Counter(lead for lead in leading.leads if lead)

    if 2 * counts.total() <= len(leading.leads):
        return None

    top = max(counts.values())
    lead = min(lead for lead, count in counts.items() if count == top)

    if lead > _HEADER_SCAN:
        return None

    rows = [
        source.labels,
        *leading.rows[:lead],
    ]
    filled = [sum(1 for cell in row if _label(cell)) for row in rows]
    best = filled.index(max(filled))
    above, below = source.skip_above_header, source.skip_below_header

    if best:
        above, below = above + below + best, lead - best
    else:
        below += lead

    return HeaderGuess(
        skip_above_header=above,
        skip_below_header=below,
        names=tuple(label for cell in rows[best] if (label := _label(cell))),
    )


MAX_STRAY_TEXT = 5
"""Most cells of text a column of fewer numbers holds and still counts as mixed rather than as text."""


def _typed(
    counts: Mapping[str, Mapping[str, int]],
) -> list[tuple[TextColumn, _Coercion]]:
    """The best parsing dtype of each text column from its `_column_counts` by name, none if nothing parses."""
    typed: list[tuple[TextColumn, _Coercion]] = []

    for name, count in counts.items():
        # One zero-padded value makes the whole column an identifier, so it is
        # neither retyped nor reported as a number a cast would recover.
        hits = [
            0 if coercion.numeric and count["padded"] else count[coercion.sql]
            for coercion in _COERCIONS
        ]
        # ``max`` keeps the first of equal counts, so a whole number stays one.
        rank = max(range(len(hits)), key=hits.__getitem__)

        # A column of text is not a typing problem to report: a name, a note,
        # and a `1,5` decimal comma are one thing to every test here, and
        # flagging them would put a hint on every string column of every
        # table.  Nor is a model name such as `200` among `a4` and `a6`, so a
        # column counts as mixed only where its numbers outweigh its text, or
        # its text is a few stray cells such as header rows or an `N/A`.
        unparsed = count["total"] - hits[rank]

        if not hits[rank] or (unparsed > hits[rank] and unparsed > MAX_STRAY_TEXT):
            continue

        coercion = _COERCIONS[rank]
        column = TextColumn(
            name=name,
            dtype=coercion.sql,
            parsed=hits[rank],
            total=count["total"],
        )
        typed.append((column, coercion))

    return typed


def _coerce(source: Source) -> Source:
    """Retype every text column whose values all parse as one other dtype.

    A CSV column of numbers that one ``N/A`` keeps as text, or a spreadsheet
    that hands out its dates as strings, is what otherwise turns a plain
    ``SUM`` or ``WHERE`` into a dtype error and a ``TRY_CAST`` retry.  The
    conversion is applied only when it loses nothing: every non-empty value
    parses, so no cell silently becomes null, and a zero-padded identifier is
    never mistaken for a number.  An empty cell reads as a missing value,
    which is what it means in every format here.

    A column that falls short is recorded with the count that did parse and a
    sample of what did not, so a genuinely mixed one is reported before a query
    fails over it, not after.  When those values sit in the first rows, the
    header rows that would drop them are guessed.
    """
    frame = source.frame
    names = [
        name for name, dtype in frame.collect_schema().items() if dtype == pl.String
    ]

    if not names:
        return source

    counts = frame.select(map(_column_counts, names)).collect().row(0, named=True)
    typed = _typed(counts)
    sampled, leading = _with_unparsed(frame, typed)
    text_columns = tuple(
        column for column, _ in sampled if source.report_complete or not column.complete
    )

    return replace(
        source,
        frame=frame.with_columns(
            coercion.convert(_text(column.name)).alias(column.name)
            for column, coercion in sampled
            if column.complete
        ),
        text_columns=text_columns,
        header_guess=_header_guess(source, leading),
    )


def _labelled(columns: Sequence[str], header: pl.DataFrame) -> tuple[str | None, ...]:
    """The `columns` of a frame with None for each whose cell in the one-row `header`, read without names, is blank."""
    cells = header.select(pl.all().cast(pl.String)).row(0)

    return tuple(
        column if _label(cell) else None
        for column, cell in zip(columns, cells, strict=True)
    )


def _distinct(labels: Sequence[str | None]) -> tuple[str, ...]:
    """Name blank and duplicate columns without taking another column's name.

    >>> _distinct(["a", "b", "a"])
    ('a', 'b', 'a_duplicated_0')
    >>> _distinct([None, "__UNNAMED__0", "__UNNAMED__0_duplicated_0"])
    ('__UNNAMED__0_duplicated_1', '__UNNAMED__0', '__UNNAMED__0_duplicated_0')
    """
    reserved = set(labels)
    distinct: dict[str, None] = {}

    for i, label in enumerate(labels):
        name = base = label or f"{_UNNAMED_EXCEL}{i}"
        suffix = 0

        while name in distinct or (name != label and name in reserved):
            name = f"{base}_duplicated_{suffix}"
            suffix += 1

        distinct[name] = None

    return tuple(distinct)


def _rehead(source: Source, above: int, below: int) -> Source:
    """Take the column names *above* rows down and drop *below* rows under them.

    Done on the loaded frame rather than by the readers, so a spreadsheet and a
    delimited file count rows alike, as the sample shows them: the loaded
    header first, an empty spreadsheet row not at all.
    """
    if not above and not below and all(source.labels):
        return source

    frame = source.frame
    labels = source.labels

    if above:
        cells = frame.slice(above - 1, 1).select(pl.all().cast(pl.String)).collect()

        if cells.is_empty():
            raise Retry(
                f"skip_above_header={above} skips every row of '{source.file_path}'"
            )

        labels = tuple(_label(cell) for cell in cells.row(0))

    if above or not all(labels):
        names = _distinct(labels)
        frame = frame.rename(dict(zip(source.columns, names, strict=True)))
        source = replace(
            source,
            labels=tuple(
                None if label is None else name
                for label, name in zip(labels, names, strict=True)
            ),
        )

    return replace(
        source,
        frame=frame.slice(above + below),
        skip_above_header=above,
        skip_below_header=below,
    )


def _check_columns(file_path: str, columns: int, max_columns: int) -> None:
    """Refuses a table of more columns than the budget allows, whose typing takes time quadratic in them.

    Raises:
        Retry: If the table holds too many columns.
    """
    if columns > max_columns:
        raise Retry(
            f"'{file_path}' is too wide to query here ({columns} columns, "
            f"and one table may hold at most {max_columns})."
        )


def _check_cells(file_path: str, cells: int, max_cells: int) -> None:
    """Refuses a table of more cells than the budget allows, known before it is decoded.

    Raises:
        Retry: If the table holds too many cells.
    """
    if cells > max_cells:
        raise Retry(
            f"'{file_path}' is too large to query here ({cells} cells, "
            f"and one table may hold at most {max_cells})."
        )


def _load_parquet(data: bytes, file_path: str, budget: Budget) -> Source:
    """A lazy scan of a parquet file, which decodes only the columns and row groups a step projects.

    Run-length and dictionary encoding pack any number of cells into a few bytes,
    so the rows its metadata declare times its columns are bounded before anything is decoded,
    and a query over the decoded frame runs within the memory limit of DuckDB.
    A nested column is left out, since a single row of it may unpack to any number of values, which no metadata bound.
    """
    frame = pl.scan_parquet(data)
    schema = frame.collect_schema()
    nested = tuple(name for name, dtype in schema.items() if dtype.is_nested())
    rows: int = frame.select(pl.len()).collect().item()
    _check_cells(file_path, rows * (len(schema) - len(nested)), budget.max_cells)

    return Source(
        frame=frame.drop(nested),
        labels=tuple(name for name in schema if name not in nested),
        file_path=file_path,
        nested=nested,
        size=len(data),
    )


def _check_workbook(data: bytes, file_path: str, budget: Budget) -> None:
    """Refuses a zipped workbook, such as an xlsx, whose parts unpack to more bytes than the budget allows, before it is decoded.

    A workbook that is no zip, such as an xls, is left to the check of its packed size.
    A sparse sheet of a few packed bytes still decodes into a table of the cells that its farthest value reaches,
    which only the cells of the decoded table bound, so a host that decodes untrusted workbooks runs the tool in a worker with a memory limit.

    Raises:
        Retry: If the workbook unpacks beyond the budget.
    """
    try:
        unpacked = zip_size(data)
    except ValueError:
        return

    if unpacked > budget.max_unpacked_bytes:
        raise Retry(
            f"'{file_path}' is too large to query here (it unpacks to {unpacked} bytes, "
            f"and one workbook may unpack to at most {budget.max_unpacked_bytes})."
        )


def _load_excel(
    data: bytes, file_path: str, sheet: str | None, budget: Budget
) -> Source:
    """Load one worksheet within the budget and retain the workbook's sheet names."""
    # Deferred, since only spreadsheets need it.
    import fastexcel

    _check_workbook(data, file_path, budget)

    try:
        sheets = tuple(fastexcel.read_excel(data).sheet_names)
    except fastexcel.FastExcelError as error:
        raise Retry(f"could not read the table: {error}.") from error

    if sheet is not None and sheet not in sheets:
        raise Retry(
            f"'{file_path}' has no sheet named '{sheet}'. "
            f"Available sheets: {', '.join(sheets)}."
        )

    name = sheet if sheet is not None else sheets[0]
    # Reading through Polars rather than off `book` narrows a column of whole
    # numbers back to an integer, which Excel stores as a double either way.
    frame = pl.read_excel(data, sheet_name=name, infer_schema_length=None)
    _check_cells(file_path, frame.height * frame.width, budget.max_cells)

    return Source(
        frame=frame.lazy(),
        labels=tuple(
            None if column.startswith(_UNNAMED_EXCEL) else column
            for column in frame.columns
        ),
        file_path=file_path,
        sheet=name,
        sheets=sheets,
        size=int(frame.estimated_size()),
    )


def _load(
    mount: Mount, local: str, file_path: str, sheet: str | None, budget: Budget
) -> Source:
    """Load the file at *local* of *mount* as a frame, however its format has to be read.

    The file is read once through no symlink within the bytes `max_chars` allows, so every query reads it from memory.
    A parquet file holds at most `max_cells` cells, and a larger one is refused before it is decoded,
    and a workbook or a delimited file as soon as it is decoded or parsed.
    Every table holds at most `max_columns` columns, checked before its columns are typed.
    A delimited file is decoded whole within `max_chars`, every encoding alike,
    and a larger one refused, then parsed once.
    """
    suffix = PurePosixPath(local).suffix.lower()

    if suffix not in DELIMITERS:
        data = read_bytes_or_retry(
            mount,
            local,
            file_path,
            lambda size: check_read_budget(file_path, size, budget.max_chars),
        )

        if suffix == ".parquet":
            return _load_parquet(data, file_path, budget)

        return _load_excel(data, file_path, sheet, budget)

    decoded = read_text_or_retry(mount, local, file_path, budget.max_chars)

    if len(decoded.text) > budget.max_chars:
        raise Retry(
            f"'{file_path}' is too large to query here ({len(decoded.text)} characters, "
            f"and one table may hold at most {budget.max_chars})."
        )

    text = decoded.text.encode()
    frame = pl.read_csv(text, separator=DELIMITERS[suffix], infer_schema=False)
    header = pl.read_csv(
        text,
        separator=DELIMITERS[suffix],
        has_header=False,
        infer_schema=False,
        n_rows=1,
    )
    _check_cells(file_path, frame.height * frame.width, budget.max_cells)

    return Source(
        frame=frame.lazy(),
        labels=_labelled(frame.columns, header),
        file_path=file_path,
        encoding=decoded.encoding,
        report_complete=False,
        size=int(frame.estimated_size()),
    )


def _open(
    file_path: str,
    mount: Mount,
    local: str,
    sheet: str | None,
    above: int,
    below: int,
    budget: Budget,
) -> Source:
    """Load, rehead, and retype the file.

    Loading parses a file whole, so one that cannot be read fails now rather
    than mid-query, and the query phase is left with only its own failures to report.
    """
    try:
        loaded = _load(mount, local, file_path, sheet, budget)
        _check_columns(file_path, len(loaded.columns), budget.max_columns)

        return _coerce(_rehead(loaded, above, below))

    except pl.exceptions.PolarsError as exc:
        raise Retry(f"could not read the table: {polars_message(exc)}") from exc


@dataclass(slots=True)
class _Loaded:
    """The files loaded lately, kept for the next call, which asks about the same few files again and again.

    Bound the number of sources too, since an empty frame reports zero bytes.
    """

    max_bytes: int
    max_sources: int = 16
    _sources: OrderedDict[Hashable, Source] = field(default_factory=OrderedDict)
    _lock: Lock = field(default_factory=Lock)

    def get(self, key: Hashable, load: Callable[[], Source]) -> Source:
        """The source of the key, loaded with `load` unless it is kept."""
        with self._lock:
            if (source := self._sources.get(key)) is not None:
                self._sources.move_to_end(key)

                return source

        source = load()

        with self._lock:
            self._sources[key] = source

            while (
                len(self._sources) > self.max_sources
                or sum(kept.size for kept in self._sources.values()) > self.max_bytes
            ):
                _ = self._sources.popitem(last=False)

        return source


_LOADED = _Loaded(max_bytes=_CACHED_BYTES)


def open_source(
    file_path: str,
    mount: Mount,
    local: str,
    sheet: str | None,
    above: int,
    below: int,
    budget: Budget,
) -> Source:
    """Load, rehead, and retype the file, as `_open` does, reusing an earlier load of a file that did not change.

    The modification time, change time, size, and inode key the reuse, so a replaced file or changed permissions load again, and a file that is gone meanwhile is refused with `Retry`.
    """
    status = mount.stat(local)

    if status is None:
        raise Retry(f"'{file_path}' cannot be read.")

    key = (file_path, mount, local, sheet, above, below, budget)

    return _LOADED.get(
        (*key, status.st_mtime_ns, status.st_ctime_ns, status.st_size, status.st_ino),
        lambda: _open(*key),
    )
