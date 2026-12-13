import asyncio
import zipfile
from pathlib import Path
from unittest.mock import Mock

import pytest

from exar.errors import Retry
from exar.helpers import effect_of, get_name
from exar.ingest.executors import ProcessPool, WorkerCrashed
from exar.memory import Mount
from exar.tools import ItemFailure
from exar.tools.table import Table, frames


def ok[R](item: R | ItemFailure) -> R:
    assert not isinstance(item, ItemFailure)

    return item


def table(path: Path) -> Table:
    return Table(mounts=[Mount(source=path)])


async def test_table_cache_limits_entries_and_skips_oversized_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = frames._Loaded(max_bytes=1024, max_sources=1)
    monkeypatch.setattr(frames, "_LOADED", cache)
    tool = table(tmp_path)

    for name in ("a.csv", "b.csv"):
        (tmp_path / name).write_text("n\n")
        await tool.run([name])

    (tmp_path / "large.csv").write_text("n\n" + "x" * (cache.max_bytes + 1))
    result = await tool.run(["large.csv"])

    assert ok(result.data[0]).total_rows == 1
    assert [source.file_path for source in cache._sources.values()] == ["b.csv"]


async def test_table(tmp_path: Path) -> None:
    (tmp_path / "a.csv").write_text("region,amount\nEU,5\nUS,7\nEU,N/A\n")
    (tmp_path / "a.md").write_text("no table")
    tool = table(tmp_path)

    described = await tool.run(["a.csv"])
    assert ok(described.data[0]).columns == ("region", "amount")
    assert ok(described.data[0]).total_rows == 3
    assert "amount: VARCHAR" in str(described.text)
    assert "mixed text, wrap in TRY_CAST" in str(described.text)

    answered = await tool.run(
        ["a.csv"],
        [
            "SELECT region, SUM(TRY_CAST(amount AS DOUBLE)) AS n FROM t GROUP BY region ORDER BY region",
            "SELECT nope FROM t",
        ],
    )
    rows, failure = answered.data
    assert ok(rows).rows == (("EU", "5.0"), ("US", "7.0"))
    assert isinstance(failure, ItemFailure)
    assert "==> SELECT nope FROM t <==\nfailed: query failed" in str(answered.text)

    with pytest.raises(Retry, match="not a tabular file"):
        await tool.run(["a.md"])

    for query in (
        "SELECT * FROM read_csv('a.csv')",
        f"SELECT * FROM t, \"READ_CSV\"('{tmp_path / 'a.csv'}')",
        "COPY t TO 'out.csv'",
        "SET threads = 64",
        "INSTALL httpfs",
    ):
        with pytest.raises(
            Retry, match="disabled|Cannot change configuration|Permission"
        ):
            await tool.run(["a.csv"], [query])

    allowed = await tool.run(
        ["a.csv"], ["SELECT 'read_only' AS read_count FROM t LIMIT 1"]
    )
    assert ok(allowed.data[0]).rows == (("read_only",),)

    assert (get_name(tool.tool()), effect_of(tool.tool())) == (
        "query_table",
        "read",
    )


async def test_table_clipping_hints_are_per_query(tmp_path: Path) -> None:
    (tmp_path / "a.csv").write_text("n\n1\n")
    tool = Table(mounts=[Mount(source=tmp_path)], max_cell_chars=8, concurrency=1)
    output = await tool.run(
        ["a.csv"], ["SELECT 'abcdefghijklmnop' AS n", "SELECT 'ok' AS n"]
    )

    assert output.text.count("cells clipped at 8 chars") == 1


async def test_table_hints_name_only_mixed_columns(tmp_path: Path) -> None:
    makes = ["a4", "a6", "golf", "polo", "astra", "corsa", "200"]
    (tmp_path / "cars.csv").write_text(
        "make,price\n" + "".join(f"{make},1\n" for make in makes)
    )
    tool = table(tmp_path)

    assert "mixed text" not in str((await tool.run(["cars.csv"])).text)

    with pytest.raises(Retry) as failed:
        await tool.run(["cars.csv"], ["SELECT nope, make FROM t"])

    assert "Table t has the columns: make, price." in str(failed.value)
    assert "TRY_CAST" not in str(failed.value)


async def test_table_guesses_the_header_rows_above_a_blank_header_cell(
    tmp_path: Path,
) -> None:
    (tmp_path / "a.csv").write_text(
        "Title,,\n,,\nname,,qty\nA,x,1\nB,y,2\nC,z,3\nD,w,4\n"
    )

    text = str((await table(tmp_path).run(["a.csv"])).text)

    assert (
        "skip_above_header=2, skip_below_header=0 to name the columns: name, qty"
        in text
    )


async def test_table_queries_blank_and_literal_headers(tmp_path: Path) -> None:
    (tmp_path / "a.csv").write_text("a,,*,^.*$\n1,2,3,4\n")
    tool = table(tmp_path)
    result = await tool.run(["a.csv"], ['SELECT __UNNAMED__1, "*", "^.*$" FROM t'])

    assert ok(result.data[0]).rows == (("2", "3", "4"),)

    with pytest.raises(Retry, match=r'__UNNAMED__1, "\*"'):
        await tool.run(["a.csv"], ["SELECT missing FROM t"])


async def test_table_quotes_hints_by_the_tokens_of_the_query(tmp_path: Path) -> None:
    (tmp_path / "a.csv").write_text("Menge (kg),id\n1,2\n")
    tool = table(tmp_path)

    with pytest.raises(Retry, match=r"as in `SELECT \"Menge \(kg\)\" FROM t`"):
        await tool.run(["a.csv"], ["SELECT Menge (kg) FROM t"])

    with pytest.raises(Retry) as failed:
        await tool.run(["a.csv"], ['SELECT "Menge (kg)", nope FROM t'])

    assert "double-quoted" not in str(failed.value)


async def test_table_interrupts_a_slow_query(tmp_path: Path) -> None:
    (tmp_path / "a.csv").write_text("n\n" + "\n".join(map(str, range(5000))))
    tool = Table(mounts=[Mount(source=tmp_path)], timeout_seconds=0.5)

    with pytest.raises(Retry, match="took longer than 0.5 seconds"):
        await tool.run(["a.csv"], ["SELECT count(*) FROM t, t AS u, t AS v"])


async def test_a_cancelled_query_is_interrupted_before_its_connection_closes(
    tmp_path: Path,
) -> None:
    (tmp_path / "a.csv").write_text("n\n" + "\n".join(map(str, range(5000))))
    tool = table(tmp_path)
    # cancelled natively, as pydantic-ai cancels the task of a tool
    query = asyncio.ensure_future(
        tool.run(["a.csv"], ["SELECT count(*) FROM t, t AS u, t AS v"])
    )
    await asyncio.sleep(0.5)
    _ = query.cancel()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(query, 5)


async def test_table_coercion(tmp_path: Path) -> None:
    (tmp_path / "a.csv").write_text(
        "aware,bad,phone,exp,word,big,num\n"
        "2024-01-02T10:00:00+02:00,2024-13-45 10:00:00,+4915112345,12E3,Inf,"
        f"{'1' * 41},1.5\n"
        "2024-01-02T10:00:00Z,2024-01-02 10:00:00,+4915112346,1E3,NaN,2,2\n"
    )
    result = ok((await table(tmp_path).run(["a.csv"])).data[0])

    assert dict(zip(result.columns, result.dtypes, strict=True)) == {
        "aware": "TIMESTAMP WITH TIME ZONE",
        "bad": "VARCHAR",
        "phone": "VARCHAR",
        "exp": "VARCHAR",
        "word": "VARCHAR",
        "big": "VARCHAR",
        "num": "DOUBLE",
    }


async def test_table_refuses_a_delimited_file_beyond_its_budget(tmp_path: Path) -> None:
    (tmp_path / "a.csv").write_bytes("name\nM\xfcller\n".encode("cp1252") * 3)
    tool = Table(mounts=[Mount(source=tmp_path)], max_document_chars=20)

    with pytest.raises(Retry, match="too large"):
        await tool.run(["a.csv"])

    assert "decoded from" in str((await table(tmp_path).run(["a.csv"])).text)


async def test_table_reads_a_workbook_with_an_empty_column(tmp_path: Path) -> None:
    xlsxwriter = pytest.importorskip("xlsxwriter")

    with xlsxwriter.Workbook(tmp_path / "gap.xlsx") as book:
        sheet = book.add_worksheet()
        sheet.write_row(0, 0, ["a", None, "c"])
        sheet.write_row(1, 0, [1, None, 3])

    with ProcessPool(1, timeout=30, max_tasks=1) as pool:
        executor = Mock(wraps=pool)
        tool = Table(mounts=[Mount(source=tmp_path)], executor=executor)
        described = await tool.run(["gap.xlsx"])
        executor.submit.side_effect = WorkerCrashed()
        cached = await tool.run(["gap.xlsx"], ["SELECT c FROM t"])

        assert ok(cached.data[0]).rows == (("3",),)
        executor.submit.assert_called_once()

        with pytest.raises(Retry, match="worker"):
            await tool.run(["gap.xlsx"], sheet="Sheet1")

    assert ok(described.data[0]).columns == ("a", "c")


async def test_table_refuses_a_workbook_that_unpacks_beyond_its_budget(
    tmp_path: Path,
) -> None:
    with zipfile.ZipFile(tmp_path / "bomb.xlsx", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("xl/worksheets/sheet1.xml", b"\0" * 1_000_000)

    tool = Table(mounts=[Mount(source=tmp_path)], max_unpacked_bytes=10_000)

    with pytest.raises(Retry, match="unpacks to 1000000 bytes"):
        await tool.run(["bomb.xlsx"])


async def test_table_refuses_tables_that_decode_beyond_their_budget(
    tmp_path: Path,
) -> None:
    pl = pytest.importorskip("polars")
    rows = "".join(
        f'<row r="{n}"><c r="A{n}"><v>{n}</v></c><c r="B{n}"><v>{n}</v></c></row>'
        for n in range(1, 1502)
    )
    sheet = (
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"<sheetData>{rows}</sheetData></worksheet>"
    )

    with zipfile.ZipFile(tmp_path / "dense.xlsx", "w") as archive:
        archive.writestr(
            "[Content_Types].xml",
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/></Types>',
        )
        archive.writestr(
            "_rels/.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>',
        )
        archive.writestr(
            "xl/workbook.xml",
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            '<sheets><sheet name="s" sheetId="1" r:id="rId1"/></sheets></workbook>',
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/></Relationships>',
        )
        archive.writestr("xl/worksheets/sheet1.xml", sheet)

    with zipfile.ZipFile(tmp_path / "binary.xlsb", "w") as archive:
        archive.writestr("xl/workbook.bin", b"")

    pl.DataFrame({"a": [7] * 5000}).write_parquet(tmp_path / "long.parquet")
    pl.DataFrame({"id": [1], "tags": [[1, 2]]}).write_parquet(
        tmp_path / "nested.parquet"
    )
    tool = Table(mounts=[Mount(source=tmp_path)], max_cells=2000)

    for name, reason in [
        ("dense.xlsx", "3000 cells"),
        ("long.parquet", "5000 cells"),
    ]:
        with pytest.raises(Retry, match=reason):
            await tool.run([name])

    with pytest.raises(Retry, match="could not read the table"):
        await tool.run(["binary.xlsb"])

    nested = await tool.run(["nested.parquet"], ["SELECT * FROM t"])
    assert ok(nested.data[0]).columns == ("id",)
    assert "nested columns left out: tags" in str(nested.text)

    (tmp_path / "wide.csv").write_text("a,b,c\n1,2,3\n")

    with pytest.raises(Retry, match="3 columns"):
        await Table(mounts=[Mount(source=tmp_path)], max_columns=2).run(["wide.csv"])

    with pytest.raises(Retry, match="3 cells"):
        await Table(mounts=[Mount(source=tmp_path)], max_cells=2).run(["wide.csv"])


def test_queries_reach_no_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    duckdb = pytest.importorskip("duckdb")
    from exar.tools.table._table import _connect

    monkeypatch.chdir(tmp_path)

    with (
        _connect([], 1, "64MB") as connection,
        pytest.raises(duckdb.PermissionException),
    ):
        _ = connection.execute("COPY (SELECT 1) TO '.tmp/planted.csv'")


def test_queries_reveal_no_home() -> None:
    pytest.importorskip("duckdb")
    from exar.tools.table._table import _connect

    with _connect([], 1, "64MB") as connection:
        directory = connection.execute("SELECT current_setting('secret_directory')")

        assert directory.fetchone() == ("/nonexistent",)


async def test_table_reloads_a_replaced_file(tmp_path: Path) -> None:
    tool = table(tmp_path)
    (tmp_path / "a.csv").write_text("n\n1\n")
    first = await tool.run(["a.csv"], ["SELECT n FROM t"])
    (tmp_path / "b.csv").write_text("n\n2\n")
    (tmp_path / "b.csv").replace(tmp_path / "a.csv")
    second = await tool.run(["a.csv"], ["SELECT n FROM t"])

    assert ok(first.data[0]).rows == (("1",),)
    assert ok(second.data[0]).rows == (("2",),)
