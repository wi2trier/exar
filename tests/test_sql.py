import sqlite3
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
import sqlalchemy as sa
from sqlalchemy.exc import ArgumentError, OperationalError

from exar.errors import Retry
from exar.helpers import effect_of, get_name
from exar.tools import _sql, as_result
from exar.tools._sql import _connection, build_select
from exar.tools.sql import (
    Aggregate,
    Filter,
    HostEngine,
    Order,
    Rows,
    Selection,
    Sql,
    Statement,
)
from exar.typing import ToolSpec


@pytest.fixture
def engine(tmp_path: Path) -> Iterator[sa.Engine]:
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'db.sqlite'}")

    with engine.begin() as conn:
        _ = conn.exec_driver_sql(
            "create table pets (id integer primary key, name text not null, kind text)"
        )
        _ = conn.exec_driver_sql("create table secrets (id integer primary key)")
        _ = conn.exec_driver_sql(
            "insert into pets (name, kind) values ('a|b', 'cat'), ('c', 'dog'), ('d', 'cat')"
        )

    yield engine
    engine.dispose()


def sql(engine: sa.Engine, **statements: Statement) -> Sql:
    return Sql(
        engine=HostEngine("db", func=lambda: engine),
        prefix="sql_",
        max_rows=2,
        tables=("pets",),
        statements=statements,
    )


async def test_explore_and_select(engine: sa.Engine) -> None:
    tools = {
        get_name(tool): tool
        for tool in sql(engine).tools()
        if not isinstance(tool, ToolSpec)
    }

    assert set(tools) == {"sql_tables", "sql_describe", "sql_select"}
    assert {effect_of(tool) for tool in tools.values()} == {"read"}
    assert await tools["sql_tables"]() == "pets"
    described = str(await tools["sql_describe"]("pets"))

    assert described.startswith("CREATE TABLE pets")
    assert "name TEXT NOT NULL" in described and "PRIMARY KEY (id)" in described

    with pytest.raises(Retry, match="unknown table"):
        await tools["sql_describe"]("secrets")

    with pytest.raises(Retry, match="unknown table"):
        await tools["sql_select"]("secrets")

    names = as_result(
        await tools["sql_select"](
            "pets", columns=["name"], order_by=[Order(column="id")]
        )
    )

    assert (
        names.text
        == "| name |\n|---|\n| a\\|b |\n| c |\n\n(cut at 2 rows, narrow the selection)"
    )
    assert names.data == Rows(
        columns=("name",), rows=(("a|b",), ("c",)), truncated=True
    )
    assert (
        as_result(
            await tools["sql_select"](
                "pets",
                group_by=["kind"],
                aggregates=[Aggregate(function="count", alias="n")],
                filters=[Filter(column="kind", op="in", value=["cat", "dog"])],
                order_by=[Order(column="n", descending=True)],
            )
        ).text
        == "| kind | n |\n|---|---|\n| cat | 2 |\n| dog | 1 |"
    )


def test_selection_binds_values_and_refuses_unknown_names() -> None:
    table = sa.Table(
        "pets", sa.MetaData(), sa.Column("id", sa.Integer), sa.Column("name", sa.String)
    )
    injected = "x'; drop table pets; --"
    statement = build_select(
        table,
        Selection(
            table="pets",
            columns=("name",),
            filters=(Filter(column="name", op="=", value=injected),),
            limit=5,
        ),
    )
    compiled = statement.compile()

    assert injected not in str(compiled) and injected in compiled.params.values()

    for selection in (
        Selection(table="pets", columns=("name; drop table pets",), limit=5),
        Selection(
            table="pets", filters=(Filter(column="id", op="in", value=1),), limit=5
        ),
        Selection(
            table="pets",
            columns=("name",),
            aggregates=(Aggregate(function="count", alias="n"),),
            limit=5,
        ),
    ):
        with pytest.raises((Retry, ArgumentError)):
            _ = build_select(table, selection)


async def test_statements_bind_their_parameters_and_declare_their_effect(
    engine: sa.Engine,
) -> None:
    tools = {
        tool.name: tool
        for tool in sql(
            engine,
            rename=Statement(
                sql="update pets set name = :name where id = :id",
                description="Rename a pet.",
                params={"id": "integer", "name": "string"},
                effect="write",
            ),
            named=Statement(
                sql="select id from pets where name = :name",
                description="Find a pet.",
                params={"name": "string"},
            ),
        ).tools()
        if isinstance(tool, ToolSpec)
    }

    assert {name: tool.effect for name, tool in tools.items()} == {
        "sql_rename": "write",
        "sql_named": "read",
    }
    assert tools["sql_rename"].schema["required"] == ["id", "name"]
    assert as_result(await tools["sql_rename"](id=2, name="x")).data == Rows(affected=1)
    assert as_result(await tools["sql_named"](name="x")).text == "| id |\n|---|\n| 2 |"

    with pytest.raises(Retry, match="missing"):
        await tools["sql_named"]()

    (wipe,) = Sql(
        engine=HostEngine("db", func=lambda: engine),
        statements={"wipe": Statement(sql="delete from pets", description="Wipe.")},
    ).tools()

    assert isinstance(wipe, ToolSpec)

    with pytest.raises(Retry, match="readonly"):
        await wipe()


def test_statements_must_declare_what_they_bind(engine: sa.Engine) -> None:
    for statement in (
        Statement(sql="select * from pets where id = :id", description="x"),
        Statement(sql="select * from pets", description="x", params={"id": "integer"}),
    ):
        with pytest.raises(ValueError, match="binds"):
            _ = sql(engine, find=statement).tools()

    with pytest.raises(ValueError, match="tables or statements"):
        _ = Sql(engine=HostEngine("db", func=lambda: engine)).tools()


@pytest.mark.parametrize("dialect", ["mysql+pymysql", "mariadb+pymysql"])
def test_writes_are_refused_on_mysql_and_mariadb(dialect: str) -> None:
    engine = sa.create_engine(f"{dialect}://u@h/db", module=sqlite3)
    host = HostEngine("db", func=lambda: engine)
    write = Statement(sql="delete from pets", description="Delete.", effect="write")

    with pytest.raises(ValueError, match="no timeout for writes"):
        _ = Sql(engine=host, statements={"purge": write}).tools()

    with (
        pytest.raises(ValueError, match="no timeout for writes"),
        _connection(engine, 5, write=True),
    ):
        pass


def test_a_failed_restore_does_not_mask_the_error(
    engine: sa.Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_args: object, **_kwargs: object) -> Callable[[], None]:
        def restore() -> None:
            raise OperationalError("restore", None, Exception("lost"))

        return restore

    monkeypatch.setattr(_sql, "_limit_sqlite", broken)

    with pytest.raises(KeyError, match="original"), _connection(engine, 5, write=False):
        raise KeyError("original")


def test_a_pooled_connection_keeps_its_query_only_setting(engine: sa.Engine) -> None:
    with engine.connect() as conn:
        _ = conn.exec_driver_sql("PRAGMA query_only = ON")

    with _connection(engine, 5, write=False):
        pass

    with engine.connect() as conn:
        assert conn.exec_driver_sql("PRAGMA query_only").scalar_one() == 1


async def test_describe_hides_foreign_keys_to_other_tables(engine: sa.Engine) -> None:
    with engine.begin() as conn:
        _ = conn.exec_driver_sql(
            "create table owners (id integer primary key, secret integer references secrets(id), pet integer references pets(id))"
        )

    tool = Sql(engine=HostEngine("db", func=lambda: engine), tables=("pets", "owners"))
    (describe,) = [t for t in tool.tools() if get_name(t) == "describe"]
    described = str(await describe("owners"))

    assert "REFERENCES pets" in described and "secrets" not in described
