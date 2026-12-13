import errno
import os
from collections.abc import Callable, Mapping, Sequence
from copy import replace
from pathlib import Path
from uuid import UUID

import anyio.lowlevel
import pytest

from exar.agents import run
from exar.errors import Conflict, Refused, Retry
from exar.helpers import effect_of, frozendict, gather
from exar.memory import (
    Document,
    Gated,
    InMemory,
    Mount,
    Mounted,
    memory_tools,
)
from exar.memory.mounts import MAX_FILE_BYTES
from exar.policy import Effect, allow_all
from exar.tools import to_spec
from exar.tools.files import file_tools
from exar.typing import Action, Add, Edit, Remove, RunConfig, ToolResult, Update


def note(key: str, text: str, **meta: str | float) -> Update[str, Document]:
    return Update(
        key=key, value=Document(text=text, meta=frozendict(meta)), reason="test"
    )


async def test_in_memory_memory() -> None:
    memory = InMemory[int, str](key_type=int, entries={0: "red apple"})
    added = Add(value="green apple", reason="seen", rule="duplicate", related=(0,))
    changes = await memory.write([added])

    assert changes == [replace(added, key=1)]
    assert [hit.key for hit in await memory.search("green apple")] == [1, 0]
    assert await memory.read([0, 5]) == {0: "red apple"}

    with pytest.raises(Conflict):
        await memory.write([Remove(key=0, reason="old")], expected={0: "x"})


async def test_gated_memory() -> None:
    approved: list[Action] = []

    async def approve(action: Action) -> bool:
        approved.append(action)

        return action.target == "a"

    inner = InMemory[str, str](
        key_type=str,
        new_keys=lambda taken, count: [f"k{len(taken) + i}" for i in range(count)],
    )
    memory = Gated(memory=inner, policy=Effect(), name="notes")

    async def write(key: str) -> None:
        await memory.write([Update(key=key, value=key, reason="r")])

    await run(write, "a", RunConfig(policy=allow_all, approve=approve))

    with pytest.raises(Refused):
        await run(write, "b", RunConfig(policy=allow_all, approve=approve))

    with pytest.raises(Refused):
        await write("c")

    assert await inner.read(["a", "b", "c"]) == {"a": "a"}
    assert [(a.name, a.target) for a in approved] == [("notes", "a"), ("notes", "b")]

    changes = await inner.write([Add(value="x", reason="r")])

    assert changes[0].key == "k1"


class SlowIndex(InMemory[str, Document]):
    """An index whose writes suspend, as one of a database does."""

    async def write(
        self,
        changes: Sequence[Edit[str, Document]],
        /,
        *,
        expected: Mapping[str, Document] | None = None,
    ) -> list[Edit[str, Document]]:
        await anyio.lowlevel.checkpoint()

        return await super().write(changes, expected=expected)


async def test_file_memory_syncs_a_mount_at_a_time(tmp_path: Path) -> None:
    (tmp_path / "lake.md").write_text("The lake is calm")
    memory = Mounted(
        mounts=[Mount(source=tmp_path, target="/notes")],
        indexes={"/notes": SlowIndex(key_type=str)},
    )
    await memory.sync("/notes")
    (tmp_path / "lake.md").unlink()
    first, second = await gather(lambda _: memory.sync("/notes"), range(2))

    assert [c.op for c in [*first, *second]] == ["remove"]


async def test_file_memory_skips_unreadable_files_once_and_keeps_them_on_transient_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "bin.md").write_bytes(b"\xff\xfe")
    (tmp_path / "lake.md").write_text("The lake is calm")
    index = InMemory[str, Document](key_type=str)
    mount = Mount(source=tmp_path, target="/notes")
    memory = Mounted(mounts=[mount], indexes={"/notes": index})
    reads: list[str] = []
    read_bytes = Mount.read_bytes

    def counting(
        self: Mount, local: str, check: Callable[[int], None] | None = None, /
    ) -> bytes:
        reads.append(local)

        return read_bytes(self, local, check)

    monkeypatch.setattr(Mount, "read_bytes", counting)
    await memory.sync("/notes")
    await memory.sync("/notes")

    assert reads == ["bin.md", "lake.md"]

    def failing(
        self: Mount, local: str, check: Callable[[int], None] | None = None, /
    ) -> bytes:
        raise OSError(errno.EIO, "transient")

    monkeypatch.setattr(Mount, "read_bytes", failing)
    (tmp_path / "lake.md").write_text("The lake is wavy")

    with pytest.raises(OSError, match="transient"):
        await memory.sync("/notes")

    assert await index.keys() == ["/notes/lake.md"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads files of any mode")
async def test_file_memory_reads_a_skipped_file_again_once_its_mode_allows(
    tmp_path: Path,
) -> None:
    path = tmp_path / "lake.md"
    path.write_text("The lake is calm")
    path.chmod(0)
    index = InMemory[str, Document](key_type=str)
    memory = Mounted(
        mounts=[Mount(source=tmp_path, target="/notes")], indexes={"/notes": index}
    )
    await memory.sync("/notes")

    assert await index.keys() == []

    path.chmod(0o644)
    await memory.sync("/notes")

    assert await index.keys() == ["/notes/lake.md"]


@pytest.mark.parametrize("nested_first", [False, True])
async def test_nested_mount_owns_its_whole_path(
    tmp_path: Path, nested_first: bool
) -> None:
    parent = Mount(source=tmp_path / "outer", target="/notes")
    child = Mount(source=tmp_path / "inner", target="/notes/team")
    (parent.source / "team").mkdir(parents=True)
    (parent.source / "team" / "doc.md").write_text("outer")
    child.source.mkdir()
    path = child.source / "doc.md"
    path.write_text("inner")
    key = "/notes/team/doc.md"
    mounts = [child, parent] if nested_first else [parent, child]
    memory = Mounted(mounts=mounts)

    assert await memory.keys() == [key]
    assert await memory.read([key]) == {key: Document(text="inner")}
    [hit] = await memory.search("outer")
    assert hit.key == key and hit.value.text == "inner"

    path.unlink()

    assert await memory.keys() == []
    assert await memory.read([key]) == {}
    assert await memory.search("outer") == []

    index = InMemory[str, Document](key_type=str, entries={key: Document(text="outer")})
    indexed = Mounted(mounts=mounts, indexes={parent.target: index})

    assert await indexed.search("outer") == []
    assert await index.keys() == []


async def test_file_memory(tmp_path: Path) -> None:
    index = InMemory[str, Document](key_type=str)
    memory = Mounted(
        mounts=[
            Mount(source=tmp_path / "notes", target="/notes"),
            Mount(source=tmp_path / "docs", target="/docs"),
        ],
        indexes={"/notes": index},
        trust={"/docs": 0.5},
    )
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "sky.md").write_text(
        "---\nsource: web\n---\nThe sky is blue\n"
    )
    (tmp_path / "docs" / ".hidden.md").write_text("The sky is green")
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "sea.md").write_text(
        "---\nconfidence: 0.9\n---\nThe sea is blue\n"
    )

    assert (
        (tmp_path / "notes" / "sea.md")
        .read_text()
        .startswith("---\nconfidence: 0.9\n---\n")
    )
    assert await memory.read(["/docs/sky.md", "/docs/missing.md"]) == {
        "/docs/sky.md": Document(
            text="The sky is blue\n", meta=frozendict(source="web")
        )
    }
    assert [hit.key for hit in await memory.search("blue sea")] == [
        "/notes/sea.md",
        "/docs/sky.md",
    ]
    assert await memory.keys("/docs") == ["/docs/sky.md"]
    assert not await memory.sync("/notes")
    # The index scores the text of a document, not its representation.
    assert [hit.score for hit in await index.search("meta")] == [0.0]

    with pytest.raises(ValueError, match="no mount"):
        await memory.sync("/missing")

    (tmp_path / "notes" / "sea.md").write_text("The sea is green")
    (tmp_path / "notes" / "lake.md").write_text("The lake is calm")
    changes = await memory.sync("/notes")

    assert {change.key for change in changes} == {
        "/notes/lake.md",
        "/notes/sea.md",
    }
    assert (await index.read(["/notes/sea.md"]))[
        "/notes/sea.md"
    ].text == "The sea is green"
    # Indexed documents carry their digest and stay hashable.
    assert len(set((await index.read(await index.keys())).values())) == 2

    (tmp_path / "notes" / "lake.md").unlink()

    assert [c.op for c in await memory.sync("/notes")] == ["remove"]

    # A new process reads the digests back from the index instead of indexing again.
    fresh = Mounted(
        mounts=[Mount(source=tmp_path / "notes", target="/notes")],
        indexes={"/notes": index},
    )

    assert not await fresh.sync("/notes")

    (tmp_path / "notes" / "sea.md").write_text(
        "---\nsource: web\n---\nThe sea is green"
    )

    assert [c.op for c in await fresh.sync("/notes")] == ["update"]

    # A new process removes the files deleted meanwhile.
    (tmp_path / "notes" / "pond.md").write_text("The pond is still")
    await fresh.sync("/notes")
    (tmp_path / "notes" / "pond.md").unlink()
    fresh = Mounted(
        mounts=[Mount(source=tmp_path / "notes", target="/notes")],
        indexes={"/notes": index},
    )

    assert [c.op for c in await fresh.sync("/notes")] == ["remove"]

    # Links to files outside a mount are left out.
    (tmp_path / "secret.md").write_text("secret")
    (tmp_path / "notes" / "link.md").symlink_to(tmp_path / "secret.md")

    assert await memory.keys("/notes") == ["/notes/sea.md"]

    with pytest.raises(Refused):
        await memory.write([note("/docs/new.md", "x")])

    with pytest.raises(Refused):
        await memory.write(note(key, "x") for key in ["/docs/new.md"])

    with pytest.raises(ValueError, match="no file"):
        await memory.read(["/notes/../docs/sky.md"])

    # Excluded files are refused as keys, as they are left out of listings.
    with pytest.raises(ValueError, match="excluded"):
        await memory.read(["/docs/.hidden.md"])


async def test_tools(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("one two\ntwo three")
    memory = Mounted(mounts=[Mount(source=tmp_path, target="/notes", write="allow")])
    list_, grep, edit = file_tools(memory, "notes")[3:]

    assert await list_() == "/notes/a.md"
    found = await grep("thr+ee", context=0)

    assert isinstance(found, ToolResult)
    assert found.text == "/notes/a.md\n2:two three"

    with pytest.raises(Retry, match="occurs 2 times"):
        await edit("/notes/a.md", "two", "2")

    assert effect_of(edit) == "write"
    assert await edit("/notes/a.md", "one", "1") == "Edited /notes/a.md."
    assert (tmp_path / "a.md").read_text() == "1 two\ntwo three"


async def test_read_only_and_hooked_memories() -> None:
    inner = InMemory[int, str](key_type=int, entries={0: "red apple"})
    read_only = Gated(memory=inner, policy=Effect(write="deny"))
    seen: list[int] = []

    async def record(changes: Sequence[Edit[int, str]]) -> None:
        seen.append(len(changes))

    hooked = Gated(memory=inner, before=record)

    assert [hit.key for hit in await read_only.search("apple")] == [0]

    with pytest.raises(Refused):
        await read_only.write([Add(value="x", reason="r")])

    await hooked.write(Add(value=value, reason="r") for value in ["green apple"])

    assert seen == [1] and await hooked.read([1]) == {1: "green apple"}


async def test_the_write_tool_needs_the_op_of_each_change() -> None:
    write = to_spec(memory_tools(InMemory[int, str](key_type=int))[2])

    assert await write(changes=[{"op": "add", "value": "x", "reason": "r"}]) == [
        Add(key=0, value="x", reason="r")
    ]

    with pytest.raises(Retry, match="discriminator 'op'"):
        await write(changes=[{"value": "x", "reason": "r"}])


async def test_the_tools_parse_keys_into_the_key_type_of_the_memory() -> None:
    first = UUID(int=1)
    memory = InMemory[UUID, str](key_type=UUID, entries={first: "red apple"})
    read, write = (to_spec(tool) for tool in memory_tools(memory)[1:])

    assert await read(keys=[str(first), str(UUID(int=2))]) == {first: "red apple"}

    with pytest.raises(Retry):
        await read(keys=["1"])

    _ = await write(changes=[{"op": "add", "value": "x", "reason": "r"}])

    assert {type(key) for key in await memory.keys()} == {UUID}
    assert len(await memory.keys()) == 2


@pytest.mark.parametrize(
    "frontmatter", ["when: 2001-13-45", "nested: " + "[" * 5000 + "]" * 5000]
)
def test_unloadable_frontmatter_is_kept_as_text(frontmatter: str) -> None:
    content = f"---\n{frontmatter}\n---\nbody"

    assert Document.parse(content) == Document(text=content)


async def test_files_are_read_safely_and_approved_by_their_resolved_address(
    tmp_path: Path,
) -> None:
    (tmp_path / "ok.md").write_text("fine")

    with (tmp_path / "big.md").open("wb") as file:
        file.truncate(MAX_FILE_BYTES + 1)

    os.mkfifo(tmp_path / "pipe.md")
    memory = Mounted(mounts=[Mount(source=tmp_path, target="/notes", write="ask")])
    read = await memory.read([f"/notes/{name}.md" for name in ("ok", "big", "pipe")])
    approved: list[str | None] = []

    async def approve(action: Action) -> bool:
        approved.append(action.target)

        return True

    async def write(_: None) -> None:
        await memory.write([note("/notes/ne\N{COMBINING ACUTE ACCENT}w.md", "text")])

    await run(write, None, RunConfig(policy=allow_all, approve=approve))

    assert list(read) == ["/notes/ok.md"]
    assert "/notes/big.md" not in await memory.keys()

    assert approved == ["/notes/n\xe9w.md"]
    assert (tmp_path / "n\xe9w.md").read_text() == "text"


async def test_a_file_changed_during_approval_is_not_overwritten(
    tmp_path: Path,
) -> None:
    (tmp_path / "a.md").write_text("reviewed")
    memory = Mounted(mounts=[Mount(source=tmp_path, target="/notes", write="ask")])

    async def approve(action: Action) -> bool:
        (tmp_path / "a.md").write_text("changed meanwhile")

        return True

    async def write(_: None) -> None:
        await memory.write([note("/notes/a.md", "new")])

    with pytest.raises(Conflict):
        await run(write, None, RunConfig(policy=allow_all, approve=approve))

    assert (tmp_path / "a.md").read_text() == "changed meanwhile"


async def test_a_folder_replaced_during_approval_is_a_conflict(tmp_path: Path) -> None:
    (tmp_path / "dir").mkdir()
    (tmp_path / "dir" / "a.md").write_text("reviewed")
    (tmp_path / "elsewhere").mkdir()
    memory = Mounted(mounts=[Mount(source=tmp_path, target="/notes", write="ask")])

    async def approve(action: Action) -> bool:
        (tmp_path / "dir" / "a.md").unlink()
        (tmp_path / "dir").rmdir()
        (tmp_path / "dir").symlink_to(tmp_path / "elsewhere")

        return True

    async def write(_: None) -> None:
        await memory.write([note("/notes/dir/a.md", "new")])

    with pytest.raises(Conflict):
        await run(write, None, RunConfig(policy=allow_all, approve=approve))

    assert list((tmp_path / "elsewhere").iterdir()) == []


async def test_mounted_files_change_one_by_one(tmp_path: Path) -> None:
    memory = Mounted(mounts=[Mount(source=tmp_path, target="/notes", write="allow")])

    with pytest.raises(Refused, match="once per file"):
        await memory.write([note("/notes/a.md", "a"), note("/notes/b.md", "b")])

    assert list(tmp_path.iterdir()) == []
