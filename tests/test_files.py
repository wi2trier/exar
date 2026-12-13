import asyncio
import errno
import io
import os
import shutil
from pathlib import Path

import anyio
import anyio.lowlevel
import PIL.Image
import pytest
from pydantic import TypeAdapter
from pydantic_core import to_json

from exar.errors import Retry
from exar.helpers import effect_of, get_name
from exar.ingest.model import MAX_DIMENSION
from exar.memory import Mount
from exar.memory.mounts import canonical, narrow, open_beneath, resolve
from exar.text import hint_suffix
from exar.tools import ItemFailure, as_result
from exar.tools.common import WorkerLimiter, resolve_file_or_retry
from exar.tools.files import Grep, Jq, Ls, Read
from exar.tools.files.engines import GrepQuery, Python
from exar.tools.files.read import DocumentRead
from exar.tools.media import BinaryRead, View
from exar.typing import File, ToolResult


def ok[R](item: R | ItemFailure) -> R:
    assert not isinstance(item, ItemFailure)

    return item


def mounts(*pairs: tuple[Path, str]) -> list[Mount]:
    return [Mount(source=path, target=target, exclude=()) for path, target in pairs]


def test_mounts_resolve_prefixes(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "x.md").write_text("x")
    both = mounts((tmp_path / "a", "@a"), (tmp_path / "b", "@b"))

    assert narrow(both, "@b/*.md") == ([both[1]], "*.md")
    assert resolve(both, "x.md") is None
    assert resolve_file_or_retry(both, "@b/x.md")[1] == "x.md"

    with pytest.raises(Retry, match="This tool addresses @a, @b"):
        resolve_file_or_retry(both, "x.md")

    with pytest.raises(Retry, match="not found"):
        resolve_file_or_retry(both, "@b/../a/../../x.md")


def test_mounts_include_exclude_hidden(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text("a")
    (tmp_path / "docs" / "b.txt").write_text("b")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "c.md").write_text("c")
    mount = Mount(
        source=tmp_path, include=("*.md",), exclude=(".*", "docs/*", "!docs/a.md")
    )

    assert mount.excludes("docs/b.txt") and not mount.excludes("docs/a.md")
    assert [local for local, _ in mount.walk()] == ["docs/a.md"]


async def test_scoped_file_tools_skip_shadowed_entries(tmp_path: Path) -> None:
    outer = tmp_path / "outer"
    inner = tmp_path / "inner"
    (outer / "team").mkdir(parents=True)
    (outer / "team" / "a.md").write_text("outer")
    inner.mkdir()
    (inner / "a.md").write_text("inner")
    both = mounts((outer, "/notes"), (inner, "/notes/team"))
    grep = Grep(mounts=both)
    ls = Ls(mounts=both)

    assert (await ls.run(path="/notes", patterns=["*.md"])).data == []
    assert (await grep.run("outer", glob="/notes/*.md")).data == []
    assert (await grep.run("inner")).text == "/notes/team/a.md\n1:inner"


async def test_grep(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("one\nNeedle two\nthree\nfour\nneedle\n")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "b.md").write_text("needle\n")
    grep = Grep(mounts=mounts((tmp_path, "/notes")))

    hint = hint_suffix(
        [
            "1 hidden entry (common build and vendor directories), pass include_ignored=True to reveal them"
        ]
    )
    result = await grep.run("needle")

    assert isinstance(result, ToolResult)
    assert [match.file_path for match in result.data] == ["/notes/a.md"]
    assert (
        result.text
        == f"/notes/a.md\n1-one\n2:Needle two\n3-three\n4-four\n5:needle{hint}"
    )
    assert (
        await grep.run("needle", output_mode="count")
    ).text == f"/notes/a.md: 2{hint}"
    assert (
        await grep.run("needle", case_sensitive=True, context=0)
    ).text == f"/notes/a.md\n5:needle{hint}"
    assert (await grep.run("e.*e", literal=True)).text == f"(no matches){hint}"
    assert (await grep.run("needle", glob="*.txt")).text == f"(no matches){hint}"
    assert (
        await grep.run("needle", include_ignored=True, output_mode="files_with_matches")
    ).text == "/notes/a.md\n/notes/node_modules/b.md"

    with pytest.raises(Retry, match="Invalid pattern"):
        await grep.run("needle(")


@pytest.mark.parametrize("glob", [None, "*.md", "**/*.md"])
async def test_grep_prunes_ignored_trees(tmp_path: Path, glob: str | None) -> None:
    ignored = tmp_path / "nested" / "node_modules"
    ignored.mkdir(parents=True)

    for name in ("a.md", "b.md"):
        (ignored / name).write_text("needle")

    grep = Grep(mounts=mounts((tmp_path, "")))
    assert "1 hidden entry" in (await grep.run("needle", glob=glob)).text
    assert len((await grep.run("needle", glob=glob, include_ignored=True)).data) == 2


async def test_grep_matches_each_line_alone(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("foo\nbar foo\n")

    for pattern in (r"(?<!\s)foo", r"\Afoo\Z"):
        [match] = await Python().search(
            GrepQuery(pattern=pattern, case_sensitive=True, max_count=10),
            tmp_path,
            ["a.md"],
        )

        assert [line.line_number for line in match.lines] == [1]


async def test_grep_refuses_patterns_that_backtrack_for_too_long(
    tmp_path: Path,
) -> None:
    (tmp_path / "a.md").write_text("a" * 60 + "b\n")
    grep = Grep(mounts=mounts((tmp_path, "")), engine=Python(timeout_seconds=2))

    assert (await grep.run("b", output_mode="count")).text != "(no matches)"

    with pytest.raises(Retry, match="takes too long"):
        await grep.run("^(a|aa)+$")

    assert (await grep.run("b", output_mode="count")).text != "(no matches)"


def test_worker_limiter_serves_every_event_loop() -> None:
    limiter = WorkerLimiter(1)

    async def bounded() -> int:
        active = peak = 0

        async def work() -> None:
            nonlocal active, peak

            async with limiter:
                active += 1
                peak = max(peak, active)
                await anyio.lowlevel.checkpoint()
                active -= 1

        async with anyio.create_task_group() as group:
            for _ in range(3):
                group.start_soon(work)

        return peak

    assert [asyncio.run(bounded()), asyncio.run(bounded())] == [1, 1]


async def test_python_engine_matches_each_line_alone(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("a\nb\nxa b\nb\n")

    async def count(pattern: str) -> dict[str, int]:
        return await Python().count(
            GrepQuery(pattern=pattern, case_sensitive=True), tmp_path, ["a.md"]
        )

    assert await count(r"a\sb") == {"a.md": 1}
    assert await count("^b$") == {"a.md": 2}


async def test_grep_is_a_tool(tmp_path: Path) -> None:
    tool = Grep(
        mounts=mounts((tmp_path, "")),
        name="search_files",
        description="Searches.",
        arguments={"pattern": "What to find."},
    ).tool()

    assert (get_name(tool), tool.__doc__, effect_of(tool)) == (
        "search_files",
        "Searches.",
        "read",
    )
    assert isinstance(await tool("x"), ToolResult)


async def test_grep_is_serializable(tmp_path: Path) -> None:
    adapter = TypeAdapter(Grep)
    grep = adapter.validate_python(
        {
            "mounts": [{"source": str(tmp_path), "target": "/notes"}],
            "engine": {"kind": "python"},
        }
    )

    assert (await grep.run("x")).text == "(no matches)"
    assert adapter.dump_python(grep)["mounts"][0]["target"] == "/notes"


@pytest.mark.skipif(shutil.which("jq") is None, reason="jq is not installed")
async def test_jq(tmp_path: Path) -> None:
    (tmp_path / "a.json").write_bytes(to_json({"items": [1, 2]}))
    (tmp_path / "b.md").write_text("text")
    jq = Jq(mounts=mounts((tmp_path, "")))

    result = await jq.run(["a.json", "b.md"], ".items | add")

    assert (
        result.text
        == "==> a.json <==\n3\n\n==> b.md <==\nfailed: 'b.md' is not a JSON document. Filterable formats: .json."
    )
    shape = await jq.run(["a.json"])

    assert str(shape.text).endswith("[shape only, pass a filter to select values]")


async def test_read(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("one\ntwo\n" + "x" * 30 + "\nfour\n")
    (tmp_path / "pic.png").write_bytes(b"\x89PNG")
    (tmp_path / "bin.dat").write_bytes(b"\x00\x01\x02")
    read = Read(
        mounts=mounts((tmp_path, "/notes")),
        max_line_chars=10,
        viewer="look",
        media_type=lambda path: "image/png" if path.endswith(".png") else None,
        advice=lambda mount, local: f"see {local}",
    )

    result = await read.run(
        [
            DocumentRead(file_path="/notes/a.md", limit=3),
            DocumentRead(file_path="/notes/pic.png"),
            DocumentRead(file_path="/notes/b.md"),
        ]
    )

    assert result.text == (
        "==> /notes/a.md (limit=3) <==\n"
        f"lines 1-3 of 4 (hash {ok(result.data[0]).content_hash}):\n1: one\n2: two\n3: xxxxxxxxx…\n\n"
        "[see a.md; lines clipped at 10 chars, pass full_lines=true to see them whole; 1 more line, call again with offset=4]\n\n"
        "==> /notes/pic.png <==\nfailed: '/notes/pic.png' is a image/png binary, use look to send it to a vision model.\n\n"
        "==> /notes/b.md <==\nfailed: '/notes/b.md' not found."
    )
    assert "x" * 30 in ok(result.data[0]).content
    assert str(
        (await read.run([DocumentRead(file_path="/notes/a.md", offset=9)])).text
    ).endswith("(offset 9 is past the end of the file with 4 lines)")

    with pytest.raises(Retry, match="is not text-like content"):
        await read.run([DocumentRead(file_path="/notes/bin.dat")])


async def test_ls(tmp_path: Path) -> None:
    (tmp_path / "docs" / "deep").mkdir(parents=True)
    (tmp_path / "docs" / "a.md").write_text("one")
    (tmp_path / "docs" / "deep" / "b.md").write_text("two")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "c.md").write_text("three")
    ls = Ls(
        mounts=mounts((tmp_path, "/notes")),
        case_base=lambda mount, local: local == "docs/a.md",
    )

    top = await ls.run()
    names = [entry.file_path for entry in top.data]

    assert names == ["/notes/docs"]
    assert (
        "[1 hidden entry (common build and vendor directories), pass include_ignored=True to reveal them; 3 entries below max_depth=1"
        in as_result(top).text
    )
    assert [
        entry.file_path for entry in (await ls.run("/notes/docs", max_depth=2)).data
    ] == ["/notes/docs/a.md", "/notes/docs/deep", "/notes/docs/deep/b.md"]
    assert "(case base)" in as_result(await ls.run("docs")).text
    assert [
        entry.file_path
        for entry in (await ls.run(patterns=["*.md"], include_ignored=True)).data
    ] == ["/notes/docs/a.md", "/notes/docs/deep/b.md", "/notes/node_modules/c.md"]
    assert (await ls.run(patterns=["*.txt"])).text == "(no matches under '/notes')"

    with pytest.raises(
        Retry, match="Directory 'ghost' does not exist. This tool addresses /notes."
    ):
        await ls.run("ghost")


async def test_view(tmp_path: Path) -> None:
    def png(color: str) -> bytes:
        buffer = io.BytesIO()
        PIL.Image.new("RGB", (8, 8), color).save(buffer, format="PNG")

        return buffer.getvalue()

    def gif(frames: int) -> bytes:
        buffer = io.BytesIO()
        images = [
            PIL.Image.new("RGB", (8, 8), (index * 20, 0, 0)) for index in range(frames)
        ]
        images[0].save(
            buffer, format="GIF", save_all=True, append_images=images[1:], duration=100
        )

        return buffer.getvalue()

    (tmp_path / "a.png").write_bytes(png("red"))
    PIL.Image.effect_noise((3000, 1500), 64).save(tmp_path / "large.png")
    (tmp_path / "anim.gif").write_bytes(gif(6))
    (tmp_path / "a.md").write_text("text")
    view = View(
        mounts=mounts((tmp_path, "")),
        max_frames=4,
        max_images=2,
        hint=lambda refusal, path: " Use read.",
    )

    still = await view.run([BinaryRead(file_path="a.png")])
    large = as_result(await view.run([BinaryRead(file_path="large.png")])).files[0]
    sampled = await view.run([BinaryRead(file_path="anim.gif")])
    failed = await view.run(
        [
            BinaryRead(file_path="a.png"),
            BinaryRead(file_path="a.md"),
            BinaryRead(file_path="a.png", pages="1"),
        ]
    )

    assert ok(still.data[0]).media_type == "image/png"
    assert isinstance(large, File)
    assert PIL.Image.open(io.BytesIO(large.data)).size == (
        MAX_DIMENSION,
        MAX_DIMENSION // 2,
    )
    assert ok(sampled.data[0]).frames == 2
    assert [content.media_type for content in as_result(sampled).files] == [
        "image/png"
    ] * 2
    assert (
        "is not a format a vision model can be shown Use read."
        in as_result(failed).text
    )
    assert "pages= is only valid for PDF and TIFF inputs" in as_result(failed).text

    with pytest.raises(Retry, match="At most 2 files"):
        await view.run(
            [
                BinaryRead(file_path="a.png"),
                BinaryRead(file_path="anim.gif"),
                BinaryRead(file_path="a.png", pages="2"),
            ]
        )

    (tmp_path / "clip.mp4").write_bytes(b"x" * 10)

    with pytest.raises(Retry, match="file too large"):
        await View(mounts=mounts((tmp_path, "")), max_video_bytes=5).run(
            [BinaryRead(file_path="clip.mp4")]
        )


def test_symlinks_and_special_files_are_never_followed(tmp_path: Path) -> None:
    root = tmp_path / "root"
    (root / "dir").mkdir(parents=True)
    (root / "dir" / "a.md").write_text("a")
    (tmp_path / "secret.md").write_text("secret")
    (root / "link.md").symlink_to(tmp_path / "secret.md")
    (root / "inner.md").symlink_to(root / "dir" / "a.md")
    (root / "via").symlink_to(root / "dir")
    os.mkfifo(root / "pipe")

    assert canonical(root, "dir/../dir/a.md") == "dir/a.md"
    assert canonical(root, "link.md") is None
    assert canonical(root, "inner.md") is None
    assert canonical(root, "via/a.md") is None
    assert canonical(root, "new/b.md") == "new/b.md"
    assert canonical(root / "absent", "new/b.md") == "new/b.md"

    mount = Mount(source=root)

    assert mount.stat("dir/a.md") is not None
    assert mount.stat("link.md") is None
    assert mount.stat("via/a.md") is None
    assert mount.listdir("via") == []

    with open_beneath(root, "dir/a.md") as file:
        assert file.read() == b"a"

    for local, code in (
        ("link.md", errno.ELOOP),
        ("via/a.md", errno.ELOOP),
        ("pipe", errno.EINVAL),
        ("../secret.md", errno.EINVAL),
    ):
        with pytest.raises(OSError) as raised:
            _ = open_beneath(root, local)

        assert raised.value.errno in (code, errno.ENOTDIR)


async def test_listing_never_leaves_the_mount(tmp_path: Path) -> None:
    root = tmp_path / "root"
    (root / "dir").mkdir(parents=True)
    (root / "dir" / "a.md").write_text("a")
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "secret.md").write_text("secret")
    (root / "away").symlink_to(tmp_path / "outside")
    (root / "via").symlink_to(root / "dir")
    [mount] = mounts((root, ""))

    assert [local for local, _ in mount.walk("", "*/*.md")] == ["dir/a.md"]

    for escape in ("../outside/*", "/etc/*"):
        assert list(mount.walk("", escape)) == []

        with pytest.raises(Retry, match="must be relative"):
            await Ls(mounts=[mount]).run(patterns=[escape])
