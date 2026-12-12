"""Unit tests for the async wrappers of `rg` and `jq`."""

import shutil
from pathlib import Path
from typing import Any

import pytest

from exar.errors import Retry
from exar.tools.files import GrepLine, GrepMatch, GrepQuery
from exar.tools.files.jq import jq_filter
from exar.tools.files.rg import rg_count, rg_search

needs_rg = pytest.mark.skipif(shutil.which("rg") is None, reason="rg is not installed")
needs_jq = pytest.mark.skipif(shutil.which("jq") is None, reason="jq is not installed")


async def _search(pattern: str, root: Path, **kwargs: Any) -> list[GrepMatch]:
    query = GrepQuery(pattern=pattern, **kwargs)

    return await rg_search(query, root, [p.name for p in root.iterdir()])


@needs_rg
class TestRgSearch:
    """Tests for ``rg_search``."""

    async def test_finds_matches(self, tmp_path: Path) -> None:
        (tmp_path / "hello.txt").write_text("Hello World\nGoodbye World\n")
        matches = await _search("Hello", tmp_path)
        assert len(matches) == 1
        assert matches[0].lines[0].line_number == 1
        assert matches[0].lines[0].is_match
        assert "Hello" in matches[0].lines[0].text

    async def test_no_matches_returns_empty(self, tmp_path: Path) -> None:
        (tmp_path / "hello.txt").write_text("nothing here\n")
        matches = await _search("zzz_missing", tmp_path)
        assert matches == []

    async def test_pattern_starting_with_dash(self, tmp_path: Path) -> None:
        (tmp_path / "options.txt").write_text("--version\n")

        matches = await _search("--version", tmp_path)

        assert len(matches) == 1
        assert matches[0].lines[0].text == "--version"

    async def test_counts_the_named_files(self, tmp_path: Path) -> None:
        (tmp_path / "include.md").write_text("target\n")
        (tmp_path / "exclude.txt").write_text("target\n")

        assert await rg_count(
            GrepQuery(pattern="target"), tmp_path, ["include.md"]
        ) == {"include.md": 1}

    async def test_decodes_legacy_encoded_lines(self, tmp_path: Path) -> None:
        # ripgrep hands back non-UTF-8 lines base64-encoded under a `bytes`
        # key instead of `text`, in CRLF sources including the terminator.
        (tmp_path / "legacy.txt").write_bytes("Leitfähigkeit\r\n".encode("cp1252"))
        matches = await _search("Leitf", tmp_path)
        assert matches[0].lines == (
            GrepLine(line_number=1, text="Leitfähigkeit", is_match=True),
        )

    async def test_context_lines(self, tmp_path: Path) -> None:
        (tmp_path / "test.txt").write_text("aaa\nbbb\näb ccc\nddd\neee\n")
        matches = await _search("ccc", tmp_path, context_lines=1)
        assert len(matches) == 1
        # The offset counts characters, not the two bytes UTF-8 spends on ä.
        assert matches[0].lines == (
            GrepLine(line_number=2, text="bbb", is_match=False),
            GrepLine(line_number=3, text="äb ccc", is_match=True, match_start=3),
            GrepLine(line_number=4, text="ddd", is_match=False),
        )


@needs_jq
class TestJqFilter:
    """Tests for ``jq_filter``."""

    async def test_identity(self) -> None:
        result = await jq_filter(".", '{"key": "value"}')
        assert result == [{"key": "value"}]

    async def test_field_access(self) -> None:
        result = await jq_filter(".name", '{"name": "Alice", "age": 30}')
        assert result == ["Alice"]

    async def test_array_iteration(self) -> None:
        result = await jq_filter(".[].x", '[{"x": 1}, {"x": 2}]')
        assert result == [1, 2]

    async def test_invalid_expression_raises(self) -> None:
        with pytest.raises(Retry, match="jq failed"):
            await jq_filter("invalid [[[", '{"x": 1}')

    async def test_malformed_document_raises(self) -> None:
        with pytest.raises(Retry, match="jq failed"):
            await jq_filter(".", "{not json")

    async def test_empty_input(self) -> None:
        result = await jq_filter(".", "[]")
        assert result == [[]]

    @pytest.mark.parametrize(
        "filter_expr",
        [
            'import "x" as $d {search: "/"}; $d',
            '# c\ninclude "x"; .',
            '# c \\\nfoo\nimport "x" as $d {search: "/"}; $d',
            "module {}; .",
            '# a\x0b\x85\x1c\u2028b\nimport "x" as $d {search: "/"}; $d',
            '# c\r\ninclude "x"; .',
            '# c \\\\\nimport "x" as $d {search: "/"}; $d',
        ],
    )
    async def test_module_directive_refused(self, filter_expr: str) -> None:
        with pytest.raises(Retry, match="module directives"):
            await jq_filter(filter_expr, "{}")

    async def test_keywords_after_the_start_are_no_directive(self) -> None:
        document = '{"include": 1, "type": "module"}'

        assert await jq_filter(".include", document) == [1]
        assert await jq_filter('select(.type == "module") | .include', document) == [1]
        assert await jq_filter('# import "x"\n.include', document) == [1]
        assert await jq_filter('"\\(.type)"', document) == ["module"]

        with pytest.raises(Retry, match="jq failed") as error:
            await jq_filter('. as $x | import "x" as $d {search: "/"}; $d', "{}")

        assert "module directives" not in str(error.value)

    async def test_server_environment_hidden(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("EXAR_TEST_SECRET", "secret")
        [keys] = await jq_filter("$ENV | keys", "{}")
        assert isinstance(keys, list)
        assert "PATH" in keys
        assert set(keys) <= {"PATH", "SHLVL"}


@needs_rg
async def test_rg_count_path_with_newline(tmp_path: Path) -> None:
    (tmp_path / "a\nb\r.txt").write_text("x\n")

    assert await rg_count(GrepQuery(pattern="x"), tmp_path, ["a\nb\r.txt"]) == {
        "a\nb\r.txt": 1
    }


@needs_jq
async def test_nul_argument_is_refused() -> None:
    with pytest.raises(Retry, match="NUL character"):
        await jq_filter(".a\0", "{}")
