import io
import struct
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import pytest

from exar.ingest import macros
from exar.ingest.macros import extract_macros

_OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"


def _module(source: str) -> bytes:
    """A module stream of MS-OVBA, some p-code, then *source* compressed as literal tokens."""
    raw = source.encode()
    data = b"".join(b"\0" + raw[index : index + 8] for index in range(0, len(raw), 8))

    return b"\0" * 16 + b"\x01" + struct.pack("<H", 0xB000 | (len(data) - 1)) + data


@dataclass(slots=True, frozen=True)
class _Project:
    """The streams of a VBA project as `olefile` lists and opens them."""

    modules: Mapping[str, bytes]

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def listdir(self) -> list[list[str]]:
        return [["VBA", name] for name in self.modules]

    def get_size(self, path: Sequence[str]) -> int:
        return len(self.modules[path[-1]])

    def openstream(self, path: Sequence[str]) -> io.BytesIO:
        return io.BytesIO(self.modules[path[-1]])


_PROJECT = _Project(
    {
        "Module1": _module(
            'Attribute VB_Name = "Module1"\r\nSub Total()\r\nEnd Sub\r\n'
        ),
        # A document module without code, which is left out.
        "ThisWorkbook": _module('Attribute VB_Name = "ThisWorkbook"\r\n'),
    }
)


def _zip(parts: Mapping[str, str | bytes]) -> bytes:
    buffer = io.BytesIO()

    with zipfile.ZipFile(buffer, "w") as package:
        for name, content in parts.items():
            package.writestr(name, content)

    return buffer.getvalue()


@pytest.mark.parametrize(
    ("name", "content", "expected"),
    [
        ("legacy.xls", _OLE_MAGIC, [("Module1", "vba", "Sub Total()")]),
        (
            "book.xlsm",
            _zip(
                {
                    "xl/vbaProject.bin": _OLE_MAGIC,
                    "xl/pythonScripts.xml": "<pythonScripts><pythonScript><code>xl('A1')</code></pythonScript></pythonScripts>",
                }
            ),
            [("Module1", "vba", "Sub Total()"), ("Script 1", "python", "xl('A1')")],
        ),
        (
            "sheet.ods",
            _zip(
                {
                    "Basic/Standard/Module1.xml": '<script:module xmlns:script="http://openoffice.org/2000/script" script:name="Module1">Sub Main</script:module>',
                    # The index of the library, which holds no code.
                    "Basic/Standard/script-lb.xml": "<library/>",
                    "Scripts/python/tools.py": "def main(): pass",
                }
            ),
            [("Module1", "basic", "Sub Main"), ("tools.py", "python", "def main()")],
        ),
        ("note.txt", b"Plain", []),
    ],
    ids=["legacy vba", "open xml", "opendocument", "plain"],
)
def test_extract_macros(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    content: bytes,
    expected: list[tuple[str, str, str]],
) -> None:
    olefile = pytest.importorskip("olefile")
    monkeypatch.setattr(olefile, "OleFileIO", lambda _: _PROJECT)
    source = tmp_path / name
    source.write_bytes(content)

    for macro, (module, language, snippet) in zip(
        extract_macros(source), expected, strict=True
    ):
        assert (macro.name, macro.language) == (module, language)
        assert snippet in macro.code


def test_decompress_spends_the_budget_on_what_it_unpacks_to() -> None:
    chunk = b"a" * 200
    container = b"\x01" + (0x3000 | len(chunk) - 1).to_bytes(2, "little") + chunk

    assert macros._decompress(container, macros._Budget(left=200)) == chunk

    with pytest.raises(ValueError, match="unpack to more than"):
        macros._decompress(container, macros._Budget(left=100))


def test_extract_macros_refuses_a_bomb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(macros, "_MAX_BYTES", 100)
    source = tmp_path / "bomb.docm"

    with zipfile.ZipFile(source, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/vbaProject.bin", b"\0" * 1000)

    with pytest.raises(ValueError, match="more than 100 bytes"):
        extract_macros(source)
