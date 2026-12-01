"""The macros and scripts Office and OpenDocument files embed, read without running them.

- VBA projects of Office files, legacy (`.doc`, `.xls`) and Open XML (`.docm`, `.xlsm`, `.pptm`) alike,
  read with `olefile` and decompressed as MS-OVBA specifies, which needs the `macros` extra.
- Python in Excel, from the `xl/pythonScripts.xml` part of a workbook.
- Basic and Python macros of OpenDocument files, from the `Basic` and `Scripts/python` folders of their packages.

`render` turns them into Markdown, one fenced code block per module.
"""

import io
import zipfile
import zlib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Literal
from xml.etree import ElementTree

from .._lazy import extra_hint
from ..text import decode, fenced

__all__ = ["Macro", "extract_macros", "render"]

type Language = Literal["vba", "basic", "python"]

_OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_ZIP_MAGIC = b"PK\x03\x04"
_CHUNK = 4096


@dataclass(frozen=True, slots=True)
class Macro:
    """A module of code a document embeds.

    Args:
        name: The name of the module, such as `Module1`, `ThisWorkbook`, or `Script 1`.
        language: The language of its code, which tags its code block.
        code: Its source.
    """

    name: str
    language: Language
    code: str


def extract_macros(source: Path) -> tuple[Macro, ...]:
    """The macros and scripts *source* embeds, by its content rather than its suffix, none for any other file.

    Raises:
        ValueError: For a package or macro storage that cannot be read.
        exar.errors.MissingExtra: For a VBA project without the `macros` extra.
    """
    try:
        with source.open("rb") as file:
            magic = file.read(len(_OLE_MAGIC))
            file.seek(0)

            if magic.startswith(_ZIP_MAGIC):
                with zipfile.ZipFile(file) as package:
                    return tuple(_packaged(package))

            if magic == _OLE_MAGIC:
                return tuple(_vba(file))
    except (OSError, zipfile.BadZipFile, zlib.error, ElementTree.ParseError) as error:
        raise ValueError(
            f"The macros of {source.name} cannot be read: {error}"
        ) from error

    return ()


def render(macros: Iterable[Macro]) -> str:
    """The Markdown of *macros*, a heading and a code block per module.

    Examples:
        >>> print(render([Macro("Module1", "vba", 'MsgBox "Hi"')]), end="")
        ### Module1
        <BLANKLINE>
        ```vba
        MsgBox "Hi"
        ```
    """
    return "\n".join(
        f"### {macro.name}\n\n{fenced(macro.code.strip(), macro.language)}"
        for macro in macros
    )


def _packaged(package: zipfile.ZipFile) -> Iterator[Macro]:
    """The macros of an Open XML or OpenDocument package."""
    for name in package.namelist():
        path = PurePosixPath(name)

        if path.name == "vbaProject.bin":
            yield from _vba(io.BytesIO(package.read(name)))
        elif name == "xl/pythonScripts.xml":
            yield from _python_in_excel(package.read(name))
        elif path.parts[0] == "Basic" and path.suffix == ".xml":
            yield from _basic(package.read(name))
        elif (
            path.parts[:2] == ("Scripts", "python")
            and path.suffix == ".py"
            and (decoded := decode(package.read(name))) is not None
        ):
            yield Macro(path.name, "python", decoded.text)


def _local(tag: str) -> str:
    return tag.rpartition("}")[2]


def _python_in_excel(data: bytes) -> Iterator[Macro]:
    """The scripts of `xl/pythonScripts.xml`, numbered in the order their `PY` formulas index them."""
    scripts = (
        element
        for element in ElementTree.fromstring(data)
        if _local(element.tag) == "pythonScript"
    )

    for number, script in enumerate(scripts, start=1):
        code = next((child for child in script if _local(child.tag) == "code"), script)
        yield Macro(f"Script {number}", "python", "".join(code.itertext()))


def _basic(data: bytes) -> Iterator[Macro]:
    """The Basic module of an OpenDocument file, none for the library indexes beside it."""
    root = ElementTree.fromstring(data)

    if _local(root.tag) == "module":
        name = next(
            (value for key, value in root.attrib.items() if _local(key) == "name"),
            "Module",
        )
        yield Macro(name, "basic", root.text or "")


def _vba(file: BinaryIO) -> Iterator[Macro]:
    """The modules of every VBA project of an OLE file, the streams of a storage `VBA` holding compressed source.

    The source of a module starts with its `Attribute VB_Name` line,
    whose compressed form opens with a container signature, a chunk header, and the literals `Attribut`,
    so it is found by that rather than by the index of the `dir` stream.
    It is read as Western European, the code page of German and English projects.
    """
    with extra_hint("extract_macros", "macros"):
        import olefile

    with olefile.OleFileIO(file) as ole:
        for path in ole.listdir():
            if len(path) < 2 or path[-2].lower() != "vba":
                continue

            data = ole.openstream(path).read()
            start = data.find(b"\x00Attribut") - 3

            if start >= 0 and data[start] == 1:
                code = _source(_decompress(data[start:]).decode("cp1252", "replace"))

                if code.strip():
                    yield Macro(path[-1], "vba", code)


def _source(code: str) -> str:
    """*code* without the `Attribute VB_` lines of the module header, which hold no logic."""
    return "\n".join(
        line for line in code.splitlines() if not line.startswith("Attribute VB_")
    )


def _decompress(data: bytes) -> bytes:
    """Decompresses a CompressedContainer of MS-OVBA (2.4.1).

    Raises:
        ValueError: For data that is no such container.

    Examples:
        The examples of MS-OVBA 3.2, without and with compression:

        >>> _decompress(bytes.fromhex("0119b000616263646566676800696a6b6c6d6e6f70007172737475762e"))
        b'abcdefghijklmnopqrstuv.'
        >>> _decompress(bytes.fromhex(
        ...     "012fb000236161616263646582660070616768696a013808616b6c00306d6e6f70"
        ...     "0671027004107273747576107778797a003c"
        ... ))
        b'#aaabcdefaaaaghijaaaaaklaaamnopqaaaaaaaaaaaarstuvwxyzaaa'
    """
    if not data or data[0] != 1:
        raise ValueError("No compressed container of MS-OVBA")

    output = bytearray()
    position = 1

    while position + 2 <= len(data):
        header = int.from_bytes(data[position : position + 2], "little")
        end = position + 2 + (header & 0x0FFF) + 1
        chunk = data[position + 2 : end]
        position = end
        start = len(output)

        if not header & 0x8000:
            output += chunk
            continue

        index = 0

        while index < len(chunk):
            flags = chunk[index]
            index += 1

            for bit in range(8):
                if index >= len(chunk):
                    break

                if not flags >> bit & 1:
                    output.append(chunk[index])
                    index += 1
                    continue

                token = int.from_bytes(chunk[index : index + 2], "little")
                index += 2
                size = len(output) - start
                bits = max((size - 1).bit_length(), 4)
                distance = (token >> (16 - bits)) + 1
                length = (token & (0xFFFF >> bits)) + 3

                if distance > size or size + length > _CHUNK:
                    raise ValueError("A copy token of MS-OVBA points outside its chunk")

                # A copy may overlap its own output, repeating the last `distance` bytes.
                output += (output[-distance:] * -(-length // distance))[:length]

    return bytes(output)
