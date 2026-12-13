"""Parsers that turn source files into Markdown with the images they contain.

A parser is a callable from the path of a source file to a `Parsed` result, see `exar.typing.Parser`.
The parsers here are synchronous and picklable (`exar.typing.SyncParser`), so the caller decides where they run with `exar.ingest.host.Offloaded`,
in a thread or a crash-resilient process pool (see `exar.ingest.executors`).
Backends import their library on the first call, each behind an extra of its own.
`AsyncWithFallback` recovers from a failed or degraded parse and runs each parser as a task of its own,
while the other wrappers run synchronous parsers, `Repaired` repairs the prose of what a parser produced (`exar.ingest.repair`), so a composition of them runs as one in a worker of `exar.ingest.host.Offloaded`.
"""

import logging
import re
import tempfile
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from io import BytesIO
from pathlib import Path
from typing import Annotated, ClassVar, TypeIs, override

import PIL.Image
from pydantic import PlainSerializer
from pydantic_core import from_json, to_json

from .._lazy import EXTRAS
from .._shared.aio import gather, run_sync
from ..errors import MissingExtra
from ..subprocess import ProcessLimits, SubprocessError, run, sanitized_env
from ..text import Decoded, decode, fenced, markdown_cell, markdown_table
from ..typing import Asset, JsonEntry, Parsed, Parser, SyncParser
from ._fields import DoclingFields, PdfOxideFields
from .assets import drop_assets
from .executors import WorkerCrashed
from .host import (
    COMPONENT,
    RUNTIME,
    IncompleteConversion,
    prepare,
    prepare_sync,
)
from .macros import extract_macros, render
from .media import png
from .model import ZIP_CONTAINER_EXTENSIONS, collect_assets
from .repair import dehyphenate, inline_footnotes

__all__ = [
    "Anydoc",
    "AsyncWithFallback",
    "Docling",
    "Email",
    "Json",
    "Kreuzberg",
    "MarkItDown",
    "Pandoc",
    "Parser",
    "PdfInspector",
    "PdfOxide",
    "Pdftotext",
    "PlainText",
    "Repaired",
    "WithMacros",
    "cut_short",
    "failed",
    "garbled",
]

logger = logging.getLogger(__name__)


def _text(content: bytes, /) -> Decoded:
    """The decoded content, or a refusal if it is no text."""
    if (decoded := decode(content)) is None:
        raise ValueError("The content is not text")

    return decoded


@dataclass(slots=True, frozen=True, kw_only=True)
class PlainText(SyncParser):
    """Reads Unicode or Western text as is.

    Args:
        fence: Whether to wrap the text in a code fence tagged with the suffix of the file,
            so source code and configuration files do not render as Markdown.
    """

    fence: bool = True

    @override
    def __call__(self, source: Path, /) -> Parsed:
        return self.parse_bytes(source.read_bytes(), source.suffix)

    def parse_bytes(self, content: bytes, suffix: str, /) -> Parsed:
        """Reads the content of a file with a suffix, such as `".ini"`, which tags the fence.

        Raises:
            ValueError: If the content is not text.

        Examples:
            >>> PlainText().parse_bytes(b"a = 1", ".INI").markdown
            '```ini\\na = 1\\n```\\n'
        """
        decoded = _text(content)
        text = (
            fenced(decoded.text, suffix.lstrip(".").lower())
            if self.fence
            else decoded.text
        )

        return Parsed(markdown=text, encoding=decoded.encoding)


_JSON_LINES = frozenset({".jsonl", ".ndjson"})

_MAX_JSON_COLUMNS = 64
"""Columns of a table of JSON objects, past which its objects are rendered as key/value rows."""


def _key(key: object) -> str:
    r"""A key of an object as part of a key path, quoted as JSON if it is empty, holds a separator, or does not print on one line.

    Examples:
        >>> [_key(key) for key in ("a", "a.b", "", "a\n## x")]
        ['a', '"a.b"', '""', '"a\\n## x"']
    """
    text = str(key)

    if text and text.isprintable() and not any(char in text for char in '.[]"'):
        return text

    return to_json(text).decode()


def _flat(value: JsonEntry, path: str | None = None) -> Iterator[tuple[str, JsonEntry]]:
    """The leaves of nested objects by their dotted key path, anything else a leaf of its own."""
    if isinstance(value, Mapping) and value:
        for key, item in value.items():
            yield from _flat(item, _key(key) if path is None else f"{path}.{_key(key)}")
    else:
        yield path or "", value


def _records(value: JsonEntry) -> TypeIs[list[Mapping[str, JsonEntry]]]:
    """Whether *value* is a non-empty array of non-empty objects, which flatten to rows of named columns."""
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(item, Mapping) and item for item in value)
    )


def _tabular(rows: list[dict[str, JsonEntry]]) -> bool:
    """Whether flattened objects make a table of few columns and of no more empty cells than filled ones.

    Objects of differing keys would otherwise render a table that grows with their count times their keys.

    >>> _tabular([{"a": 1}, {"b": 2}]), _tabular([{"a": 1}, {"b": 2}, {"c": 3}])
    (True, False)
    """
    columns = len({key for row in rows for key in row})
    filled = sum(map(len, rows))

    return columns <= _MAX_JSON_COLUMNS and len(rows) * columns <= 2 * filled


def _json_cell(value: JsonEntry) -> str:
    return markdown_cell(value if isinstance(value, str) else to_json(value).decode())


@dataclass(slots=True, frozen=True, kw_only=True)
class Json(SyncParser):
    r"""Renders JSON, or JSON Lines by the suffix `.jsonl` or `.ndjson`, as Markdown tables, which chunk by rows under their header.

    An array of objects is a table with a column for every key path of its objects, nested objects flattened with dots,
    so objects of differing keys share one table,
    unless the table would be too wide or mostly empty, when every key path of every object is a key/value row instead.
    Any other value is a table of key paths and values, every array of objects in it a table of its own under a heading of its path,
    and every other array a cell of JSON.

    Raises:
        ValueError: If the file is no JSON.

    Examples:
        >>> print(Json().parse_bytes(b'{"name": "a", "tags": [1], "items": [{"id": 1, "x": {"y": 2}}, {"id": 2}]}', ".json").markdown)
        | key | value |
        | --- | --- |
        | name | a |
        | tags | [1] |
        <BLANKLINE>
        ## items
        <BLANKLINE>
        | id | x.y |
        | --- | --- |
        | 1 | 2 |
        | 2 |  |
    """

    extensions: ClassVar[frozenset[str]] = _JSON_LINES | {".json"}
    """Suffixes that identify JSON and JSON Lines files."""

    @override
    def __call__(self, source: Path, /) -> Parsed:
        return self.parse_bytes(source.read_bytes(), source.suffix)

    def parse_bytes(self, content: bytes, suffix: str, /) -> Parsed:
        """Renders the content of a file with a suffix, which tells JSON Lines apart."""
        decoded = _text(content)
        value: JsonEntry = (
            [from_json(line) for line in decoded.text.splitlines() if line.strip()]
            if suffix.lower() in _JSON_LINES
            else from_json(decoded.text)
        )
        pairs: list[tuple[str, JsonEntry]] = []
        tables: list[tuple[str, list[dict[str, JsonEntry]]]] = []

        for path, item in _flat(value):
            if not _records(item):
                pairs.append((path, item))
            elif _tabular(flat := [dict(_flat(row)) for row in item]):
                tables.append((path, flat))
            else:
                pairs.extend(
                    (f"{path}[{index}].{key}", leaf)
                    for index, row in enumerate(flat)
                    for key, leaf in row.items()
                )

        blocks: list[str] = []

        if pairs:
            blocks.append(
                markdown_table(
                    ["key", "value"],
                    ([markdown_cell(path), _json_cell(item)] for path, item in pairs),
                )
            )

        for path, flat in tables:
            columns = list(dict.fromkeys(key for row in flat for key in row))
            table = markdown_table(
                map(markdown_cell, columns),
                (
                    [
                        _json_cell(row[column]) if column in row else ""
                        for column in columns
                    ]
                    for row in flat
                ),
            )
            blocks.append(f"## {path}\n\n{table}" if path else table)

        return Parsed(markdown="\n\n".join(blocks) + "\n", encoding=decoded.encoding)


_EMAIL_HEADERS = ("From", "To", "Cc", "Date")


@dataclass(slots=True, frozen=True, kw_only=True)
class Email(SyncParser):
    r"""Parses an email in the MIME format, such as a `.eml` file, into its subject, senders, recipients, date, body, and attachments.

    The plain text body is preferred, an HTML one is converted to Markdown with its images dropped,
    and the attachments are listed by name.
    An HTML body needs the `email` extra.

    Examples:
        >>> print(Email().parse_bytes(b"Subject: Hi\nFrom: a@b.c\nContent-Type: text/html\n\n<p>Hello <b>you</b></p>").markdown)
        # Hi
        <BLANKLINE>
        - **From:** a@b.c
        <BLANKLINE>
        Hello **you**
    """

    @override
    def __call__(self, source: Path, /) -> Parsed:
        return self.parse_bytes(source.read_bytes())

    def parse_bytes(self, content: bytes, /) -> Parsed:
        """Parses the bytes of an email."""
        message = BytesParser(_class=EmailMessage, policy=policy.default).parsebytes(
            content
        )
        headers = [
            f"- **{name}:** {value}"
            for name in _EMAIL_HEADERS
            if (value := message.get(name))
        ]
        blocks = [f"# {message.get('Subject') or '(no subject)'}", "\n".join(headers)]

        if (body := message.get_body(preferencelist=("plain", "html"))) is not None:
            try:
                text = str(body.get_content())
            except LookupError:
                # An unknown charset, decoded as UTF-8 with its errors replaced.
                text = bytes(body.get_payload(decode=True)).decode(errors="replace")

            if body.get_content_subtype() == "html":
                with EXTRAS.hint("Email", "email"):
                    from markdownify import markdownify

                text = markdownify(text, heading_style="ATX", strip=["img"])

            blocks.append(text.strip())

        if names := [
            part.get_filename() or "(unnamed)" for part in message.iter_attachments()
        ]:
            blocks.append(
                "## Attachments\n\n" + "\n".join(f"- {name}" for name in names)
            )

        return Parsed(markdown="\n\n".join(block for block in blocks if block) + "\n")


def cut_short(outcome: Parsed | Exception, /) -> bool:
    """Whether a parser stopped before reading the whole document, by an `IncompleteConversion`, a crash of its worker, or a timeout.

    Its document may be fine, so a host fails the conversion and retries it later,
    rather than falling back to a parser that reads less, such as only the native text of a scanned PDF.

    Examples:
        >>> cut_short(IncompleteConversion("page 2")), cut_short(ValueError("malformed"))
        (True, False)
    """
    return isinstance(outcome, IncompleteConversion | WorkerCrashed | TimeoutError)


def failed(outcome: Parsed | Exception, /) -> bool:
    """Whether a parser raised for its document, such as a malformed file, not because the conversion was `cut_short`.

    Examples:
        >>> failed(ValueError("malformed")), failed(TimeoutError())
        (True, False)
    """
    return isinstance(outcome, Exception) and not cut_short(outcome)


# Three or more glyph name tokens in a row, the signature of a PDF font without a ToUnicode map.
_GLYPH_RUN = re.compile(r"(?:/[A-Za-z][A-Za-z0-9]{0,6}){3,}")


def garbled(outcome: Parsed | str | Exception, /) -> bool:
    """Whether a parser produced mostly raw PDF glyph names instead of text.

    Examples:
        >>> garbled("## /G56/G6F/G6C/G75/G6D/G65/G6E")
        True
        >>> garbled("# Volumenstromangaben in der Drucklufttechnik")
        False
    """
    if isinstance(outcome, Exception):
        return False

    text = outcome if isinstance(outcome, str) else outcome.markdown
    total = sum(not char.isspace() for char in text)
    glyphs = sum(
        not char.isspace()
        for match in _GLYPH_RUN.finditer(text)
        for char in match.group()
    )

    return total > 0 and glyphs / total >= 0.25


async def _attempt(parser: Parser, source: Path, /) -> Parsed | Exception:
    """The result of a parser or the error it raised, for a trigger to judge."""
    try:
        return await parser(source)
    except Exception as error:  # noqa: BLE001
        return error


def _settled(
    source: Path, outcome: Parsed | Exception, recovery: Parsed | Exception | None, /
) -> Parsed:
    """The recovery if it has text, else the outcome of the primary parser, raised if it is an error."""
    if isinstance(recovery, Parsed) and recovery.markdown.strip():
        logger.warning(
            "A fallback parsed %s where the primary parser %s",
            source.name,
            "failed" if isinstance(outcome, Exception) else "degraded",
            exc_info=outcome if isinstance(outcome, Exception) else None,
        )

        return recovery

    if isinstance(outcome, Exception):
        raise outcome from (recovery if isinstance(recovery, Exception) else None)

    return outcome


@dataclass(slots=True, frozen=True, kw_only=True)
class AsyncWithFallback:
    """Parses with a fallback parser when the outcome of the primary one triggers it.

    Each parser runs as a task of its own,
    such as in a worker process of its own through `exar.ingest.host.Offloaded`, so a fallback gets an isolated worker.
    The primary outcome is kept if the fallback fails too or yields no text, so its error is raised.
    A recovery is logged as a warning, since it hides the failure of the primary parser.

    Args:
        primary: The parser tried first.
        fallback: The parser tried when the trigger fires.
        trigger: Whether the outcome of the primary parser, its result or its error, needs the fallback,
            by default when it `failed`, so a conversion `cut_short` is raised rather than replaced.

    Examples:
        >>> import anyio, tempfile
        >>> from exar.ingest.host import Offloaded
        >>> parser = AsyncWithFallback(primary=Offloaded(Json()), fallback=Offloaded(PlainText(fence=False)))
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     path = Path(tmp, "a.txt")
        ...     _ = path.write_text("hello")
        ...     anyio.run(parser, path).markdown
        'hello'
    """

    primary: Annotated[Parser, COMPONENT]
    fallback: Annotated[Parser, COMPONENT]
    trigger: Annotated[
        Callable[[Parsed | Exception], bool],
        PlainSerializer(lambda trigger: f"{trigger.__module__}.{trigger.__qualname__}"),
    ] = failed

    async def __call__(self, source: Path, /) -> Parsed:
        outcome = await _attempt(self.primary, source)
        recovery = (
            await _attempt(self.fallback, source) if self.trigger(outcome) else None
        )

        return _settled(source, outcome, recovery)

    async def prepare(self) -> None:
        """Prepares both parsers at once."""
        _ = await gather(prepare, [self.primary, self.fallback])


@dataclass(slots=True, frozen=True, kw_only=True)
class Repaired(SyncParser):
    r"""Parses with a parser, then repairs the prose of its Markdown, never code, math, HTML, or link targets.

    The repairs run with the parse, such as in its worker process, and before chunking,
    so the chunks index the repaired text and their spans point into it.
    Wrap only the parsers whose output needs a repair, such as dehyphenation for PDFs,
    since a hyphen at the end of a line elsewhere is usually meant.

    Args:
        parser: The parser whose Markdown is repaired.
        dehyphenate: Whether to join the words a hyphen at the end of a line split, see `exar.ingest.repair.dehyphenate`.
        footnotes: Whether to inline every footnote at its references, see `exar.ingest.repair.inline_footnotes`.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     path = Path(tmp, "scan.txt")
        ...     _ = path.write_text("A Verbin-\ndung[^1].\n\n[^1]: A note.\n")
        ...     Repaired(parser=PlainText(fence=False))(path).markdown
        'A Verbindung (A note).\n\n'
    """

    parser: Annotated[SyncParser, COMPONENT]
    dehyphenate: bool = True
    footnotes: bool = True

    @override
    def __call__(self, source: Path, /) -> Parsed:
        parsed = self.parser(source)
        markdown = parsed.markdown

        if self.dehyphenate:
            markdown = dehyphenate(markdown)

        if self.footnotes:
            markdown = inline_footnotes(markdown)

        return replace(parsed, markdown=markdown)

    def prepare(self) -> None:
        prepare_sync(self.parser)


@dataclass(slots=True, frozen=True, kw_only=True)
class WithMacros(SyncParser):
    """Parses with a parser, then appends the macros and scripts the file embeds, such as VBA modules, see `exar.ingest.macros`.

    They follow the document under a `## Macros` heading, a code block per module,
    so the logic of a workbook or a form is searchable with its content.
    Macros that cannot be read are logged and left out, since the document itself was read.

    Args:
        parser: The parser of the document.
    """

    parser: Annotated[SyncParser, COMPONENT]

    @override
    def __call__(self, source: Path, /) -> Parsed:
        parsed = self.parser(source)

        try:
            macros = extract_macros(source)
        except ValueError, MissingExtra:
            logger.warning("Skipping the macros of %s", source.name, exc_info=True)
            macros = ()

        if not macros:
            return parsed

        return replace(
            parsed,
            markdown=f"{parsed.markdown.rstrip()}\n\n## Macros\n\n{render(macros)}",
        )

    def prepare(self) -> None:
        prepare_sync(self.parser)


_DROP_IMAGES = "function Image(el) return {} end\n"
"""A pandoc Lua filter that removes every image from the document."""

_MAX_OUTPUT = 256 * 1024**2
"""Bytes of Markdown a converter may write, past which it is killed rather than filling memory."""

_MEMORY = 4 * 1024**3
"""Default of the bytes of memory a converter may use."""


def _run(
    args: list[str],
    *,
    timeout: float | None,
    memory: int | None = None,
    files: int | None = _MAX_OUTPUT,
    cwd: Path | None = None,
) -> bytes:
    """Runs an executable through `exar.subprocess.run` and returns its standard output.

    Blocking, as a parser is, so it runs the command on an event loop of its own.
    The executable sees only the `PATH`, the locale, and the temporary directory of the environment, never the secrets of the server,
    and joins the process group of the caller, so a `ProcessPool` that kills its worker kills it too.
    A file it writes is cut off at *files* bytes, failing it, before it fills the disk.

    Raises:
        ValueError: If it fails, with its standard error and return code, which is negative for a signal.
        TimeoutError: If it runs longer than the timeout, after it is killed.
        exar.subprocess.OutputTooLarge: If it writes more than `_MAX_OUTPUT` bytes, after it is killed.
    """
    limits = ProcessLimits(
        timeout=timeout, cpu=None, memory=memory, files=files, output=_MAX_OUTPUT
    )
    env = sanitized_env("LANG", "LC_ALL", "TMPDIR")

    try:
        return run_sync(
            run(args, cwd=cwd, env=env, limits=limits, own_group=False)
        ).stdout
    except SubprocessError as error:
        result = error.result

        raise ValueError(
            f"{result.stderr_text.strip()} (return code {result.returncode})".strip()
        ) from error


@dataclass(slots=True, frozen=True, kw_only=True)
class Pandoc(SyncParser):
    """Parses the many formats of the `pandoc` executable, such as ODT, RST, EPUB, LaTeX, and Org.

    pandoc runs with `--sandbox`, so the includes and images a file references, such as an RST `include`,
    a LaTeX `\\input`, or an HTML `<img>` of a path or URL, are never read.
    Images are extracted only from the formats that contain them, such as DOCX, EPUB, and ODT.

    Args:
        formats: Input formats of suffixes that pandoc does not infer, such as `{".txt": "markdown"}`.
        extract_assets: Whether to extract the assets, such as images, else they are dropped with their references.
        timeout: Seconds pandoc may run.
        memory: Bytes of heap pandoc may use, unlimited if None,
            enforced by its runtime since a limit of its address space breaks it.
        max_assets: Bytes of the images extracted from one file, unlimited if None,
            and of each one while pandoc writes it.

    Raises:
        ValueError: If pandoc fails, exceeds its memory, or extracts more than `max_assets` bytes.
    """

    formats: Mapping[str, str] = field(default_factory=dict)
    extract_assets: bool = True
    timeout: Annotated[float | None, RUNTIME] = 300
    memory: Annotated[int | None, RUNTIME] = _MEMORY
    max_assets: Annotated[int | None, RUNTIME] = _MAX_OUTPUT

    @override
    def __call__(self, source: Path, /) -> Parsed:
        suffix = source.suffix.lower()
        heap = [] if self.memory is None else ["+RTS", f"-M{self.memory}", "-RTS"]
        args = ["pandoc", *heap, "--sandbox", "--to", "markdown"]

        if (format := self.formats.get(suffix)) is not None:
            args += ["--from", format]

        with tempfile.TemporaryDirectory() as tmp:
            media = Path(tmp).resolve() / "media"
            media.mkdir()

            if not self.extract_assets:
                # The sandbox confines readers and writers, not filters, so pandoc reads it.
                drop = media.parent / "drop-images.lua"
                drop.write_text(_DROP_IMAGES)
                args += ["--lua-filter", str(drop)]
            elif suffix in ZIP_CONTAINER_EXTENSIONS:
                # Relative to the working directory, so pandoc references the images by their asset paths.
                args.append("--extract-media=")

            output = _run(
                [*args, str(source.resolve())],
                cwd=media,
                timeout=self.timeout,
                files=self.max_assets,
            )

            return Parsed(
                markdown=output.decode(errors="replace"),
                assets=collect_assets(media, limit=self.max_assets),
            )


@dataclass(slots=True, frozen=True, kw_only=True)
class Pdftotext(SyncParser):
    """Extracts the text of a PDF with poppler's `pdftotext`.

    Poppler maps glyph names to Unicode for fonts without a ToUnicode map,
    so it recovers PDFs that other backends turn into raw glyph names.

    Args:
        layout: Whether to keep the physical layout instead of the reading order.
        timeout: Seconds pdftotext may run.
        memory: Bytes of address space pdftotext may use, unlimited if None, where the platform enforces it.

    Raises:
        ValueError: If the text is empty or still garbled.
    """

    layout: bool = False
    timeout: Annotated[float | None, RUNTIME] = 300
    memory: Annotated[int | None, RUNTIME] = _MEMORY

    @override
    def __call__(self, source: Path, /) -> Parsed:
        args = [
            "pdftotext",
            "-enc",
            "UTF-8",
            "-q",
            *(["-layout"] if self.layout else []),
            str(source.resolve()),
            "-",
        ]
        text = (
            _run(args, timeout=self.timeout, memory=self.memory)
            .decode(errors="replace")
            .replace("\f", "\n\n")
            .strip()
        )

        if not text or garbled(text):
            raise ValueError(f"{source.name} has no readable text")

        return Parsed(markdown=text)


@dataclass(slots=True, frozen=True, kw_only=True)
class MarkItDown(SyncParser):
    """Parses Office documents, PDFs, HTML, and more with Microsoft's MarkItDown."""

    @override
    def __call__(self, source: Path, /) -> Parsed:
        from markitdown import MarkItDown as Converter

        return Parsed(markdown=str(Converter().convert(source).text_content))


@dataclass(slots=True, frozen=True, kw_only=True)
class Anydoc(SyncParser):
    """Parses Office, OpenDocument, RTF, EPUB, and CSV files with anydoc, fast and without models.

    Embedded images are left out, since anydoc renders them as their alternative text only.
    """

    @override
    def __call__(self, source: Path, /) -> Parsed:
        import anydoc

        return Parsed(markdown=anydoc.to_markdown(source))


@dataclass(slots=True, frozen=True, kw_only=True)
class PdfInspector(SyncParser):
    """Parses PDFs with a text layer with pdf-inspector, layout aware and without OCR.

    Args:
        page_markers: Whether to precede every page with a `<!-- Page N -->` comment,
            which sizes headings per page instead of per document.

    Raises:
        ValueError: If the PDF has no text layer.
    """

    page_markers: bool = False

    @override
    def __call__(self, source: Path, /) -> Parsed:
        import pdf_inspector

        if self.page_markers:
            pages = pdf_inspector.extract_pages_markdown(str(source)).pages
            markdown = "\n\n".join(
                f"<!-- Page {page.page + 1} -->\n\n{page.markdown}".rstrip()
                for page in pages
            )
        else:
            markdown = pdf_inspector.process_pdf(str(source)).markdown or ""

        if not markdown.strip():
            raise ValueError(f"{source.name} has no text layer")

        return Parsed(markdown=markdown)


@dataclass(slots=True, frozen=True, kw_only=True)
class PdfOxide(PdfOxideFields, SyncParser):
    """Parses PDFs with pdf_oxide, optionally running OCR on the pages without a text layer.

    Args:
        preserve_layout: Whether to keep the visual columns instead of the reading order.
        detect_headings: Whether to turn detected headings into Markdown headings.
        extract_assets: Whether to extract the assets, such as images, else they are dropped with their references.
        ocr_models: Paths of the PaddleOCR detection model, recognition model, and dictionary,
            no OCR if None.
        threads: Threads of the OCR engine.
    """

    @override
    def __call__(self, source: Path, /) -> Parsed:
        from ._pdf_oxide import parse

        return parse(source, self)


@dataclass(slots=True, frozen=True, kw_only=True)
class Kreuzberg(SyncParser):
    """Parses more than 75 formats with Kreuzberg, running Tesseract OCR where needed.

    Args:
        force_ocr: Whether to run OCR even on files with a text layer.
        ocr_languages: Tesseract language codes, resolved through `TESSDATA_PREFIX`.
        quality_processing: Whether to clean up the extracted text.
        extract_assets: Whether to extract the assets, such as images, else they are dropped with their references.
    """

    force_ocr: bool = False
    ocr_languages: tuple[str, ...] = ("eng",)
    quality_processing: bool = True
    extract_assets: bool = True

    @override
    def __call__(self, source: Path, /) -> Parsed:
        from kreuzberg import (
            ExtractionConfig,
            ImageExtractionConfig,
            OcrConfig,
            TesseractConfig,
            extract_file_sync,
        )

        config = ExtractionConfig(
            force_ocr=self.force_ocr,
            output_format="markdown",
            # Its caches would grow without bound, and inputs are never parsed twice.
            use_cache=False,
            enable_quality_processing=self.quality_processing,
            ocr=OcrConfig(
                backend="tesseract",
                language="+".join(self.ocr_languages),
                tesseract_config=TesseractConfig(use_cache=False),
            ),
            images=ImageExtractionConfig(),
        )
        result = extract_file_sync(source, config=config)
        markdown = str(result.content)

        # Kreuzberg's own switch keeps the images of some formats, such as DOCX, referenced,
        # so they are dropped here instead, sparing their conversion to PNG.
        if not self.extract_assets:
            return drop_assets(Parsed(markdown=markdown))

        assets: dict[str, Asset] = {}

        for image in result.images or []:
            if (data := image.get("data")) is None:
                continue

            index = image.get("image_index", len(assets))
            format = image.get("format", "png")
            # Kreuzberg references each image by its index and original format.
            reference = f"![](image_{index}.{format})"
            name = f"image_{index:06}.png"

            if format.lower() != "png":
                data = png(PIL.Image.open(BytesIO(data)))

            page = image.get("page_number")
            assets[name] = Asset(data=data, page=None if page is None else int(page))
            markdown = markdown.replace(reference, f"![]({name})")

        return Parsed(markdown=markdown, assets=dict(assets))


@dataclass(slots=True, frozen=True, kw_only=True)
class Docling(DoclingFields, SyncParser):
    """Parses Office documents, PDFs, images, and HTML with Docling, with layout and table models.

    Converters are shared per process by the settings that change their models, see `exar.ingest.resources`.

    Args:
        ocr: Whether to run OCR on PDFs and images.
        ocr_languages: Tesseract language codes, resolved through `TESSDATA_PREFIX`.
        skip_ocr_with_text: Whether a PDF with a text layer on every page skips OCR.
        remote_ocr: The model that reads the pages needing OCR in place of Tesseract,
            which then runs only on the other formats Docling renders as pages.
            A PDF sends it only those pages, rendered as images, and keeps the local conversion of the others,
            while an image is sent whole.
            Tesseract reads a page it fails on, such as one it loops on, if `ocr_languages` holds a language.
        extract_assets: Whether to extract the assets, such as images, else they are dropped with their references.
        classify_assets: Whether to classify the assets for their `AssetRole`.
        threads: Threads of the models.
        batch_size: Pages fed to the layout, table, and OCR models at once.
        device: Device of the models.
        max_image_pixels: Pixels an image of an image, HTML, or Markdown file may have, the default of Docling if None.
            Images embedded in other formats, such as Office documents, keep the limit of Pillow, see `limit_worker`.

    Raises:
        IncompleteConversion: When a page was not read in full, locally or by the `RemoteOcr` and Tesseract.
    """

    @override
    def __call__(self, source: Path, /) -> Parsed:
        from ._docling import parse

        return parse(source, self)

    def prepare(self) -> None:
        """Loads the layout, table, and classification models of its PDF pipeline."""
        from ._docling import prepare

        prepare(self)
