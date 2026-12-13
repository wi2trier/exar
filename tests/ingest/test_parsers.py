import shutil
import subprocess
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from email.message import EmailMessage
from functools import partial
from io import BytesIO
from pathlib import Path
from typing import Self

import PIL.Image
import pytest
from pydantic_core import from_json, to_json

from exar.ingest.host import IncompleteConversion, Offloaded, RemoteOcr, fingerprint
from exar.ingest.media import png
from exar.ingest.parsers import (
    AsyncWithFallback,
    Docling,
    Email,
    Json,
    Kreuzberg,
    Pandoc,
    PdfOxide,
    Pdftotext,
    PlainText,
    Repaired,
    WithMacros,
    garbled,
)
from exar.typing import Parsed, SyncParser


@dataclass(slots=True, frozen=True)
class Fixed(SyncParser):
    markdown: str

    def __call__(self, source: Path, /) -> Parsed:
        return Parsed(markdown=self.markdown)


@dataclass(slots=True, frozen=True)
class Failing(SyncParser):
    error: Exception = field(default_factory=lambda: ValueError("unreadable"))

    def __call__(self, source: Path, /) -> Parsed:
        raise self.error


@dataclass(slots=True, frozen=True)
class Recording(SyncParser):
    name: str
    prepared: list[str]

    def __call__(self, source: Path, /) -> Parsed:
        return Parsed(markdown=self.name)

    def prepare(self) -> None:
        self.prepared.append(self.name)


def test_plain_text_decodes_legacy_text(tmp_path: Path) -> None:
    source = tmp_path / "config.ini"
    source.write_bytes("key = Grüße".encode("cp1252"))

    parsed = PlainText()(source)

    assert parsed.markdown == "```ini\nkey = Grüße\n```\n"
    assert parsed.encoding == "cp1252"

    source.write_bytes(b"\x89PNG\r\n\x1a\n\x00")

    with pytest.raises(ValueError, match="not text"):
        PlainText()(source)


async def test_fallback(tmp_path: Path) -> None:
    source = tmp_path / "scan.PDF"
    source.touch()
    garbled_pdf = Offloaded(Fixed("/G56/G6F/G6C/G75/G6D/G65"))

    assert (
        await AsyncWithFallback(
            primary=garbled_pdf, fallback=Offloaded(Fixed("Volume")), trigger=garbled
        )(source)
    ).markdown == "Volume"
    assert await AsyncWithFallback(
        primary=garbled_pdf, fallback=Offloaded(Failing()), trigger=garbled
    )(source) == Parsed(markdown="/G56/G6F/G6C/G75/G6D/G65")

    with pytest.raises(ValueError, match="unreadable"):
        await AsyncWithFallback(
            primary=Offloaded(Failing()), fallback=Offloaded(Fixed(" \n"))
        )(source)

    # A conversion cut short is raised rather than replaced by a fallback reading less.
    with pytest.raises(IncompleteConversion):
        await AsyncWithFallback(
            primary=Offloaded(Failing(IncompleteConversion("page 2"))),
            fallback=Offloaded(Fixed("Native")),
        )(source)


def test_with_macros_appends_the_macros_of_a_document(tmp_path: Path) -> None:
    sheet, note = tmp_path / "sheet.ods", tmp_path / "note.txt"

    with zipfile.ZipFile(sheet, "w") as package:
        package.writestr("Scripts/python/tools.py", "def main():\n    pass\n")

    note.write_text("Plain")
    parser = WithMacros(parser=Fixed("# Sheet\n"))

    markdown = parser(sheet).markdown

    assert markdown.startswith("# Sheet")
    assert "## Macros" in markdown
    assert "def main():" in markdown
    assert parser(note).markdown == "# Sheet\n"


def test_repaired_joins_hyphenated_words_and_inlines_footnotes(tmp_path: Path) -> None:
    source = tmp_path / "scan.pdf"
    markdown = "A Verbin-\ndung[^1], `co-\nde`.\n\n[^1]: A note.\n"

    assert (
        Repaired(parser=Fixed(markdown))(source).markdown
        == "A Verbindung (A note), `co-\nde`.\n\n"
    )
    assert (
        Repaired(parser=Fixed(markdown), dehyphenate=False, footnotes=False)(
            source
        ).markdown
        == markdown
    )


async def test_wrappers_prepare_every_parser_they_run_where_it_runs() -> None:
    prepared: list[str] = []

    for parser in (
        WithMacros(parser=Recording("wrapped", prepared)),
        Repaired(parser=Recording("repaired", prepared)),
    ):
        await Offloaded(parser).prepare()

    assert prepared == ["wrapped", "repaired"]


async def test_async_fallback_runs_each_parser_as_a_task_of_its_own(
    tmp_path: Path,
) -> None:
    source = tmp_path / "scan.pdf"
    source.touch()

    parser = AsyncWithFallback(
        primary=Offloaded(Failing()), fallback=Offloaded(Fixed("Volume"))
    )

    assert (await parser(source)).markdown == "Volume"


@pytest.mark.skipif(shutil.which("pandoc") is None, reason="needs pandoc")
def test_pandoc(tmp_path: Path) -> None:
    source = tmp_path / "notes.rst"
    source.write_text("Title\n=====\n\nSome *text*.\n")

    assert Pandoc()(source).markdown.strip() == "# Title\n\nSome *text*."


@pytest.mark.skipif(shutil.which("pandoc") is None, reason="needs pandoc")
def test_pandoc_reads_nothing_but_its_file(tmp_path: Path) -> None:
    secret, image = tmp_path / "secret.txt", tmp_path / "secret.png"
    secret.write_text("SECRET")
    image.write_bytes(png(PIL.Image.new("RGB", (1, 1))))
    sources = {
        "a.rst": f"Title\n=====\n\n.. include:: {secret}\n",
        "b.tex": f"\\input{{{secret}}}\n",
        "c.org": f'#+INCLUDE: "{secret}"\n',
        "d.html": f'<img src="{image}"><img src="file://{image}"><img src="{secret}">',
    }
    parser = Pandoc(
        formats={".rst": "rst", ".tex": "latex", ".org": "org", ".html": "html"}
    )

    for name, content in sources.items():
        source = tmp_path / name
        source.write_text(content)
        parsed = parser(source)

        assert "SECRET" not in parsed.markdown
        assert not parsed.assets

    page = tmp_path / "page.md"
    page.write_text(f"![]({image})\n")
    subprocess.run(["pandoc", str(page), "-o", str(tmp_path / "page.docx")], check=True)
    parsed = parser(tmp_path / "page.docx")

    assert len(parsed.assets) == 1
    assert all(path in parsed.markdown for path in parsed.assets)

    for limited in (Pandoc(max_assets=1), Pandoc(memory=1024**2)):
        with pytest.raises(ValueError):
            limited(tmp_path / "page.docx")


def test_markitdown(tmp_path: Path) -> None:
    pytest.importorskip("markitdown")
    from exar.ingest.parsers import MarkItDown

    source = tmp_path / "page.html"
    source.write_text("<html><body><h1>Title</h1><p>Body</p></body></html>")

    assert MarkItDown()(source).markdown.strip() == "# Title\n\nBody"


def test_kreuzberg_links_images(tmp_path: Path) -> None:
    pytest.importorskip("kreuzberg")
    source = _docx_with_images(tmp_path / "images.docx", ("PNG", "JPEG"))
    parsed = Kreuzberg()(source)

    assert parsed.markdown.split() == [
        "![](image_000000.png)",
        "![](image_000001.png)",
    ]
    assert list(parsed.assets) == ["image_000000.png", "image_000001.png"]


def _pdf(path: Path, *lines: str) -> Path:
    """Writes a single page PDF drawing `lines` in a standard font, with a real cross-reference table."""
    shown = " 0 -30 Td ".join(f"({line}) Tj" for line in lines)
    stream = f"BT /F1 24 Tf 72 700 Td {shown} ET".encode()
    objects = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Resources<</Font<</F1 4 0 R>>>>/Contents 5 0 R>>",
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
        b"<</Length %d>>stream\n%s\nendstream" % (len(stream), stream),
    ]
    output = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []

    for number, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output += b"%d 0 obj%s endobj\n" % (number, body)

    xref = len(output)
    output += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    output += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    output += b"trailer<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    path.write_bytes(bytes(output))

    return path


def test_pdf_inspector(tmp_path: Path) -> None:
    pytest.importorskip("pdf_inspector")
    from exar.ingest.parsers import PdfInspector

    source = _pdf(tmp_path / "report.pdf", "Fixture Heading")
    plain = PdfInspector()(source)

    assert "Fixture Heading" in plain.markdown
    assert "<!-- Page" not in plain.markdown
    assert PdfInspector(page_markers=True)(source).markdown.startswith(
        "<!-- Page 1 -->"
    )

    with pytest.raises(ValueError, match="no text layer"):
        PdfInspector()(_pdf(tmp_path / "scan.pdf", ""))


def test_docling_runs_ocr_only_where_it_changes_the_conversion(tmp_path: Path) -> None:
    pytest.importorskip("docling")
    from exar.ingest._docling import _ocr_locally

    config = Docling()

    assert not _ocr_locally(_pdf(tmp_path / "report.pdf", "Fixture Heading"), config)
    assert _ocr_locally(_pdf(tmp_path / "scan.pdf", ""), config)
    # A PDF that cannot be classified is read with OCR.
    assert _ocr_locally(tmp_path / "missing.pdf", config)
    assert _ocr_locally(tmp_path / "photo.PNG", config)
    assert not _ocr_locally(tmp_path / "letter.docx", config)
    assert not _ocr_locally(tmp_path / "photo.png", Docling(ocr=False))


def test_docling_shares_a_converter_between_settings_that_change_no_model() -> None:
    pytest.importorskip("docling")
    from exar.ingest._docling import _models

    other = Docling(skip_ocr_with_text=False, ocr_languages=("deu",))

    assert _models(Docling(), False) == _models(other, False)
    assert _models(Docling(), True) != _models(other, True)


def test_docling_prepares_the_converter_it_reads_pdfs_with(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("docling")
    from exar.ingest import _docling

    built: list[bool] = []

    class Converter:
        def initialize_pipeline(self, format: object) -> None:
            pass

    def converter(config: Docling, ocr: bool) -> Converter:
        built.append(ocr)

        return Converter()

    monkeypatch.setattr(_docling, "_converter", converter)
    remote = RemoteOcr(base_url="http://ocr.test/v1", preset="lightonocr3_4b")

    Docling().prepare()
    Docling(remote_ocr=remote).prepare()

    assert built == [True, False]


def test_docling_reads_pages_needing_ocr_with_a_remote_model() -> None:
    pytest.importorskip("docling")
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        VlmConvertOptions,
        VlmPipelineOptions,
    )

    from exar.ingest._docling import _build, _EngineOptions, _models, _RemotePipeline

    remote = RemoteOcr(
        preset="lightonocr3_4b",
        base_url="http://localhost:8000/v1",
        model="lightonocr-3-4b",
        api_key="secret",
        unix_socket="/run/ocr.sock",
        proxy="http://proxy:3128",
    )
    config = Docling(remote_ocr=remote)
    scanned = _build(_models(config, True, remote)).format_to_options

    assert scanned[InputFormat.PDF].pipeline_cls is _RemotePipeline
    assert scanned[InputFormat.IMAGE].pipeline_cls is _RemotePipeline

    options = scanned[InputFormat.PDF].pipeline_options
    assert isinstance(options, VlmPipelineOptions)
    assert isinstance(options.vlm_options, VlmConvertOptions)
    engine = options.vlm_options.engine_options
    assert isinstance(engine, _EngineOptions)
    assert str(engine.url) == "http://localhost:8000/v1/chat/completions"
    assert engine.headers == {"Authorization": "Bearer secret"}
    assert engine.params == {"model": "lightonocr-3-4b"}
    assert engine.unix_socket == "/run/ocr.sock"
    assert engine.proxy == "http://proxy:3128"

    # The endpoint and its key name no output, unlike the preset and the model.
    moved = replace(remote, base_url="http://other/v1", api_key=None, unix_socket=None)
    assert fingerprint(config) == fingerprint(Docling(remote_ocr=moved))
    assert fingerprint(config) != fingerprint(
        Docling(remote_ocr=replace(remote, model="m"))
    )
    assert "secret" not in repr(config)


def test_docling_remote_ocr_connects_through_its_proxy_unless_it_has_a_socket() -> None:
    pytest.importorskip("docling")
    import httpcore2
    import httpx2
    from docling.datamodel.vlm_engine_options import VlmEngineType
    from pydantic import AnyUrl

    from exar.ingest._docling import _client, _EngineOptions

    url = httpx2.URL("http://localhost:8000/v1/chat/completions")
    options = _EngineOptions(
        engine_type=VlmEngineType.API, url=AnyUrl(str(url)), proxy="http://proxy:3128"
    )
    proxied = _client(options)._transport_for_url(url)
    direct = _client(
        options.model_copy(update={"unix_socket": "/run/ocr.sock"})
    )._transport_for_url(url)

    assert isinstance(proxied, httpx2.HTTPTransport)
    assert isinstance(proxied._pool, httpcore2.HTTPProxy)
    assert isinstance(direct, httpx2.HTTPTransport)
    assert not isinstance(direct._pool, httpcore2.HTTPProxy)


def _remote_ocr(
    monkeypatch: pytest.MonkeyPatch, respond: Callable[[], object]
) -> list[dict[str, object]]:
    """Answers every page sent to the remote OCR model with *respond*, returning the payloads of the requests.

    The converters it builds stay with the test, rather than with the process until it exits.
    """
    import httpx2

    from exar.ingest import _docling, resources

    monkeypatch.setattr(resources, "SHARED", resources.Loader())
    requests: list[dict[str, object]] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        requests.append(from_json(request.content))
        response = respond()
        assert isinstance(response, httpx2.Response)

        return response

    monkeypatch.setattr(
        _docling,
        "_client",
        lambda options: httpx2.Client(
            transport=httpx2.MockTransport(handle), headers=options.headers
        ),
    )

    return requests


def _answer(content: str, finish_reason: str) -> object:
    """A chat completion of the remote OCR model."""
    import httpx2

    return httpx2.Response(
        200,
        json={
            "id": "page",
            "created": 0,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": finish_reason,
                }
            ],
        },
    )


def _redirect() -> object:
    """A redirect, which fails the page rather than taking it elsewhere."""
    import httpx2

    return httpx2.Response(307, headers={"Location": "http://elsewhere/v1"})


@pytest.mark.parametrize(
    "failure",
    [_redirect, partial(_answer, "Looping", "repetition")],
    ids=["redirect", "loop"],
)
def test_docling_reads_a_page_the_remote_model_failed_on_with_tesseract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Callable[[], object]
) -> None:
    pytest.importorskip("docling")
    from docling.datamodel.base_models import ConversionStatus
    from docling_core.types.doc import DocItemLabel, DoclingDocument

    from exar.ingest import _docling

    document = DoclingDocument(name="local")
    _ = document.add_text(label=DocItemLabel.TEXT, text="Tesseract text")

    @dataclass(slots=True, frozen=True)
    class Local:
        document: DoclingDocument
        status: ConversionStatus = ConversionStatus.SUCCESS
        errors: tuple[()] = ()

        def convert(self, source: object) -> Self:
            return self

    monkeypatch.setattr(_docling, "_converter", lambda config, ocr: Local(document))
    requests = _remote_ocr(monkeypatch, failure)
    source = tmp_path / "scan.png"
    PIL.Image.new("RGB", (200, 150), "green").save(source)
    remote = RemoteOcr(preset="lightonocr3_4b", base_url="http://ocr/v1")

    assert Docling(remote_ocr=remote)(source).markdown == "Tesseract text"
    assert len(requests) == 1
    assert "repetition_detection" in requests[0]


def test_docling_raises_instead_of_dropping_pages_it_did_not_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("docling")
    from docling.datamodel.base_models import (
        ConversionStatus,
        DoclingComponentType,
        ErrorItem,
    )
    from docling_core.types.doc import DocItemLabel, DoclingDocument

    from exar.ingest import _docling
    from exar.ingest.host import IncompleteConversion

    document = DoclingDocument(name="native")
    _ = document.add_text(label=DocItemLabel.TEXT, text="Native text")

    @dataclass(slots=True, frozen=True)
    class Local:
        document: DoclingDocument
        status: ConversionStatus = ConversionStatus.SUCCESS
        errors: tuple[ErrorItem, ...] = ()

        def convert(self, source: Path) -> Self:
            return self

    source = _pdf(tmp_path / "native.pdf", "Native text")
    monkeypatch.setattr(_docling, "_converter", lambda config, ocr: Local(document))

    assert Docling()(source).markdown == "Native text"

    # Docling reports a page its OCR failed on as a partial conversion without it.
    failed = ErrorItem(
        component_type=DoclingComponentType.MODEL,
        module_name="TesseractOcrModel",
        error_message="OCR failed",
        page_no=2,
    )
    monkeypatch.setattr(
        _docling,
        "_converter",
        lambda config, ocr: Local(
            document, ConversionStatus.PARTIAL_SUCCESS, (failed,)
        ),
    )

    with pytest.raises(IncompleteConversion, match="page 2"):
        Docling()(source)


def test_docling_sends_only_the_pages_needing_ocr_to_the_remote_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("docling")
    import pypdfium2
    from docling.datamodel.base_models import ConversionStatus
    from docling_core.types.doc import (
        BoundingBox,
        DocItemLabel,
        DoclingDocument,
        ProvenanceItem,
        Size,
    )

    from exar.ingest import _docling

    source = tmp_path / "mixed.pdf"

    with pypdfium2.PdfDocument.new() as mixed:
        # Enough lines that the text page counts as native beside the scanned one.
        text = _pdf(
            tmp_path / "text.pdf", *(f"Native line {line}" for line in range(5))
        )

        for part in (text, _scan_pdf(tmp_path / "scan")):
            with pypdfium2.PdfDocument(part) as pdf:
                mixed.import_pages(pdf)

        mixed.save(source)

    # The local conversion of the native page, which needs no layout model here.
    native = DoclingDocument(name="mixed")
    _ = native.add_page(page_no=1, size=Size(width=612, height=792))
    _ = native.add_text(
        label=DocItemLabel.TEXT,
        text="Native text",
        prov=ProvenanceItem(
            page_no=1, bbox=BoundingBox(l=0, t=0, r=1, b=1), charspan=(0, 11)
        ),
    )

    @dataclass(slots=True, frozen=True)
    class Converted:
        document: DoclingDocument
        status: ConversionStatus = ConversionStatus.SUCCESS
        errors: tuple[()] = ()

    @dataclass(slots=True, frozen=True)
    class Local:
        def convert(self, source: Path) -> Converted:
            return Converted(native)

    monkeypatch.setattr(_docling, "_converter", lambda config, ocr: Local())
    requests = _remote_ocr(monkeypatch, lambda: _answer("Scanned text", "stop"))
    remote = RemoteOcr(preset="lightonocr3_4b", base_url="http://ocr/v1")
    parsed = Docling(remote_ocr=remote)(source)

    assert len(requests) == 1
    assert parsed.markdown == "Native text\n\nScanned text"


def test_anydoc_converts_structure_to_markdown(tmp_path: Path) -> None:
    pytest.importorskip("anydoc")
    from exar.ingest.parsers import Anydoc

    source = tmp_path / "note.rtf"
    source.write_text(r"{\rtf1\ansi \b Heading\b0 \par Plain body text.\par}")
    parsed = Anydoc()(source)

    assert "**Heading**" in parsed.markdown
    assert "Plain body text." in parsed.markdown


def test_pdftotext(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "legacy.pdf"
    outputs = iter([b"Volume\fflow\n", b"/G56/G6F/G6C/G75/G6D/G65", b" \n"])
    calls: list[list[str]] = []

    def fake_run(args: list[str], **_: object) -> bytes:
        calls.append(args)

        return next(outputs)

    monkeypatch.setattr("exar.ingest.parsers._run", fake_run)

    assert Pdftotext()(source).markdown == "Volume\n\nflow"
    assert calls[0][0] == "pdftotext" and calls[0][-2:] == [str(source), "-"]

    for _ in range(2):
        with pytest.raises(ValueError, match="no readable text"):
            Pdftotext()(source)


def _docx_with_images(path: Path, formats: tuple[str, ...] = ("PNG", "PNG")) -> Path:
    """Writes a DOCX of one picture per format, each a solid color, at *path* with its suffix."""
    docx = pytest.importorskip("docx")
    path = path.with_suffix(".docx")
    document = docx.Document()

    for color, format in zip(("red", "blue", "green"), formats, strict=False):
        image = BytesIO()
        PIL.Image.new("RGB", (40, 30), color).save(image, format)
        document.add_picture(image)

    document.save(str(path))

    return path


def _scan_pdf(path: Path) -> Path:
    """Writes a PDF of a single picture at *path* with its suffix."""
    path = path.with_suffix(".pdf")
    PIL.Image.new("RGB", (200, 150), "green").save(path, "PDF")

    return path


@pytest.mark.parametrize(
    ("parser", "backend", "write"),
    [
        pytest.param(
            Pandoc,
            None,
            _docx_with_images,
            marks=pytest.mark.skipif(
                shutil.which("pandoc") is None, reason="needs pandoc"
            ),
        ),
        (Kreuzberg, "kreuzberg", _docx_with_images),
        (Docling, "docling", _docx_with_images),
        (PdfOxide, "pdf_oxide", _scan_pdf),
    ],
)
def test_images_are_dropped_with_their_references_unless_extracted(
    tmp_path: Path,
    parser: Callable[..., Callable[[Path], Parsed]],
    backend: str | None,
    write: Callable[[Path], Path],
) -> None:
    if backend is not None:
        pytest.importorskip(backend)

    source = write(tmp_path / "source")
    extracted = parser()(source)
    dropped = parser(extract_assets=False)(source)

    assert extracted.assets
    assert all(path in extracted.markdown for path in extracted.assets)
    assert not dropped.assets
    assert "![" not in dropped.markdown


def test_json_lines_of_differing_keys_share_a_table(tmp_path: Path) -> None:
    source = tmp_path / "rows.JSONL"
    source.write_text('{"a": 1, "b": {"c": "x|y"}}\n\n{"a": 2, "d": [1, 2]}\n')

    assert Json()(source).markdown == (
        "| a | b.c | d |\n| --- | --- | --- |\n| 1 | x\\|y |  |\n| 2 |  | [1,2] |\n"
    )

    source.write_text("{")

    with pytest.raises(ValueError):
        Json()(source)


def test_json_keeps_colliding_and_unusual_keys_apart(tmp_path: Path) -> None:
    source = tmp_path / "data.json"
    source.write_bytes(
        to_json(
            {
                "a.b": 1,
                "a": {"b": 2},
                "x\n## injected": 3,
                "empty": [{}, {}],
                "wide": [{f"k{index}": index for index in range(65)}, {"k0": 0}],
            }
        )
    )

    assert Json()(source).markdown == (
        "| key | value |\n| --- | --- |\n"
        '| "a.b" | 1 |\n| a.b | 2 |\n| "x\\n## injected" | 3 |\n'
        + "| empty | [{},{}] |\n"
        + "".join(f"| wide[0].k{index} | {index} |\n" for index in range(65))
        + "| wide[1].k0 | 0 |\n"
    )


def test_a_fallback_parser_has_a_fingerprint() -> None:
    primary = Offloaded(PlainText())

    assert fingerprint(
        AsyncWithFallback(primary=primary, fallback=Offloaded(PlainText()))
    ) != fingerprint(
        AsyncWithFallback(primary=primary, fallback=Offloaded(PlainText(fence=False)))
    )


def test_email_prefers_plain_text_and_lists_attachments() -> None:
    message = EmailMessage()
    message["Subject"] = "Report"
    message["From"] = "a@example.org"
    message["To"] = "b@example.org"
    message.set_content("Plain body.")
    message.add_alternative("<p>HTML body.</p>", subtype="html")
    message.add_attachment(
        b"%PDF", maintype="application", subtype="pdf", filename="r.pdf"
    )

    assert Email().parse_bytes(message.as_bytes()).markdown == (
        "# Report\n\n- **From:** a@example.org\n- **To:** b@example.org\n\n"
        "Plain body.\n\n## Attachments\n\n- r.pdf\n"
    )
