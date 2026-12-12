"""The Docling backend of `exar.ingest.parsers.Docling`."""

import base64
import logging
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from io import BytesIO
from pathlib import Path
from types import MappingProxyType
from typing import TypedDict, override

import httpx2
import pdf_inspector
import PIL.PngImagePlugin
import pypdfium2
from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.backend_options import (
    HTMLBackendOptions,
    MarkdownBackendOptions,
    PdfBackendOptions,
)
from docling.datamodel.base_models import (
    ConversionStatus,
    DocumentStream,
    FormatToExtensions,
    InputFormat,
    OpenAiApiResponse,
    VlmStopReason,
)
from docling.datamodel.document import ConversionResult
from docling.datamodel.pipeline_options import (
    ConvertPipelineOptions,
    TesseractOcrOptions,
    ThreadedPdfPipelineOptions,
    VlmConvertOptions,
    VlmPipelineOptions,
)
from docling.datamodel.vlm_engine_options import ApiVlmEngineOptions, VlmEngineType
from docling.document_converter import DocumentConverter
from docling.models.inference_engines.vlm.api_openai_compatible_engine import (
    ApiVlmEngine,
)
from docling.models.inference_engines.vlm.base import VlmEngineInput, VlmEngineOutput
from docling.models.stages.vlm_convert.vlm_convert_model import VlmConvertModel
from docling.pipeline.vlm_pipeline import VlmPipeline
from docling.utils.stop_reason import normalize_stop_reason
from docling_core.types.doc import DoclingDocument, PictureItem
from pydantic import AnyUrl, ValidationError

from ..typing import Asset, AssetRole, BBox, Parsed
from ._fields import DoclingFields
from .host import Device, IncompleteConversion, RemoteOcr
from .media import png
from .model import link_images
from .resources import load

logger = logging.getLogger(__name__)


# The formats whose pipeline runs OCR, every other one converting alike without it.
_PDF_FORMATS = frozenset({InputFormat.PDF, InputFormat.IMAGE, InputFormat.METS_GBS})
# The formats a `RemoteOcr` reads, rendered page by page.
_PAGE_FORMATS = frozenset({InputFormat.PDF, InputFormat.IMAGE})
# The format of each lowercase suffix of `_PDF_FORMATS`.
_SUFFIX_FORMATS = MappingProxyType(
    {
        f".{extension}": format
        for format in _PDF_FORMATS
        for extension in FormatToExtensions[format]
    }
)
# Backends that bound the pixels of an image by an option of their own instead of the limit of Pillow.
_PIXEL_BOUNDED = MappingProxyType(
    {
        InputFormat.IMAGE: PdfBackendOptions,
        InputFormat.HTML: HTMLBackendOptions,
        InputFormat.MHTML: HTMLBackendOptions,
        InputFormat.MD: MarkdownBackendOptions,
    }
)
_DECORATIVE = frozenset(
    {"icon", "logo", "signature", "stamp", "bar_code", "qr_code", "page_thumbnail"}
)
_UNKNOWN = frozenset({"other", "picture_group"})


class _Update(TypedDict, total=False):
    pipeline_cls: type[VlmPipeline]
    pipeline_options: ConvertPipelineOptions
    backend_options: PdfBackendOptions | HTMLBackendOptions | MarkdownBackendOptions


# Office documents embed images with text chunks beyond the 1 MB default of Pillow.
# The derived constants are set since PngImagePlugin reads SAFEBLOCK only on import.
PIL.PngImagePlugin.MAX_TEXT_CHUNK = 32 * 1024 * 1024  # ty: ignore[invalid-assignment]
PIL.PngImagePlugin.MAX_TEXT_MEMORY = 64 * 1024 * 1024


def _pages_needing_ocr(source: Path) -> list[int] | None:
    """The 0-based pages of a PDF that need OCR, None if it cannot be classified."""
    try:
        classification = pdf_inspector.classify_pdf(str(source))
    except Exception:  # noqa: BLE001
        # The bindings document no errors, and a needless OCR pass beats a failed parse.
        return None

    if classification.page_count == 0:
        return None

    return sorted(classification.pages_needing_ocr)


def _has_text_layer(source: Path) -> bool:
    """Whether no page of a PDF needs OCR, false if it cannot be classified.

    A single scanned page sends the whole document to OCR, which keeps its text.
    """
    return _pages_needing_ocr(source) == []


def _format(source: Path) -> InputFormat | None:
    """The format of *source* among `_PDF_FORMATS`, None for any other one."""
    return _SUFFIX_FORMATS.get(source.suffix.lower())


def _ocr_locally(source: Path, config: DoclingFields) -> bool:
    """Whether Tesseract reads *source*, false for a format that converts alike without it.

    Every such format thus shares the converter without OCR, the only local one a `RemoteOcr` needs.
    """
    format = _format(source)

    return (
        config.ocr
        and format is not None
        and not (
            config.skip_ocr_with_text
            and format == InputFormat.PDF
            and _has_text_layer(source)
        )
    )


@dataclass(slots=True, frozen=True)
class _Models:
    """What a converter is built from, the key under which it is shared, so settings that change no model share one."""

    ocr: bool
    ocr_languages: tuple[str, ...]
    extract_assets: bool
    classify_assets: bool
    threads: int
    batch_size: int
    device: Device
    max_image_pixels: int | None
    remote: RemoteOcr | None


def _models(
    config: DoclingFields, ocr: bool, remote: RemoteOcr | None = None
) -> _Models:
    return _Models(
        ocr=ocr,
        ocr_languages=config.ocr_languages if ocr else (),
        extract_assets=config.extract_assets,
        classify_assets=config.classify_assets,
        threads=config.threads,
        batch_size=config.batch_size,
        device=config.device,
        max_image_pixels=config.max_image_pixels,
        remote=None if remote is None else replace(remote, concurrency=1),
    )


def _build(config: _Models) -> DocumentConverter:
    accelerator = AcceleratorOptions(
        num_threads=config.threads,
        device=AcceleratorDevice(config.device),
    )
    batch_size = config.batch_size
    pdf = ThreadedPdfPipelineOptions(
        do_ocr=config.ocr,
        do_picture_classification=config.extract_assets and config.classify_assets,
        generate_picture_images=config.extract_assets,
        ocr_options=TesseractOcrOptions(lang=list(config.ocr_languages)),
        accelerator_options=accelerator,
        ocr_batch_size=batch_size,
        layout_batch_size=batch_size,
        table_batch_size=batch_size,
    )
    convert = ConvertPipelineOptions(accelerator_options=accelerator)
    vlm = None if config.remote is None else _vlm(config.remote, config)
    converter = DocumentConverter()

    for format, default in converter.format_to_options.items():
        update: _Update = {
            "pipeline_options": pdf if format in _PDF_FORMATS else convert
        }

        if vlm is not None and format in _PAGE_FORMATS:
            update = {"pipeline_cls": _RemotePipeline, "pipeline_options": vlm}

        backend = _PIXEL_BOUNDED.get(format)

        if backend is not None and config.max_image_pixels is not None:
            update["backend_options"] = backend.model_validate(
                {"max_image_pixels": config.max_image_pixels}
            )

        converter.format_to_options[format] = default.model_copy(update=update)

    return converter


def _converter(config: DoclingFields, ocr: bool) -> DocumentConverter:
    """The local converter of the process, which holds its own models."""
    return load(_build, _models(config, ocr))


class _EngineOptions(ApiVlmEngineOptions):
    """The options of the API engine of Docling, with the socket or proxy `_Engine` connects through."""

    unix_socket: str | None = None
    proxy: str | None = None


def _vlm(remote: RemoteOcr, config: _Models) -> VlmPipelineOptions:
    """The pipeline that sends every page to *remote*, whose preset sets the prompt and the output format."""
    key = remote.api_key
    engine = _EngineOptions(
        engine_type=VlmEngineType.API,
        url=AnyUrl(f"{remote.base_url.rstrip('/')}/chat/completions"),
        headers={} if key is None else {"Authorization": f"Bearer {key}"},
        # Any param replaces the API params of the preset,
        # while its token limit and temperature are sent per request.
        params={} if remote.model is None else {"model": remote.model},
        timeout=remote.timeout,
        unix_socket=remote.unix_socket,
        proxy=remote.proxy,
    )

    return VlmPipelineOptions(
        vlm_options=VlmConvertOptions.from_preset(remote.preset, engine_options=engine),
        enable_remote_services=True,
        generate_picture_images=config.extract_assets,
    )


# A field of vLLM, which ends a generation that repeats a span of 4 to 64 tokens 32 times in a row,
# as a looping model does long before its token limit.
_REPETITION_DETECTION = {"min_pattern_size": 4, "max_pattern_size": 64, "min_count": 32}


def _client(options: ApiVlmEngineOptions) -> httpx2.Client:
    """A client of the endpoint in *options* alone, following no redirect and taking no proxy from the environment.

    It connects over the socket of *options* if it names one, else through its proxy, else directly.
    """
    socket, proxy = (
        (options.unix_socket, options.proxy)
        if isinstance(options, _EngineOptions)
        else (None, None)
    )

    return httpx2.Client(
        transport=None if socket is None else httpx2.HTTPTransport(uds=socket),
        proxy=proxy if socket is None else None,
        headers=options.headers,
        timeout=options.timeout,
        follow_redirects=False,
        trust_env=False,
    )


def _failed(reason: str) -> VlmEngineOutput:
    """The output of a page the model did not read, which Docling reports as a partial conversion."""
    return VlmEngineOutput(
        text="", stop_reason=VlmStopReason.INFERENCE_ERROR, metadata={"error": reason}
    )


class _Engine(ApiVlmEngine):
    """The API engine of Docling, posting every page through `_client` rather than a session of its own."""

    @override
    def predict_batch(self, input_batch: list[VlmEngineInput]) -> list[VlmEngineOutput]:
        """Read the pages of a batch one after another, as every conversion sends one page."""
        with _client(self.options) as client:
            return [self._read(client, page) for page in input_batch]

    def _read(self, client: httpx2.Client, page: VlmEngineInput) -> VlmEngineOutput:
        image = base64.b64encode(png(page.image)).decode()
        content = [
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{image}"},
            },
            {"type": "text", "text": page.prompt},
        ]
        payload = {
            "messages": [{"role": "user", "content": content}],
            "repetition_detection": _REPETITION_DETECTION,
            **self._params(page),
        }

        try:
            response = client.post(str(self.options.url), json=payload)

            # A redirect counts as a failure too, since the page may go nowhere else.
            if not response.is_success:
                return _failed(f"HTTP {response.status_code}")

            answer = OpenAiApiResponse.model_validate_json(response.content)
        except (httpx2.HTTPError, ValidationError) as error:
            return _failed(f"{type(error).__name__}: {error}")

        if not answer.choices:
            return _failed("The response holds no choice")

        choice = answer.choices[0]

        return VlmEngineOutput(
            text=(choice.message.content or "").strip(),
            # A loop vLLM ended early, which Docling does not know, would have run into the token limit.
            stop_reason=normalize_stop_reason(
                "length"
                if choice.finish_reason == "repetition"
                else choice.finish_reason
            ),
        )

    def _params(self, page: VlmEngineInput) -> dict[str, object]:
        """The API params of *page*, layered as the API engine of Docling does."""
        params: dict[str, object] = (
            {} if self.user_params else dict(self.model_api_params)
        )
        params["temperature"] = page.temperature

        if page.max_new_tokens:
            params["max_tokens"] = page.max_new_tokens

        params.update(page.extra_generation_config.get("api_params", {}))
        params.update(self.user_params)

        if "max_completion_tokens" in params:
            _ = params.pop("max_tokens", None)

        if page.stop_strings and "stop" not in self.user_params:
            params["stop"] = page.stop_strings

        return params


class _RemotePipeline(VlmPipeline):
    """The VLM pipeline of Docling, reading its pages through `_Engine`."""

    def __init__(self, pipeline_options: VlmPipelineOptions) -> None:
        super().__init__(pipeline_options)

        for stage in self.build_pipe:
            if isinstance(stage, VlmConvertModel) and isinstance(
                stage.engine, ApiVlmEngine
            ):
                stage.engine = _Engine(
                    enable_remote_services=True,
                    options=stage.engine.options,
                    model_config=stage.engine.model_config,
                )


def _role(item: PictureItem) -> AssetRole:
    meta = item.meta

    if (
        meta is None
        or meta.classification is None
        or not meta.classification.predictions
    ):
        return AssetRole.UNKNOWN

    label = str(meta.classification.get_main_prediction().class_name)

    if label in _DECORATIVE:
        return AssetRole.DECORATIVE

    return AssetRole.UNKNOWN if label in _UNKNOWN else AssetRole.INFORMATIVE


def _bbox(item: PictureItem, document: DoclingDocument) -> BBox | None:
    if not item.prov:
        return None

    prov = item.prov[0]
    page = document.pages.get(prov.page_no)

    if page is None or page.size is None:
        return None

    box = prov.bbox.to_top_left_origin(page_height=page.size.height).normalized(
        page.size
    )

    return BBox(
        x_min=float(box.l), y_min=float(box.t), x_max=float(box.r), y_max=float(box.b)
    )


def prepare(config: DoclingFields) -> None:
    """Builds the PDF pipeline of the converter reading PDFs locally, which loads every model it holds, downloading them on the first run.

    With a `RemoteOcr`, that is the converter without OCR, which reads the pages not sent to the model.
    """
    ocr = config.ocr and config.remote_ocr is None
    _ = _converter(config, ocr).initialize_pipeline(InputFormat.PDF)


@dataclass(slots=True, frozen=True)
class _Part:
    """The pages of a parsed file taken from one converted document.

    Args:
        document: The converted document.
        page_no: Its one page taken, every page if None.
        page: The page of the file it holds, if it differs from the pages of *document*.
    """

    document: DoclingDocument
    page_no: int | None = None
    page: int | None = None


def _document(result: ConversionResult, shown: str) -> DoclingDocument:
    """The document of *result*, converted from *shown*.

    Raises:
        IncompleteConversion: When Docling did not convert every page, naming those it failed.
    """
    if result.status != ConversionStatus.SUCCESS:
        errors = "; ".join(
            f"page {error.page_no or '?'} {error.component_type}: {error.error_message}"
            for error in result.errors
        )

        raise IncompleteConversion(
            f"Docling did not read {shown}: {errors or result.status.value}"
        )

    return result.document


def _convert(
    converter: DocumentConverter, source: Path | DocumentStream
) -> DoclingDocument:
    """Converts *source* locally, a corrupt one raising the `ConversionError` of Docling.

    Raises:
        IncompleteConversion: When a page was not converted in full.
    """
    return _document(converter.convert(source), source.name)


def _read_remotely(
    source: Path | DocumentStream, config: DoclingFields, remote: RemoteOcr, shown: str
) -> DoclingDocument | IncompleteConversion:
    """Reads every page of *source*, *shown* in errors, with *remote*, the failure if a page was not read in full."""
    try:
        return _document(
            load(_build, _models(config, True, remote)).convert(
                source, raises_on_error=False
            ),
            shown,
        )
    except IncompleteConversion as failure:
        return failure


def _recovered(
    outcome: DoclingDocument | IncompleteConversion,
    source: Callable[[], Path | DocumentStream],
    config: DoclingFields,
) -> DoclingDocument:
    """The *outcome* of the remote model, or Tesseract reading *source* where the model failed.

    Raises:
        IncompleteConversion: The failure, when Tesseract has no language or fails too.
    """
    if isinstance(outcome, DoclingDocument):
        return outcome

    if not config.ocr_languages:
        raise outcome

    try:
        document = _convert(_converter(config, True), source())
    except Exception as error:
        raise outcome from error

    logger.warning("Tesseract read what the remote OCR did not: %s", outcome)

    return document


def _page(source: Path, page: int) -> DocumentStream:
    """The 0-based *page* of the PDF *source* as a document of its own."""
    output = BytesIO()

    with pypdfium2.PdfDocument(source) as pdf, pypdfium2.PdfDocument.new() as single:
        single.import_pages(pdf, [page])
        single.save(output)

    output.seek(0)

    return DocumentStream(name=source.name, stream=output)


def _read_page(
    source: Path, config: DoclingFields, remote: RemoteOcr, page: int
) -> DoclingDocument | IncompleteConversion:
    """Reads the 0-based *page* of the PDF *source* with *remote*, sending it alone."""
    return _read_remotely(
        _page(source, page), config, remote, f"page {page + 1} of {source.name}"
    )


def _native(source: Path, config: DoclingFields) -> DoclingDocument:
    """Converts the PDF *source* locally without OCR."""
    return _convert(_converter(config, False), source)


def _scanned(source: Path, config: DoclingFields, remote: RemoteOcr) -> list[_Part]:
    """Reads the pages of a PDF that need OCR with *remote*, each on its own, and the others locally without OCR.

    The local conversion runs in a worker of its own while the remote pages are in flight.
    Tesseract reads the pages the remote model failed on in this thread, since a local converter is not thread-safe,
    and a page it fails on too stops the pages not yet sent.
    """
    with pypdfium2.PdfDocument(source) as pdf:
        count = len(pdf)

    # A PDF that cannot be classified is read wholly with OCR.
    needing = _pages_needing_ocr(source) if config.skip_ocr_with_text else None
    scanned = list(range(count)) if needing is None else needing

    if not scanned:
        return [_Part(_native(source, config))]

    with ThreadPoolExecutor(remote.concurrency + 1) as pool:
        native = pool.submit(_native, source, config) if len(scanned) < count else None
        outcomes = pool.map(
            partial(_read_page, source, config, remote),
            scanned,
            buffersize=remote.concurrency,
        )
        read = {
            page: _recovered(outcome, partial(_page, source, page), config)
            for page, outcome in zip(scanned, outcomes, strict=True)
        }

    if native is None:
        return [_Part(read[page], page=page + 1) for page in range(count)]

    document = native.result()

    return [
        _Part(read[page], page=page + 1) if page in read else _Part(document, page + 1)
        for page in range(count)
    ]


def _assets(part: _Part, extract: bool) -> Iterator[Asset | None]:
    """One asset per image placeholder of *part*, None for a picture without an image."""
    document = part.document

    for item, _ in document.iterate_items(page_no=part.page_no):
        if not isinstance(item, PictureItem):
            continue

        # Without images, every placeholder is dropped.
        image = item.get_image(document) if extract else None
        page = part.page or (int(item.prov[0].page_no) if item.prov else None)
        yield (
            None
            if image is None
            else Asset(
                data=png(image),
                role=_role(item),
                bbox=_bbox(item, document),
                page=page,
                caption=item.caption_text(document).strip() or None,
            )
        )


def parse(source: Path, config: DoclingFields) -> Parsed:
    """Parses a file, replacing every image placeholder of Docling with a reference to its asset.

    With a `RemoteOcr`, a PDF sends only its pages needing OCR to the model and an image is sent whole,
    while Tesseract reads a page the model failed on if it has a language.

    Raises:
        IncompleteConversion: When a page was not read in full, locally or by the `RemoteOcr` and Tesseract.
    """
    format = _format(source)
    remote = config.remote_ocr

    if config.ocr and remote is not None and format in _PAGE_FORMATS:
        parts = (
            _scanned(source, config, remote)
            if format == InputFormat.PDF
            else [
                _Part(
                    _recovered(
                        _read_remotely(source, config, remote, source.name),
                        lambda: source,
                        config,
                    )
                )
            ]
        )
    else:
        converter = _converter(config, _ocr_locally(source, config))
        parts = [_Part(_convert(converter, source))]

    # Compact tables, since padding would turn into chunks of whitespace.
    # The placeholders follow the document order of the pictures.
    markdown = "\n\n".join(
        filter(
            None,
            (
                part.document.export_to_markdown(
                    compact_tables=True, page_no=part.page_no
                )
                for part in parts
            ),
        )
    )

    return link_images(
        markdown,
        "<!-- image -->",
        [asset for part in parts for asset in _assets(part, config.extract_assets)],
    )
