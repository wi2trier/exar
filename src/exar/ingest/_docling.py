"""The Docling backend of `exar.ingest.parsers.Docling`."""

import logging
from functools import lru_cache
from pathlib import Path
from typing import Protocol, TypedDict

import pdf_inspector
import PIL.PngImagePlugin
from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.backend_options import (
    HTMLBackendOptions,
    MarkdownBackendOptions,
    PdfBackendOptions,
)
from docling.datamodel.base_models import (
    ConversionStatus,
    FormatToExtensions,
    InputFormat,
)
from docling.datamodel.pipeline_options import (
    ConvertPipelineOptions,
    TesseractOcrOptions,
    ThreadedPdfPipelineOptions,
    VlmConvertOptions,
    VlmPipelineOptions,
)
from docling.datamodel.settings import settings as docling_settings
from docling.datamodel.vlm_engine_options import ApiVlmEngineOptions, VlmEngineType
from docling.document_converter import DocumentConverter
from docling.pipeline.vlm_pipeline import VlmPipeline
from docling_core.types.doc import DoclingDocument, PictureItem
from pydantic import AnyUrl

from .host import Device, RemoteOcr
from .media import png
from .model import Asset, AssetRole, BBox, Parsed, link_images

logger = logging.getLogger(__name__)


class Settings(Protocol):
    """What the backend reads of the configuration of `Docling`, which it hashes as the key of its converter."""

    @property
    def ocr(self) -> bool: ...

    @property
    def ocr_languages(self) -> tuple[str, ...]: ...

    @property
    def skip_ocr_with_text(self) -> bool: ...

    @property
    def remote_ocr(self) -> RemoteOcr | None: ...

    @property
    def extract_assets(self) -> bool: ...

    @property
    def classify_assets(self) -> bool: ...

    @property
    def threads(self) -> int: ...

    @property
    def batch_size(self) -> int: ...

    @property
    def device(self) -> Device: ...

    @property
    def max_image_pixels(self) -> int | None: ...

    def __hash__(self) -> int: ...


_PDF_FORMATS = frozenset({InputFormat.PDF, InputFormat.IMAGE, InputFormat.METS_GBS})
# The formats a `RemoteOcr` reads, rendered page by page.
_PAGE_FORMATS = frozenset({InputFormat.PDF, InputFormat.IMAGE})
_PAGE_EXTENSIONS = frozenset(
    f".{extension}"
    for format in _PAGE_FORMATS
    for extension in FormatToExtensions[format]
)
# Backends that bound the pixels of an image by an option of their own instead of the limit of Pillow.
_PIXEL_BOUNDED = {
    InputFormat.IMAGE: PdfBackendOptions,
    InputFormat.HTML: HTMLBackendOptions,
    InputFormat.MHTML: HTMLBackendOptions,
    InputFormat.MD: MarkdownBackendOptions,
}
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


def _has_text_layer(source: Path) -> bool:
    """Whether no page of a PDF needs OCR, false if it cannot be classified.

    A single scanned page sends the whole document to OCR, which keeps its text.
    """
    try:
        classification = pdf_inspector.classify_pdf(str(source))
    except Exception:  # noqa: BLE001
        # The bindings document no errors, and a needless OCR pass beats a failed parse.
        return False

    return classification.page_count > 0 and not classification.pages_needing_ocr


def _build(config: Settings, ocr: bool, remote: RemoteOcr | None) -> DocumentConverter:
    accelerator = AcceleratorOptions(
        num_threads=config.threads,
        device=AcceleratorDevice(config.device),
    )
    batch_size = config.batch_size
    pdf = ThreadedPdfPipelineOptions(
        do_ocr=ocr,
        do_picture_classification=config.extract_assets and config.classify_assets,
        generate_picture_images=config.extract_assets,
        ocr_options=TesseractOcrOptions(lang=list(config.ocr_languages)),
        accelerator_options=accelerator,
        ocr_batch_size=batch_size,
        layout_batch_size=batch_size,
        table_batch_size=batch_size,
    )
    convert = ConvertPipelineOptions(accelerator_options=accelerator)
    vlm = None if remote is None else _vlm(remote, config)
    converter = DocumentConverter()

    for format, default in converter.format_to_options.items():
        update: _Update = {
            "pipeline_options": pdf if format in _PDF_FORMATS else convert
        }

        if vlm is not None and format in _PAGE_FORMATS:
            update = {"pipeline_cls": VlmPipeline, "pipeline_options": vlm}

        backend = _PIXEL_BOUNDED.get(format)

        if backend is not None and config.max_image_pixels is not None:
            update["backend_options"] = backend.model_validate(
                {"max_image_pixels": config.max_image_pixels}
            )

        converter.format_to_options[format] = default.model_copy(update=update)

    return converter


# Every local converter holds its own models, so only the configurations in use stay.
@lru_cache(maxsize=2)
def _converter(config: Settings, ocr: bool) -> DocumentConverter:
    return _build(config, ocr, None)


# A remote one holds no models, so it evicts no local one.
@lru_cache(maxsize=2)
def _remote_converter(config: Settings, remote: RemoteOcr) -> DocumentConverter:
    return _build(config, True, remote)


def _vlm(remote: RemoteOcr, config: Settings) -> VlmPipelineOptions:
    """The pipeline that sends every page to *remote*, whose preset sets the prompt and the output format."""
    key = remote.api_key
    engine = ApiVlmEngineOptions(
        engine_type=VlmEngineType.API,
        url=AnyUrl(f"{remote.base_url.rstrip('/')}/chat/completions"),
        headers={} if key is None else {"Authorization": f"Bearer {key}"},
        # Any param replaces the API params of the preset,
        # while its token limit and temperature are sent per request.
        params={} if remote.model is None else {"model": remote.model},
        timeout=remote.timeout,
        concurrency=remote.concurrency,
    )

    return VlmPipelineOptions(
        vlm_options=VlmConvertOptions.from_preset(remote.preset, engine_options=engine),
        enable_remote_services=True,
        generate_picture_images=config.extract_assets,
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


def prepare(config: Settings) -> None:
    """Builds the PDF pipeline of the converter, which loads every model it holds, downloading them on the first run."""
    _ = _converter(config, config.ocr).initialize_pipeline(InputFormat.PDF)


def parse(source: Path, config: Settings) -> Parsed:
    """Parses a file, replacing every image placeholder of Docling with a reference to its asset."""
    ocr = config.ocr and not (
        config.skip_ocr_with_text
        and source.suffix.lower() == ".pdf"
        and _has_text_layer(source)
    )
    remote = config.remote_ocr
    perf = docling_settings.perf
    batch = perf.page_batch_size

    if ocr and remote is not None and source.suffix.lower() in _PAGE_EXTENSIONS:
        converter = _remote_converter(config, remote)
        # The pipeline sends the pages of one batch at a time, a process-wide setting.
        perf.page_batch_size = max(batch, remote.concurrency)
    else:
        converter = _converter(config, ocr)

    try:
        result = converter.convert(source)
    finally:
        perf.page_batch_size = batch
    document = result.document

    if result.status == ConversionStatus.PARTIAL_SUCCESS:
        logger.warning(
            "Docling converted %s only in part: %s",
            source.name,
            "; ".join(
                f"page {error.page_no or '?'} {error.component_type}: {error.error_message}"
                for error in result.errors
            )
            or "no errors reported",
        )

    # One entry per placeholder, so a picture without an image keeps the later ones aligned.
    assets: list[Asset | None] = []

    for item, _ in document.iterate_items():
        if not isinstance(item, PictureItem):
            continue

        # Without images, every placeholder is dropped.
        image = item.get_image(document) if config.extract_assets else None
        assets.append(
            None
            if image is None
            else Asset(
                data=png(image),
                role=_role(item),
                bbox=_bbox(item, document),
                page=int(item.prov[0].page_no) if item.prov else None,
                caption=item.caption_text(document).strip() or None,
            )
        )

    # Compact tables, since padding would turn into chunks of whitespace.
    # The placeholders follow the document order of the pictures.
    return link_images(
        str(document.export_to_markdown(compact_tables=True)), "<!-- image -->", assets
    )
