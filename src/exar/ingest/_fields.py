"""The configuration of the parsers whose backends read it, apart from them so the backend does not import its parser."""

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from .host import RUNTIME, Device, RemoteOcr

__all__ = ["DoclingFields", "PdfOxideFields"]


@dataclass(slots=True, frozen=True, kw_only=True)
class DoclingFields:
    """The configuration of `exar.ingest.parsers.Docling`, see there."""

    ocr: bool = True
    ocr_languages: tuple[str, ...] = ("eng",)
    skip_ocr_with_text: bool = True
    remote_ocr: RemoteOcr | None = None
    extract_assets: bool = True
    classify_assets: Annotated[bool, RUNTIME] = False
    threads: Annotated[int, RUNTIME] = 1
    batch_size: Annotated[int, RUNTIME] = 8
    device: Annotated[Device, RUNTIME] = "cpu"
    max_image_pixels: Annotated[int | None, RUNTIME] = None


@dataclass(slots=True, frozen=True, kw_only=True)
class PdfOxideFields:
    """The configuration of `exar.ingest.parsers.PdfOxide`, see there."""

    preserve_layout: bool = False
    detect_headings: bool = True
    extract_assets: bool = True
    ocr_models: tuple[Path, Path, Path] | None = None
    threads: Annotated[int, RUNTIME] = 1
