import io
from pathlib import Path

import PIL.Image
import pytest

from exar.ingest import (
    extract_pages,
    normalize,
    render_pages,
    sample_animation,
    sample_video,
)


def test_pdf_pages() -> None:
    pdfium = pytest.importorskip("pypdfium2")
    document = pdfium.PdfDocument.new()

    for _ in range(3):
        document.new_page(200, 100)

    buffer = io.BytesIO()
    document.save(buffer)
    pdf = buffer.getvalue()

    images = render_pages(pdf, "application/pdf", "2-3", max_dimension=50)

    assert [image.number for image in images] == [2, 3]
    assert PIL.Image.open(io.BytesIO(images[0].data)).size == (50, 25)

    extracted, pages = extract_pages(pdf, "3,1")

    assert pages == (3, 1)
    assert len(pdfium.PdfDocument(extracted)) == 2

    with pytest.raises(ValueError, match="limit"):
        render_pages(pdf, max_pages=2)

    with pytest.raises(ValueError, match="could not be opened"):
        render_pages(b"no pdf")


def test_sample_animation() -> None:
    frames = [PIL.Image.new("RGB", (64, 32), (i * 20, 0, 0)) for i in range(10)]
    buffer = io.BytesIO()
    frames[0].save(
        buffer, format="GIF", save_all=True, append_images=frames[1:], duration=200
    )
    pages = io.BytesIO()
    frames[0].save(pages, format="TIFF", save_all=True, append_images=frames[1:])

    # The pages of a TIFF are a still to a reader, not the frames of an animation.
    assert sample_animation(pages.getvalue()) is None

    sample = sample_animation(buffer.getvalue(), max_frames=2, max_dimension=16)

    assert sample is not None
    assert sample.duration == pytest.approx(2.0)
    assert [frame.timestamp for frame in sample.frames] == pytest.approx([0.4, 1.4])
    assert PIL.Image.open(io.BytesIO(sample.frames[0].data)).size == (16, 8)


def test_sample_video(tmp_path: Path) -> None:
    cv2 = pytest.importorskip("cv2")
    numpy = pytest.importorskip("numpy")
    source = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter.fourcc(*"MJPG"), 10, (64, 32))

    for i in range(30):
        writer.write(numpy.full((32, 64, 3), i * 8, dtype=numpy.uint8))

    writer.release()
    sample = sample_video(source, max_frames=2, max_dimension=16)

    assert sample.duration == pytest.approx(3.0)
    assert [frame.timestamp for frame in sample.frames] == pytest.approx([0.75, 2.25])
    assert PIL.Image.open(io.BytesIO(sample.frames[0].data)).size == (16, 8)


def test_sample_video_refuses_undecodable_files(tmp_path: Path) -> None:
    pytest.importorskip("cv2")
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"no video")

    with pytest.raises(ValueError, match="no duration"):
        sample_video(source)


def test_tiff_pages() -> None:
    buffer = io.BytesIO()
    pages = [PIL.Image.new("I;16", (400, 100), value) for value in (0, 32768, 65535)]
    pages[0].save(buffer, format="TIFF", save_all=True, append_images=pages[1:])

    images = render_pages(buffer.getvalue(), "image/tiff", "2", max_dimension=200)
    page = PIL.Image.open(io.BytesIO(images[0].data))

    # A 16-bit sample is scaled to 8 bits rather than clipped to white.
    assert (images[0].number, page.size, page.getpixel((0, 0))) == (
        2,
        (200, 50),
        (128, 128, 128),
    )

    first = render_pages(buffer.getvalue(), "image/tiff", max_pages=2, truncate=True)

    assert [image.number for image in first] == [1, 2]

    with pytest.raises(ValueError, match="limit"):
        render_pages(buffer.getvalue(), "image/tiff", max_pages=2)


def test_normalize() -> None:
    def encode(image: PIL.Image.Image, kind: str, **params: object) -> bytes:
        buffer = io.BytesIO()
        image.save(buffer, format=kind, **params)

        return buffer.getvalue()

    exif = PIL.Image.Exif()
    exif[0x0112] = 6
    photo = encode(PIL.Image.new("RGB", (40, 20)), "JPEG", exif=exif)
    mpo = encode(
        PIL.Image.new("RGB", (400, 100)),
        "MPO",
        save_all=True,
        append_images=[PIL.Image.new("RGB", (400, 100))],
    )
    palette = PIL.Image.new("RGB", (400, 100), "white")
    palette.paste("black", (0, 0, 200, 100))
    logo = encode(PIL.Image.new("RGBA", (16, 16)), "ICO")

    results = {
        name: normalize(data, media_type, 200)
        for name, (data, media_type) in {
            "photo": (photo, "image/jpeg"),
            "mpo": (mpo, "image/jpeg"),
            "palette": (encode(palette.convert("P"), "PNG"), "image/png"),
            "logo": (logo, "image/vnd.microsoft.icon"),
        }.items()
    }
    images = {
        name: PIL.Image.open(io.BytesIO(data)) for name, (data, _) in results.items()
    }

    # A small photo is still turned upright and stripped of its metadata.
    assert results["photo"][1] == "image/jpeg"
    assert (images["photo"].size, images["photo"].getexif()) == ((20, 40), {})
    assert (results["mpo"][1], images["mpo"].format, images["mpo"].size) == (
        "image/jpeg",
        "JPEG",
        (200, 50),
    )
    assert (images["palette"].mode, images["palette"].size) == ("RGB", (200, 50))
    assert results["logo"][1] == "image/png"
    assert images["logo"].getpixel((0, 0)) == (255, 255, 255)

    with pytest.raises(ValueError, match="could not be decoded"):
        normalize(b"no image", "image/png")


def test_normalize_svg() -> None:
    pytest.importorskip("resvg_py")
    svg = b"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 30 10">
        <rect width="15" height="10" fill="blue"/>
        <image href="/etc/secret.png" x="15" width="15" height="10"/>
    </svg>"""

    data, media_type = normalize(svg, "image/svg+xml", 300)
    image = PIL.Image.open(io.BytesIO(data))

    # A small SVG is scaled up, its transparency flattened onto white.
    assert (media_type, image.size) == ("image/png", (300, 100))
    assert image.getpixel((0, 0)) == (0, 0, 255)
    assert image.getpixel((299, 99)) == (255, 255, 255)

    with pytest.raises(ValueError, match="SVG could not be parsed"):
        normalize(b"<svg", "image/svg+xml")
