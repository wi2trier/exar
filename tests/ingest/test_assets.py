import io
from collections.abc import Sequence

import PIL.Image

from exar.ingest.assets import caption_assets, relink
from exar.ingest.model import Media
from exar.typing import Asset, AssetRole, Parsed


def noise() -> bytes:
    buffer = io.BytesIO()
    PIL.Image.effect_noise((300, 200), 64).save(buffer, format="PNG")

    return buffer.getvalue()


def test_relink_keeps_nested_images_in_alt_text() -> None:
    text = "ß ![alpha ![ä](in.png)](out.png) ç ![omega](o.png)"

    assert relink(text, str.upper) == (
        "ß ![alpha ![ä](in.png)](OUT.PNG) ç ![omega](O.PNG)"
    )


async def test_caption_assets_describes_duplicates_once() -> None:
    prompts: list[Sequence[str | Media]] = []

    async def describe(prompt: Sequence[str | Media], /) -> str:
        prompts.append(prompt)

        return f" caption {len(prompts)} "

    photo = noise()
    parsed = Parsed(
        markdown="Intro ![a](a.png) middle ![b](b.png) end ![logo](c.png)",
        assets={
            "a.png": Asset(data=photo),
            "b.png": Asset(data=photo),
            "c.png": Asset(data=noise(), role=AssetRole.DECORATIVE),
        },
    )

    result = await caption_assets(parsed, describe)

    ((task, image),) = prompts

    assert isinstance(task, str) and isinstance(image, Media)
    assert "Alternative text: a" in task and "Alternative text: b" in task
    assert image.media_type == "image/png"
    assert [asset.caption for asset in result.assets.values()] == [
        "caption 1",
        "caption 1",
        None,
    ]


async def test_caption_assets_keeps_the_caption_of_an_image_that_cannot_be_decoded() -> (
    None
):
    async def describe(prompt: Sequence[str | Media], /) -> str:
        raise AssertionError("nothing to describe")

    parsed = Parsed(
        markdown="![a](a.png)",
        assets={
            "a.png": Asset(data=b"broken", role=AssetRole.INFORMATIVE, caption="kept")
        },
    )

    result = await caption_assets(parsed, describe)

    assert result.assets["a.png"].caption == "kept"
