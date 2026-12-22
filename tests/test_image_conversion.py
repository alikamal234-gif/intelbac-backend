"""Offline conversion tests, independent of application startup and model weights."""
import io

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image, ImageOps, JpegImagePlugin

from app.api.routes.conversion import router
from app.core.config import settings
from app.services.image_conversion import OUTPUTS

app = FastAPI()
app.include_router(router)
client = TestClient(app)


def encode(image, fmt="PNG", **options):
    buf = io.BytesIO()
    image.save(buf, format=fmt, **options)
    return buf.getvalue()


def convert(data, target, color="ffffff"):
    return client.post("/images/convert", content=data, params={"to": target, "background": color},
                       headers={"content-type": "application/octet-stream"})


def sample():
    pixels = np.random.default_rng(8).integers(0, 256, (65, 97, 4), dtype=np.uint8)
    pixels[:32, :32, 3] = 0
    pixels[:32, 40:72, 3] = 255
    return Image.fromarray(pixels)


@pytest.mark.parametrize("target", OUTPUTS)
def test_every_export_decodes_at_original_size(target):
    original = sample()
    response = convert(encode(original), target)
    assert response.status_code == 200, response.text[:100]
    assert response.headers["content-type"] == OUTPUTS[target][1]
    assert response.headers["content-disposition"].endswith(f'image.{target}"')
    assert "no-store" in response.headers["cache-control"]
    assert response.headers["x-image-width"] == "97" and response.headers["x-image-height"] == "65"
    # Decode in the worker again, including formats that require optional native codecs.
    back = convert(response.content, "png")
    assert back.status_code == 200, target
    restored = Image.open(io.BytesIO(back.content)).convert("RGBA")
    assert restored.size == original.size
    if target in {"png", "webp", "jxl", "tif", "tiff", "ico", "jp2", "j2k", "qoi", "tga", "sgi", "dds"}:
        np.testing.assert_array_equal(np.asarray(restored), np.asarray(original))
    elif target in {"avif", "heic", "heif"}:
        np.testing.assert_array_equal(np.asarray(restored.getchannel("A")), np.asarray(original.getchannel("A")))
    elif target == "gif":
        assert restored.getpixel((2, 2))[3] == 0 and restored.getpixel((45, 2))[3] == 255
    else:
        assert restored.getpixel((15, 15)) == (255, 255, 255, 255)


def test_jpeg_aliases_preserve_entire_stream_and_png_keeps_oriented_pixels():
    exif = Image.Exif()
    exif[274] = 6
    exif[315] = "test metadata"
    jpeg = encode(sample().convert("RGB"), "JPEG", quality=87, exif=exif)
    for extension in ("jpg", "jpeg", "jfif"):
        response = convert(jpeg, extension)
        assert response.content == jpeg and response.headers["x-conversion"] == "original"
    converted = convert(jpeg, "png")
    png = Image.open(io.BytesIO(converted.content))
    assert png.size == (65, 97) and not png.getexif()
    expected = ImageOps.exif_transpose(Image.open(io.BytesIO(jpeg)))
    np.testing.assert_array_equal(np.asarray(png), np.asarray(expected))


def test_jpeg_uses_full_chroma_and_selected_background():
    result = convert(encode(sample()), "jpg", "00ff00")
    jpg = Image.open(io.BytesIO(result.content))
    assert jpg.format == "JPEG" and JpegImagePlugin.get_sampling(jpg) == 0
    np.testing.assert_allclose(jpg.getpixel((12, 12)), [0, 255, 0], atol=2)
    assert max(max(table) for table in jpg.quantization.values()) == 1


@pytest.mark.parametrize("shape", [(33, 53), (33, 53, 3), (33, 53, 4)])
def test_16bit_png_tiff_round_trip(shape):
    import cv2
    original = np.random.default_rng(44).integers(0, 65536, size=shape, dtype=np.uint16)
    payload = cv2.imencode(".png", original)[1].tobytes()
    for target in ("tiff", "png"):
        response = convert(payload, target)
        assert response.status_code == 200
        payload = response.content
        restored = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_UNCHANGED)
        assert restored.dtype == np.uint16
        np.testing.assert_array_equal(restored, original)


def test_first_frame_and_palette_transparency():
    gif = encode(Image.new("RGB", (19, 28), "red"), "GIF", save_all=True,
                 append_images=[Image.new("RGB", (19, 28), "blue")], duration=100)
    png = Image.open(io.BytesIO(convert(gif, "png").content))
    assert png.convert("RGB").getpixel((0, 0)) == (255, 0, 0)
    indexed = Image.new("P", (7, 5), 0)
    indexed.putpalette([0, 0, 0, 255, 255, 255])
    webp = convert(encode(indexed, transparency=0), "webp")
    assert Image.open(io.BytesIO(webp.content)).convert("RGBA").getpixel((0, 0))[3] == 0


def test_no_silent_downsize_and_invalid_inputs(monkeypatch):
    assert convert(b"", "png").status_code == 400
    assert convert(b"this is not an image", "png").status_code == 415
    assert convert(b"<svg></svg>", "png").status_code == 415
    assert convert(b"data", "xyz").status_code == 400
    assert convert(b"data", "jpg", "nope").status_code == 422
    too_big = encode(Image.new("RGB", (257, 20)))
    assert convert(too_big, "ico").json()["detail"] == "icon"
    huge = encode(Image.new("L", (16385, 3)))
    assert convert(huge, "webp").json()["detail"] == "dimensions"
    monkeypatch.setattr(settings, "MAX_IMAGE_SIZE_MB", 1)
    assert convert(b"x" * (1024 * 1024 + 1), "png").status_code == 413
