"""Raster conversion in a short-lived process. Only stdin/stdout carry image data."""
import io
import os
import sys

# URL extension -> internal encoder, content type. No decoder for scripts, documents or URLs.
OUTPUTS = {
    "png": ("PNG", "image/png"),
    "jpg": ("JPEG", "image/jpeg"),
    "jpeg": ("JPEG", "image/jpeg"),
    "jfif": ("JPEG", "image/jpeg"),
    "webp": ("WEBP", "image/webp"),
    "avif": ("AVIF", "image/avif"),
    "heic": ("HEIF", "image/heic"),
    "heif": ("HEIF", "image/heif"),
    "jxl": ("JXL", "image/jxl"),
    "tiff": ("TIFF", "image/tiff"),
    "tif": ("TIFF", "image/tiff"),
    "gif": ("GIF", "image/gif"),
    "bmp": ("BMP", "image/bmp"),
    "dib": ("DIB", "image/bmp"),
    "ico": ("ICO", "image/x-icon"),
    "jp2": ("JPEG2000", "image/jp2"),
    "j2k": ("JPEG2000", "image/j2c"),
    "tga": ("TGA", "image/x-tga"),
    "qoi": ("QOI", "image/qoi"),
    "ppm": ("PPM", "image/x-portable-pixmap"),
    "pcx": ("PCX", "image/x-pcx"),
    "sgi": ("SGI", "image/sgi"),
    "dds": ("DDS", "image/vnd-ms.dds"),
}
INPUTS = tuple(dict.fromkeys(fmt for fmt, _ in OUTPUTS.values())) + (
    "PSD", "ICNS", "CUR", "DCX", "XBM", "XPM", "SUN", "PCD", "BLP", "FITS",
)
OPAQUE = {"JPEG", "BMP", "DIB", "PPM", "PCX"}
MAX_PIXELS = 25_000_000
MAX_OUTPUT = 128 * 1024 * 1024


class ConversionError(Exception):
    """A known error code safe to display via a fixed client-side message."""


def _gif(image):
    # GIF reserves one palette entry for fully transparent pixels.
    if image.mode == "RGB":
        return image.quantize(colors=256)
    alpha = image.getchannel("A")
    indexed = image.convert("RGB").quantize(colors=255)
    indexed.paste(255, mask=alpha.point(lambda a: 255 if a < 128 else 0))
    indexed.info["transparency"] = 255
    return indexed


def _prepare(image, fmt, background):
    from PIL import Image, ImageCms

    if image.mode == "I;16" and fmt in {"PNG", "TIFF"}:
        return image
    if image.mode in ("I", "F", "I;16", "I;16B", "I;16L"):
        if image.mode in ("I", "F"):
            raise ConversionError("precision")
        # Scale the full intensity range instead of clipping 16-bit highlights at 255.
        image = image.convert("I").point(lambda p: p / 257).convert("L")

    if image.mode == "CMYK" and image.info.get("icc_profile"):
        profile = ImageCms.ImageCmsProfile(io.BytesIO(image.info["icc_profile"]))
        image = ImageCms.profileToProfile(image, profile, ImageCms.createProfile("sRGB"), outputMode="RGB")
    has_alpha = "A" in image.getbands() or "transparency" in image.info
    mode = "RGBA" if has_alpha else "RGB"
    if image.mode != mode:
        image = image.convert(mode)
    if has_alpha and fmt in OPAQUE:
        flat = Image.new("RGB", image.size, "#" + background)
        flat.paste(image, mask=image.getchannel("A"))
        return flat
    return _gif(image) if fmt == "GIF" else image


def _convert_16bit(data, source, fmt):
    """Preserve native RGB(A) samples that Pillow otherwise decodes as 8-bit."""
    import cv2
    import numpy as np

    cv2.setNumThreads(1)
    pixels = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if pixels is None or pixels.dtype != np.uint16:
        raise ConversionError("precision")
    # The TIFF decoder already applies its orientation tag. PNG EXIF is separate.
    if source.format == "PNG":
        orientation = source.getexif().get(274, 1)
        if orientation in (5, 6, 7, 8):
            pixels = pixels.swapaxes(0, 1)
        if orientation in (2, 3, 6, 7):
            pixels = pixels[:, ::-1]
        if orientation in (3, 4, 7, 8):
            pixels = pixels[::-1]
    extension = ".png" if fmt == "PNG" else ".tiff"
    options = [cv2.IMWRITE_PNG_COMPRESSION, 6] if fmt == "PNG" else [cv2.IMWRITE_TIFF_COMPRESSION, 1]
    ok, encoded = cv2.imencode(extension, pixels, options)
    if not ok or encoded.nbytes > MAX_OUTPUT:
        raise ConversionError("size")
    return encoded.tobytes(), pixels.shape[1], pixels.shape[0], "converted"


def convert(data: bytes, target: str, background: str):
    from PIL import Image, ImageOps, AvifImagePlugin
    from pillow_heif import register_heif_opener
    from pillow_jxl import JpegXLImagePlugin

    # These settings are process-local and never change the background remover.
    register_heif_opener(thumbnails=False, depth_images=False, aux_images=False, decode_threads=2)
    JpegXLImagePlugin.DECODE_THREADS = 2
    AvifImagePlugin.DEFAULT_MAX_THREADS = 2
    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    Image.init()
    fmt = OUTPUTS[target][0]
    enabled = tuple(name for name in INPUTS if name in Image.OPEN)
    if fmt not in Image.SAVE:
        raise ConversionError("codec")
    with Image.open(io.BytesIO(data), formats=enabled) as source:
        if max(source.size) > 16384 or source.width * source.height > MAX_PIXELS:
            raise ConversionError("dimensions")
        if fmt == "ICO" and max(source.size) > 256:
            raise ConversionError("icon")
        if (source.format == "PNG" and fmt == "TIFF" and data[24] == 16) or (
            source.format == "TIFF" and fmt == "PNG" and source.tag_v2.get(258) in (
                (16,), (16, 16), (16, 16, 16), (16, 16, 16, 16)
            )
        ):
            return _convert_16bit(data, source, fmt)
        source.load()
        # Aliases of the very same encoding keep the entire original bitstream.
        # JP2 and J2K use different containers. PPM also covers PBM/PGM on input.
        if source.format == fmt and fmt not in {"JPEG2000", "PPM"}:
            w, h = source.size
            if source.getexif().get(274) in (5, 6, 7, 8):
                w, h = h, w
            return data, w, h, "original"
        ImageOps.exif_transpose(source, in_place=True)
        icc, dpi = source.info.get("icc_profile"), source.info.get("dpi")
        image = _prepare(source, fmt, background)
        options = {
            "JPEG": dict(quality=100, subsampling=0),
            "WEBP": dict(lossless=True, exact=True, method=4, quality=100),
            "PNG": dict(compress_level=6),
            "TIFF": dict(compression="tiff_deflate"),
            "JXL": dict(lossless=True, num_threads=2, effort=5),
            "AVIF": dict(quality=100, subsampling="4:4:4", speed=7, max_threads=2),
            "HEIF": dict(quality=-1, subsampling="4:4:4",
                         enc_params={"x265:pools": "2", "x265:frame-threads": "1"}),
            "JPEG2000": dict(irreversible=False, no_jp2=target == "j2k"),
            "ICO": dict(sizes=[image.size]),
        }.get(fmt, {})
        if fmt in {"PNG", "JPEG", "WEBP", "TIFF", "HEIF", "AVIF", "JXL"}:
            if source.mode == "CMYK":
                icc = image.info.get("icc_profile") if image.mode == "RGB" else None
            if icc and source.mode not in ("1", "L", "LA", "P"):
                options["icc_profile"] = icc
        if dpi and fmt in {"JPEG", "TIFF", "PNG", "BMP"}:
            options["dpi"] = dpi
        # A re-encode keeps colour information but drops private EXIF/GPS and comments.
        image.info = {"transparency": 255} if fmt == "GIF" and "transparency" in image.info else {}
        output = io.BytesIO()
        image.save(output, format=fmt, **options)
        if output.getbuffer().nbytes > MAX_OUTPUT:
            raise ConversionError("size")
        return output.getvalue(), image.width, image.height, "converted"


def main():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "2"
    if sys.platform.startswith("linux"):
        import resource

        # Bound native decoder allocations, including formats that decode at open().
        limit = 1536 * 1024 * 1024
        hard = resource.getrlimit(resource.RLIMIT_AS)[1]
        resource.setrlimit(resource.RLIMIT_AS, (limit if hard < 0 else min(hard, limit), hard))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    from PIL import Image
    try:
        content, width, height, mode = convert(sys.stdin.buffer.read(), sys.argv[1], sys.argv[2])
    except ConversionError as exc:
        print(str(exc))
        return 1
    except (Image.DecompressionBombError, MemoryError):
        print("dimensions")
        return 1
    except ImportError:
        print("codec")
        return 1
    except Exception:
        print("invalid")
        return 1
    sys.stdout.buffer.write(f"{width} {height} {mode}\n".encode("ascii"))
    sys.stdout.buffer.write(content)
    return 0


if __name__ == "__main__":
    sys.exit(main())
