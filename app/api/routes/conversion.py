"""Stateless image conversion. No session, AI registry or persistent uploads."""
import asyncio
from pathlib import Path
import subprocess
import sys
import time
import logging

from fastapi import APIRouter, HTTPException, Query, Request, Response
from starlette.concurrency import run_in_threadpool

from app.core.config import settings
from app.services import image_conversion

router = APIRouter(prefix="/images", tags=["Image conversion"])
logger = logging.getLogger(__name__)
_slot = asyncio.Semaphore(1)
_worker = str(Path(image_conversion.__file__).resolve())


def _convert(data: bytes, target: str, background: str):
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-B", _worker, target, background],
            input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            timeout=90, check=False,
        )
    except subprocess.TimeoutExpired:
        raise HTTPException(422, "timeout") from None
    if result.returncode:
        code = result.stdout.strip()
        if code in (b"dimensions", b"icon", b"precision", b"size", b"codec"):
            raise HTTPException(503 if code == b"codec" else 422, code.decode("ascii"))
        raise HTTPException(415, "invalid")
    header, _, content = result.stdout.partition(b"\n")
    width, height, mode = header.decode("ascii").split()
    return Response(
        content=content,
        media_type=image_conversion.OUTPUTS[target][1],
        headers={
            "Content-Disposition": f'attachment; filename="image.{target}"',
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
            "X-Image-Width": width,
            "X-Image-Height": height,
            "X-Conversion": mode,
        },
    )


@router.post("/convert", response_class=Response, openapi_extra={"requestBody": {
    "required": True, "content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}}
}})
async def convert_image(
    request: Request, to: str = Query(..., max_length=5),
    background: str = Query("ffffff", pattern="^[a-fA-F0-9]{6}$"),
):
    """Convert a raw image into the requested raster format, keeping original dimensions."""
    target = to.lower()
    if target not in image_conversion.OUTPUTS:
        raise HTTPException(400, "format")
    limit = settings.MAX_IMAGE_SIZE_MB * 1024 * 1024
    length = request.headers.get("content-length", "0")
    if not length.isdecimal() or len(length) > 20:
        raise HTTPException(400, "invalid")
    if int(length) > limit:
        raise HTTPException(413, "size")
    # A single subprocess at a time bounds peak RAM on the two-core deployment.
    async with _slot:
        data = bytearray()
        try:
            async with asyncio.timeout(60):
                async for chunk in request.stream():
                    if len(data) + len(chunk) > limit:
                        raise HTTPException(413, "size")
                    data.extend(chunk)
        except TimeoutError:
            raise HTTPException(408, "timeout") from None
        if not data:
            raise HTTPException(400, "invalid")
        start = time.perf_counter()
        response = await run_in_threadpool(_convert, bytes(data), target, background)
        logger.info("Image conversion format=%s duration_ms=%.1f", target, 1000 * (time.perf_counter() - start))
        return response
