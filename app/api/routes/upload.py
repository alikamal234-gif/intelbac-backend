import uuid
from fastapi import APIRouter, UploadFile, File, HTTPException, status
from PIL import Image, ImageOps
import io

from app.core.config import settings
from app.core.session_manager import session_manager
from app.core.processing_logger import ProcessingLogger, ProcessingStatus
from app.schemas.image import ImageUploadResponse, ImageMetadata

router = APIRouter(prefix="/images", tags=["Images"])


@router.post("/upload", response_model=ImageUploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_image(file: UploadFile = File(...)):
    """
    Receives user image and creates an ephemeral, privacy-protected in-memory session.
    Never persists to disk or database.
    """
    processing_id = str(uuid.uuid4())
    log = ProcessingLogger(processing_id)
    log.log("image_upload", "System", ProcessingStatus.PENDING, "Upload request received.")

    try:
        ext = file.filename.split(".")[-1].lower() if file.filename and "." in file.filename else ""
        log.log(
            "image_validation",
            "System",
            ProcessingStatus.RUNNING,
            "Validating image format and integrity.",
        )
        if ext not in settings.allowed_extensions:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported file format '{ext}'. Allowed: {', '.join(settings.allowed_extensions)}",
            )

        content = await file.read()
        file_size = len(content)
        max_bytes = settings.MAX_IMAGE_SIZE_MB * 1024 * 1024
        if file_size > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"File exceeds maximum allowed size of {settings.MAX_IMAGE_SIZE_MB}MB.",
            )

        try:
            image_stream = io.BytesIO(content)
            pil_image = Image.open(image_stream)
            pil_image = ImageOps.exif_transpose(pil_image)
            w, h = pil_image.size
            img_format = pil_image.format or ext.upper()

            if max(w, h) > settings.MAX_IMAGE_DIMENSION:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Image dimension {max(w, h)}px exceeds max allowable {settings.MAX_IMAGE_DIMENSION}px.",
                )
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid image file: {str(e)}",
            )

        log.log(
            "image_validation",
            "System",
            ProcessingStatus.SUCCESS,
            f"Image validation completed ({w}x{h}).",
        )

        session = session_manager.create_session(
            session_id=processing_id,
            image=pil_image,
            file_bytes=content,
            ext=ext,
        )
        log.log(
            "image_upload",
            "System",
            ProcessingStatus.SUCCESS,
            "Image uploaded successfully.",
        )

        metadata = ImageMetadata(
            width=w,
            height=h,
            format=img_format,
            size_bytes=file_size,
            filename=file.filename or f"image.{ext}",
        )

        return ImageUploadResponse(
            image_id=session.session_id,
            processing_id=processing_id,
            filename=file.filename or f"image.{ext}",
            preview_url=f"/api/v1/images/{session.session_id}/preview",
            metadata=metadata,
            message="Image loaded into secure ephemeral session (Zero permanent storage).",
        )
    except HTTPException as exc:
        log.log(
            "image_upload" if exc.status_code >= 500 else "image_validation",
            "System",
            ProcessingStatus.ERROR,
            str(exc.detail),
            detail=exc.detail,
        )
        raise
    except Exception as exc:
        log.log(
            "image_upload",
            "System",
            ProcessingStatus.ERROR,
            "Upload failed unexpectedly.",
            detail=exc,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Upload failed. Please try again.",
        )
