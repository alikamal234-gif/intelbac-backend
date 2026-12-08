import asyncio
from fastapi import APIRouter, HTTPException, status
from app.core.processing_logger import ProcessingLogger, ProcessingStatus
from app.schemas.background import BackgroundRemovalRequest, BackgroundRemovalResponse
from app.services.background_service import background_service

router = APIRouter(prefix="/background", tags=["Background Removal"])


@router.post("/remove/{image_id}", response_model=BackgroundRemovalResponse)
async def remove_background(image_id: str, request: BackgroundRemovalRequest):
    """
    Combines selected object masks, optionally applies BRIA RMBG 2.0 alpha refinement,
    and produces the final transparent RGBA PNG.
    """
    try:
        return await asyncio.to_thread(
            background_service.remove_background,
            session_id=image_id,
            selected_object_ids=request.selected_object_ids,
            use_bria=request.use_bria_refinement,
            feather_radius=request.feather_radius,
            processing_id=image_id,
        )
    except FileNotFoundError as e:
        ProcessingLogger(image_id).log(
            "png_generation",
            "Image Processing",
            ProcessingStatus.ERROR,
            str(e),
            detail=e,
        )
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except Exception as e:
        ProcessingLogger(image_id).log(
            "png_generation",
            "Image Processing",
            ProcessingStatus.ERROR,
            "Background removal failed.",
            detail=e,
        )
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))
