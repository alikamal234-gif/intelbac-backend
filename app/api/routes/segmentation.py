import asyncio

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import Response

from app.core.session_manager import session_manager
from app.core.model_loader import ModelUnavailable
from app.core.processing_logger import ProcessingLogger, ProcessingStatus
from app.schemas.segmentation import (
    RegionMergeRequest,
    RegionPreviewRequest,
    PromptSegmentationRequest,
    PromptSegmentationResponse,
    SegmentationRequest,
    SegmentationResponse,
)
from app.services.region_fallback_service import region_fallback_service
from app.services.segmentation_service import segmentation_service

router = APIRouter(prefix="/segmentation", tags=["Segmentation"])


def _require_session(image_id: str, log: ProcessingLogger):
    session = session_manager.get_session(image_id)
    if not session or not session.original_image:
        log.log(
            "sam2_segmentation",
            "SAM 2",
            ProcessingStatus.ERROR,
            "Ephemeral session expired or not found.",
        )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Ephemeral session '{image_id}' expired or not found. Please upload the image again.",
        )
    return session


@router.post("/{image_id}/prompt", response_model=PromptSegmentationResponse)
async def segment_with_prompt(image_id: str, request: PromptSegmentationRequest):
    if not request.points and not request.box:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide at least one point prompt or a bounding box.",
        )
    try:
        region, elapsed_ms = await asyncio.to_thread(
            region_fallback_service.prompt_segment,
            session_id=image_id,
            points=request.points,
            box=request.box,
            processing_id=image_id,
        )
    except ModelUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except ValueError:
        raise HTTPException(status_code=400, detail="Try selecting the object with different points or a box.")
    except Exception:
        raise HTTPException(status_code=500, detail="Could not process this selection. Please try again.")

    return PromptSegmentationResponse(
        image_id=image_id,
        region=region,
        execution_time_ms=round(elapsed_ms, 2),
        status="success",
    )


@router.post("/{image_id}/merge")
async def merge_regions(image_id: str, request: RegionMergeRequest):
    try:
        return await asyncio.to_thread(
            region_fallback_service.merge_regions,
            session_id=image_id,
            region_ids=request.region_ids,
            processing_id=image_id,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))


@router.post("/{image_id}/preview")
async def preview_regions(image_id: str, request: RegionPreviewRequest):
    try:
        png_bytes = await asyncio.to_thread(
            region_fallback_service.preview_regions,
            session_id=image_id,
            region_ids=request.region_ids,
            processing_id=image_id,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))

    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


@router.post("/{image_id}", response_model=SegmentationResponse)
async def segment_objects(image_id: str, request: SegmentationRequest):
    log = ProcessingLogger(image_id)
    session = _require_session(image_id, log)

    if not request.selected_object_ids:
        log.log(
            "sam2_segmentation",
            "SAM 2",
            ProcessingStatus.ERROR,
            "Empty object selection rejected.",
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one detected object ID must be selected.",
        )

    detected_ids = {d["id"] for d in session.detection_results}
    invalid_ids = [obj_id for obj_id in request.selected_object_ids if obj_id not in detected_ids]
    if len(invalid_ids) == len(request.selected_object_ids):
        log.log(
            "sam2_segmentation",
            "SAM 2",
            ProcessingStatus.ERROR,
            "None of the selected IDs matched detected objects.",
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"None of the selected IDs {invalid_ids} match detected objects {list(detected_ids)}.",
        )

    try:
        return await asyncio.to_thread(
            segmentation_service.run_segmentation,
            session_id=image_id,
            selected_object_ids=request.selected_object_ids,
            processing_id=image_id,
        )
    except ModelUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except Exception:
        raise HTTPException(status_code=500, detail="Could not isolate this selection. Please try again.")
