import asyncio
from fastapi import APIRouter, HTTPException, status
from app.core.model_loader import ModelUnavailable
from app.schemas.detection import DetectionResponse
from app.services.detection_service import detection_service

router = APIRouter(prefix="/detection", tags=["Detection"])


@router.post("/{image_id}", response_model=DetectionResponse)
async def detect_objects(image_id: str):
    """
    Executes YOLO26x-Seg to detect all supported objects.
    Returns object IDs, labels, confidence scores, bounding boxes, and initial polygons.
    """
    try:
        return await asyncio.to_thread(
            detection_service.run_detection, image_id, processing_id=image_id
        )
    except ModelUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except Exception:
        raise HTTPException(status_code=500, detail="Could not analyze this image. Please try again.")
