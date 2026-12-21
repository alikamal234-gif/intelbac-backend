from pydantic import BaseModel, Field
from typing import Optional

from app.core.config import ProcessingMode


class BoundingBox(BaseModel):
    x_min: float
    y_min: float
    x_max: float
    y_max: float


class DetectedObject(BaseModel):
    id: str = Field(..., description="Unique detected object or region identifier")
    label: str = Field(..., description="YOLO class name or SAM-generated region label")
    confidence: float = Field(..., description="Detection or mask quality score between 0 and 1")
    bbox: BoundingBox
    mask_polygon: Optional[list[list[float]]] = Field(
        default=None,
        description="Polygon points [[x, y], ...] in original image coordinates"
    )
    thumbnail_url: Optional[str] = None
    source: str = Field(default="yolo", description="yolo, sam2_region, sam2_prompt, or sam2_merged")
    area_pixels: Optional[int] = None


class DetectionResponse(BaseModel):
    image_id: str
    processing_mode: ProcessingMode
    object_count: int
    objects: list[DetectedObject]
    execution_time_ms: float
    status: str = "success"
    mode: str = "yolo"
    fallback_used: bool = False
    manual_prompts_required: bool = False
