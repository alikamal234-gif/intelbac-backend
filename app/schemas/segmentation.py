from pydantic import BaseModel, Field
from typing import Optional

from app.schemas.detection import DetectedObject


class SegmentationRequest(BaseModel):
    selected_object_ids: list[str] = Field(
        ...,
        min_length=1,
        description="List of detected object or SAM region IDs to preserve"
    )
    use_box_prompt: bool = True
    use_mask_guidance: bool = True


class SegmentedObject(BaseModel):
    id: str
    label: str
    mask_path: str
    mask_preview_url: Optional[str] = None
    area_pixels: int


class SegmentationResponse(BaseModel):
    image_id: str
    selected_count: int
    segmented_objects: list[SegmentedObject]
    combined_mask_url: str
    execution_time_ms: float
    status: str = "success"


class PointPrompt(BaseModel):
    x: float
    y: float
    label: int = Field(..., ge=-1, le=1, description="1 for positive, -1 for negative")


class PromptSegmentationRequest(BaseModel):
    points: list[PointPrompt] = Field(default_factory=list)
    box: Optional[dict[str, float]] = None


class PromptSegmentationResponse(BaseModel):
    image_id: str
    region: DetectedObject
    execution_time_ms: float
    status: str = "success"


class RegionMergeRequest(BaseModel):
    region_ids: list[str] = Field(..., min_length=2)


class RegionPreviewRequest(BaseModel):
    region_ids: list[str] = Field(..., min_length=1)
