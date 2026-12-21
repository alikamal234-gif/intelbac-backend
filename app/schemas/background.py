from pydantic import BaseModel, Field
from typing import Optional, List


class BackgroundRemovalRequest(BaseModel):
    selected_object_ids: list[str] = Field(
        ..., 
        min_length=1, 
        description="IDs of objects to keep in final output"
    )
    use_bria_refinement: bool = Field(
        default=False,
        description="Whether to refine edges and hair with BRIA RMBG 2.0"
    )
    feather_radius: int = Field(
        default=0, 
        ge=0, 
        le=20, 
        description="Edge feathering radius in pixels"
    )


class BackgroundRemovalResponse(BaseModel):
    image_id: str
    result_url: str
    download_url: str
    width: int
    height: int
    refined_with_bria: bool
    refined_portrait: bool = False
    execution_time_ms: float
    status: str = "completed"
