from pydantic import BaseModel

from app.core.config import ProcessingMode


class ImageMetadata(BaseModel):
    width: int
    height: int
    format: str
    size_bytes: int
    filename: str


class ImageUploadResponse(BaseModel):
    image_id: str
    processing_mode: ProcessingMode
    processing_id: str
    filename: str
    preview_url: str
    metadata: ImageMetadata
    message: str = "Image uploaded successfully"
