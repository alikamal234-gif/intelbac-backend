import sys
from pathlib import Path
import io
from PIL import Image, ImageDraw

# Add backend to path
BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def generate_test_image_bytes() -> bytes:
    """Generates in-memory JPEG bytes of a synthetic image with two distinct subjects."""
    img = Image.new("RGB", (640, 480), color=(245, 245, 245))
    draw = ImageDraw.Draw(img)
    # Subject 1: A green rectangle
    draw.rectangle([60, 60, 240, 320], fill=(16, 185, 129), outline=(5, 150, 105), width=3)
    # Subject 2: A blue circle
    draw.ellipse([340, 120, 560, 340], fill=(59, 130, 246), outline=(37, 99, 235), width=3)
    
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def test_upload_and_detection_workflow():
    """Test full Phase 3: Upload -> YOLO Detection -> Thumbnail streaming."""
    # 1. Upload test image
    img_bytes = generate_test_image_bytes()
    upload_res = client.post(
        "/api/v1/images/upload",
        files={"file": ("test_studio_image.jpg", img_bytes, "image/jpeg")},
    )
    assert upload_res.status_code == 201, f"Upload failed: {upload_res.text}"
    upload_data = upload_res.json()
    
    session_id = upload_data["image_id"]
    assert session_id is not None
    assert upload_data["metadata"]["width"] == 640
    assert upload_data["metadata"]["height"] == 480
    assert upload_data["metadata"]["format"] in ["JPEG", "JPG"]

    # 2. Run YOLO26x-Seg Detection
    detect_res = client.post(f"/api/v1/detection/{session_id}")
    assert detect_res.status_code == 200, f"Detection failed: {detect_res.text}"
    detect_data = detect_res.json()

    assert detect_data["image_id"] == session_id
    assert "object_count" in detect_data
    assert "objects" in detect_data
    assert "execution_time_ms" in detect_data
    assert detect_data["status"] == "success"

    # If objects were detected, verify their schema
    for obj in detect_data["objects"]:
        assert "id" in obj
        assert "label" in obj
        assert 0.0 <= obj["confidence"] <= 1.0
        assert "bbox" in obj
        bbox = obj["bbox"]
        assert 0 <= bbox["x_min"] < bbox["x_max"] <= 640
        assert 0 <= bbox["y_min"] < bbox["y_max"] <= 480

        # 3. Test thumbnail retrieval if thumbnail_url is provided
        if obj.get("thumbnail_url"):
            thumb_res = client.get(obj["thumbnail_url"])
            assert thumb_res.status_code == 200
            assert thumb_res.headers["content-type"] == "image/jpeg"
            assert len(thumb_res.content) > 0


def test_upload_invalid_file_type():
    """Test upload rejection for unsupported file formats."""
    text_bytes = b"This is a text file, not an image."
    res = client.post(
        "/api/v1/images/upload",
        files={"file": ("document.txt", text_bytes, "text/plain")},
    )
    assert res.status_code == 400
    assert "Unsupported file format" in res.json()["detail"]


def test_detection_nonexistent_session():
    """Test detection error handling for expired or invalid session ID."""
    res = client.post("/api/v1/detection/non-existent-uuid-12345")
    assert res.status_code == 404
