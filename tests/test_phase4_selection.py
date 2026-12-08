import sys
from pathlib import Path
import io
from PIL import Image, ImageDraw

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


def test_phase4_interactive_selection_validation():
    """Test object selection validation rules and rejection of invalid/empty IDs."""
    # 1. Upload and detect
    img_bytes = generate_test_image_bytes()
    upload_res = client.post(
        "/api/v1/images/upload",
        files={"file": ("test_selection.jpg", img_bytes, "image/jpeg")},
    )
    assert upload_res.status_code == 201
    session_id = upload_res.json()["image_id"]

    detect_res = client.post(f"/api/v1/detection/{session_id}")
    assert detect_res.status_code == 200
    detected_objects = detect_res.json()["objects"]
    assert len(detected_objects) > 0, "Expected at least 1 object detected in test image."

    valid_id = detected_objects[0]["id"]

    # 2. Test empty selection rejection (Pydantic / route validation)
    empty_res = client.post(
        f"/api/v1/segmentation/{session_id}",
        json={"selected_object_ids": []},
    )
    assert empty_res.status_code in [400, 422], f"Expected 400/422 on empty selection, got {empty_res.status_code}"

    # 3. Test non-existent object ID rejection
    invalid_res = client.post(
        f"/api/v1/segmentation/{session_id}",
        json={"selected_object_ids": ["non_existent_object_9999"]},
    )
    assert invalid_res.status_code == 400
    assert "None of the selected IDs" in invalid_res.json()["detail"]

    # 4. Test non-existent session ID rejection
    missing_session_res = client.post(
        "/api/v1/segmentation/invalid-uuid-session-000",
        json={"selected_object_ids": [valid_id]},
    )
    assert missing_session_res.status_code == 404
