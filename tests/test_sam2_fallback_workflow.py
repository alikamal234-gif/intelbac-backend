import io
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.main import app

client = TestClient(app)


def build_fallback_image() -> bytes:
    image = Image.new("RGB", (512, 512), "white")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 220)
    except OSError:
        font = ImageFont.load_default()
    draw.text((30, 120), "SAM", fill="black", font=font, stroke_width=0)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.mark.parametrize("mode", ["fast", "quality"])
def test_sam2_fallback_prompt_merge_preview_and_background(mode):
    session_id = None
    try:
        upload = client.post(
            "/api/v1/images/upload",
            data={"processing_mode": mode},
            files={"file": ("sam2_fallback.png", build_fallback_image(), "image/png")},
        )
        assert upload.status_code == 201, upload.text
        session_id = upload.json()["image_id"]

        detection = client.post(f"/api/v1/detection/{session_id}")
        assert detection.status_code == 200, detection.text
        detected = detection.json()
        assert detected["processing_mode"] == mode
        assert detected["mode"] == "sam2_fallback"
        assert detected["fallback_used"] is True
        assert detected["object_count"] >= 2
        assert all(obj["source"] == "sam2_region" for obj in detected["objects"])
        assert all(obj["label"].startswith("Region ") for obj in detected["objects"])

        events = client.get(f"/api/v1/processing/{session_id}/logs").json()["events"]
        messages = [event["message"] for event in events]
        assert "YOLO26x-Seg detecting objects." in messages
        assert "No supported YOLO classes detected." in messages
        assert "Activating SAM 2 Automatic Mask Generation." in messages
        assert "Waiting for user object selection." in messages

        region_ids = [obj["id"] for obj in detected["objects"]]
        segmentation = client.post(
            f"/api/v1/segmentation/{session_id}",
            json={"selected_object_ids": region_ids[:1]},
        )
        assert segmentation.status_code == 200, segmentation.text
        assert segmentation.json()["status"] == "success"

        first_region = detected["objects"][0]
        bbox = first_region["bbox"]
        prompt_point = {
            "x": (bbox["x_min"] + bbox["x_max"]) / 2,
            "y": (bbox["y_min"] + bbox["y_max"]) / 2,
            "label": 1,
        }
        prompt = client.post(
            f"/api/v1/segmentation/{session_id}/prompt",
            json={"points": [prompt_point], "box": None},
        )
        assert prompt.status_code == 200, prompt.text
        prompted = prompt.json()
        assert prompted["status"] == "success"
        assert prompted["region"]["source"] == "sam2_prompt"
        assert prompted["region"]["label"].startswith("Region ")
        events = client.get(f"/api/v1/processing/{session_id}/logs").json()["events"]
        assert sum(e["message"] == "Image encoded." for e in events) == 1
        assert any(e["message"] == "Reused image embedding." for e in events)

        merge = client.post(
            f"/api/v1/segmentation/{session_id}/merge",
            json={"region_ids": region_ids[:2]},
        )
        assert merge.status_code == 200, merge.text
        merged = merge.json()
        assert merged["source"] == "sam2_merged"

        preview = client.post(
            f"/api/v1/segmentation/{session_id}/preview",
            json={"region_ids": [merged["id"]]},
        )
        assert preview.status_code == 200, preview.text
        assert preview.headers["content-type"] == "image/png"
        assert len(preview.content) > 0

        background = client.post(
            f"/api/v1/background/remove/{session_id}",
            json={
                "selected_object_ids": [merged["id"]],
                "use_bria_refinement": False,
                "feather_radius": 0,
            },
        )
        assert background.status_code == 200, background.text
        assert background.json()["status"] == "completed"

        result = client.get(f"/api/v1/images/{session_id}/result")
        assert result.status_code == 200, result.text
        assert result.headers["content-type"] == "image/png"
        assert len(result.content) > 0
        with Image.open(io.BytesIO(result.content)) as image:
            assert image.mode == "RGBA" and image.size == (512, 512)
    finally:
        if session_id:
            client.delete(f"/api/v1/images/sessions/{session_id}")
