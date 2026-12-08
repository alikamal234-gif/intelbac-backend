import io
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.core.model_loader import model_registry
from app.core.session_manager import session_manager
from app.main import app
from app.services.image_processing import image_processor


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def generate_test_image_bytes() -> bytes:
    img = Image.new("RGB", (400, 400), color=(245, 245, 245))
    draw = ImageDraw.Draw(img)
    draw.rectangle([60, 60, 180, 180], fill=(16, 185, 129))
    draw.ellipse([220, 220, 340, 340], fill=(59, 130, 246))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def detection_results():
    return [
        {
            "id": "obj_rect",
            "label": "rectangle",
            "confidence": 0.99,
            "bbox": {"x_min": 60, "y_min": 60, "x_max": 180, "y_max": 180},
            "mask_polygon": [],
        },
        {
            "id": "obj_circle",
            "label": "circle",
            "confidence": 0.99,
            "bbox": {"x_min": 220, "y_min": 220, "x_max": 340, "y_max": 340},
            "mask_polygon": [],
        },
    ]


def test_phase5_sam2_loaded_at_startup(client):
    status = model_registry.get_status()
    assert status["sam2_loaded"] is True
    assert status["yolo_loaded"] is True


def test_phase5_6_segmentation_and_background_pipeline(client):
    upload_res = client.post(
        "/api/v1/images/upload",
        files={"file": ("pipeline.png", generate_test_image_bytes(), "image/png")},
    )
    assert upload_res.status_code == 201
    session_id = upload_res.json()["image_id"]

    session = session_manager.get_session(session_id)
    session.detection_results = detection_results()

    segment_res = client.post(
        f"/api/v1/segmentation/{session_id}",
        json={"selected_object_ids": ["obj_rect", "obj_circle"]},
    )
    assert segment_res.status_code == 200, segment_res.text
    data = segment_res.json()
    assert data["selected_count"] == 2
    assert len(data["segmented_objects"]) == 2

    mask_res = client.get(data["combined_mask_url"])
    assert mask_res.status_code == 200
    combined = np.array(Image.open(io.BytesIO(mask_res.content)))
    assert combined.shape == (400, 400)
    assert combined[120, 120] > 0
    assert combined[280, 280] > 0
    assert combined[0, 0] == 0

    empty_res = client.post(
        f"/api/v1/background/remove/{session_id}",
        json={"selected_object_ids": []},
    )
    assert empty_res.status_code in [400, 422]

    remove_res = client.post(
        f"/api/v1/background/remove/{session_id}",
        json={
            "selected_object_ids": ["obj_rect"],
            "use_bria_refinement": True,
            "feather_radius": 0,
        },
    )
    assert remove_res.status_code == 200, remove_res.text
    result_data = remove_res.json()
    assert result_data["width"] == 400
    assert result_data["height"] == 400
    assert result_data["status"] == "completed"

    result_res = client.get(result_data["result_url"])
    assert result_res.status_code == 200
    rgba = Image.open(io.BytesIO(result_res.content))
    assert rgba.mode == "RGBA"
    assert rgba.size == (400, 400)
    alpha = np.array(rgba)[:, :, 3]
    assert alpha[120, 120] > 0
    assert alpha[280, 280] == 0
    assert alpha[0, 0] == 0

    download_res = client.get(result_data["download_url"])
    assert download_res.status_code == 200
    assert download_res.headers["content-type"] == "image/png"
    assert len(download_res.content) > 0


def test_remove_background_reuses_yolo_polygon_without_refinement(client, monkeypatch):
    sam2 = Mock()
    bria = Mock()
    monkeypatch.setattr(model_registry, "sam2_predictor", sam2)
    monkeypatch.setattr(model_registry, "bria_model", bria)

    upload = client.post(
        "/api/v1/images/upload",
        files={"file": ("yolo.png", generate_test_image_bytes(), "image/png")},
    )
    assert upload.status_code == 201
    session_id = upload.json()["image_id"]
    try:
        session = session_manager.get_session(session_id)
        session.detection_results = detection_results()
        session.detection_results[0]["mask_polygon"] = [
            [60, 60], [180, 60], [180, 180], [60, 180],
        ]
        selection = {"selected_object_ids": ["obj_rect"]}

        segmentation = client.post(f"/api/v1/segmentation/{session_id}", json=selection)
        assert segmentation.status_code == 200, segmentation.text
        sam2.set_image.assert_not_called()

        removal = client.post(f"/api/v1/background/remove/{session_id}", json=selection)
        assert removal.status_code == 200, removal.text
        assert removal.json()["refined_with_bria"] is False
        bria.generate_alpha_matte.assert_not_called()

        result = client.get(removal.json()["result_url"])
        assert result.status_code == 200
        with Image.open(io.BytesIO(result.content)) as rgba:
            assert rgba.mode == "RGBA"
            assert rgba.getpixel((120, 120)) == (16, 185, 129, 255)
            assert rgba.getpixel((280, 280))[3] == 0
    finally:
        session_manager.cleanup_session(session_id)


def test_alpha_constraint_never_leaks_unselected_objects():
    bria_alpha = np.ones((20, 20), dtype=np.float32)
    selected_mask = np.zeros((20, 20), dtype=np.uint8)
    selected_mask[5:10, 5:10] = 255
    final_alpha = image_processor.constrain_bria_with_selection(bria_alpha, selected_mask)
    assert final_alpha[0, 0] == 0.0
    assert final_alpha[7, 7] == 1.0
