"""Deterministic HTTP, lifecycle and concurrency tests without network or checkpoints."""
import io
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app.core.config import settings
from app.core.model_loader import ModelRegistry, model_registry
from app.core.processing_logger import ProcessingLogger, processing_log_hub
from app.core.session_manager import session_manager
from app.main import app
from app.models import sam_segmenter

client = TestClient(app)


def upload(mode=None):
    buf = io.BytesIO()
    Image.new("RGB", (80, 48), "#fefdfc").save(buf, format="PNG")
    return client.post("/api/v1/images/upload", files={"file": ("test.png", buf.getvalue(), "image/png")},
                       data={} if mode is None else {"processing_mode": mode})


@pytest.fixture
def fake(monkeypatch, tmp_path):
    previous = set(session_manager._sessions)
    monkeypatch.setattr(settings, "EPHEMERAL_TEMP_DIR", tmp_path)
    monkeypatch.setattr(settings, "AUTO_DELETE_ON_DOWNLOAD", True)
    for name in ("SAM2_TINY_CHECKPOINT_PATH", "SAM2_CHECKPOINT_PATH"):
        path = tmp_path / name
        path.touch()
        monkeypatch.setattr(settings, name, str(path))

    calls = []
    target = np.zeros((48, 80), dtype=bool)
    target[5:35, 10:60] = True

    def build(config, path, **kwargs):
        calls.append(("load", config))
        return torch.nn.Identity().eval()

    class Predictor:
        def __init__(self, model):
            self.model = model

        def set_image(self, image):
            assert torch.is_inference_mode_enabled()
            calls.append(("encode", image.size))

        def predict(self, point_coords, point_labels, **kwargs):
            assert self.model is not None and torch.is_inference_mode_enabled()
            calls.append(("decode", point_labels.tolist() if point_labels is not None else None))
            return [target], [0.95], None

    class Generator:
        def __init__(self, model, **kwargs):
            assert kwargs["crop_n_layers"] == 0

        def generate(self, image):
            assert torch.is_inference_mode_enabled()
            self.predictor.set_image(image)
            self.predictor.reset_predictor()
            calls.append(("auto", image.shape))
            return [dict(segmentation=target, predicted_iou=0.95, stability_score=0.95)]

    monkeypatch.setattr(sam_segmenter, "build_sam2", build)
    monkeypatch.setattr(sam_segmenter, "SAM2ImagePredictor", Predictor)
    monkeypatch.setattr(sam_segmenter, "SAM2AutomaticMaskGenerator", Generator)
    monkeypatch.setattr(model_registry, "sam2_mode", None)
    monkeypatch.setattr(model_registry, "sam2_predictor", None)
    monkeypatch.setattr(model_registry, "model_status", ModelRegistry().model_status)
    monkeypatch.setattr(model_registry, "yolo_model", Mock())
    monkeypatch.setattr(model_registry, "portrait_model", None)
    model_registry.yolo_model.detect.return_value = []
    yield calls
    for sid in set(session_manager._sessions) - previous:
        session_manager.cleanup_session(sid)
    model_registry.unload_sam2()


def test_mode_validation_and_lazy_startup(fake, monkeypatch):
    registry = ModelRegistry()
    monkeypatch.setattr(registry, "_load_yolo", Mock())
    monkeypatch.setattr(registry, "_load_bria", Mock())
    registry.initialize_models()
    assert not registry.get_status()["sam2_loaded"]
    assert upload("other").status_code == 422
    assert upload().json()["processing_mode"] == "fast"
    assert not fake


@pytest.mark.parametrize("mode", ["fast", "quality"])
def test_session_mode_automatic_prompt_reuse_and_purge(fake, mode):
    data = upload(mode).json()
    sid = data["image_id"]
    assert data["processing_mode"] == mode
    session = session_manager.get_session(sid)
    detection = client.post(f"/api/v1/detection/{sid}").json()
    assert detection["processing_mode"] == mode and detection["mode"] == "sam2_fallback"
    assert session.sam_predictor.model is None
    assert client.post(f"/api/v1/detection/{sid}").json()["objects"] == detection["objects"]
    assert model_registry.yolo_model.detect.call_count == 1
    prompt = client.post(f"/api/v1/segmentation/{sid}/prompt", json={
        "points": [{"x": 21, "y": 25, "label": 1}, {"x": 5, "y": 1, "label": -1}]
    })
    assert prompt.status_code == 200, prompt.text
    selection = {"selected_object_ids": [detection["objects"][0]["id"], prompt.json()["region"]["id"]]}
    segment = client.post(f"/api/v1/segmentation/{sid}", json=selection)
    assert segment.status_code == 200, segment.text
    assert fake == [("load", settings.sam2_files(mode)[0]), ("encode", (80, 48)),
                    ("auto", (48, 80, 3)), ("decode", [1, 0])]
    events = processing_log_hub.get_history(sid)
    for stage in ("sam2_load", "sam2_auto_mask", "sam2_embedding", "sam2_prompt", "sam2_segmentation"):
        assert any(e.stage == stage and e.duration_ms is not None and e.peak_rss_mb > 0 for e in events)
    assert client.post(f"/api/v1/background/remove/{sid}", json=selection).status_code == 200
    result = client.get(f"/api/v1/images/{sid}/download")
    image = Image.open(io.BytesIO(result.content))
    assert image.mode == "RGBA" and image.size == (80, 48)
    assert image.getpixel((0, 0))[3] == 0 and image.getpixel((20, 20))[3] == 255
    assert session_manager.get_session(sid) is None and not session.temp_dir.exists()
    assert session.sam_predictor is None and not processing_log_hub.get_history(sid)


@pytest.mark.parametrize("mode,polygon,expected", [("quality", True, 1), ("fast", False, 1), ("fast", True, 0)])
def test_polygon_and_box_cache(fake, mode, polygon, expected):
    sid = upload(mode).json()["image_id"]
    model_registry.yolo_model.detect.return_value = [{
        "id": "a", "label": "bag", "confidence": 0.9,
        "bbox": dict(x_min=10, y_min=5, x_max=60, y_max=35),
        "mask_polygon": [[10, 5], [60, 5], [60, 35], [10, 35]] if polygon else [],
    }]
    assert client.post(f"/api/v1/detection/{sid}").status_code == 200
    for _ in range(2):
        result = client.post(f"/api/v1/segmentation/{sid}", json={"selected_object_ids": ["a"]})
        assert result.status_code == 200, result.text
    assert fake.count(("decode", None)) == expected
    assert fake.count(("load", settings.sam2_files(mode)[0])) == expected


def test_quality_missing_never_downgrades(fake, monkeypatch):
    fast = upload().json()["image_id"]
    assert client.post(f"/api/v1/detection/{fast}").status_code == 200
    assert model_registry.yolo_model.detect.return_value == []
    monkeypatch.setattr(settings, "SAM2_CHECKPOINT_PATH", "does-not-exist.pt")
    sid = upload("quality").json()["image_id"]
    response = client.post(f"/api/v1/detection/{sid}")
    assert response.status_code == 503
    assert "SAM" not in response.text and "does-not-exist" not in response.text
    assert model_registry.sam2_mode is None
    assert session_manager.get_session(sid).processing_mode == "quality"
    assert len([call for call in fake if call[0] == "auto"]) == 1


def _portrait_selection(mode="fast", label="person", multiple=False):
    sid = upload(mode).json()["image_id"]
    obj = {
        "id": "a", "label": label, "confidence": 0.9,
        "bbox": dict(x_min=10, y_min=5, x_max=60, y_max=35),
        "mask_polygon": [[10, 5], [60, 5], [60, 35], [10, 35]],
    }
    detections = [obj, dict(obj, id="b")] if multiple else [obj]
    model_registry.yolo_model.detect.return_value = detections
    selection = {"selected_object_ids": [d["id"] for d in detections]}
    assert client.post(f"/api/v1/detection/{sid}").status_code == 200
    assert client.post(f"/api/v1/segmentation/{sid}", json=selection).status_code == 200
    return sid, selection


def test_quick_portrait_loaded_once_reused_and_purged(fake, monkeypatch, tmp_path):
    weights = tmp_path / "portrait.onnx"
    weights.touch()
    monkeypatch.setattr(settings, "MODNET_CHECKPOINT_PATH", str(weights))
    loader = Mock()
    alpha = np.zeros((48, 80), np.uint8)
    alpha[6:35, 11:60] = 255
    alpha[5, 11:60] = 99
    loader.return_value.predict.return_value = alpha
    monkeypatch.setattr("app.services.background_service.PortraitMatte", loader)
    for index in (1, 2):
        sid, selection = _portrait_selection()
        session = session_manager.get_session(sid)
        for _ in range(2):
            result = client.post(f"/api/v1/background/remove/{sid}", json=selection)
            assert result.status_code == 200 and result.json()["refined_portrait"]
            assert not result.json()["refined_with_bria"]
        assert not fake
        loader.assert_called_once_with(weights, settings.CPU_THREADS)
        assert loader.return_value.predict.call_count == index
        assert loader.return_value.predict.call_args.kwargs["isolated"]
        events = processing_log_hub.get_history(sid)
        for stage in ("portrait_matte", "portrait_edges"):
            assert any(e.stage == stage and e.duration_ms is not None and e.peak_rss_mb > 0 for e in events)
        output = client.get(f"/api/v1/images/{sid}/download")
        np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(output.content)))[:, :, 3], alpha)
        assert session.portrait_matte is None and session.original_image is None


@pytest.mark.parametrize("mode,label,multiple", [
    ("quality", "person", False), ("fast", "bag", False), ("quality", "person", True),
    ("fast", "bag", True),
])
def test_no_portrait_outside_quick_people(fake, mode, label, multiple):
    sid, selection = _portrait_selection(mode, label, multiple)
    model_registry.portrait_model = Mock()
    result = client.post(f"/api/v1/background/remove/{sid}", json=selection)
    assert result.status_code == 200 and not result.json()["refined_portrait"]
    model_registry.portrait_model.predict.assert_not_called()
    model_registry.portrait_model.predict_group.assert_not_called()


def test_quick_group_protects_exclusions_and_reuses_people_when_objects_change(fake):
    def box(key, left, right, label="person"):
        return dict(id=key, label=label, confidence=0.95,
                    bbox=dict(x_min=left, y_min=8, x_max=right, y_max=40),
                    mask_polygon=[[left, 8], [right, 8], [right, 40], [left, 40]])

    model_registry.yolo_model.detect.return_value = [
        box("a", 4, 18), box("b", 32, 50), box("c", 51, 60), box("d", 65, 75, "bag")
    ]
    sid = upload().json()["image_id"]
    assert client.post(f"/api/v1/detection/{sid}").status_code == 200
    session = session_manager.get_session(sid)
    model = model_registry.portrait_model = Mock()

    def group(image, people):
        assert len(people) == 2 and image.size == (80, 48)
        opacity = np.logical_or(*people).astype(np.uint8) * 255
        opacity[7, 11] = 172  # a recovered hair
        opacity[12, 51] = 255  # a neighbour's shoulder
        return opacity

    model.predict_group.side_effect = group

    def export(*ids):
        selection = {"selected_object_ids": list(ids)}
        assert client.post(f"/api/v1/segmentation/{sid}", json=selection).status_code == 200
        res = client.post(f"/api/v1/background/remove/{sid}", json=selection)
        assert res.status_code == 200 and res.json()["refined_portrait"]
        return np.asarray(session.processed_rgba.getchannel("A"))

    first = export("a", "b")
    assert first[7, 11] == 172 and first[12, 51] == first[18, 68] == 0
    assert first[18, 10] == first[18, 40] == 255
    with_bag = export("b", "a", "d")
    assert with_bag[18, 68] == 255 and with_bag[12, 51] == 0
    np.testing.assert_array_equal(export("b", "a"), first)
    model.predict_group.assert_called_once()
    changed = export("a", "c")
    assert changed[18, 55] == 255 and changed[18, 40] == 0
    assert model.predict_group.call_count == 2
    model.predict.assert_not_called()
    assert not fake
    assert client.delete(f"/api/v1/images/sessions/{sid}").json()["purged"]
    assert session.portrait_matte is None


def test_group_recovers_edges_of_a_person_missing_from_matte():
    from app.models.portrait_matte import PortraitMatte

    main = np.zeros((80, 150), bool)
    main[10:68, 10:60] = True
    distant = np.zeros_like(main)
    distant[20:58, 85:125] = True
    reference = np.zeros_like(main)
    reference[18:58, 87:124] = True
    image = Image.fromarray(np.where(main | reference, 30, 230).astype(np.uint8)).convert("RGB")
    refiner = PortraitMatte.__new__(PortraitMatte)
    refiner._estimate = Mock(return_value=(0, 0, main.astype(np.uint8) * 255))
    alpha = refiner.predict_group(image, [main, distant])
    refiner._estimate.assert_called_once()
    assert alpha[35, 25] == alpha[35, 105] == 255
    assert 128 < alpha[18, 102] < 255 and alpha[34, 85] < 128
    assert np.count_nonzero((alpha >= 128) ^ (main | reference)) < np.count_nonzero(distant ^ reference)
    assert not alpha[:, 65:80].any()


def test_group_preserves_thin_small_subject_and_rejects_flooded_estimate():
    from app.models.portrait_matte import PortraitMatte

    image = Image.new("RGB", (128, 540), "gray")
    main = np.zeros((540, 128), bool)
    main[4:534, 0:72] = True
    thin = np.zeros_like(main)
    thin[250:262, 116] = True
    refiner = PortraitMatte.__new__(PortraitMatte)
    refiner._estimate = Mock(return_value=(0, 0, np.full_like(main, 255, dtype=np.uint8)))
    alpha = refiner.predict_group(image, [main, thin])
    assert np.all(alpha[thin] >= 128) and not alpha[:, 76:110].any()
    assert alpha[256, 45] == 255
    np.testing.assert_array_equal(alpha[255, :90], alpha[256, :90])


@pytest.mark.parametrize("failure", ["absent", "invalid", "mismatch"])
def test_optional_portrait_failure_keeps_selection(fake, monkeypatch, tmp_path, failure):
    sid, selection = _portrait_selection()
    monkeypatch.setattr(settings, "MODNET_CHECKPOINT_PATH", str(tmp_path / "missing"))
    if failure != "absent":
        model_registry.portrait_model = Mock()
        model_registry.portrait_model.predict.return_value = None
        if failure == "invalid":
            model_registry.portrait_model.predict.side_effect = ValueError("bad output")
    result = client.post(f"/api/v1/background/remove/{sid}", json=selection)
    assert result.status_code == 200 and not result.json()["refined_portrait"]
    session = session_manager.get_session(sid)
    np.testing.assert_array_equal(np.asarray(session.processed_rgba)[:, :, 3], session.combined_mask)
    assert session.portrait_matte is None


def test_portrait_opacity_respects_neighbouring_objects():
    from app.models.portrait_matte import PortraitMatte

    refiner = PortraitMatte.__new__(PortraitMatte)
    refiner.net, refiner.input_name = Mock(), "input"
    image = Image.new("RGB", (105, 75), "red")
    selection = np.zeros((75, 105), np.uint8)
    selection[18:58, 25:80] = 255
    refiner.net.run.return_value = [np.ones((1, 1, 64, 64), dtype=np.float32)]
    clipped = refiner.predict(image, selection, isolated=False)
    np.testing.assert_array_equal(clipped, selection)
    tensor = refiner.net.run.call_args.args[1]["input"]
    assert tensor.dtype == np.float32 and max(tensor.shape) <= 768
    np.testing.assert_allclose(tensor[0, :, 0, 0], [1, -1, -1])
    # Even on an isolated person a flooded crop must not widen the selection.
    np.testing.assert_array_equal(refiner.predict(image, selection, isolated=True), selection)
    prediction = np.zeros((1, 1, 56, 71), dtype=np.float32)
    prediction[:, :, 6:50, 6:65] = 1
    refiner.net.run.return_value = [prediction]
    expanded = refiner.predict(image, selection, isolated=True)
    assert expanded[17, 26] and not expanded[6, 26]
    refiner.net.run.return_value = [np.zeros((1, 1, 64, 64), dtype=np.float32)]
    assert refiner.predict(image, selection, isolated=True) is None


def test_requested_bria_has_priority_over_quick_portrait(fake, monkeypatch):
    sid, selection = _portrait_selection()
    model_registry.portrait_model = Mock()
    bria = Mock()
    monkeypatch.setattr(model_registry, "bria_model", bria)
    bria.generate_alpha_matte.return_value = np.full((48, 80), 0.5, np.float32)
    result = client.post(f"/api/v1/background/remove/{sid}", json={**selection, "use_bria_refinement": True})
    assert result.status_code == 200 and result.json()["refined_with_bria"]
    assert not result.json()["refined_portrait"]
    model_registry.portrait_model.predict.assert_not_called()


def test_edge_cleanup_does_not_expose_background_or_repaint_opaque_pixels():
    from app.models.portrait_matte import reduce_color_spill
    from app.services.image_processing import image_processor

    colors = np.zeros((40, 40, 3), np.uint8)
    colors[:, :12] = [255, 215, 0]
    colors[20, 28] = [255, 215, 0]
    alpha = np.full((40, 40), 255, np.uint8)
    alpha[:, :11] = 0
    alpha[:, 11] = 85
    cleaned = reduce_color_spill(Image.fromarray(colors), alpha)
    assert cleaned.getpixel((11, 16))[0] < 110
    np.testing.assert_array_equal(np.asarray(cleaned)[alpha == 255], colors[alpha == 255])
    result = image_processor.apply_alpha_matte(cleaned, alpha, feather_radius=5)
    assert np.all(np.asarray(result)[:, :, 3] <= alpha)


def test_switch_waits_for_active_inference_and_reuses_session_features(fake):
    fast, quality = [session_manager.get_session(upload(m).json()["image_id"]) for m in ("fast", "quality")]
    waiting = threading.Event()
    entered = threading.Event()

    def switch():
        waiting.set()
        with model_registry.sam2(quality, ProcessingLogger(quality.session_id)):
            entered.set()

    with ThreadPoolExecutor(1) as pool:
        with model_registry.sam2(fast, ProcessingLogger(fast.session_id)) as old:
            future = pool.submit(switch)
            assert waiting.wait(2) and not entered.wait(0.15)
            assert old.model is not None and model_registry.sam2_mode == "fast"
        future.result(timeout=10)
    assert old.model is None and model_registry.sam2_mode == "quality"
    with model_registry.sam2(fast, ProcessingLogger(fast.session_id)) as restored:
        assert restored.predict_box([10, 5, 60, 35]).any()
    assert fake.count(("encode", (80, 48))) == 2
    assert fast.sam_predictor.model is None and quality.sam_predictor.model is None
    fast.last_accessed = 0
    session_manager.purge_expired()
    assert fast.sam_predictor is None and not fast.temp_dir.exists()
    assert client.delete(f"/api/v1/images/sessions/{quality.session_id}").json()["purged"]
    assert quality.sam_predictor is None


def test_delete_while_busy_releases_all_buffers_on_exit(fake):
    session = session_manager.get_session(upload().json()["image_id"])

    @session_manager.serialized
    def active(_service, session_id):
        session.last_accessed = 0
        session_manager.purge_expired()
        assert session_manager.get_session(session_id) is session
        assert session_manager.cleanup_session(session_id)
        assert session_manager.get_session(session_id) is None
        assert session.original_image is not None

    active(None, session.session_id)
    assert session.original_image is None and not session.temp_dir.exists()


def test_large_image_candidates_decode_only_useful_masks():
    from app.services.region_fallback_service import filter_candidates

    # Column-major RLE of a 400 x 1000 stripe, including an identical duplicate.
    stripe = dict(segmentation={"size": [1000, 1200], "counts": [100000, 400000, 700000]},
                  area=400000, predicted_iou=0.95, stability_score=0.95)
    candidates = filter_candidates([stripe, stripe], 1000, 1200)
    assert len(candidates) == 1 and candidates[0]["area"] == 400000
    assert candidates[0]["mask"][500, 499] and not candidates[0]["mask"][500, 500]
