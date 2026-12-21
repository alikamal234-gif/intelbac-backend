import time
import io
import logging
from typing import Optional

import torch
from PIL import Image

from app.core.model_loader import ModelUnavailable, configure_cpu, model_registry
from app.core.session_manager import session_manager
from app.core.processing_logger import ProcessingLogger, ProcessingStatus, StageTimer
from app.schemas.detection import DetectionResponse, DetectedObject, BoundingBox
from app.services.image_processing import image_processor
from app.services.region_fallback_service import region_fallback_service

logger = logging.getLogger(__name__)


class DetectionService:
    """
    Service handling YOLO26x-Seg object detection & instance segmentation.
    Extracts object metadata, polygon masks, and in-memory thumbnail crops.
    Falls back to SAM 2 Automatic Mask Generation for unsupported classes.
    """

    @session_manager.serialized
    def run_detection(self, session_id: str, processing_id: Optional[str] = None) -> DetectionResponse:
        started = time.perf_counter()
        log = ProcessingLogger(processing_id or session_id)

        session = session_manager.get_session(session_id)
        if not session or not session.original_image_path:
            log.log(
                "yolo_detection",
                "YOLO26x-Seg",
                ProcessingStatus.ERROR,
                "Session expired before detection.",
            )
            raise FileNotFoundError(f"Ephemeral session {session_id} not found or expired.")

        if session.detection_complete:
            objects = [DetectedObject.model_validate(obj) for obj in session.detection_results]
            log.log("detection_cache", "System", ProcessingStatus.SUCCESS, "Reused image detections.")
        else:
            objects = self._detect(session, log)
            session.fallback_used = not objects
            if session.fallback_used:
                objects, _ = region_fallback_service.generate_automatic_regions(session, log)
            session.detection_complete = True

        return DetectionResponse(
            image_id=session_id,
            processing_mode=session.processing_mode,
            object_count=len(objects),
            objects=objects,
            execution_time_ms=round((time.perf_counter() - started) * 1000, 2),
            status="success" if objects else "manual_prompts_required",
            mode="sam2_fallback" if session.fallback_used else "yolo",
            fallback_used=session.fallback_used,
            manual_prompts_required=not objects,
        )

    def _detect(self, session, log: ProcessingLogger) -> list[DetectedObject]:
        session_id = session.session_id
        with model_registry.inference_lock:
            if not model_registry.health_check("yolo"):
                with StageTimer(log, "model_load", "YOLO26x-Seg", "Loading detector.") as timer:
                    model_registry._load_yolo()
                    if not model_registry.health_check("yolo"):
                        raise ModelUnavailable("Detection is unavailable. Please try again later.")
                    timer.success("Detector loaded.")

            with StageTimer(
                log, "yolo_detection", "YOLO26x-Seg", "YOLO26x-Seg detecting objects."
            ) as timer:
                try:
                    model_registry.set_running("yolo")
                    with torch.inference_mode():
                        raw_detections = model_registry.yolo_model.detect(str(session.original_image_path))
                    # Appending SAM regions must only mutate this session's list.
                    session.detection_results = [dict(detection) for detection in raw_detections]
                    model_registry.set_ready_after_inference("yolo")
                except Exception as exc:
                    model_registry.set_error("yolo", exc)
                    raise
                finally:
                    # Ultralytics can reset PyTorch's CPU thread count on first predict.
                    configure_cpu()
                if raw_detections:
                    timer.success(f"YOLO26x-Seg detected {len(raw_detections)} objects.")
                else:
                    timer.warning("No supported YOLO classes detected.")

        with StageTimer(log, "detection_regions", "System", "Preparing object previews.") as timer:
            objects: list[DetectedObject] = []
            session.thumbnails.clear()
            session.automatic_regions.clear()
            orig_img = session.original_image
            orig_w, orig_h = orig_img.size if orig_img else (100, 100)

            for detection in session.detection_results:
                obj_id = detection["id"]
                bbox = detection["bbox"]
                thumbnail_url = None
                if orig_img:
                    try:
                        pad_x = (bbox["x_max"] - bbox["x_min"]) * 0.05
                        pad_y = (bbox["y_max"] - bbox["y_min"]) * 0.05
                        crop_box = (
                            max(0, int(bbox["x_min"] - pad_x)),
                            max(0, int(bbox["y_min"] - pad_y)),
                            min(orig_w, int(bbox["x_max"] + pad_x)),
                            min(orig_h, int(bbox["y_max"] + pad_y)),
                        )
                        cropped = orig_img.crop(crop_box)
                        cropped.thumbnail((120, 120), Image.Resampling.BILINEAR)
                        buf = io.BytesIO()
                        cropped.convert("RGB").save(buf, format="JPEG", quality=85)
                        session.thumbnails[obj_id] = buf.getvalue()
                        thumbnail_url = f"/api/v1/images/{session_id}/thumbnail/{obj_id}"
                    except Exception as exc:
                        logger.warning("Could not generate thumbnail for %s: %s", obj_id, exc)

                detection["thumbnail_url"] = thumbnail_url
                if orig_img and session.processing_mode == "fast":
                    precomputed_mask = image_processor.polygon_mask(
                        detection.get("mask_polygon"), orig_w, orig_h
                    )
                    if precomputed_mask is not None:
                        session.automatic_regions[obj_id] = precomputed_mask

                objects.append(
                    DetectedObject(
                        id=obj_id,
                        label=detection["label"],
                        confidence=detection["confidence"],
                        bbox=BoundingBox(**bbox),
                        mask_polygon=detection.get("mask_polygon"),
                        thumbnail_url=thumbnail_url,
                        source="yolo",
                    )
                )

            timer.success(f"Prepared {len(objects)} object previews.")
            return objects


detection_service = DetectionService()
