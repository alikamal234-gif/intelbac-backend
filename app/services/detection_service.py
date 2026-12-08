import time
import io
import logging
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from app.core.model_loader import model_registry
from app.core.session_manager import session_manager
from app.core.processing_logger import ProcessingLogger, ProcessingStatus, StageTimer
from app.schemas.detection import DetectionResponse, DetectedObject, BoundingBox
from app.services.region_fallback_service import region_fallback_service

logger = logging.getLogger(__name__)


class DetectionService:
    """
    Service handling YOLO26x-Seg object detection & instance segmentation.
    Extracts object metadata, polygon masks, and in-memory thumbnail crops.
    Falls back to SAM 2 Automatic Mask Generation for unsupported classes.
    """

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

        yolo = model_registry.yolo_model
        if yolo is None or not yolo.health_check():
            model_registry._load_yolo()
            yolo = model_registry.yolo_model
            if yolo is None or not yolo.health_check():
                message = "YOLO26x-Seg checkpoint is missing or failed to initialize."
                log.log(
                    "yolo_detection",
                    "YOLO26x-Seg",
                    ProcessingStatus.ERROR,
                    message,
                )
                raise RuntimeError(message)

        with StageTimer(
            log, "yolo_detection", "YOLO26x-Seg", "YOLO26x-Seg detecting objects."
        ) as timer:
            try:
                model_registry.set_running("yolo")
                raw_detections = yolo.detect(str(session.original_image_path))
                session.detection_results = raw_detections
                model_registry.set_ready_after_inference("yolo")
            except Exception as exc:
                model_registry.set_error("yolo", exc)
                timer.fail(exc)
                raise

            objects: list[DetectedObject] = []
            session.thumbnails.clear()
            session.automatic_regions.clear()
            orig_img = session.original_image
            orig_w, orig_h = orig_img.size if orig_img else (100, 100)

            for detection in raw_detections:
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

                if orig_img:
                    precomputed_mask = self._rasterize_polygon(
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

            if objects:
                timer.success(f"YOLO26x-Seg detected {len(objects)} objects.")
            else:
                timer.warning(
                    "No supported YOLO classes detected.",
                    "SAM 2 Automatic Mask Generation will inspect the image directly.",
                )

        fallback_used = False
        if not objects:
            fallback_used = True
            try:
                objects, _ = region_fallback_service.generate_automatic_regions(session, log)
            except Exception as exc:
                log.log(
                    "sam2_auto_mask",
                    "SAM 2 Large",
                    ProcessingStatus.ERROR,
                    "SAM 2 fallback failed.",
                    detail=exc,
                )
                raise

        manual_prompts_required = len(objects) == 0
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return DetectionResponse(
            image_id=session_id,
            object_count=len(objects),
            objects=objects,
            execution_time_ms=round(elapsed_ms, 2),
            status="success" if objects else "manual_prompts_required",
            mode="sam2_fallback" if fallback_used else "yolo",
            fallback_used=fallback_used,
            manual_prompts_required=manual_prompts_required,
        )

    @staticmethod
    def _rasterize_polygon(
        polygon: Optional[list[list[float]]],
        width: int,
        height: int,
    ) -> Optional[np.ndarray]:
        """Rasterizes a YOLO instance polygon into a full-resolution binary mask.

        The mask is cached in the session so the segmentation step can reuse it
        directly instead of re-running the heavyweight SAM 2 image encoder.
        """
        if not polygon or len(polygon) < 3:
            return None
        points = np.asarray(polygon, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 2 or width <= 0 or height <= 0:
            return None
        points = np.round(points).astype(np.int32)
        points[:, 0] = np.clip(points[:, 0], 0, width - 1)
        points[:, 1] = np.clip(points[:, 1], 0, height - 1)
        canvas = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(canvas, [points], 255)
        mask = canvas > 0
        return mask if bool(mask.any()) else None


detection_service = DetectionService()
