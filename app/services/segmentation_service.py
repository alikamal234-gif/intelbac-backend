import time
import io
import logging
from typing import Optional

import numpy as np
from PIL import Image

from app.core.model_loader import model_registry, sam2_lock
from app.core.session_manager import session_manager
from app.core.processing_logger import ProcessingLogger, ProcessingStatus, StageTimer
from app.schemas.segmentation import SegmentationResponse, SegmentedObject
from app.services.image_processing import image_processor

logger = logging.getLogger(__name__)


class SegmentationService:
    """
    Service handling SAM 2 Large precise object segmentation.
    Generates pixel-level masks for user-selected objects in ephemeral memory.
    """

    def run_segmentation(
        self,
        session_id: str,
        selected_object_ids: list[str],
        processing_id: Optional[str] = None,
    ) -> SegmentationResponse:
        with sam2_lock:
            return self._run_segmentation(session_id, selected_object_ids, processing_id)

    def _run_segmentation(
        self,
        session_id: str,
        selected_object_ids: list[str],
        processing_id: Optional[str],
    ) -> SegmentationResponse:
        start_time = time.perf_counter()
        log = ProcessingLogger(processing_id or session_id)

        session = session_manager.get_session(session_id)
        if not session or session.original_image is None:
            log.log(
                "sam2_segmentation",
                "SAM 2 Large",
                ProcessingStatus.ERROR,
                "Session expired before segmentation.",
            )
            raise FileNotFoundError(f"Ephemeral session {session_id} not found or expired.")

        orig_img = session.original_image
        w, h = orig_img.size
        detection_map = {d["id"]: d for d in session.detection_results}

        with StageTimer(
            log, "sam2_segmentation", "SAM 2 Large", "Generating segmentation masks."
        ) as timer:
            try:
                selected_detections = []
                for obj_id in selected_object_ids:
                    det = detection_map.get(obj_id)
                    if not det:
                        log.log(
                            "sam2_segmentation",
                            "SAM 2 Large",
                            ProcessingStatus.WARNING,
                            f"Selected object {obj_id} was not found in detection results.",
                        )
                        continue

                    mask = session.automatic_regions.get(obj_id)
                    if mask is None:
                        mask = image_processor.polygon_mask(det.get("mask_polygon"), w, h)
                    else:
                        mask = np.asarray(mask, dtype=bool)
                        if mask.shape != (h, w):
                            raise ValueError(
                                f"Stored region mask shape {mask.shape} does not match image {(h, w)}."
                            )
                    selected_detections.append((obj_id, det, mask))

                sam2 = None
                engine = "precomputed instance masks"
                if any(mask is None for _, _, mask in selected_detections):
                    sam2 = model_registry.sam2_predictor
                    if sam2 is None or not sam2.health_check():
                        model_registry._load_sam2()
                        sam2 = model_registry.sam2_predictor
                    if sam2 is not None and sam2.health_check():
                        model_registry.set_running("sam2")
                        sam2.set_image(image_processor.to_rgb_array(orig_img))
                        model_registry.set_ready_after_inference("sam2")
                        engine = "SAM 2 Large"
                    else:
                        sam2 = None
                        engine = "detection boxes for missing masks"
                        timer.warning(
                            "SAM 2 Large is unavailable; using detection boxes for missing masks.",
                            "Check the SAM 2 checkpoint path and package installation.",
                        )

                segmented_objects: list[SegmentedObject] = []
                masks_to_combine: list[np.ndarray] = []

                session.masks.clear()
                session.mask_bytes.clear()

                for obj_id, det, mask in selected_detections:
                    if mask is None:
                        bbox = det["bbox"]
                        box = [bbox["x_min"], bbox["y_min"], bbox["x_max"], bbox["y_max"]]
                        if sam2 is None:
                            x1, y1, x2, y2 = [int(value) for value in box]
                            mask = np.zeros((h, w), dtype=bool)
                            mask[max(0, y1):min(h, y2), max(0, x1):min(w, x2)] = True
                        else:
                            try:
                                mask = np.asarray(sam2.predict_box(box), dtype=bool)
                                if mask.shape != (h, w):
                                    raise ValueError(
                                        f"SAM 2 returned mask shape {mask.shape}, expected {(h, w)}."
                                    )
                            except Exception as exc:
                                model_registry.set_error("sam2", exc)
                                raise

                    session.masks[obj_id] = mask
                    masks_to_combine.append(mask)

                    mask_uint8 = mask.astype(np.uint8) * 255
                    buf = io.BytesIO()
                    Image.fromarray(mask_uint8, mode="L").save(buf, format="PNG")
                    session.mask_bytes[obj_id] = buf.getvalue()

                    segmented_objects.append(
                        SegmentedObject(
                            id=obj_id,
                            label=det.get("label", "selected_object"),
                            mask_path="ephemeral_memory",
                            mask_preview_url=f"/api/v1/images/{session_id}/mask/{obj_id}",
                            area_pixels=int(np.sum(mask)),
                        )
                    )

                if not masks_to_combine:
                    raise ValueError("No valid segmentation masks were generated.")

                combined = image_processor.combine_binary_masks(masks_to_combine)
                if int(np.count_nonzero(combined)) == 0:
                    raise ValueError("Segmentation produced an empty foreground mask.")

                session.combined_mask = combined
                combined_buf = io.BytesIO()
                Image.fromarray(combined, mode="L").save(combined_buf, format="PNG")
                session.combined_mask_bytes = combined_buf.getvalue()

                timer.success(
                    f"Segmentation completed for {len(segmented_objects)} objects "
                    f"using {engine}."
                )
            except Exception as exc:
                if not isinstance(exc, (ValueError, FileNotFoundError)):
                    logger.exception("Segmentation failed")
                timer.fail(exc)
                raise

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return SegmentationResponse(
            image_id=session_id,
            selected_count=len(segmented_objects),
            segmented_objects=segmented_objects,
            combined_mask_url=f"/api/v1/images/{session_id}/mask/combined",
            execution_time_ms=round(elapsed_ms, 2),
            status="success",
        )


segmentation_service = SegmentationService()
