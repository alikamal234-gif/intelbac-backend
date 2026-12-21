import io
import time
from typing import Optional

import numpy as np
from PIL import Image

from app.core.model_loader import SAM_LABELS, model_registry
from app.core.session_manager import session_manager
from app.core.processing_logger import ProcessingLogger, StageTimer
from app.schemas.segmentation import SegmentationResponse, SegmentedObject
from app.services.image_processing import image_processor


def _mask_png(mask: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(mask).save(buf, format="PNG", compress_level=3)
    return buf.getvalue()


class SegmentationService:
    @session_manager.serialized
    def run_segmentation(
        self,
        session_id: str,
        selected_object_ids: list[str],
        processing_id: Optional[str] = None,
    ) -> SegmentationResponse:
        start_time = time.perf_counter()
        log = ProcessingLogger(processing_id or session_id)
        session = session_manager.get_session(session_id)
        if not session or session.original_image is None:
            raise FileNotFoundError("Image session expired. Please upload again.")

        w, h = session.original_image.size
        mode = session.processing_mode
        label = SAM_LABELS[mode]
        detections = {d["id"]: d for d in session.detection_results}
        ids = [key for key in dict.fromkeys(selected_object_ids) if key in detections]
        if not ids:
            raise ValueError("No selected objects found.")

        masks = {}
        pending = []
        for key in ids:
            det = detections[key]
            mask = session.masks.get(key)
            if mask is None:
                # SAM regions already have full-resolution masks. Refine YOLO once in quality.
                if mode == "fast" or det.get("source", "yolo") != "yolo":
                    mask = session.automatic_regions.get(key)
                    if mask is None:
                        mask = image_processor.polygon_mask(det.get("mask_polygon"), w, h)
            if mask is None:
                pending.append(key)
            else:
                masks[key] = mask

        if pending:
            with model_registry.sam2(session, log) as sam2:
                with StageTimer(log, "sam2_boxes", label, "Segmenting selection.") as timer:
                    for key in pending:
                        bbox = detections[key]["bbox"]
                        box = [bbox[k] for k in ("x_min", "y_min", "x_max", "y_max")]
                        mask = np.asarray(sam2.predict_box(box), dtype=bool)
                        if mask.shape != (h, w) or not mask.any():
                            raise ValueError("Could not isolate the selection. Try another object.")
                        masks[key] = mask
                    timer.success(f"Decoded {len(pending)} boxes.")

        with StageTimer(log, "sam2_segmentation", label, "Combining selected masks.") as timer:
            segmented_objects = []
            for key in ids:
                mask = masks[key]
                if mask.shape != (h, w):
                    raise ValueError("Invalid mask dimensions.")
                if key not in session.mask_bytes:
                    session.mask_bytes[key] = _mask_png(mask.astype(np.uint8) * 255)
                segmented_objects.append(SegmentedObject(
                    id=key,
                    label=detections[key]["label"],
                    mask_path="ephemeral_memory",
                    mask_preview_url=f"/api/v1/images/{session_id}/mask/{key}",
                    area_pixels=int(np.count_nonzero(mask)),
                ))

            combined = image_processor.combine_binary_masks(list(masks.values()))
            if not combined.any():
                raise ValueError("Segmentation produced an empty foreground mask.")
            session.masks.update(masks)
            session.combined_mask = combined
            session.combined_ids = frozenset(ids)
            session.combined_mask_bytes = (
                session.mask_bytes[ids[0]] if len(ids) == 1 else _mask_png(combined)
            )
            timer.success(f"Combined {len(ids)} masks, reused {len(ids) - len(pending)}.")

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
