import io
import time
import logging
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image

from app.core.model_loader import model_registry, sam2_lock
from app.core.processing_logger import ProcessingLogger, ProcessingStatus, StageTimer
from app.core.session_manager import session_manager
from app.schemas.detection import DetectedObject, BoundingBox
from app.services.image_processing import image_processor

logger = logging.getLogger(__name__)


def mask_bbox(mask: np.ndarray) -> dict[str, float]:
    rows, cols = np.nonzero(mask)
    if len(rows) == 0:
        return {"x_min": 0.0, "y_min": 0.0, "x_max": 0.0, "y_max": 0.0}
    height, width = mask.shape
    return {
        "x_min": float(np.min(cols)),
        "y_min": float(np.min(rows)),
        "x_max": float(min(width, np.max(cols) + 1)),
        "y_max": float(min(height, np.max(rows) + 1)),
    }


def mask_polygon(mask: np.ndarray, max_points: int = 80) -> list[list[float]]:
    binary = mask.astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    box = mask_bbox(mask)
    fallback = [
        [box["x_min"], box["y_min"]],
        [box["x_max"], box["y_min"]],
        [box["x_max"], box["y_max"]],
        [box["x_min"], box["y_max"]],
    ]
    if not contours:
        return fallback

    contour = max(contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(contour, True)
    epsilon = 0.004 * perimeter
    approx = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    while len(approx) > max_points and epsilon < perimeter:
        epsilon *= 1.5
        approx = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    return [[float(point[0]), float(point[1])] for point in approx]


def filter_candidates(raw_masks: list[dict[str, Any]], height: int, width: int) -> list[dict[str, Any]]:
    min_area = max(64, int(height * width * 0.0004))
    max_area = int(height * width * 0.94)
    min_side = max(4, int(min(height, width) * 0.01))
    candidates: list[dict[str, Any]] = []

    for item in raw_masks:
        mask = np.asarray(item.get("segmentation"))
        if mask.ndim != 2 or mask.shape != (height, width):
            continue
        mask = mask.astype(bool)
        area = int(np.count_nonzero(mask))
        if area < min_area or area > max_area:
            continue

        box = mask_bbox(mask)
        if box["x_max"] - box["x_min"] < min_side or box["y_max"] - box["y_min"] < min_side:
            continue

        quality = float(item.get("predicted_iou", 0.0))
        stability = float(item.get("stability_score", 0.0))
        if quality < 0.6 or stability < 0.75:
            continue

        candidates.append(
            {
                "mask": mask,
                "area": area,
                "quality": quality,
                "stability": stability,
            }
        )

    candidates.sort(key=lambda entry: (entry["quality"] * entry["stability"]), reverse=True)
    accepted: list[dict[str, Any]] = []
    for candidate in candidates:
        duplicate = False
        for existing in accepted:
            intersection = int(np.count_nonzero(candidate["mask"] & existing["mask"]))
            if intersection == 0:
                continue
            smaller = min(candidate["area"], existing["area"])
            union = candidate["area"] + existing["area"] - intersection
            containment = intersection / smaller
            iou = intersection / union
            if containment > 0.92 or iou > 0.85:
                duplicate = True
                break
        if not duplicate:
            accepted.append(candidate)
        if len(accepted) >= 24:
            break
    return accepted


class RegionFallbackService:
    def generate_automatic_regions(
        self,
        session: Any,
        log: ProcessingLogger,
    ) -> tuple[list[DetectedObject], int]:
        image_rgb = image_processor.to_rgb_array(session.original_image)
        height, width = image_rgb.shape[:2]

        sam2 = model_registry.sam2_predictor
        if sam2 is None or not sam2.health_check():
            model_registry._load_sam2()
            sam2 = model_registry.sam2_predictor
        if sam2 is None or not sam2.health_check():
            raise RuntimeError("SAM 2 Large is unavailable for automatic mask generation.")

        log.log(
            "sam2_auto_mask",
            "SAM 2 Large",
            ProcessingStatus.RUNNING,
            "Activating SAM 2 Automatic Mask Generation.",
        )

        with sam2_lock:
            with StageTimer(
                log,
                "sam2_auto_mask",
                "SAM 2 Large",
                "Generating automatic candidate masks.",
            ) as timer:
                try:
                    model_registry.set_running("sam2")
                    raw_masks = sam2.generate_automatic_masks(image_rgb)
                    model_registry.set_ready_after_inference("sam2")
                except Exception as exc:
                    model_registry.set_error("sam2", exc)
                    timer.fail(exc)
                    raise

        if raw_masks:
            log.log(
                "sam2_auto_mask",
                "SAM 2 Large",
                ProcessingStatus.SUCCESS,
                f"SAM 2 generated {len(raw_masks)} candidate masks.",
            )
        else:
            log.log(
                "sam2_auto_mask",
                "SAM 2 Large",
                ProcessingStatus.WARNING,
                "SAM 2 generated 0 candidate masks.",
            )

        candidates = filter_candidates(raw_masks, height, width)
        if candidates:
            log.log(
                "sam2_auto_mask",
                "SAM 2 Large",
                ProcessingStatus.SUCCESS,
                f"{len(candidates)} valid regions available for selection.",
            )
        else:
            log.log(
                "sam2_auto_mask",
                "SAM 2 Large",
                ProcessingStatus.WARNING,
                "SAM 2 automatic segmentation found no useful regions.",
                detail="Manual positive/negative point prompts are required.",
            )

        objects: list[DetectedObject] = []
        for candidate in candidates:
            objects.append(
                self._register_region(
                    session,
                    candidate["mask"],
                    source="sam2_region",
                    confidence=candidate["quality"],
                )
            )

        log.log(
            "user_selection",
            "System",
            ProcessingStatus.RUNNING,
            "Waiting for user object selection.",
        )
        return objects, len(raw_masks)

    def prompt_segment(
        self,
        session_id: str,
        points: list[Any],
        box: Optional[dict[str, float]],
        processing_id: Optional[str] = None,
    ) -> tuple[DetectedObject, float]:
        started = time.perf_counter()
        log = ProcessingLogger(processing_id or session_id)
        session = session_manager.get_session(session_id)
        if not session or session.original_image is None:
            raise FileNotFoundError(f"Ephemeral session {session_id} not found or expired.")

        image_rgb = image_processor.to_rgb_array(session.original_image)
        height, width = image_rgb.shape[:2]
        point_pairs = [(float(point.x), float(point.y)) for point in points]
        point_labels = [int(point.label) for point in points]

        box_values = None
        if box is not None:
            box_values = [
                max(0.0, min(float(box["x_min"]), width)),
                max(0.0, min(float(box["y_min"]), height)),
                max(0.0, min(float(box["x_max"]), width)),
                max(0.0, min(float(box["y_max"]), height)),
            ]
            if box_values[2] <= box_values[0] or box_values[3] <= box_values[1]:
                raise ValueError("Bounding box must have positive width and height.")

        sam2 = model_registry.sam2_predictor
        if sam2 is None or not sam2.health_check():
            model_registry._load_sam2()
            sam2 = model_registry.sam2_predictor
        if sam2 is None or not sam2.health_check():
            raise RuntimeError("SAM 2 Large is unavailable for prompt segmentation.")

        with StageTimer(
            log, "sam2_prompt", "SAM 2 Large", "Generating mask from manual prompts."
        ) as timer:
            try:
                with sam2_lock:
                    model_registry.set_running("sam2")
                    sam2.set_image(image_rgb)
                    raw_mask, score = sam2.predict_points(point_pairs, point_labels, box_values)
                    model_registry.set_ready_after_inference("sam2")
                mask = np.asarray(raw_mask).astype(bool)
                if mask.shape != (height, width):
                    raise ValueError(
                        f"SAM 2 prompt mask shape {mask.shape} does not match image {(height, width)}."
                    )
                if not np.any(mask):
                    raise ValueError("Manual SAM 2 prompt produced an empty mask.")
            except Exception as exc:
                if not isinstance(exc, ValueError):
                    model_registry.set_error("sam2", exc)
                timer.fail(exc)
                raise

        region = self._register_region(
            session,
            mask,
            source="sam2_prompt",
            confidence=float(score),
        )
        timer.success(f"SAM 2 prompt generated {region.id}.")
        return region, (time.perf_counter() - started) * 1000.0

    def merge_regions(
        self,
        session_id: str,
        region_ids: list[str],
        processing_id: Optional[str] = None,
    ) -> DetectedObject:
        log = ProcessingLogger(processing_id or session_id)
        session = session_manager.get_session(session_id)
        if not session or session.original_image is None:
            raise FileNotFoundError(f"Ephemeral session {session_id} not found or expired.")

        masks = [session.automatic_regions.get(region_id) for region_id in region_ids]
        if any(mask is None for mask in masks):
            raise ValueError("One or more selected regions no longer exist.")

        combined = image_processor.combine_binary_masks([mask for mask in masks if mask is not None]).astype(bool)
        if not np.any(combined):
            raise ValueError("Selected regions produced an empty merged mask.")

        for region_id in region_ids:
            session.automatic_regions.pop(region_id, None)
            session.region_metadata.pop(region_id, None)
            session.thumbnails.pop(region_id, None)
            session.mask_bytes.pop(region_id, None)
        session.detection_results = [
            entry for entry in session.detection_results if entry.get("id") not in region_ids
        ]

        region = self._register_region(
            session,
            combined,
            source="sam2_merged",
            confidence=1.0,
            label_override=f"Region {session.region_counter} (merged)",
        )
        log.log(
            "region_merge",
            "SAM 2 Large",
            ProcessingStatus.SUCCESS,
            f"Merged {len(region_ids)} regions into {region.id}.",
        )
        return region

    def preview_regions(
        self,
        session_id: str,
        region_ids: list[str],
        processing_id: Optional[str] = None,
    ) -> bytes:
        log = ProcessingLogger(processing_id or session_id)
        session = session_manager.get_session(session_id)
        if not session or session.original_image is None:
            raise FileNotFoundError(f"Ephemeral session {session_id} not found or expired.")

        masks = [session.automatic_regions.get(region_id) for region_id in region_ids]
        if any(mask is None for mask in masks):
            raise ValueError("One or more selected regions no longer exist.")
        combined = image_processor.combine_binary_masks([mask for mask in masks if mask is not None]).astype(bool)
        if not np.any(combined):
            raise ValueError("Selected regions produced an empty preview mask.")

        base = session.original_image.convert("RGBA")
        overlay = Image.new("RGBA", base.size, (16, 185, 129, 96))
        alpha = Image.fromarray(combined.astype(np.uint8) * 255, mode="L")
        preview = Image.alpha_composite(base, Image.composite(overlay, Image.new("RGBA", base.size, (0, 0, 0, 0)), alpha))
        buffer = io.BytesIO()
        preview.convert("RGB").save(buffer, format="PNG")
        log.log(
            "region_preview",
            "System",
            ProcessingStatus.SUCCESS,
            f"Generated preview for {len(region_ids)} selected regions.",
        )
        return buffer.getvalue()

    def _register_region(
        self,
        session: Any,
        mask: np.ndarray,
        source: str,
        confidence: float,
        label_override: Optional[str] = None,
    ) -> DetectedObject:
        session.region_counter += 1
        region_id = f"region_{session.region_counter}"
        label = label_override or f"Region {session.region_counter}"
        box = mask_bbox(mask)
        area = int(np.count_nonzero(mask))

        session.automatic_regions[region_id] = mask.astype(bool)
        session.region_metadata[region_id] = {
            "id": region_id,
            "source": source,
            "confidence": confidence,
            "area_pixels": area,
        }
        self._create_thumbnail(session, region_id, box)

        entry = {
            "id": region_id,
            "label": label,
            "confidence": confidence,
            "bbox": box,
            "mask_polygon": mask_polygon(mask),
            "thumbnail_url": f"/api/v1/images/{session.session_id}/thumbnail/{region_id}",
            "source": source,
            "area_pixels": area,
        }
        session.detection_results.append(entry)
        return DetectedObject(
            id=region_id,
            label=label,
            confidence=float(max(0.0, min(confidence, 1.0))),
            bbox=BoundingBox(**box),
            mask_polygon=entry["mask_polygon"],
            thumbnail_url=entry["thumbnail_url"],
            source=source,
            area_pixels=area,
        )

    def _create_thumbnail(self, session: Any, region_id: str, box: dict[str, float]) -> None:
        image = session.original_image
        if image is None:
            return
        width, height = image.size
        pad_x = (box["x_max"] - box["x_min"]) * 0.05
        pad_y = (box["y_max"] - box["y_min"]) * 0.05
        crop_box = (
            max(0, int(box["x_min"] - pad_x)),
            max(0, int(box["y_min"] - pad_y)),
            min(width, int(box["x_max"] + pad_x)),
            min(height, int(box["y_max"] + pad_y)),
        )
        if crop_box[2] <= crop_box[0] or crop_box[3] <= crop_box[1]:
            return
        cropped = image.crop(crop_box)
        cropped.thumbnail((120, 120), Image.Resampling.BILINEAR)
        buffer = io.BytesIO()
        cropped.convert("RGB").save(buffer, format="JPEG", quality=85)
        session.thumbnails[region_id] = buffer.getvalue()


region_fallback_service = RegionFallbackService()
