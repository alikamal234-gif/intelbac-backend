import io
import time
import logging
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image

from app.core.model_loader import model_registry, SAM_LABELS
from app.core.processing_logger import ProcessingLogger, ProcessingStatus, StageTimer
from app.core.session_manager import session_manager
from app.schemas.detection import DetectedObject, BoundingBox
from app.services.image_processing import image_processor

logger = logging.getLogger(__name__)


def mask_bbox(mask: np.ndarray) -> dict[str, float]:
    x, y, w, h = cv2.boundingRect(np.asarray(mask, dtype=np.uint8))
    return {"x_min": float(x), "y_min": float(y), "x_max": float(x + w), "y_max": float(y + h)}


def mask_polygon(mask: np.ndarray, max_points: int = 80) -> list[list[float]]:
    binary = mask.astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        box = mask_bbox(mask)
        return [
            [box["x_min"], box["y_min"]],
            [box["x_max"], box["y_min"]],
            [box["x_max"], box["y_max"]],
            [box["x_min"], box["y_max"]],
        ]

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
    accepted: list[dict[str, Any]] = []

    def rank(item):
        return float(item.get("predicted_iou", 0)) * float(item.get("stability_score", 0))

    for item in sorted(raw_masks, key=rank, reverse=True):
        quality = float(item.get("predicted_iou", 0))
        stability = float(item.get("stability_score", 0))
        if quality < 0.6 or stability < 0.75:
            continue
        mask = item.get("segmentation")
        if isinstance(mask, dict):
            from sam2.utils.amg import rle_to_mask
            if not min_area <= item["area"] <= max_area:
                continue
            mask = rle_to_mask(mask)
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (height, width):
            continue
        area = int(np.count_nonzero(mask))
        if not min_area <= area <= max_area:
            continue

        box = mask_bbox(mask)
        if box["x_max"] - box["x_min"] < min_side or box["y_max"] - box["y_min"] < min_side:
            continue

        candidate = {"mask": mask, "area": area, "quality": quality, "stability": stability}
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
        mode = session.processing_mode
        label = SAM_LABELS[mode]
        width, height = session.original_image.size
        with model_registry.sam2(session, log) as sam2:
            with StageTimer(
                log, "sam2_auto_mask", label, "Activating SAM 2 Automatic Mask Generation."
            ) as timer:
                raw_masks = sam2.generate_automatic_masks(
                    image_processor.to_rgb_array(session.original_image), mode
                )
                timer.success(f"Generated {len(raw_masks)} candidate masks.")

        with StageTimer(log, "sam2_filter", label, "Filtering and registering regions.") as timer:
            candidates = filter_candidates(raw_masks, height, width)
            objects = [
                self._register_region(
                    session, candidate["mask"], source="sam2_region", confidence=candidate["quality"]
                )
                for candidate in candidates
            ]
            if objects:
                timer.success(f"{len(objects)} valid regions available for selection.")
            else:
                timer.warning("No useful regions. Manual prompts are required.")

        log.log(
            "user_selection",
            "System",
            ProcessingStatus.RUNNING,
            "Waiting for user object selection.",
        )
        return objects, len(raw_masks)

    @session_manager.serialized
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

        width, height = session.original_image.size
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

        with model_registry.sam2(session, log) as sam2:
            with StageTimer(
                log, "sam2_prompt", SAM_LABELS[session.processing_mode], "Generating prompt mask."
            ) as timer:
                raw_mask, score = sam2.predict_points(point_pairs, point_labels, box_values)
                mask = np.asarray(raw_mask, dtype=bool)
                if mask.shape != (height, width) or not mask.any():
                    raise ValueError("No object found. Try different points or a box.")
                timer.success("Prompt mask generated.")

        region = self._register_region(session, mask, source="sam2_prompt", confidence=float(score))
        return region, (time.perf_counter() - started) * 1000.0

    @session_manager.serialized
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

        with StageTimer(log, "region_merge", "System", "Merging selected regions.") as timer:
            masks = [session.automatic_regions.get(region_id) for region_id in region_ids]
            if any(mask is None for mask in masks):
                raise ValueError("One or more selected regions no longer exist.")

            combined = image_processor.combine_binary_masks([mask for mask in masks if mask is not None]).astype(bool)
            if not np.any(combined):
                raise ValueError("Selected regions produced an empty merged mask.")

            for region_id in region_ids:
                session.automatic_regions.pop(region_id, None)
                session.masks.pop(region_id, None)
                session.region_metadata.pop(region_id, None)
                session.thumbnails.pop(region_id, None)
                session.mask_bytes.pop(region_id, None)
            if session.combined_ids.intersection(region_ids):
                session.combined_ids = frozenset()
                session.combined_mask = session.combined_mask_bytes = None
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
            timer.success(f"Merged {len(region_ids)} regions into {region.id}.")
            return region

    @session_manager.serialized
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
        with StageTimer(log, "region_preview", "System", "Preparing preview.") as timer:
            combined = image_processor.combine_binary_masks([mask for mask in masks if mask is not None])
            if not np.any(combined):
                raise ValueError("Selected regions produced an empty preview mask.")

            base = session.original_image.convert("RGBA")
            overlay = Image.new("RGBA", base.size, (16, 185, 129, 96))
            alpha = Image.fromarray(combined)
            preview = Image.alpha_composite(base, Image.composite(overlay, Image.new("RGBA", base.size, (0, 0, 0, 0)), alpha))
            buffer = io.BytesIO()
            preview.convert("RGB").save(buffer, format="PNG")
            timer.success(f"Generated preview for {len(region_ids)} selected regions.")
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

        session.automatic_regions[region_id] = mask.astype(bool, copy=False)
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
