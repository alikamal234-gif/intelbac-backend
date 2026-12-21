import time
import io
import logging
from typing import Optional

import numpy as np

from app.core.config import settings
from app.core.model_loader import model_registry
from app.core.session_manager import EphemeralSession, session_manager
from app.core.processing_logger import ProcessingLogger, ProcessingStatus, StageTimer
from app.models.portrait_matte import PortraitMatte, reduce_color_spill
from app.schemas.background import BackgroundRemovalResponse
from app.services.image_processing import image_processor

logger = logging.getLogger(__name__)


class BackgroundService:
    """Service handling background removal & alpha refinement with strict zero-persistence."""

    def _portrait_alpha(
        self, session: EphemeralSession, ids: list[str], selection: np.ndarray, log: ProcessingLogger,
    ) -> np.ndarray | None:
        if session.processing_mode != "fast":
            return None
        selected = frozenset(ids)
        detections = {d["id"]: d for d in session.detection_results}
        people = frozenset(
            k for k in selected if detections.get(k, {}).get("label") == "person"
            and detections[k].get("source", "yolo") == "yolo"
        )
        if not people:
            return None
        others = selected - people
        if session.portrait_matte is not None and session.portrait_matte[:2] == (people, len(detections)):
            log.log("portrait_matte", "MODNet", ProcessingStatus.SUCCESS, "Reused portrait matte.")
            return self._with_objects(session, session.portrait_matte[2], others)

        with model_registry.inference_lock:
            if model_registry.portrait_model is None:
                path = settings.BASE_DIR / settings.MODNET_CHECKPOINT_PATH
                if not path.is_file():
                    log.log("portrait_load", "MODNet", ProcessingStatus.WARNING,
                            "Local portrait weights absent. Keeping the selection mask.")
                    return None
                with StageTimer(log, "portrait_load", "MODNet", "Loading portrait weights.") as timer:
                    model_registry.portrait_model = PortraitMatte(path, settings.CPU_THREADS)
                    timer.success("Portrait weights loaded.")
            with StageTimer(log, "portrait_matte", "MODNet", "Estimating edge opacity.") as timer:
                if len(people) == 1:
                    person = next(iter(people))
                    mask = self._mask_for(session, person) if others else selection
                    if mask is None:
                        timer.warning("Missing person mask. Keeping selection.")
                        return None
                    alpha = model_registry.portrait_model.predict(
                        session.original_image, mask, isolated=len(detections) == 1
                    )
                else:
                    alpha = self._group_alpha(session, people)
                if alpha is None:
                    timer.warning("Portrait matte does not match the selected subject. Keeping selection.")
                    return None
                session.portrait_matte = (people, len(detections), alpha)
                timer.success(f"Portrait matte ready for {len(people)} selected people.")
                return self._with_objects(session, alpha, others)

    @staticmethod
    def _mask_for(session: EphemeralSession, key: str) -> np.ndarray | None:
        mask = session.masks.get(key, session.automatic_regions.get(key))
        return None if mask is None else mask.view(np.uint8)

    def _group_alpha(self, session: EphemeralSession, people: frozenset[str]) -> np.ndarray | None:
        masks = [self._mask_for(session, k) for k in people]
        if any(mask is None for mask in masks):
            return None
        alpha = model_registry.portrait_model.predict_group(session.original_image, masks)
        if alpha is None:
            return None
        # Never grow into deselected objects, including people standing next to the group.
        # Test only newly recovered pixels against other masks. Keep the cached
        # person opacity independent of accompanying objects such as bags and ties.
        growth = alpha > 0
        for mask in masks:
            growth[mask != 0] = False
        pixels = np.nonzero(growth)
        blocked = np.zeros(len(pixels[0]), dtype=bool)
        for det in session.detection_results:
            if det["id"] in people:
                continue
            excluded = self._mask_for(session, det["id"])
            if excluded is None:
                alpha[growth] = 0
                break
            blocked |= excluded[pixels] != 0
        alpha[pixels[0][blocked], pixels[1][blocked]] = 0
        return alpha

    def _with_objects(
        self, session: EphemeralSession, alpha: np.ndarray, others: frozenset[str],
    ) -> np.ndarray | None:
        if not others:
            return alpha
        result = alpha.copy()
        for key in others:
            other = self._mask_for(session, key)
            if other is None:
                return None
            result[other != 0] = 255
        return result

    @session_manager.serialized
    def remove_background(
        self,
        session_id: str,
        selected_object_ids: list[str],
        use_bria: bool = False,
        feather_radius: int = 0,
        processing_id: Optional[str] = None,
    ) -> BackgroundRemovalResponse:
        started = time.perf_counter()
        log = ProcessingLogger(processing_id or session_id)

        session = session_manager.get_session(session_id)
        if not session or session.original_image is None:
            log.log(
                "png_generation",
                "Image Processing",
                ProcessingStatus.ERROR,
                "Session expired before background removal.",
            )
            raise FileNotFoundError(f"Session {session_id} not found or expired.")

        image_pil = session.original_image
        w, h = image_pil.size

        if session.combined_mask is not None and session.combined_ids == frozenset(selected_object_ids):
            selected_mask = session.combined_mask
        elif all(key in session.masks for key in selected_object_ids):
            selected_mask = image_processor.combine_binary_masks([session.masks[key] for key in selected_object_ids])
        elif all(key in session.region_metadata for key in selected_object_ids):
            selected_mask = image_processor.combine_binary_masks(
                [session.automatic_regions[key] for key in selected_object_ids]
            )
        else:
            log.log(
                "png_generation",
                "Image Processing",
                ProcessingStatus.ERROR,
                "No segmentation mask found. Run segmentation first.",
            )
            raise FileNotFoundError(
                f"Segmentation mask not found for session {session_id}. Run segmentation first."
            )

        if int(np.count_nonzero(selected_mask)) == 0:
            log.log(
                "png_generation",
                "Image Processing",
                ProcessingStatus.ERROR,
                "Selected object mask is empty.",
            )
            raise ValueError("Selected object mask is empty.")

        refined_with_bria = False
        final_alpha = selected_mask

        if use_bria:
            bria = model_registry.bria_model
            if bria is None or not bria.health_check():
                log.log(
                    "bria_refinement",
                    "BRIA RMBG 2.0",
                    ProcessingStatus.WARNING,
                    "BRIA RMBG 2.0 is unavailable. Continuing with standard processing.",
                    detail="Check BRIA checkpoint access or HF_TOKEN configuration.",
                )
            else:
                with model_registry.inference_lock, StageTimer(
                    log,
                    "bria_refinement",
                    "BRIA RMBG 2.0",
                    "Refining alpha matte.",
                ) as bria_timer:
                    try:
                        model_registry.set_running("bria")
                        bria_alpha = bria.generate_alpha_matte(image_pil)
                        if bria_alpha.shape != (h, w):
                            raise ValueError(
                                f"BRIA alpha shape {bria_alpha.shape} does not match image {(h, w)}."
                            )
                        final_alpha = image_processor.constrain_bria_with_selection(
                            bria_alpha=bria_alpha,
                            selected_mask=selected_mask,
                        )
                        model_registry.set_ready_after_inference("bria")
                        refined_with_bria = True
                        bria_timer.success("Alpha refinement completed.")
                    except Exception as exc:
                        model_registry.set_error("bria", exc)
                        bria_timer.fail(exc)
                        raise

        refined_portrait = False
        if not refined_with_bria:
            try:
                portrait = self._portrait_alpha(session, selected_object_ids, selected_mask, log)
                if portrait is not None:
                    with StageTimer(log, "portrait_edges", "Image Processing", "Cleaning edge colors.") as timer:
                        image_pil = reduce_color_spill(image_pil, portrait)
                        final_alpha = portrait
                        refined_portrait = True
                        timer.success("Edge colors adjusted.")
            except Exception as exc:
                # The optional CPU refiner must not break an existing valid cutout.
                log.log("portrait_matte", "MODNet", ProcessingStatus.WARNING,
                        "Portrait refinement unavailable. Keeping the selection mask.", detail=exc)

        with StageTimer(
            log, "png_generation", "Image Processing", "Generating transparent PNG."
        ) as png_timer:
            try:
                rgba_result = image_processor.apply_alpha_matte(
                    rgb_image=image_pil,
                    alpha_mask=final_alpha,
                    feather_radius=feather_radius,
                )
                if rgba_result.mode != "RGBA" or rgba_result.size != (w, h):
                    raise ValueError("Generated PNG has invalid mode or dimensions.")

                buffer = io.BytesIO()
                rgba_result.save(buffer, format="PNG", compress_level=3)
                session.processed_rgba = rgba_result
                session.processed_bytes = buffer.getvalue()
                png_timer.success(
                    f"Transparent PNG generated ({w}x{h}, {len(session.processed_bytes)} bytes)."
                )
            except Exception as exc:
                png_timer.fail(exc)
                raise

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return BackgroundRemovalResponse(
            image_id=session_id,
            result_url=f"/api/v1/images/{session_id}/result",
            download_url=f"/api/v1/images/{session_id}/download",
            width=w,
            height=h,
            refined_with_bria=refined_with_bria,
            refined_portrait=refined_portrait,
            execution_time_ms=round(elapsed_ms, 2),
            status="completed",
        )


background_service = BackgroundService()
