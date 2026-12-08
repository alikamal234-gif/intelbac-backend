import time
import io
import logging
from typing import Optional

import numpy as np

from app.core.model_loader import model_registry
from app.core.session_manager import session_manager
from app.core.processing_logger import ProcessingLogger, ProcessingStatus, StageTimer
from app.schemas.background import BackgroundRemovalResponse
from app.services.image_processing import image_processor

logger = logging.getLogger(__name__)


class BackgroundService:
    """Service handling background removal & alpha refinement with strict zero-persistence."""

    def remove_background(
        self,
        session_id: str,
        selected_object_ids: list[str],
        use_bria: bool = True,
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

        selected_masks = [
            session.masks[obj_id]
            for obj_id in selected_object_ids
            if obj_id in session.masks
        ]
        if selected_masks:
            selected_mask = image_processor.combine_binary_masks(selected_masks)
        elif session.combined_mask is not None:
            selected_mask = session.combined_mask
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
        final_alpha = selected_mask.astype(np.float32) / 255.0

        if use_bria:
            bria = model_registry.bria_model
            if bria is None or not bria.health_check():
                log.log(
                    "bria_refinement",
                    "BRIA RMBG 2.0",
                    ProcessingStatus.WARNING,
                    "BRIA RMBG 2.0 is unavailable; using SAM 2 alpha directly.",
                    detail="Check BRIA checkpoint access or HF_TOKEN configuration.",
                )
            else:
                with StageTimer(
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
                rgba_result.save(buffer, format="PNG", optimize=True)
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
            execution_time_ms=round(elapsed_ms, 2),
            status="completed",
        )


background_service = BackgroundService()
