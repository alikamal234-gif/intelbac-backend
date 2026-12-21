import gc
import logging
import threading
import time
from contextlib import contextmanager
from typing import Optional, Any

import cv2
import torch

from app.core.config import ProcessingMode, settings
from app.core.session_manager import EphemeralSession
from app.core.processing_logger import (
    ProcessingLogger,
    ProcessingStatus,
    StageTimer,
    sanitize_detail,
)

logger = logging.getLogger(__name__)

MODEL_LABELS = {
    "yolo": "YOLO26x-Seg",
    "sam2": "SAM 2",
    "bria": "BRIA RMBG 2.0",
}

SAM_LABELS = {"fast": "SAM 2 Tiny", "quality": "SAM 2 Large"}


class ModelUnavailable(RuntimeError):
    """The requested operation cannot run with its configured weights."""


def configure_cpu() -> None:
    if settings.DEVICE == "cpu":
        if torch.get_num_threads() != settings.CPU_THREADS:
            torch.set_num_threads(settings.CPU_THREADS)
        cv2.setNumThreads(1)
        if torch.get_num_interop_threads() != 1:
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                logger.warning("PyTorch inter-op pool already initialized.")


configure_cpu()


_STATUS_TO_LOG = {
    "not_initialized": ProcessingStatus.PENDING,
    "initializing": ProcessingStatus.RUNNING,
    "ready": ProcessingStatus.SUCCESS,
    "running": ProcessingStatus.RUNNING,
    "error": ProcessingStatus.ERROR,
}


class ModelRegistry:
    """One inference at a time on the two-vCPU host, with one resident SAM variant."""

    def __init__(self):
        self.yolo_model: Optional[Any] = None
        self.inference_lock = threading.Lock()
        self.sam2_mode: Optional[ProcessingMode] = None
        self.sam2_predictor: Optional[Any] = None
        self.bria_model: Optional[Any] = None
        self.portrait_model: Optional[Any] = None
        self.device: str = settings.DEVICE
        self.is_initialized: bool = False
        self.model_status: dict[str, dict[str, Any]] = {
            key: {
                "status": "not_initialized",
                "message": "Awaiting initialization.",
                "inference_count": 0,
                "last_updated": time.time(),
            }
            for key in MODEL_LABELS
        }
        self._startup_logger = ProcessingLogger("startup")

    def initialize_models(self) -> None:
        """SAM is deliberately absent from startup."""
        with self.inference_lock:
            if self.is_initialized:
                return
            for key, load in (("yolo", self._load_yolo), ("bria", self._load_bria)):
                with StageTimer(self._startup_logger, "model_load", MODEL_LABELS[key], "Loading model.") as timer:
                    load()
                    if self.health_check(key):
                        timer.success("Model loaded.")
                    else:
                        timer.warning("Model unavailable.")
            self.is_initialized = True

    def _set_status(
        self,
        key: str,
        status: str,
        message: str,
        error: Optional[Exception] = None,
    ) -> None:
        self.model_status[key] = {
            "status": status,
            "message": message,
            "inference_count": self.model_status[key].get("inference_count", 0),
            "last_updated": time.time(),
            "detail": sanitize_detail(error) if error is not None else None,
        }
        self._startup_logger.log(
            stage="model_initialization",
            model=MODEL_LABELS[key],
            status=_STATUS_TO_LOG[status],
            message=message,
            detail=error,
        )

    def set_running(self, key: str) -> None:
        entry = self.model_status.setdefault(key, {"inference_count": 0})
        entry["status"] = "running"
        entry["message"] = f"{MODEL_LABELS[key]} is running inference."
        entry["last_updated"] = time.time()

    def set_ready_after_inference(self, key: str) -> None:
        entry = self.model_status.setdefault(key, {"inference_count": 0})
        entry["inference_count"] = int(entry.get("inference_count", 0)) + 1
        entry["status"] = "ready"
        entry["message"] = f"{MODEL_LABELS[key]} inference completed."
        entry["last_updated"] = time.time()

    def set_error(self, key: str, exc: Exception) -> None:
        self._set_status(key, "error", f"{MODEL_LABELS[key]} inference failed.", exc)

    def health_check(self, key: str) -> bool:
        wrapper = {
            "yolo": self.yolo_model,
            "sam2": self.sam2_predictor,
            "bria": self.bria_model,
        }.get(key)
        if wrapper is None or not wrapper.is_ready():
            return False
        check = getattr(wrapper, "health_check", None)
        return bool(check()) if callable(check) else True

    def get_model_status(self) -> dict[str, Any]:
        return {
            key: {
                "status": entry["status"],
                "message": entry["message"],
                "initialized": self.health_check(key),
                **({"resident_mode": self.sam2_mode} if key == "sam2" else {}),
                "inference_count": entry.get("inference_count", 0),
                "last_error": sanitize_detail(entry.get("detail")),
                "detail": sanitize_detail(entry.get("detail")),
            }
            for key, entry in self.model_status.items()
        }

    def _load_yolo(self) -> None:
        """Initialize YOLO26x-Seg instance segmentation model."""
        key = "yolo"
        try:
            self._set_status(key, "initializing", "Initializing YOLO26x-Seg.")
            from app.models.yolo_detector import YOLO26Detector

            self.yolo_model = YOLO26Detector(
                weights_path=str(settings.WEIGHTS_DIR / settings.YOLO_MODEL_NAME),
                device=self.device,
                confidence_threshold=settings.YOLO_CONFIDENCE_THRESHOLD,
                iou_threshold=settings.YOLO_IOU_THRESHOLD,
            )
            if self.health_check(key):
                self._set_status(key, "ready", "YOLO26x-Seg is ready.")
            else:
                self._set_status(key, "error", "YOLO26x-Seg health check failed.")
        except Exception as e:
            logger.exception("YOLO26x-Seg initialization failed")
            self.yolo_model = None
            self._set_status(key, "error", "YOLO26x-Seg initialization failed.", e)

    def _release_sam2(self) -> None:
        if self.sam2_predictor is not None:
            self.sam2_predictor.close()
            self.sam2_predictor = None
            self.sam2_mode = None
            gc.collect()

    def unload_sam2(self) -> None:
        with self.inference_lock:
            self._release_sam2()
            self._set_status("sam2", "not_initialized", "Waiting for an image.")

    def _load_sam2(self, mode: ProcessingMode, log: ProcessingLogger) -> None:
        """Called only while holding inference_lock. Never download, retry or substitute."""
        if self.sam2_mode == mode and self.health_check("sam2"):
            return
        label = SAM_LABELS[mode]
        config, path = settings.sam2_files(mode)
        self._set_status("sam2", "initializing", f"Loading {label}.")
        try:
            if self.sam2_predictor is not None:
                with StageTimer(log, "sam2_unload", "SAM 2", "Releasing previous model.") as timer:
                    self._release_sam2()
                    timer.success("Previous model released.")
            with StageTimer(log, "sam2_load", label, "Loading local checkpoint.") as timer:
                if not path.is_file():
                    raise FileNotFoundError(f"{label} checkpoint missing.")
                from app.models.sam_segmenter import SAM2Segmenter

                self.sam2_predictor = SAM2Segmenter(config, str(path), device=self.device)
                if not self.health_check("sam2"):
                    raise RuntimeError(f"{label} failed its health check.")
                self.sam2_mode = mode
                timer.success(f"{label} loaded.")
        except Exception as exc:
            self._release_sam2()
            self._set_status("sam2", "error", f"{label} initialization failed.", exc)
            raise ModelUnavailable("This removal mode is unavailable. Please try again later.") from None

    @contextmanager
    def sam2(self, session: EphemeralSession, log: ProcessingLogger):
        """Protect loading, image encoding and all prompts with the same lock."""
        mode = session.processing_mode
        label = SAM_LABELS[mode]
        started = time.perf_counter()
        with self.inference_lock:
            log.log("sam2_wait", label, ProcessingStatus.SUCCESS, "Inference slot acquired.",
                    (time.perf_counter() - started) * 1000)
            self._load_sam2(mode, log)
            self.set_running("sam2")
            try:
                with torch.inference_mode():
                    with StageTimer(log, "sam2_embedding", label, "Preparing image.") as timer:
                        reused = self.sam2_predictor.bind_image(session)
                        timer.success("Reused image embedding." if reused else "Image encoded.")
                    yield self.sam2_predictor
                self.set_ready_after_inference("sam2")
            except Exception as exc:
                self.set_error("sam2", exc)
                raise
            finally:
                self.sam2_predictor.unbind_image()

    def _load_bria(self) -> None:
        """Initialize BRIA RMBG 2.0 alpha matting model."""
        key = "bria"
        try:
            self._set_status(key, "initializing", "Initializing BRIA RMBG 2.0.")
            from app.models.bria_remover import BRIARemover

            self.bria_model = BRIARemover(
                model_id=settings.BRIA_MODEL_ID,
                checkpoint_path=str(settings.BASE_DIR / settings.BRIA_CHECKPOINT_PATH),
                device=self.device,
            )
            if self.health_check(key):
                self._set_status(key, "ready", "BRIA RMBG 2.0 is ready.")
            else:
                self._set_status(
                    key,
                    "error",
                    "BRIA RMBG 2.0 unavailable; alpha refinement will be skipped.",
                )
        except Exception as e:
            logger.exception("BRIA RMBG 2.0 initialization failed")
            self.bria_model = None
            self._set_status(key, "error", "BRIA RMBG 2.0 initialization failed.", e)

    def get_status(self) -> dict[str, Any]:
        """Return operational readiness and model residency status."""
        return {
            "device": self.device,
            "yolo_loaded": self.health_check("yolo"),
            "sam2_loaded": self.health_check("sam2"),
            "bria_loaded": self.health_check("bria"),
            "is_initialized": self.is_initialized,
            "models": self.get_model_status(),
        }


# Global Singleton Instance
model_registry = ModelRegistry()
