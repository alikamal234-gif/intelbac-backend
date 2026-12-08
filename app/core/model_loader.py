import logging
import threading
import time
from typing import Optional, Any

from app.core.config import settings
from app.core.processing_logger import (
    ProcessingLogger,
    ProcessingStatus,
    sanitize_detail,
)

logger = logging.getLogger(__name__)

MODEL_LABELS = {
    "yolo": "YOLO26x-Seg",
    "sam2": "SAM 2 Large",
    "bria": "BRIA RMBG 2.0",
}

sam2_lock = threading.Lock()

_STATUS_TO_LOG = {
    "not_initialized": ProcessingStatus.PENDING,
    "initializing": ProcessingStatus.RUNNING,
    "ready": ProcessingStatus.SUCCESS,
    "running": ProcessingStatus.RUNNING,
    "error": ProcessingStatus.ERROR,
}


class ModelRegistry:
    """
    Central Model Registry and Lifespan Manager.
    Ensures all 3 models (YOLO26x-Seg, SAM 2 Large, BRIA RMBG 2.0)
    are loaded strictly once during startup and kept in memory for inference.
    """

    def __init__(self):
        self.yolo_model: Optional[Any] = None
        self.sam2_predictor: Optional[Any] = None
        self.bria_model: Optional[Any] = None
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
        """Load all AI models once at application startup."""
        logger.info(f"Initializing AI Models on target device: {self.device}")

        self._load_yolo()
        self._load_sam2()
        self._load_bria()

        self.is_initialized = True
        logger.info("All AI model wrappers registered successfully.")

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

    def _load_sam2(self) -> None:
        """Initialize SAM 2 Large predictor."""
        key = "sam2"
        try:
            self._set_status(key, "initializing", "Initializing SAM 2 Large.")
            from app.models.sam_segmenter import SAM2Segmenter

            self.sam2_predictor = SAM2Segmenter(
                config_file=settings.SAM2_MODEL_CONFIG,
                checkpoint_path=str(settings.BASE_DIR / settings.SAM2_CHECKPOINT_PATH),
                device=self.device,
            )
            if self.health_check(key):
                self._set_status(key, "ready", "SAM 2 Large is ready.")
            else:
                self._set_status(key, "error", "SAM 2 Large health check failed.")
        except Exception as e:
            logger.exception("SAM 2 Large initialization failed")
            self.sam2_predictor = None
            self._set_status(key, "error", "SAM 2 Large initialization failed.", e)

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
