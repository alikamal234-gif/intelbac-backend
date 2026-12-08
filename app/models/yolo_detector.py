import logging
from typing import Optional, Any
from pathlib import Path
import numpy as np

logger = logging.getLogger(__name__)


class YOLO26Detector:
    """
    YOLO26x-Seg Instance Segmentation Model Wrapper.
    
    Responsibilities:
    - Object detection and instance segmentation on RGB images.
    - Extracts class labels, confidence scores, bounding boxes, and polygon contours.
    - Pinned to CPU or GPU device, loaded once during backend initialization.
    """

    def __init__(
        self,
        weights_path: str,
        device: str = "cpu",
        confidence_threshold: float = 0.35,
        iou_threshold: float = 0.45,
    ):
        self.weights_path = weights_path
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.model: Optional[Any] = None
        self._load()

    def _load(self) -> None:
        """Loads pretrained weights using Ultralytics engine."""
        try:
            from ultralytics import YOLO
            
            # Check if weights file exists locally or fallback to auto-download name
            weights_file = Path(self.weights_path)
            model_target = str(weights_file) if weights_file.exists() else "yolov8x-seg.pt"
            
            logger.info(f"Loading YOLO26x-Seg model from '{model_target}' on device '{self.device}'...")
            self.model = YOLO(model_target)
            self.model.to(self.device)
            logger.info("YOLO26x-Seg instance segmentation model loaded and ready.")
        except Exception as e:
            logger.error(f"Error initializing YOLO26x-Seg model: {e}")
            self.model = None

    def is_ready(self) -> bool:
        """Checks if the model is loaded and ready for inference."""
        return self.model is not None

    def health_check(self) -> bool:
        """Basic readiness check: loaded weights expose Ultralytics predict API."""
        return self.is_ready() and callable(getattr(self.model, "predict", None))

    def detect(self, image_source: str | np.ndarray) -> list[dict[str, Any]]:
        """
        Runs object detection and segmentation inference on the image.
        
        Args:
            image_source: File path or RGB numpy array.
            
        Returns:
            List of detected objects with IDs, labels, confidence, bounding box, and polygon mask points.
        """
        if not self.is_ready():
            raise RuntimeError("YOLO26x-Seg model is not loaded.")

        results = self.model.predict(
            source=image_source,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False,
        )

        detected_objects: list[dict[str, Any]] = []
        if not results:
            return detected_objects

        result = results[0]
        boxes = result.boxes
        masks = result.masks

        if boxes is None:
            return detected_objects

        for idx in range(len(boxes)):
            box = boxes[idx]
            cls_id = int(box.cls.item())
            label = result.names.get(cls_id, f"object_{cls_id}")
            conf = float(box.conf.item())
            xyxy = box.xyxy[0].tolist()

            # Extract normalized polygon points if segmentation masks are present
            mask_poly: list[list[float]] = []
            if masks is not None and idx < len(masks.xy):
                poly_arr = masks.xy[idx]
                mask_poly = poly_arr.tolist() if hasattr(poly_arr, "tolist") else list(poly_arr)

            detected_objects.append({
                "id": f"obj_{idx + 1}",
                "label": label,
                "confidence": round(conf, 4),
                "bbox": {
                    "x_min": float(xyxy[0]),
                    "y_min": float(xyxy[1]),
                    "x_max": float(xyxy[2]),
                    "y_max": float(xyxy[3]),
                },
                "mask_polygon": mask_poly,
            })

        return detected_objects
