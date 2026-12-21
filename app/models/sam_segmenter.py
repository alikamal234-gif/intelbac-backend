from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

from app.core.config import ProcessingMode, settings
from app.core.session_manager import EphemeralSession


class _EncodedImage:
    """Adapter for SAM 2's single full-image crop, sharing the prompt predictor."""

    def __init__(self, predictor: SAM2ImagePredictor, size: tuple[int, int]):
        self.predictor = predictor
        self.size = size

    def set_image(self, image: np.ndarray) -> None:
        # crop_n_layers=0 guarantees that the generator only sees the encoded image.
        if image.shape[:2] != self.size:
            raise ValueError("Unexpected crop for a full-image embedding.")

    def reset_predictor(self) -> None:
        # The session owns these features until deletion.
        pass

    def __getattr__(self, name):
        return getattr(self.predictor, name)


class SAM2Segmenter:
    """Holds just the network between requests. Only sessions retain image features."""

    def __init__(self, config_file: str, checkpoint_path: str, device: str = "cpu"):
        self.device = device
        checkpoint = Path(checkpoint_path).resolve(strict=True)
        self.model = build_sam2(config_file, str(checkpoint), device=device, mode="eval")
        self.predictor = None

    def is_ready(self) -> bool:
        return self.model is not None

    def health_check(self) -> bool:
        return self.is_ready() and not self.model.training

    def bind_image(self, session: EphemeralSession) -> bool:
        if session.sam_predictor is not None:
            self.predictor = session.sam_predictor
            self.predictor.model = self.model
            return True
        image = session.original_image
        self.predictor = SAM2ImagePredictor(self.model)
        self.predictor.set_image(image if image.mode == "RGB" else image.convert("RGB"))
        session.sam_predictor = self.predictor
        return False

    def unbind_image(self) -> None:
        if self.predictor is not None:
            # SAM2ImagePredictor.model would otherwise pin old weights in every session.
            self.predictor.model = None
            self.predictor = None

    def close(self) -> None:
        self.unbind_image()
        self.model = None

    def predict_box(self, box: list[float]) -> np.ndarray:
        return self.predict_points([], [], box)[0]

    def predict_points(
        self,
        points: Sequence[Sequence[float]],
        labels: Sequence[int],
        box: Optional[Sequence[float]] = None,
    ) -> tuple[np.ndarray, float]:
        """Generates a mask from positive/negative points and an optional box."""
        point_coords = np.asarray(points, dtype=np.float32).reshape(-1, 2)
        point_values = (np.asarray(labels) > 0).astype(np.int32)
        if len(point_coords) == 0 and box is None:
            raise ValueError("At least one point prompt or a bounding box is required.")

        box_array = None
        if box is not None:
            box_array = np.asarray(box, dtype=np.float32)[None, :]

        masks, scores, _ = self.predictor.predict(
            point_coords=point_coords if len(point_coords) else None,
            point_labels=point_values if len(point_coords) else None,
            box=box_array,
            multimask_output=False,
        )
        return masks[0], float(scores[0])

    def generate_automatic_masks(
        self, image_rgb: np.ndarray, mode: ProcessingMode
    ) -> list[dict[str, Any]]:
        height, width = image_rgb.shape[:2]
        cpu = self.device == "cpu"
        points_per_side = 8 if min(height, width) < 256 else (12 if cpu else 24)
        if mode == "fast":
            points_per_side = min(points_per_side, 10 if cpu else 16)

        # Limit full-resolution float masks in a batch, even for a 4096² upload.
        batch = 64
        if cpu:
            batch = min(settings.SAM2_CPU_POINTS_PER_BATCH, max(1, 12_000_000 // (height * width)))
        generator = SAM2AutomaticMaskGenerator(
            self.model,
            points_per_side=points_per_side,
            points_per_batch=batch,
            crop_n_layers=0,
            pred_iou_thresh=0.75,
            stability_score_thresh=0.85,
            box_nms_thresh=0.7,
            # Decode one candidate at a time on large uploads (up to 16 MiB per mask).
            output_mode="uncompressed_rle" if height * width > 1_000_000 else "binary_mask",
        )
        generator.predictor = _EncodedImage(self.predictor, (height, width))
        return generator.generate(image_rgb)
