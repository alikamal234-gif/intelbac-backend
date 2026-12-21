import os
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import cv2
from PIL import Image, ImageOps


class ImageProcessingService:
    """Utilities for handling image orientation, color normalization, and alpha compositing."""

    @staticmethod
    def load_and_orient(image_path: str | Path) -> Image.Image:
        """Loads an image and applies EXIF orientation transpose if present."""
        img = Image.open(image_path)
        img = ImageOps.exif_transpose(img)
        return img

    @staticmethod
    def to_rgb_array(image: Image.Image) -> np.ndarray:
        """Converts PIL Image to RGB uint8 numpy array."""
        if image.mode != "RGB":
            image = image.convert("RGB")
        return np.asarray(image, dtype=np.uint8)

    @staticmethod
    def polygon_mask(
        polygon: Optional[list[list[float]]],
        width: int,
        height: int,
    ) -> Optional[np.ndarray]:
        """Rasterize an instance polygon in original image coordinates."""
        if not polygon or len(polygon) < 3 or width <= 0 or height <= 0:
            return None
        points = np.array(polygon, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            return None
        points[:, 0] = np.clip(points[:, 0], 0, width - 1)
        points[:, 1] = np.clip(points[:, 1], 0, height - 1)
        vertices = np.rint(points).astype(np.int32)
        canvas = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(canvas, [vertices], 1)
        mask = canvas > 0
        return mask if mask.any() else None

    @staticmethod
    def combine_binary_masks(masks: list[np.ndarray]) -> np.ndarray:
        """Performs a logical OR union over multiple binary masks of identical shape."""
        if not masks:
            raise ValueError("No masks provided for union.")
        combined = np.zeros_like(masks[0], dtype=bool)
        for m in masks:
            np.logical_or(combined, m, out=combined)
        return np.multiply(combined, 255, dtype=np.uint8)

    @staticmethod
    def apply_alpha_matte(
        rgb_image: Image.Image,
        alpha_mask: np.ndarray,
        feather_radius: int = 0,
    ) -> Image.Image:
        """
        Combines RGB image with an alpha mask [0..255 or 0..1] into an RGBA PNG.
        Applies feathering if requested. Ensures exact original dimensions.
        """
        w, h = rgb_image.size
        if rgb_image.mode != "RGB":
            rgb_image = rgb_image.convert("RGB")

        # Normalize alpha to uint8 [0..255]
        if alpha_mask.dtype == np.float32 or alpha_mask.dtype == np.float64:
            alpha_uint8 = np.clip(alpha_mask * 255.0, 0, 255).astype(np.uint8)
        else:
            alpha_uint8 = alpha_mask.astype(np.uint8, copy=False)

        # Ensure spatial dimension match
        if alpha_uint8.shape[:2] != (h, w):
            alpha_uint8 = cv2.resize(alpha_uint8, (w, h), interpolation=cv2.INTER_LINEAR)

        # Soften inwards only. Blurring outwards exposes the original background RGB.
        if feather_radius > 0:
            ksize = feather_radius * 2 + 1
            blurred = cv2.GaussianBlur(alpha_uint8, (ksize, ksize), 0)
            alpha_uint8 = np.minimum(alpha_uint8, blurred)

        # Create RGBA Image
        r, g, b = rgb_image.split()
        alpha_channel = Image.fromarray(alpha_uint8, mode="L")
        rgba_image = Image.merge("RGBA", (r, g, b, alpha_channel))
        return rgba_image

    @staticmethod
    def constrain_bria_with_selection(
        bria_alpha: np.ndarray,
        selected_mask: np.ndarray,
    ) -> np.ndarray:
        """
        Constrains the BRIA RMBG 2.0 alpha matte to strictly within the selected object mask.
        Prevents BRIA from re-introducing unselected objects or background artifacts.
        Formula: final_alpha = bria_alpha * (selected_mask > 0)
        """
        # Ensure both are float32 in [0, 1]
        bria_norm = bria_alpha.astype(np.float32)
        if bria_norm.max() > 1.0:
            bria_norm /= 255.0

        sel_norm = (selected_mask > 0).astype(np.float32)

        # Multiply to ensure zero probability outside user selection
        constrained = bria_norm * sel_norm
        return constrained


image_processor = ImageProcessingService()
