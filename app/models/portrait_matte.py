"""Local CPU portrait matting. No model or image requests leave this process."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


class PortraitMatte:
    def __init__(self, checkpoint: Path, threads: int):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.net = ort.InferenceSession(
            str(checkpoint), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.net.get_inputs()[0].name

    def _estimate(
        self, image: Image.Image, bounds: tuple[int, int, int, int],
    ) -> tuple[int, int, np.ndarray]:
        """One bounded inference for the entire selection, including groups."""
        x, y, w, h = bounds
        pad = max(8, round(0.12 * max(w, h)))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(image.width, x + w + pad), min(image.height, y + h + pad)
        crop = image.crop((x0, y0, x1, y1))
        if crop.mode != "RGB":
            crop = crop.convert("RGB")

        # Preserve aspect ratio to within a network stride and bound CPU work.
        scale = min(512 / min(crop.size), 768 / max(crop.size))
        size = tuple(max(32, 32 * round(n * scale / 32)) for n in crop.size)
        resized = crop.resize(size, Image.Resampling.BILINEAR)
        tensor = cv2.dnn.blobFromImage(np.asarray(resized), 1 / 127.5, mean=(127.5,) * 3)
        prediction = self.net.run(None, {self.input_name: tensor})[0][0, 0]
        if prediction.ndim != 2 or not np.isfinite(prediction).all():
            raise ValueError("Invalid portrait opacity.")
        matte = cv2.resize(np.clip(prediction * 255, 0, 255).astype(np.uint8), crop.size)
        return x0, y0, matte

    def predict(self, image: Image.Image, selection: np.ndarray, *, isolated: bool) -> np.ndarray | None:
        """Predict opacity in a padded crop, then restrict it to the selected person."""
        bounds = cv2.boundingRect(selection)
        _, _, w, h = bounds
        if not w or not h:
            return None
        x0, y0, matte = self._estimate(image, bounds)
        x1, y1 = x0 + matte.shape[1], y0 + matte.shape[0]
        reference = selection[y0:y1, x0:x1]

        # Reject empty or unrelated predictions, for example on very small subjects.
        visible = matte >= 128
        area = cv2.countNonZero(reference)
        overlap = np.count_nonzero(visible & (reference > 0))
        if overlap < 0.6 * area:
            return None

        # Recover hair just outside a coarse polygon only for a lone subject.
        # Never expand into another detected object.
        support = reference
        if isolated and np.count_nonzero(visible) <= 1.5 * area:
            radius = max(2, round(min(w, h) * 0.025))
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * radius + 1,) * 2)
            support = cv2.dilate(reference, kernel)
        matte[support == 0] = 0
        matte[matte <= 3] = 0
        matte[matte >= 252] = 255
        output = np.zeros_like(selection)
        output[y0:y1, x0:x1] = matte
        return output

    def predict_group(self, image: Image.Image, people: list[np.ndarray]) -> np.ndarray | None:
        """Estimate the group once, but validate and protect each individual separately."""
        # Session masks are boolean arrays. A byte view lets OpenCV read them without copies.
        members = []
        for mask in people:
            binary = mask.view(np.uint8)
            x, y, w, h = cv2.boundingRect(binary)
            if w and h:
                members.append((binary, x, y, w, h))
        if not members:
            return None
        left = min(m[1] for m in members)
        top = min(m[2] for m in members)
        right = max(m[1] + m[3] for m in members)
        bottom = max(m[2] + m[4] for m in members)
        x0, y0, estimate = self._estimate(image, (left, top, right - left, bottom - top))
        output = np.zeros((image.height, image.width), np.uint8)
        for binary, x, y, w, h in members:
            # Restrict changes to a narrow band, especially for small people in the distance.
            radius = min(12, max(2, round(min(w, h) * 0.02)))
            margin = radius + 12
            left, top = max(x0, x - margin), max(y0, y - margin)
            right = min(x0 + estimate.shape[1], x + w + margin)
            bottom = min(y0 + estimate.shape[0], y + h + margin)
            reference = cv2.compare(binary[top:bottom, left:right], 0, cv2.CMP_GT)
            predicted = estimate[top-y0:bottom-y0, left-x0:right-x0]
            guide = np.asarray(image.crop((left, top, right, bottom)).convert("L"))
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
            support = cv2.dilate(reference, kernel)
            core = cv2.erode(reference, kernel)
            visible = predicted >= 128
            ring = (support > 0) & (reference == 0)
            covered = np.count_nonzero(visible & (reference > 0))
            flooded = np.count_nonzero(visible & ring) > 0.8 * np.count_nonzero(ring)
            min_area = 0.8 * cv2.countNonZero(reference)
            if covered < min_area or flooded:
                # A group model may ignore a small bystander. Use the selected silhouette
                # and local image contrast to recover that person's outline.
                alpha = _guided_edges(guide, reference, radius=min(8, 2 * radius + 2), binary=True)
                # Only extend beyond the polygon where the guide supports the foreground.
                alpha[ring] = np.clip((alpha[ring].astype(np.float32) - 96) * (255 / 159), 0, 255)
            else:
                prior = cv2.bitwise_and(predicted, support)
                prior[core > 0] = 255
                alpha = _guided_edges(guide, prior, radius=min(3, max(1, radius // 2)))
            alpha[support == 0] = 0
            alpha[core > 0] = 255
            # Keep even very thin selected silhouettes when there is no eroded core.
            if np.count_nonzero((alpha >= 128) & (reference > 0)) < min_area:
                alpha = cv2.GaussianBlur(reference, (3, 3), 0)
                alpha[reference == 0] = 0
                alpha[reference > 0] = np.maximum(alpha[reference > 0], 160)
            region = output[top:bottom, left:right]
            np.maximum(region, alpha, out=region)
        return output


def _guided_edges(guide: np.ndarray, prior: np.ndarray, radius: int, *, binary=False) -> np.ndarray:
    """Align opacity to luminance edges at full resolution with a guided filter."""
    kernel = (2 * radius + 1,) * 2
    result = np.empty_like(prior)
    # Two successive box filters require a halo of twice the radius around each strip.
    for start in range(0, prior.shape[0], 256):
        end = min(start + 256, prior.shape[0])
        lo, hi = max(0, start - 2 * radius), end + 2 * radius
        gray = guide[lo:hi].astype(np.float32)
        opacity = prior[lo:hi].astype(np.float32)
        mean_gray = cv2.blur(gray, kernel)
        mean_alpha = cv2.blur(opacity, kernel)
        variance = cv2.blur(gray * gray, kernel) - mean_gray * mean_gray
        covariance = cv2.blur(gray * opacity, kernel) - mean_gray * mean_alpha
        slope = covariance / (variance + 10.0 ** 2)
        intercept = mean_alpha - slope * mean_gray
        filtered = cv2.blur(slope, kernel) * gray + cv2.blur(intercept, kernel)
        # Avoid a broad haze in low-contrast areas.
        low, high = (96, 159) if binary else (20, 235)
        result[start:end] = np.clip((filtered[start-lo:end-lo] - low) * (255 / (high - low)), 0, 255)
    return result


def reduce_color_spill(image: Image.Image, matte: np.ndarray) -> Image.Image:
    """Pull translucent edge colours towards nearby opaque foreground pixels."""
    # Estimate foreground colour at a bounded working size; edit only mixed pixels.
    if image.mode != "RGB":
        image = image.convert("RGB")
    scale = min(1.0, 1024 / max(image.size))
    size = tuple(max(1, round(dim * scale)) for dim in image.size)
    small = image if scale == 1 else image.resize(size, Image.Resampling.BILINEAR)
    alpha = cv2.resize(matte, small.size, interpolation=cv2.INTER_AREA)
    solid = (alpha >= 250).astype(np.float32)
    weight = cv2.blur(solid, (9, 9))
    colors = cv2.blur(np.asarray(small) * solid[..., None], (9, 9))
    colors /= np.maximum(weight[..., None], 1e-6)
    rgb = np.array(image)
    # Process strips to limit temporary buffers on 4K uploads.
    for start in range(0, image.height, 256):
        block = matte[start:start + 256]
        rows, cols = np.nonzero((block > 0) & (block < 255))
        if rows.size == 0:
            continue
        yy = (rows + start) * small.height // image.height
        xx = cols * small.width // image.width
        blend = (1 - block[rows, cols].astype(np.float32) / 255) * np.minimum(1, 5 * weight[yy, xx])
        original = rgb[rows + start, cols]
        rgb[rows + start, cols] = np.clip(
            original + blend[:, None] * (colors[yy, xx] - original), 0, 255
        ).round().astype(np.uint8)
    return Image.fromarray(rgb)
