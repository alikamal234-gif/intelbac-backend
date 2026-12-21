"""Offline comparison of SAM automatic masks and cached prompts on identical images."""
import argparse
import json
import sys
import uuid
from pathlib import Path
from statistics import median

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
from app.core.config import settings
from app.core.model_loader import model_registry
from app.core.processing_logger import ProcessingLogger, processing_log_hub, StageTimer
from app.core.session_manager import EphemeralSession
from app.services.region_fallback_service import region_fallback_service


def fixtures(pairs):
    if pairs:
        for index, (photo, reference) in enumerate(pairs):
            with Image.open(photo) as im, Image.open(reference) as mask:
                image = ImageOps.exif_transpose(im).convert("RGB")
                mask = ImageOps.exif_transpose(mask)
                alpha = mask.getchannel("A") if "A" in mask.getbands() else mask.convert("L")
                if image.size != alpha.size:
                    raise ValueError("Reference mask dimensions must match the image")
                yield f"image_{index+1}", image, np.asarray(alpha) >= 128
        return

    size = (554, 554)
    mask = Image.new("L", size)
    draw = ImageDraw.Draw(mask)
    draw.ellipse((75, 70, 456, 493), fill=255)
    draw.ellipse((260, 145, 385, 273), fill=0)
    draw.polygon([(406, 168), (514, 82), (473, 216), (415, 241)], fill=255)
    yield "shape", Image.composite(Image.new("RGB", size, "#187d60"),
                                   Image.new("RGB", size, "#fcf5e9"), mask), np.asarray(mask) > 0
    folder = BACKEND.parent / "frontend/public/home"
    if (folder / "backpack-original.webp").is_file():
        with Image.open(folder / "backpack-original.webp") as image, Image.open(folder / "backpack-cutout.webp") as ref:
            # Preserve the aspect ratio of the site's original and matching alpha.
            size = (554, 416)
            yield "backpack", image.convert("RGB").resize(size), np.asarray(ref.getchannel("A").resize(size)) >= 128


def scores(mask, target):
    iou = np.count_nonzero(mask & target) / max(1, np.count_nonzero(mask | target))

    def edge(m):
        m = m.astype(np.uint8)
        return m - cv2.erode(m, np.ones((3, 3), np.uint8))

    a, b = edge(mask), edge(target)
    kernel = np.ones((5, 5), np.uint8)
    precision = np.sum(a & cv2.dilate(b, kernel)) / max(1, np.sum(a))
    recall = np.sum(b & cv2.dilate(a, kernel)) / max(1, np.sum(b))
    return float(iou), float(2 * precision * recall / max(precision + recall, 1e-10))


def run_image(mode, image, target):
    sid = uuid.uuid4().hex
    # No user image or mask is written to disk.
    session = EphemeralSession(sid, settings.EPHEMERAL_TEMP_DIR / sid, mode)
    session.original_image = image
    log = ProcessingLogger(sid)
    try:
        regions, _ = region_fallback_service.generate_automatic_regions(session, log)
        candidates = [scores(mask, target) for mask in session.automatic_regions.values()]
        iou, boundary = max(candidates, default=(0, 0))
        x, y, w, h = cv2.boundingRect(target.astype(np.uint8))
        if not w or not h:
            raise ValueError("Reference must contain foreground")
        with model_registry.sam2(session, log) as sam:
            with StageTimer(log, "box", mode, "Box prompt") as timer:
                box = sam.predict_box([x, y, x+w, y+h])
                timer.success("Box decoded.")
        box_iou, box_boundary = scores(box.astype(bool), target)
        events = processing_log_hub.get_history(sid)
        timings = {e.stage: e.duration_ms for e in events if e.duration_ms is not None
                   and e.stage != "sam2_embedding"}
        embeddings = [e for e in events if e.stage == "sam2_embedding" and e.duration_ms is not None]
        assert len(embeddings) == 2 and embeddings[1].message.startswith("Reused")
        encode = embeddings[0].duration_ms
        return dict(load_ms=timings.get("sam2_load", 0), encode_ms=encode,
                    auto_decode_ms=timings["sam2_auto_mask"], auto_ms=encode + timings["sam2_auto_mask"],
                    filter_ms=timings["sam2_filter"], cached_box_ms=timings["box"],
                    peak_rss_mb=max(e.peak_rss_mb or 0 for e in events),
                    regions=len(regions), best_auto_iou=iou, best_auto_boundary_f1=boundary,
                    box_iou=box_iou, box_boundary_f1=box_boundary)
    finally:
        session.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--pair", nargs=2, action="append", metavar=("IMAGE", "MASK"))
    parser.add_argument("--mode", choices=["fast", "quality", "both"], default="both")
    args = parser.parse_args()
    if args.repeat < 1 or settings.DEVICE != "cpu":
        parser.error("Use DEVICE=cpu and at least one repetition.")
    print(json.dumps(dict(threads=torch.get_num_threads(), torch=torch.__version__, repeat=args.repeat)), flush=True)
    for mode in (["fast", "quality"] if args.mode == "both" else [args.mode]):
        for name, image, target in fixtures(args.pair):
            warm = run_image(mode, image, target)
            print(json.dumps(dict(mode=mode, image=name, warmup=True, **warm)), flush=True)
            runs = [run_image(mode, image, target) for _ in range(args.repeat)]
            assert not any(r["load_ms"] for r in runs)
            summary = {k: round((max if k == "peak_rss_mb" else median)(r[k] for r in runs), 4)
                       for k in runs[0] if k != "load_ms"}
            print(json.dumps(dict(mode=mode, image=name, size=image.size, warmup=False, **summary)), flush=True)
        model_registry.unload_sam2()


if __name__ == "__main__":
    main()
