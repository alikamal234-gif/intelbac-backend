import os
import sys
import logging
from pathlib import Path
import urllib.request

logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - %(message)s")
logger = logging.getLogger("weight_downloader")

WEIGHTS_DIR = Path(__file__).resolve().parent.parent.parent / "weights"

# Official Pretrained Checkpoint URLs
CHECKPOINTS = {
    # 1. SAM 2 Large official checkpoint
    "sam2_hiera_large.pt": "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt",
    # 2. YOLO segmentation official checkpoint (Ultralytics also auto-downloads if missing)
    "yolov8x-seg.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8x-seg.pt",
}


def download_with_progress(url: str, output_path: Path):
    """Downloads a file showing progress."""
    logger.info(f"Downloading {output_path.name} from {url}...")
    
    def report_progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            percent = downloaded / total_size * 100
            sys.stdout.write(f"\rProgress: {percent:.1f}% ({downloaded / (1024*1024):.1f}MB / {total_size / (1024*1024):.1f}MB)")
            sys.stdout.flush()

    try:
        urllib.request.urlretrieve(url, output_path, reporthook=report_progress)
        print()
        logger.info(f"Successfully downloaded {output_path.name} ({output_path.stat().st_size / (1024*1024):.1f} MB)")
    except Exception as e:
        logger.error(f"Failed to download {output_path.name}: {e}")
        if output_path.exists():
            output_path.unlink()
        raise


def setup_all_weights(download_sam2: bool = False):
    """Prepares and verifies checkpoints in the weights directory."""
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"Weights destination directory: {WEIGHTS_DIR}")

    # Check YOLO
    yolo_dest = WEIGHTS_DIR / "yolov8x-seg.pt"
    if yolo_dest.exists():
        logger.info(f"YOLO weights verified: {yolo_dest.name} ({yolo_dest.stat().st_size / (1024*1024):.1f} MB)")
    else:
        logger.info("YOLO weights will be auto-cached by Ultralytics or downloaded.")

    # Check SAM 2 Large
    sam2_dest = WEIGHTS_DIR / "sam2_hiera_large.pt"
    if sam2_dest.exists():
        logger.info(f"SAM 2 Large checkpoint verified: {sam2_dest.name} ({sam2_dest.stat().st_size / (1024*1024):.1f} MB)")
    else:
        if download_sam2:
            download_with_progress(CHECKPOINTS["sam2_hiera_large.pt"], sam2_dest)
        else:
            logger.info("SAM 2 Large checkpoint not present. To download automatically, run with --download-sam2")

    logger.info("BRIA RMBG 2.0 is managed and cached directly via Hugging Face Hub (briaai/RMBG-2.0).")


if __name__ == "__main__":
    download_flag = "--download-sam2" in sys.argv
    setup_all_weights(download_sam2=download_flag)
