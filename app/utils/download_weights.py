"""Explicit installation and verification of local SAM 2 and portrait weights."""
import argparse
import hashlib
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile
import urllib.request

BACKEND = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND))
from app.core.config import settings

BASE_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/072824"
PORTRAIT_URL = "https://huggingface.co/Xenova/modnet/resolve/main/onnx/model.onnx"
PORTRAIT_SHA256 = "07c308cf0fc7e6e8b2065a12ed7fc07e1de8febb7dc7839d7b7f15dd66584df9"
CHECKPOINTS = {
    "fast": ("sam2_hiera_tiny.pt", "65b50056e05bcb13694174f51bb6da89c894b57b75ccdf0ba6352c597c5d1125"),
    "quality": ("sam2_hiera_large.pt", "7442e4e9b732a508f80e141e7c2913437a3610ee0c77381a66658c3a445df87b"),
}


def verify(path: Path, expected: str) -> None:
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}. Check the file before replacing it.")


def install(mode: str, download: bool) -> None:
    if mode == "portrait":
        path = settings.BASE_DIR / settings.MODNET_CHECKPOINT_PATH
        url, digest = PORTRAIT_URL, PORTRAIT_SHA256
    else:
        filename, digest = CHECKPOINTS[mode]
        _, path = settings.sam2_files(mode)
        url = f"{BASE_URL}/{filename}"
    if path.is_file():
        verify(path, digest)
    elif download:
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {path.name} ...", flush=True)
        with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as tmp:
            temp_path = Path(tmp.name)
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                with temp_path.open("wb") as f:
                    shutil.copyfileobj(response, f, length=1024 * 1024)
            verify(temp_path, digest)
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)
    else:
        raise FileNotFoundError(f"Missing {path}. Run with --download-sam2 or --download-modnet.")
    print(f"{mode}: verified {path.name} (SHA-256)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-sam2", action="store_true", help="Download missing files")
    parser.add_argument("--download-modnet", action="store_true", help="Install the CPU portrait model")
    parser.add_argument("--mode", choices=["fast", "quality", "both"], default="both")
    args = parser.parse_args()
    if args.download_modnet:
        install("portrait", True)
    if args.download_sam2 or not args.download_modnet:
        for mode in CHECKPOINTS if args.mode == "both" else [args.mode]:
            install(mode, args.download_sam2)
