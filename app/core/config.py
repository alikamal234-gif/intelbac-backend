from typing import Literal, Optional
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from pathlib import Path
import tempfile
import torch

_BACKEND_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
_ROOT_ENV_FILE = Path(__file__).resolve().parents[2].parent / ".env"
if _BACKEND_ENV_FILE.is_file():
    _ENV_FILE = str(_BACKEND_ENV_FILE)
elif _ROOT_ENV_FILE.is_file():
    _ENV_FILE = str(_ROOT_ENV_FILE)
else:
    _ENV_FILE = ".env"


ProcessingMode = Literal["fast", "quality"]


class Settings(BaseSettings):
    """Application Settings and Environment Configuration (Ephemeral & Privacy First)."""
    
    # Project Identity
    APP_NAME: str = "Smart Background Remover AI"
    APP_VERSION: str = "1.0.0"
    ENVIRONMENT: str = "development"
    DEBUG: bool = True
    LOG_LEVEL: str = "INFO"
    
    # Networking
    BACKEND_HOST: str = "0.0.0.0"
    BACKEND_PORT: int = 8000
    FRONTEND_PORT: int = 3001
    ALLOWED_ORIGINS: str = (
        "http://localhost:3000,http://127.0.0.1:3000,"
        "http://localhost:3001,http://127.0.0.1:3001"
    )
    
    # Base paths
    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
    WEIGHTS_DIR: Path = BASE_DIR / "weights"
    
    # Privacy & Ephemeral Session Storage (Zero Permanent Storage)
    # Temporary directory created in OS temp storage, automatically cleared
    EPHEMERAL_TEMP_DIR: Path = Path(tempfile.gettempdir()) / "smart_bg_remover_ephemeral"
    SESSION_TTL_MINUTES: int = 10
    AUTO_DELETE_ON_DOWNLOAD: bool = True
    
    # AI Device & Precision
    DEVICE: str = Field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")
    HALF_PRECISION: bool = False
    CPU_THREADS: int = Field(default=2, ge=1)
    MODNET_CHECKPOINT_PATH: str = "weights/modnet.onnx"
    
    # Model 1: YOLO26x-Seg Configuration
    YOLO_MODEL_NAME: str = "yolov8x-seg.pt"
    YOLO_WEIGHTS_PATH: str = "weights/yolov8x-seg.pt"
    YOLO_CONFIDENCE_THRESHOLD: float = 0.35
    YOLO_IOU_THRESHOLD: float = 0.45
    
    # Keep the existing Large settings for deployed installations.
    SAM2_TINY_MODEL_CONFIG: str = "configs/sam2/sam2_hiera_t.yaml"
    SAM2_TINY_CHECKPOINT_PATH: str = "weights/sam2_hiera_tiny.pt"
    SAM2_MODEL_CONFIG: str = "configs/sam2/sam2_hiera_l.yaml"
    SAM2_CHECKPOINT_PATH: str = "weights/sam2_hiera_large.pt"
    SAM2_CPU_POINTS_PER_BATCH: int = Field(default=8, ge=1, le=64)

    def sam2_files(self, mode: ProcessingMode) -> tuple[str, Path]:
        if mode == "fast":
            return self.SAM2_TINY_MODEL_CONFIG, self.BASE_DIR / self.SAM2_TINY_CHECKPOINT_PATH
        if mode == "quality":
            return self.SAM2_MODEL_CONFIG, self.BASE_DIR / self.SAM2_CHECKPOINT_PATH
        raise ValueError("Unknown processing mode")
    
    # Model 3: BRIA RMBG 2.0 Configuration
    BRIA_MODEL_ID: str = "briaai/RMBG-2.0"
    BRIA_CHECKPOINT_PATH: str = "weights/rmbg-2.0"
    HF_TOKEN: Optional[str] = None
    
    # Image Constraints
    MAX_IMAGE_SIZE_MB: int = 25
    MAX_IMAGE_DIMENSION: int = 4096
    ALLOWED_EXTENSIONS: str = "jpg,jpeg,png,webp"
    
    @property
    def cors_origins(self) -> list[str]:
        return [origin.strip() for origin in self.ALLOWED_ORIGINS.split(",") if origin.strip()]

    @property
    def cors_origin_regex(self) -> str:
        """Allow localhost and private LAN addresses on any port for local use."""
        return (
            r"^https?://(?:localhost|127\.0\.0\.1|0\.0\.0\.0|"
            r"10(?:\.\d{1,3}){3}|"
            r"192\.168(?:\.\d{1,3}){2}|"
            r"172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2})"
            r"(?::\d+)?$"
        )
        
    @property
    def allowed_extensions(self) -> list[str]:
        return [ext.strip().lower() for ext in self.ALLOWED_EXTENSIONS.split(",") if ext.strip()]
        
    def ensure_directories(self) -> None:
        """Create ephemeral temp and weights directories if they don't exist."""
        self.EPHEMERAL_TEMP_DIR.mkdir(parents=True, exist_ok=True)
        self.WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    model_config = SettingsConfigDict(
        env_file=_ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
settings.ensure_directories()
