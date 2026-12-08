import time
import shutil
import logging
from pathlib import Path
from typing import Optional, Any
from io import BytesIO
from PIL import Image
import numpy as np

from app.core.config import settings
from app.core.processing_logger import processing_log_hub

logger = logging.getLogger(__name__)


class EphemeralSession:
    """Represents a temporary, in-memory/ephemeral user processing session."""

    def __init__(self, session_id: str, temp_dir: Path):
        self.session_id = session_id
        self.temp_dir = temp_dir
        self.created_at = time.time()
        self.last_accessed = time.time()
        
        # Ephemeral in-memory caches
        self.original_image: Optional[Image.Image] = None
        self.original_image_path: Optional[Path] = None
        self.detection_results: list[dict[str, Any]] = []
        self.thumbnails: dict[str, bytes] = {}
        self.automatic_regions: dict[str, np.ndarray] = {}
        self.region_metadata: dict[str, dict[str, Any]] = {}
        self.region_counter: int = 0
        self.masks: dict[str, np.ndarray] = {}
        self.mask_bytes: dict[str, bytes] = {}
        self.combined_mask: Optional[np.ndarray] = None
        self.combined_mask_bytes: Optional[bytes] = None
        self.processed_rgba: Optional[Image.Image] = None
        self.processed_bytes: Optional[bytes] = None

    def touch(self) -> None:
        self.last_accessed = time.time()

    def destroy(self) -> None:
        """Completely purges memory buffers and temporary disk files."""
        logger.info(f"Purging ephemeral session {self.session_id}")
        processing_log_hub.purge(self.session_id)
        self.original_image = None
        self.detection_results.clear()
        self.thumbnails.clear()
        self.automatic_regions.clear()
        self.region_metadata.clear()
        self.masks.clear()
        self.mask_bytes.clear()
        self.combined_mask = None
        self.combined_mask_bytes = None
        self.processed_rgba = None
        self.processed_bytes = None

        if self.temp_dir.exists():
            try:
                shutil.rmtree(self.temp_dir, ignore_errors=True)
            except Exception as e:
                logger.warning(f"Error removing temp directory {self.temp_dir}: {e}")


class SessionManager:
    """
    Zero-Persistence Ephemeral Session Manager.
    Enforces Strict Image Privacy:
    - Never permanently saves images to disk or database.
    - Uses OS temporary storage scoped to active request sessions.
    - Cleans up immediately after download or on session reset.
    - Automatic TTL garbage collection for abandoned sessions.
    """

    def __init__(self):
        self._sessions: dict[str, EphemeralSession] = {}

    def create_session(self, session_id: str, image: Image.Image, file_bytes: bytes, ext: str) -> EphemeralSession:
        self.purge_expired()
        
        temp_dir = settings.EPHEMERAL_TEMP_DIR / session_id
        temp_dir.mkdir(parents=True, exist_ok=True)
        
        temp_file_path = temp_dir / f"input.{ext}"
        with open(temp_file_path, "wb") as f:
            f.write(file_bytes)

        session = EphemeralSession(session_id=session_id, temp_dir=temp_dir)
        session.original_image = image
        session.original_image_path = temp_file_path
        
        self._sessions[session_id] = session
        logger.info(f"Created ephemeral session {session_id} (Zero permanent storage).")
        return session

    def get_session(self, session_id: str) -> Optional[EphemeralSession]:
        self.purge_expired()
        session = self._sessions.get(session_id)
        if session:
            session.touch()
        return session

    def cleanup_session(self, session_id: str) -> bool:
        """Immediately destroys and purges a session."""
        session = self._sessions.pop(session_id, None)
        if session:
            session.destroy()
            return True
        return False

    def purge_expired(self) -> None:
        """Garbage collects sessions exceeding TTL (default 10 minutes)."""
        now = time.time()
        ttl_seconds = settings.SESSION_TTL_MINUTES * 60
        expired_ids = [
            sid for sid, s in self._sessions.items()
            if (now - s.last_accessed) > ttl_seconds
        ]
        for sid in expired_ids:
            logger.info(f"Session {sid} expired due to inactivity. Enforcing privacy purge.")
            self.cleanup_session(sid)


# Global Singleton Session Manager
session_manager = SessionManager()
