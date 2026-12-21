import asyncio
import logging
import re
import threading
import time
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

import psutil
from pydantic import BaseModel

logger = logging.getLogger(__name__)


class ProcessingStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCESS = "SUCCESS"
    WARNING = "WARNING"
    ERROR = "ERROR"


class ProcessingEvent(BaseModel):
    processing_id: str
    timestamp: str
    stage: str
    model: str
    status: ProcessingStatus
    message: str
    duration_ms: Optional[float] = None
    peak_rss_mb: Optional[float] = None
    detail: Optional[str] = None


_TOKEN_RE = re.compile(
    r"(?i)(hf_token|token|api[_-]?key|apikey|secret|password|authorization)\s*[=:]\s*\S+"
)
_PATH_RE = re.compile(r"(?:[A-Za-z]:\\|\\\\|/)[^\s\"']+")


def sanitize_detail(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value)
    text = _TOKEN_RE.sub(r"\1=<redacted>", text)
    text = _PATH_RE.sub("<path>", text)
    text = " ".join(text.split())
    return text[:500] if text else None


class ProcessingLogHub:
    def __init__(self, max_history: int = 500) -> None:
        self._history: dict[str, list[ProcessingEvent]] = {}
        self._subscribers: dict[str, set[tuple[asyncio.Queue, asyncio.AbstractEventLoop]]] = {}
        self._lock = threading.Lock()
        self._max_history = max_history

    def subscribe(self, processing_id: str) -> asyncio.Queue:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        with self._lock:
            self._subscribers.setdefault(processing_id, set()).add((queue, loop))
        return queue

    def unsubscribe(self, processing_id: str, queue: asyncio.Queue) -> None:
        with self._lock:
            subscribers = self._subscribers.get(processing_id)
            if not subscribers:
                return
            subscribers.difference_update(
                {entry for entry in subscribers if entry[0] is queue}
            )
            if not subscribers:
                self._subscribers.pop(processing_id, None)

    def emit(
        self,
        processing_id: str,
        stage: str,
        model: str,
        status: ProcessingStatus,
        message: str,
        duration_ms: Optional[float] = None,
        detail: Any = None,
        peak_rss_mb: Optional[float] = None,
    ) -> ProcessingEvent:
        event = ProcessingEvent(
            processing_id=processing_id,
            timestamp=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            stage=stage,
            model=model,
            status=status,
            message=message,
            duration_ms=round(duration_ms, 2) if duration_ms is not None else None,
            peak_rss_mb=peak_rss_mb,
            detail=sanitize_detail(detail),
        )

        with self._lock:
            history = self._history.setdefault(processing_id, [])
            history.append(event)
            if len(history) > self._max_history:
                del history[: len(history) - self._max_history]
            subscribers = list(self._subscribers.get(processing_id, ()))

        level = {
            ProcessingStatus.ERROR: logging.ERROR,
            ProcessingStatus.WARNING: logging.WARNING,
        }.get(status, logging.INFO)
        logger.log(
            level,
            "[%s] %s/%s %s: %s%s%s",
            processing_id,
            stage,
            model,
            status.value,
            message,
            f" ({duration_ms:.1f}ms)" if duration_ms is not None else "",
            f" peak_rss={peak_rss_mb:.1f} MiB" if peak_rss_mb is not None else "",
        )

        try:
            current_loop: Optional[asyncio.AbstractEventLoop] = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None

        for queue, loop in subscribers:
            if loop.is_closed():
                continue
            try:
                if current_loop is loop:
                    queue.put_nowait(event)
                else:
                    loop.call_soon_threadsafe(queue.put_nowait, event)
            except (RuntimeError, asyncio.QueueFull):
                continue
        return event

    def get_history(self, processing_id: str) -> list[ProcessingEvent]:
        with self._lock:
            return list(self._history.get(processing_id, ()))

    def clear(self, processing_id: str) -> None:
        with self._lock:
            self._history.pop(processing_id, None)

    def purge(self, processing_id: str) -> None:
        self.clear(processing_id)
        with self._lock:
            self._subscribers.pop(processing_id, None)


processing_log_hub = ProcessingLogHub()


class ProcessingLogger:
    def __init__(self, processing_id: str) -> None:
        self.processing_id = processing_id

    def log(
        self,
        stage: str,
        model: str,
        status: ProcessingStatus,
        message: str,
        duration_ms: Optional[float] = None,
        detail: Any = None,
        peak_rss_mb: Optional[float] = None,
    ) -> ProcessingEvent:
        return processing_log_hub.emit(
            self.processing_id, stage, model, status, message, duration_ms, detail, peak_rss_mb
        )

    def error(self, stage: str, model: str, exc: Exception, started: float) -> None:
        duration = (time.perf_counter() - started) * 1000.0
        self.log(
            stage,
            model,
            ProcessingStatus.ERROR,
            f"{stage} failed",
            duration,
            detail=f"{type(exc).__name__}: {exc}",
        )


_process = psutil.Process()


class StageTimer:
    """Wall time and sampled process RSS (MiB), including temporary CPU tensors."""
    def __init__(
        self,
        log: ProcessingLogger,
        stage: str,
        model: str,
        running_message: str,
    ) -> None:
        self.log = log
        self.stage = stage
        self.model = model
        self.running_message = running_message
        self.started = 0.0
        self._failed = False
        self._done = threading.Event()
        self._peak = 0
        self._sampler = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self._done.wait(0.05):
            self._peak = max(self._peak, _process.memory_info().rss)

    @property
    def peak_rss_mb(self) -> float:
        return round(max(self._peak, _process.memory_info().rss) / 1024**2, 2)

    def __enter__(self) -> "StageTimer":
        self._peak = _process.memory_info().rss
        self._sampler.start()
        self.started = time.perf_counter()
        self.log.log(self.stage, self.model, ProcessingStatus.RUNNING, self.running_message)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._done.set()
        self._sampler.join()
        if exc_type is not None and not self._failed:
            self.fail(exc or RuntimeError(exc_type.__name__))
        return False

    @property
    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.started) * 1000.0

    def success(self, message: str) -> ProcessingEvent:
        return self.log.log(
            self.stage, self.model, ProcessingStatus.SUCCESS, message, self.elapsed_ms,
            peak_rss_mb=self.peak_rss_mb,
        )

    def warning(self, message: str, detail: Any = None) -> ProcessingEvent:
        return self.log.log(
            self.stage,
            self.model,
            ProcessingStatus.WARNING,
            message,
            self.elapsed_ms,
            detail,
            peak_rss_mb=self.peak_rss_mb,
        )

    def fail(self, exc: Exception) -> ProcessingEvent:
        self._failed = True
        return self.log.log(
            self.stage,
            self.model,
            ProcessingStatus.ERROR,
            f"{self.stage} failed",
            self.elapsed_ms,
            detail=f"{type(exc).__name__}: {exc}",
            peak_rss_mb=self.peak_rss_mb,
        )
