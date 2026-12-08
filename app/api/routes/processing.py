import asyncio
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from app.core.processing_logger import ProcessingEvent, processing_log_hub

router = APIRouter(prefix="/processing", tags=["Processing Logs"])


def _format_event(event: ProcessingEvent) -> str:
    return f"event: log\ndata: {event.model_dump_json()}\n\n"


@router.get("/{processing_id}/logs")
async def get_processing_logs(processing_id: str) -> dict[str, Any]:
    return {
        "processing_id": processing_id,
        "events": [
            event.model_dump(mode="json")
            for event in processing_log_hub.get_history(processing_id)
        ],
    }


@router.delete("/{processing_id}/logs")
async def clear_processing_logs(processing_id: str) -> dict[str, Any]:
    processing_log_hub.clear(processing_id)
    return {"processing_id": processing_id, "cleared": True}


@router.get("/{processing_id}/events")
async def stream_processing_events(processing_id: str):
    async def event_stream():
        queue = processing_log_hub.subscribe(processing_id)
        seen: set[tuple[str, str, str, str]] = set()
        try:
            snapshot = processing_log_hub.get_history(processing_id)
            for event in snapshot:
                seen.add((event.timestamp, event.stage, event.model, event.message))
                yield _format_event(event)

            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
                    continue

                key = (event.timestamp, event.stage, event.model, event.message)
                if key in seen:
                    continue
                seen.add(key)
                yield _format_event(event)
        finally:
            processing_log_hub.unsubscribe(processing_id, queue)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
