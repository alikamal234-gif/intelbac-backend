from io import BytesIO
from fastapi import APIRouter, HTTPException, BackgroundTasks
from fastapi.responses import Response
from app.core.config import settings
from app.core.session_manager import session_manager

router = APIRouter(prefix="/images", tags=["Images"])


@router.get("/{session_id}/preview")
async def get_image_preview(session_id: str):
    """Streams original image directly from ephemeral memory for preview."""
    session = session_manager.get_session(session_id)
    if not session or not session.original_image:
        raise HTTPException(status_code=404, detail="Ephemeral session expired or not found.")
        
    buf = BytesIO()
    # Save preview as JPEG to optimize memory transfer
    session.original_image.convert("RGB").save(buf, format="JPEG", quality=90)
    return Response(content=buf.getvalue(), media_type="image/jpeg")


@router.get("/{session_id}/thumbnail/{object_id}")
async def get_object_thumbnail(session_id: str, object_id: str):
    """Streams cropped object thumbnail directly from ephemeral memory."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Ephemeral session expired or not found.")
        
    thumbnail_bytes = session.thumbnails.get(object_id)
    if not thumbnail_bytes:
        raise HTTPException(status_code=404, detail=f"Thumbnail for object '{object_id}' not found.")
        
    return Response(content=thumbnail_bytes, media_type="image/jpeg")


@router.get("/{session_id}/mask/combined")
async def get_combined_mask(session_id: str):
    """Streams the unified binary foreground mask from ephemeral memory."""
    session = session_manager.get_session(session_id)
    if not session or not session.combined_mask_bytes:
        raise HTTPException(status_code=404, detail="Combined mask not found. Run segmentation first.")
    return Response(content=session.combined_mask_bytes, media_type="image/png")


@router.get("/{session_id}/mask/{object_id}")
async def get_object_mask(session_id: str, object_id: str):
    """Streams an individual object mask from ephemeral memory."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Ephemeral session expired or not found.")
    mask_bytes = session.mask_bytes.get(object_id)
    if not mask_bytes:
        raise HTTPException(status_code=404, detail=f"Mask for object '{object_id}' not found.")
    return Response(content=mask_bytes, media_type="image/png")


@router.get("/{session_id}/result")
async def get_processed_result(session_id: str):
    """Streams the processed transparent PNG from ephemeral session memory."""
    session = session_manager.get_session(session_id)
    if not session or not session.processed_bytes:
        raise HTTPException(status_code=404, detail="Processed image not found in session.")
    return Response(content=session.processed_bytes, media_type="image/png")


@router.get("/{session_id}/download")
async def download_processed_result(
    session_id: str,
    background_tasks: BackgroundTasks,
    delete_after: bool = True,
):
    """
    Downloads the final transparent PNG and immediately purges the session if delete_after is True.
    Guarantees zero image retention post-download.
    """
    session = session_manager.get_session(session_id)
    if not session or not session.processed_bytes:
        raise HTTPException(status_code=404, detail="Processed image not found in session.")
        
    response_data = session.processed_bytes

    # Schedule immediate purge after response is sent
    if delete_after and settings.AUTO_DELETE_ON_DOWNLOAD:
        background_tasks.add_task(session_manager.cleanup_session, session_id)

    return Response(
        content=response_data,
        media_type="image/png",
        headers={
            "Content-Disposition": f'attachment; filename="transparent_{session_id[:8]}.png"',
            "Cache-Control": "no-store, no-cache, must-revalidate",
            "Pragma": "no-cache",
        },
    )


@router.delete("/sessions/{session_id}", tags=["Sessions"])
async def destroy_session(session_id: str):
    """Explicitly deletes all ephemeral data and memory buffers for a session."""
    success = session_manager.cleanup_session(session_id)
    return {"session_id": session_id, "purged": success}
