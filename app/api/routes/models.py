from fastapi import APIRouter

from app.core.model_loader import model_registry

router = APIRouter(prefix="/models", tags=["Model Status"])


@router.get("/status")
async def get_model_status():
    return {
        "device": model_registry.device,
        "is_initialized": model_registry.is_initialized,
        "models": model_registry.get_model_status(),
    }
