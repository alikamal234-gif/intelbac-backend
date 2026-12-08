import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.core.model_loader import model_registry
from app.core.session_manager import session_manager
from app.api.routes import upload, detection, segmentation, background, images, processing, models

logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s - [%(levelname)s] - %(name)s - %(message)s",
)
logger = logging.getLogger("smart_background_remover")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application Lifespan Context Manager."""
    logger.info(f"Starting {settings.APP_NAME} v{settings.APP_VERSION} (Zero Permanent Storage Mode)")
    settings.ensure_directories()
    
    # Initialize all models once on startup
    try:
        model_registry.initialize_models()
    except Exception as e:
        logger.warning(f"Notice during startup model initialization: {e}")
        
    yield
    
    # Cleanup any residual ephemeral files on server shutdown
    logger.info("Purging all remaining ephemeral sessions on shutdown.")
    for sid in list(session_manager._sessions.keys()):
        session_manager.cleanup_session(sid)
    logger.info("Server shutdown complete.")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Privacy-First AI Background Removal API (Strict Zero Permanent Storage Policy).",
    lifespan=lifespan,
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_origin_regex=settings.cors_origin_regex,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API Routers under /api/v1
app.include_router(upload.router, prefix="/api/v1")
app.include_router(images.router, prefix="/api/v1")
app.include_router(detection.router, prefix="/api/v1")
app.include_router(segmentation.router, prefix="/api/v1")
app.include_router(background.router, prefix="/api/v1")
app.include_router(processing.router, prefix="/api/v1")
app.include_router(models.router, prefix="/api/v1")


@app.get("/health", tags=["Health"])
async def health_check():
    """Health check endpoint providing model readiness and privacy policy status."""
    return {
        "status": "healthy",
        "app_name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "privacy_policy": "Zero Permanent Storage (Strict in-memory ephemeral sessions)",
        "models": model_registry.get_status(),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.BACKEND_HOST,
        port=settings.BACKEND_PORT,
        reload=settings.DEBUG,
    )
