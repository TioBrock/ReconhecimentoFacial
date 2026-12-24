from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.api.credentials import router as credentials_router
from app.api.people import router as people_router
from app.api.recognition import router as recognition_router
from app.config import settings
from app.engine.deepface_engine import face_engine
from app.storage.database import Base, engine
from app.storage.migrations import (
    migrate_sqlite_consent_columns,
    migrate_sqlite_model_version,
    migrate_sqlite_multitenant,
)
from app.storage import models  # noqa: F401 - registers SQLAlchemy models


@asynccontextmanager
async def lifespan(_: FastAPI):
    Base.metadata.create_all(bind=engine)
    migrate_sqlite_model_version(engine)
    migrate_sqlite_consent_columns(engine)
    migrate_sqlite_multitenant(engine)
    face_engine.warmup()
    yield


app = FastAPI(
    title="Face Attendance",
    version="0.2.0",
    lifespan=lifespan,
    docs_url="/docs" if settings.enable_docs else None,
    redoc_url="/redoc" if settings.enable_docs else None,
    openapi_url="/openapi.json" if settings.enable_docs else None,
)
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["X-API-Key", "X-School-Id", "Content-Type"],
)
app.include_router(credentials_router)
app.include_router(people_router)
app.include_router(recognition_router)


def _require_admin_ui() -> None:
    if not settings.enable_admin_ui:
        raise HTTPException(status_code=404, detail="Not Found")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    _require_admin_ui()
    return FileResponse(Path(__file__).parent / "web" / "index.html")


@app.get("/admin", include_in_schema=False)
def admin() -> FileResponse:
    _require_admin_ui()
    return FileResponse(Path(__file__).parent / "web" / "admin.html")


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "database_ready": engine is not None,
        "models_loaded": face_engine.ready,
        "anti_spoofing_enabled": settings.require_anti_spoofing,
        "engine": face_engine.name,
        "model_version": face_engine.model_version,
        "matching_aggregation": settings.match_aggregation,
        "threshold_adult": (settings.threshold_sface_adult if settings.face_model.lower() == "sface" else settings.threshold_auraface_adult if settings.face_model.lower() == "auraface" else settings.threshold_adult),
        "match_margin": (settings.match_margin_sface if settings.face_model.lower() == "sface" else settings.match_margin_auraface if settings.face_model.lower() == "auraface" else settings.match_margin),
        "min_valid_frames": settings.min_valid_frames,
        "enrollment_min_templates": settings.enrollment_min_templates,
        "anti_spoof_min_score": settings.anti_spoof_min_score if settings.require_anti_spoofing else None,
        "allow_background_faces": settings.allow_background_faces,
        "adaptive_illumination": settings.adaptive_illumination,
        "enable_flip_tta": settings.enable_flip_tta,
        "multi_frame_fusion": settings.multi_frame_fusion,
        "allow_non_adult_biometrics": settings.allow_non_adult_biometrics,
        "require_minor_consent": True,
        "min_face_size": settings.min_face_size,
        "stage": "local-enrollment",
    }

