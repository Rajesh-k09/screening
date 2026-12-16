"""
FastAPI Main Application Entry Point.
Replaces Streamlit's app.py shell with a high-performance REST API.
"""

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.auth import require_auth, validate_auth_config
from backend.routers import analytics, auth, chat, models, overview, screening, upload
from backend.schemas import HealthResponse
from backend.state import AppState, get_app_state, get_or_init_state


@asynccontextmanager
async def lifespan(app: FastAPI):
    validate_auth_config()
    app.state.app_state = get_or_init_state()
    yield


def _get_allowed_origins() -> list[str]:
    raw = os.environ.get("ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
    origins = [o.strip() for o in raw.split(",") if o.strip() and o.strip() != "*"]
    return origins or ["http://localhost:5173", "http://127.0.0.1:5173"]


app = FastAPI(
    title="AI Candidate Screening & Recruitment Analytics API",
    version="2.0.0",
    description="FastAPI backend serving Sentence-BERT semantic screening, resume parsing, IDA recruitment analytics, and offer acceptance prediction models.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_get_allowed_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)
app.add_middleware(GZipMiddleware, minimum_size=1000)

app.include_router(auth.router)
app.include_router(overview.router, dependencies=[Depends(require_auth)])
app.include_router(screening.router, dependencies=[Depends(require_auth)])
app.include_router(upload.router, dependencies=[Depends(require_auth)])
app.include_router(analytics.router, dependencies=[Depends(require_auth)])
app.include_router(models.router, dependencies=[Depends(require_auth)])
app.include_router(chat.router, dependencies=[Depends(require_auth)])


@app.get("/api/health", response_model=HealthResponse, tags=["Health"])
def health_check(state: AppState = Depends(get_app_state)) -> HealthResponse:
    return HealthResponse(
        status="ok",
        resumes_loaded=int(len(state.cv_df)),
        jobs_loaded=int(len(state.job_df)),
        applications_loaded=int(len(state.ida_df)),
        cv_embeddings_shape=[int(x) for x in state.cv_embeddings.shape],
        job_embeddings_shape=[int(x) for x in state.job_embeddings.shape],
    )


_FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if os.environ.get("SERVE_FRONTEND", "").strip().lower() == "true" and _FRONTEND_DIST.is_dir():
    _assets_dir = _FRONTEND_DIST / "assets"
    if _assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(_assets_dir)), name="frontend-assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str):
        candidate = _FRONTEND_DIST / full_path
        if full_path and candidate.is_file() and _FRONTEND_DIST in candidate.resolve().parents:
            return FileResponse(str(candidate))
        return FileResponse(str(_FRONTEND_DIST / "index.html"))
