"""WorkProof Career Hub — FastAPI application.

Run from the project root:
    uvicorn backend.main:app --reload
The built frontend (frontend/dist) is served automatically at / when present.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .database import init_db
from .routers import assistant, jobs, resume, verify


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="WorkProof Career Hub",
    version="0.1.0",
    description=(
        "Evidence-based opportunity verification, an ATS-style resume scorer, a "
        "verified job portal, and a website assistant — built for a 24-hour hackathon."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(verify.router)
app.include_router(resume.router)
app.include_router(jobs.router)
app.include_router(assistant.router)


@app.get("/api/health")
def health():
    return {"status": "ok", "app": "WorkProof Career Hub"}


@app.get("/api/models")
def models():
    """Publish the trained ML models and their evaluation metrics.

    Transparency contract: every score the product shows can be traced to a
    model whose dataset, algorithm and held-out metrics are public here.
    """
    from .ml.serve import get_metrics, models_available

    metrics = get_metrics()
    available = models_available()
    return {
        "models": [
            {
                "name": key,
                "available": available.get(key, False),
                "metrics": metrics.get(key, {}),
            }
            for key in ("fraud_clf", "role_clf", "matcher")
        ],
        "pipeline": {
            "data_sources": [
                "EMSCAD Real/Fake Job Posting dataset (~15.9K labelled postings, Kaggle mirror on HuggingFace)",
                "Resume Dataset (962 labelled real resumes, 25 role families, Kaggle mirror on HuggingFace)",
                "Naukri.com listings (~103K real Indian postings, Kaggle mirror on HuggingFace) — portal seed + matcher corpus",
                "Remotive and Arbeitnow public job APIs — live portal refreshes",
            ],
            "train": "python -m backend.scripts.train_all",
            "refresh_jobs": "python -m backend.scripts.refresh_jobs",
        },
    }


# --- Serve the built frontend when it exists -------------------------------
DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"

if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str):
        candidate = DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(DIST / "index.html")
