"""Resume scoring endpoints: resume (file or text) + job description."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from ..services import resume as scorer
from ..services.extract import ExtractionError, extract_from_upload

router = APIRouter(prefix="/api/resume", tags=["resume"])

MAX_FILE_BYTES = 10 * 1024 * 1024
SAMPLES_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"


class ScoreTextRequest(BaseModel):
    resume_text: str = Field(min_length=1, max_length=100_000)
    job_description: str = Field(min_length=1, max_length=100_000)
    job_title: str | None = Field(default=None, max_length=120)


@router.post("/score-text")
def score_text(payload: ScoreTextRequest):
    result = scorer.score_resume(
        payload.resume_text, payload.job_description, payload.job_title
    )
    if "error" in result:
        raise HTTPException(status_code=422, detail=result["error"])
    return result


@router.get("/samples")
def samples():
    """Demo resume + job description pair for the resume-scorer demo."""
    resume_path = SAMPLES_DIR / "sample_resume.txt"
    jd_path = SAMPLES_DIR / "sample_jd.txt"
    if not (resume_path.exists() and jd_path.exists()):
        raise HTTPException(status_code=404, detail="Sample files are missing.")
    jd_text = jd_path.read_text(encoding="utf-8")
    title = next(
        (line for line in jd_text.splitlines() if line.strip()), "Sample Job"
    )
    return {
        "resume": resume_path.read_text(encoding="utf-8"),
        "job_description": jd_text,
        "job_title": title.strip(),
    }


@router.post("/score")
async def score_file(
    file: UploadFile = File(...),
    job_description: str = Form(...),
    job_title: str | None = Form(default=None),
):
    content = await file.read()
    if len(content) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="File too large (limit 10 MB).")
    try:
        resume_text = extract_from_upload(file.filename or "", content)
    except ExtractionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    result = scorer.score_resume(resume_text, job_description, job_title)
    if "error" in result:
        raise HTTPException(status_code=422, detail=result["error"])
    return result
