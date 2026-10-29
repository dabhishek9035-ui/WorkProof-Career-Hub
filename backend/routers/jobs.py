"""Job portal endpoints: browse with filters, detail, flag, campus patterns."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from .. import database as db

router = APIRouter(prefix="/api", tags=["jobs"])


@router.get("/jobs")
def jobs(
    query: str | None = None,
    work_mode: str | None = None,
    employment_type: str | None = None,
    location: str | None = None,
    skill: str | None = None,
    status: str | None = None,
):
    return db.list_jobs(query, work_mode, employment_type, location, skill, status)


@router.get("/jobs/meta")
def jobs_meta():
    return db.job_filter_meta()


@router.get("/jobs/{job_id}")
def job_detail(job_id: str):
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Listing not found.")
    return job


class FlagRequest(BaseModel):
    reason: str = Field(min_length=3, max_length=300)


@router.post("/jobs/{job_id}/flag")
def flag_job(job_id: str, payload: FlagRequest):
    job = db.flag_job(job_id, payload.reason)
    if not job:
        raise HTTPException(status_code=404, detail="Listing not found.")
    return job


@router.get("/reports/patterns")
def report_patterns():
    return db.pattern_view()
