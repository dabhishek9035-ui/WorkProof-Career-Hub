"""Offer verification endpoints: text, file upload, or URL."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from ..database import save_report
from ..services import verify as engine
from ..services.extract import ExtractionError, extract_from_upload, fetch_url_text

router = APIRouter(prefix="/api/verify", tags=["verify"])

MAX_FILE_BYTES = 10 * 1024 * 1024
SAMPLES_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"


class OfferTextRequest(BaseModel):
    text: str = Field(min_length=1, max_length=100_000)
    url: str | None = None


class OfferUrlRequest(BaseModel):
    url: str = Field(min_length=4, max_length=2000)


@router.post("/text")
def verify_text(payload: OfferTextRequest):
    text = payload.text
    input_type = "text"
    if payload.url:
        try:
            fetched = engine.try_fetch_url_for_text(payload.url)
            text = text + "\n\n" + fetched
            input_type = "text+url"
        except ExtractionError as exc:
            raise HTTPException(status_code=422, detail=f"Could not fetch URL: {exc}") from exc
    report = engine.verify_offer(text, input_type=input_type)
    report_id = save_report(report)
    return {"report_id": report_id, **report}


@router.post("/url")
def verify_url(payload: OfferUrlRequest):
    try:
        text = engine.try_fetch_url_for_text(payload.url)
    except ExtractionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    report = engine.verify_offer(text, input_type="url")
    report_id = save_report(report)
    return {"report_id": report_id, **report}


@router.get("/samples")
def samples():
    """Demo offers with planted warning signs / clean signals."""
    out = []
    labels = {
        "offer_a.txt": "Offer A — planted warning signs",
        "offer_b.txt": "Offer B — clean offer",
    }
    for filename, label in labels.items():
        path = SAMPLES_DIR / filename
        if path.exists():
            text = path.read_text(encoding="utf-8")
            lines = text.splitlines()
            body = "\n".join(lines[1:]).strip()  # drop the demo-only header line
            out.append({"id": filename, "label": label, "text": body})
    return out


@router.post("/file")
async def verify_file(file: UploadFile = File(...)):
    content = await file.read()
    if len(content) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="File too large (limit 10 MB).")
    if not content:
        raise HTTPException(status_code=422, detail="The uploaded file is empty.")
    try:
        text = extract_from_upload(file.filename or "", content)
    except ExtractionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    report = engine.verify_offer(text, input_type="file")
    report_id = save_report(report)
    return {"report_id": report_id, **report}
