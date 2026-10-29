"""Website assistant endpoint — retrieval over the curated knowledge base."""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel, Field

from ..services.assistant import answer

router = APIRouter(prefix="/api/assistant", tags=["assistant"])


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


@router.post("/chat")
def chat(payload: ChatRequest):
    return answer(payload.message)
