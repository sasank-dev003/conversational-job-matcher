from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Literal

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agent import JobAgent  # noqa: E402
from src.memory import MemoryStore  # noqa: E402
from src.retriever import Retriever  # noqa: E402
from src.schemas import (
    AgentResponse,
    JobMatch,
    JobPosting,
    UserPreferenceProfile,
)  # noqa: E402

app = FastAPI(title="Explainable Job-Matching Agent")

retriever = Retriever()
memory = MemoryStore()
agent = JobAgent(retriever, memory)


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    assistant_message: str
    updated_profile_summary: str
    matches: list[JobMatch]
    follow_up_question: str | None = None


class ProfileUpdate(BaseModel):
    target_roles: list[str] | None = None
    skills: list[str] | None = None
    preferred_locations: list[str] | None = None
    excluded_keywords: list[str] | None = None
    min_compensation: int | None = None
    experience_level: Literal["intern", "entry", "mid", "senior"] | None = None
    notes: list[str] | None = None


@app.get("/health")
def health():
    return {"status": "ok", "jobs_loaded": len(retriever.jobs)}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    try:
        response = agent.chat(req.session_id, req.message)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return ChatResponse(
        assistant_message=response.assistant_message,
        updated_profile_summary=response.updated_profile_summary,
        matches=response.matches,
        follow_up_question=response.follow_up_question,
    )


@app.get("/profile/{session_id}")
def get_profile(session_id: str):
    profile = memory.load(session_id)
    return profile.model_dump()


@app.post("/profile/{session_id}")
def update_profile(session_id: str, update: ProfileUpdate):
    updates = UserPreferenceProfile(
        target_roles=update.target_roles or [],
        skills=update.skills or [],
        preferred_locations=update.preferred_locations or [],
        excluded_keywords=update.excluded_keywords or [],
        min_compensation=update.min_compensation,
        experience_level=update.experience_level,
        notes=update.notes or [],
    )
    profile = agent.update_preferences(session_id, updates)
    return profile.model_dump()
