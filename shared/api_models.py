"""FastAPI request and response models."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field

from shared.schemas import AgentResponse


class TextQueryRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Farmer query in Telugu, English, or Tanglish")
    session_id: str = Field(default="default", description="Conversation session ID")
    language_hint: Optional[Literal["te", "en"]] = Field(
        default=None, description="Optional explicit language preference ('te' or 'en')"
    )
    farmer_location: Optional[str] = Field(default=None, description="Farmer village/city")
    include_audio: bool = Field(default=True, description="Synthesize TTS audio alongside text")


class HealthResponse(BaseModel):
    status: str
    llm_provider: str
    demo_fallback_enabled: bool
    tools_registered: list[str]
    tools_implementation_status: dict[str, str]
    api_keys: dict[str, str]


class VoiceQueryAPIResponse(BaseModel):
    ok: bool = True
    data: AgentResponse
