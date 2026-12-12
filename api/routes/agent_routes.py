"""Member 1 Agent API routes: text query (with optional simultaneous TTS) & session history."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from agent.main_agent import get_agent
from shared.api_models import TextQueryRequest, VoiceQueryAPIResponse
from shared.exceptions import LLMConfigurationError

router = APIRouter(prefix="/api/agent", tags=["Agent"])


@router.post("/query", response_model=VoiceQueryAPIResponse)
async def agent_text_query(payload: TextQueryRequest) -> VoiceQueryAPIResponse:
    """Process a text query and return simultaneous Telugu/English text + synthesized speech."""
    try:
        agent = get_agent()
        result = await agent.process_text_async(
            text=payload.text,
            session_id=payload.session_id,
            language_hint=payload.language_hint,
            farmer_location=payload.farmer_location,
            include_audio=payload.include_audio,
        )
        return VoiceQueryAPIResponse(ok=True, data=result)
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}") from exc


@router.get("/history/{session_id}")
async def get_session_history(session_id: str) -> dict:
    """Inspect conversation history and remembered farmer context for a session."""
    agent = get_agent()
    state = agent.memory.get_or_create(session_id)
    return {
        "session_id": session_id,
        "context": {
            "farmer_location": state.context.farmer_location,
            "last_crop": state.context.last_crop,
            "last_quantity_kg": state.context.last_quantity_kg,
            "preferred_language": state.context.preferred_language,
            "eligibility_profile": state.context.eligibility_profile,
        },
        "history": agent.memory.get_recent_history(session_id),
    }


@router.delete("/history/{session_id}")
async def clear_session_history(session_id: str) -> dict:
    """Reset conversation context for a session."""
    get_agent().memory.clear_session(session_id)
    return {"ok": True, "session_id": session_id}
