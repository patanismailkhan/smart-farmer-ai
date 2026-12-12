"""Member 1 Voice API routes: audio upload -> STT -> Agent -> TTS audio response."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Literal, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from agent.main_agent import get_agent
from config.settings import get_settings
from shared.api_models import VoiceQueryAPIResponse
from shared.exceptions import LLMConfigurationError, VoiceProcessingError
from voice.text_to_speech import synthesize_speech_async

router = APIRouter(prefix="/api/voice", tags=["Voice"])


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1)
    language: Optional[Literal["te", "en"]] = None


@router.post("/query", response_model=VoiceQueryAPIResponse)
async def voice_query(
    audio: UploadFile = File(..., description="Recorded farmer voice audio (.wav, .webm, .mp3, .ogg)"),
    session_id: str = Form(default="default"),
    language_hint: Optional[Literal["te", "en"]] = Form(default=None),
    farmer_location: Optional[str] = Form(default=None),
    include_audio: bool = Form(default=True),
) -> VoiceQueryAPIResponse:
    """Accept voice audio, transcribe it, run AI agent + tools, and return simultaneous text + audio."""
    settings = get_settings()
    settings.ensure_directories()

    suffix = Path(audio.filename or "voice.webm").suffix or ".webm"
    temp_path = settings.audio_cache_dir / f"upload_{uuid.uuid4().hex[:10]}{suffix}"

    try:
        content = await audio.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
        temp_path.write_bytes(content)

        agent = get_agent()
        result = await agent.process_voice_file_async(
            audio_path=temp_path,
            session_id=session_id,
            language_hint=language_hint or None,
            farmer_location=farmer_location or None,
            include_audio=include_audio,
        )
        return VoiceQueryAPIResponse(ok=True, data=result)
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except VoiceProcessingError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Voice processing error: {exc}") from exc
    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


@router.get("/audio/{filename}")
async def get_generated_audio(filename: str):
    """Serve synthesized TTS audio files safely from the audio cache directory."""
    safe_name = Path(filename).name
    if safe_name != filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid audio filename.")

    settings = get_settings()
    target = (settings.audio_cache_dir / safe_name).resolve()
    cache_root = settings.audio_cache_dir.resolve()
    if not str(target).startswith(str(cache_root)) or not target.exists():
        raise HTTPException(status_code=404, detail="Audio file not found.")

    media_type = "audio/mpeg" if target.suffix.lower() == ".mp3" else "audio/wav"
    return FileResponse(path=str(target), media_type=media_type, filename=safe_name)


@router.post("/tts")
async def synthesize_text_to_speech(payload: TTSRequest) -> dict:
    """Synthesize speech audio for any card or UI response and return its audio URL."""
    tts = await synthesize_speech_async(payload.text, language=payload.language)
    if not tts.success or not tts.audio_path:
        return {"ok": False, "error": tts.error or "TTS unavailable", "audio_url": None}
    fname = Path(tts.audio_path).name
    return {"ok": True, "audio_url": f"/api/voice/audio/{fname}", "voice": tts.voice}
