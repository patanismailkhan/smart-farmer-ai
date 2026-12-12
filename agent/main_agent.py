"""
Main AI Agent Orchestrator (Member 1) — Coordinates Voice Input -> STT -> Language Detection
-> LLM Agent + Tool Calling -> Simultaneous Text + Voice Output.
"""

from __future__ import annotations

import asyncio
import logging
import time
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from agent.conversation_memory import ConversationMemory
from agent.intent_manager import analyze_intent
from agent.llm_client import LLMClient
from agent.response_manager import build_structured_cards
from config.constants import LANGUAGE_LABELS
from config.settings import get_settings
from shared.schemas import AgentResponse
from voice.audio_utils import play_audio_file
from voice.language_detection import detect_language
from voice.recording import record_audio, record_until_silence
from voice.speech_to_text import transcribe_audio
from voice.text_to_speech import synthesize_speech, synthesize_speech_async

logger = logging.getLogger(__name__)


class SmartFarmerAgent:
    """Central Voice-First AI Conversation Manager."""

    def __init__(self) -> None:
        self.memory = ConversationMemory()
        self.llm = LLMClient()

    def _prepare_session_and_language(
        self,
        text: str,
        session_id: str,
        language_hint: Optional[Literal["te", "en"]] = None,
        stt_language: Optional[str] = None,
        stt_probability: float = 0.0,
        farmer_location: Optional[str] = None,
    ):
        settings = get_settings()
        session = self.memory.get_or_create(
            session_id=session_id,
            default_location=settings.default_farmer_location,
        )

        lang_res = detect_language(
            text=text,
            stt_language=stt_language,
            stt_probability=stt_probability,
            language_hint=language_hint,
        )
        intent_info = analyze_intent(text)

        self.memory.update_context(
            session_id=session_id,
            farmer_location=farmer_location or intent_info.location,
            last_crop=intent_info.crop,
            last_quantity_kg=intent_info.quantity_kg,
            preferred_language=lang_res.code,
        )
        return session, lang_res

    def process_text(
        self,
        text: str,
        session_id: str = "default",
        language_hint: Optional[Literal["te", "en"]] = None,
        farmer_location: Optional[str] = None,
        include_audio: bool = True,
    ) -> AgentResponse:
        """Process a text query synchronously and return simultaneous text + TTS audio."""
        started = time.perf_counter()
        session, lang_res = self._prepare_session_and_language(
            text=text,
            session_id=session_id,
            language_hint=language_hint,
            farmer_location=farmer_location,
        )
        self.memory.append_turn(session_id, "user", text, language=lang_res.code)

        turn_result = self.llm.run_turn(user_text=text, language=lang_res.code, session=session)
        cards = build_structured_cards(turn_result.tool_calls)

        audio_path_str: Optional[str] = None
        audio_url: Optional[str] = None
        tts_voice: Optional[str] = None

        if include_audio:
            tts_res = synthesize_speech(
                text=turn_result.response_text,
                language=lang_res.code,
            )
            tts_voice = tts_res.voice
            if tts_res.success and tts_res.audio_path:
                audio_path_str = str(tts_res.audio_path)
                audio_url = f"/api/voice/audio/{tts_res.audio_path.name}"

        tools_used = [t.tool_name for t in turn_result.tool_calls]
        self.memory.append_turn(
            session_id,
            "assistant",
            turn_result.response_text,
            language=lang_res.code,
            tools_used=tools_used,
        )

        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return AgentResponse(
            session_id=session_id,
            user_text=text,
            detected_language=lang_res.code,
            language_label=LANGUAGE_LABELS[lang_res.code],
            language_confidence=lang_res.confidence,
            intent=turn_result.intent,
            interview_slot=turn_result.interview_slot,
            response_text=turn_result.response_text,
            response_text_telugu=turn_result.response_text_telugu,
            response_text_english=turn_result.response_text_english,
            audio_file_path=audio_path_str,
            audio_url=audio_url,
            tts_voice=tts_voice,
            tool_calls=turn_result.tool_calls,
            structured_cards=cards,
            safety_warnings=turn_result.safety_warnings,
            llm_provider=turn_result.provider,
            latency_ms=latency_ms,
        )

    async def process_text_async(
        self,
        text: str,
        session_id: str = "default",
        language_hint: Optional[Literal["te", "en"]] = None,
        farmer_location: Optional[str] = None,
        include_audio: bool = True,
    ) -> AgentResponse:
        """Async version for FastAPI routes so edge-tts runs directly on the event loop."""
        started = time.perf_counter()
        session, lang_res = self._prepare_session_and_language(
            text=text,
            session_id=session_id,
            language_hint=language_hint,
            farmer_location=farmer_location,
        )
        self.memory.append_turn(session_id, "user", text, language=lang_res.code)

        turn_result = await asyncio.to_thread(
            self.llm.run_turn, user_text=text, language=lang_res.code, session=session
        )
        cards = build_structured_cards(turn_result.tool_calls)

        audio_path_str: Optional[str] = None
        audio_url: Optional[str] = None
        tts_voice: Optional[str] = None

        if include_audio:
            tts_res = await synthesize_speech_async(
                text=turn_result.response_text,
                language=lang_res.code,
            )
            tts_voice = tts_res.voice
            if tts_res.success and tts_res.audio_path:
                audio_path_str = str(tts_res.audio_path)
                audio_url = f"/api/voice/audio/{tts_res.audio_path.name}"

        tools_used = [t.tool_name for t in turn_result.tool_calls]
        self.memory.append_turn(
            session_id,
            "assistant",
            turn_result.response_text,
            language=lang_res.code,
            tools_used=tools_used,
        )

        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return AgentResponse(
            session_id=session_id,
            user_text=text,
            detected_language=lang_res.code,
            language_label=LANGUAGE_LABELS[lang_res.code],
            language_confidence=lang_res.confidence,
            intent=turn_result.intent,
            interview_slot=turn_result.interview_slot,
            response_text=turn_result.response_text,
            response_text_telugu=turn_result.response_text_telugu,
            response_text_english=turn_result.response_text_english,
            audio_file_path=audio_path_str,
            audio_url=audio_url,
            tts_voice=tts_voice,
            tool_calls=turn_result.tool_calls,
            structured_cards=cards,
            safety_warnings=turn_result.safety_warnings,
            llm_provider=turn_result.provider,
            latency_ms=latency_ms,
        )

    def process_voice_file(
        self,
        audio_path: Path | str,
        session_id: str = "default",
        language_hint: Optional[Literal["te", "en"]] = None,
        farmer_location: Optional[str] = None,
        include_audio: bool = True,
    ) -> AgentResponse:
        """Transcribe an audio file, detect Telugu/English, run agent, synthesize voice reply."""
        stt = transcribe_audio(audio_path, language=language_hint)
        if not stt.text:
            return AgentResponse(
                session_id=session_id,
                user_text="",
                detected_language=language_hint or "en",
                language_label=LANGUAGE_LABELS.get(language_hint or "en", "English"),
                intent="no_speech",
                response_text=(
                    "మాట స్పష్టంగా వినిపించలేదు. దయచేసి మళ్లీ మాట్లాడండి."
                    if language_hint == "te"
                    else "I could not hear speech clearly. Please try speaking again."
                ),
                response_text_telugu="మాట స్పష్టంగా వినిపించలేదు. దయచేసి మళ్లీ మాట్లాడండి.",
                response_text_english="I could not hear speech clearly. Please try speaking again.",
            )

        lang_res = detect_language(
            text=stt.text,
            stt_language=stt.language,
            stt_probability=stt.language_probability,
            language_hint=language_hint,
        )
        return self.process_text(
            text=stt.text,
            session_id=session_id,
            language_hint=lang_res.code,
            farmer_location=farmer_location,
            include_audio=include_audio,
        )

    async def process_voice_file_async(
        self,
        audio_path: Path | str,
        session_id: str = "default",
        language_hint: Optional[Literal["te", "en"]] = None,
        farmer_location: Optional[str] = None,
        include_audio: bool = True,
    ) -> AgentResponse:
        """Async voice pipeline for FastAPI upload endpoint."""
        stt = await asyncio.to_thread(transcribe_audio, audio_path, language_hint)
        if not stt.text:
            return AgentResponse(
                session_id=session_id,
                user_text="",
                detected_language=language_hint or "en",
                language_label=LANGUAGE_LABELS.get(language_hint or "en", "English"),
                intent="no_speech",
                response_text=(
                    "మాట స్పష్టంగా వినిపించలేదు. దయచేసి మళ్లీ మాట్లాడండి."
                    if language_hint == "te"
                    else "I could not hear speech clearly. Please try speaking again."
                ),
                response_text_telugu="మాట స్పష్టంగా వినిపించలేదు. దయచేసి మళ్లీ మాట్లాడండి.",
                response_text_english="I could not hear speech clearly. Please try speaking again.",
            )

        lang_res = detect_language(
            text=stt.text,
            stt_language=stt.language,
            stt_probability=stt.language_probability,
            language_hint=language_hint,
        )
        return await self.process_text_async(
            text=stt.text,
            session_id=session_id,
            language_hint=lang_res.code,
            farmer_location=farmer_location,
            include_audio=include_audio,
        )

    def process_microphone(
        self,
        duration_seconds: Optional[float] = None,
        session_id: str = "default",
        language_hint: Optional[Literal["te", "en"]] = None,
        farmer_location: Optional[str] = None,
        play_response: bool = True,
    ) -> AgentResponse:
        """Full end-to-end microphone loop: Record -> STT -> Agent -> Text + Play TTS."""
        if duration_seconds is not None:
            wav_path = record_audio(duration_seconds=duration_seconds)
        else:
            wav_path = record_until_silence()

        response = self.process_voice_file(
            audio_path=wav_path,
            session_id=session_id,
            language_hint=language_hint,
            farmer_location=farmer_location,
            include_audio=True,
        )
        if play_response and response.audio_file_path:
            play_audio_file(Path(response.audio_file_path))
        return response


@lru_cache(maxsize=1)
def get_agent() -> SmartFarmerAgent:
    """Singleton agent instance shared across CLI and FastAPI."""
    return SmartFarmerAgent()
