"""Text-to-Speech (TTS) synthesis for Telugu and English using edge-tts with safe fallbacks."""

from __future__ import annotations

import asyncio
import logging
import re
import socket
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from config.constants import DEFAULT_TTS_VOICES
from config.settings import get_settings
from shared.exceptions import TextToSpeechError
from voice.audio_utils import generate_audio_filename

logger = logging.getLogger(__name__)


@dataclass
class TTSResult:
    audio_path: Optional[Path]
    voice: str
    language: str
    backend: str
    success: bool
    error: Optional[str] = None


def clean_text_for_speech(text: str, max_chars: int = 4000, language: str = "en") -> str:
    """
    Prepare text for natural TTS playback in English or Telugu:
    - Strip Markdown, URLs, emojis, dashes/hyphens, brackets, and noisy symbols so TTS never reads them aloud.
    - Convert meaningful symbols (₹, %, °C/°F, unit slashes like /qtl, ranges, negative signs) into spoken words.
    """
    is_te = (language or "en").lower().startswith("te")
    rupee_word = "రూపాయలు" if is_te else "rupees"
    to_word = "నుండి" if is_te else "to"
    minus_word = "మైనస్" if is_te else "minus"
    pct_word = "శాతం" if is_te else "percent"
    deg_c_word = "డిగ్రీల సెల్సియస్" if is_te else "degrees Celsius"
    deg_f_word = "డిగ్రీల ఫారెన్‌హీట్" if is_te else "degrees Fahrenheit"
    deg_word = "డిగ్రీలు" if is_te else "degrees"
    or_word = "లేదా" if is_te else "or"
    and_word = "మరియు" if is_te else "and"

    cleaned = text or ""
    cleaned = re.sub(r"```[\s\S]*?```", " ", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", cleaned)

    # Remove decorative emojis & pictographs silently
    cleaned = re.sub(r"[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F\u200D↗→←↓↑]+", " ", cleaned)

    # Normalize Unicode dash variants to ASCII hyphen first so downstream rules match uniformly
    cleaned = re.sub(r"[\u00AD\u2010-\u2015\u2212]", "-", cleaned)

    # Normalize dates like 10-12-2026 or 2026-12-10 before dash/range rules
    cleaned = re.sub(r"\b(\d{1,4})[-/](\d{1,2})[-/](\d{1,4})\b", r"\1 \2 \3", cleaned)

    # Convert currency/numeric/temperature ranges cleanly BEFORE currency expansion (e.g. ₹1800-₹2200)
    cleaned = re.sub(
        r"(\d+(?:\.\d+)?\s*°\s*[CF]?)\s*-+\s*(\d+(?:\.\d+)?\s*°\s*[CF]?)",
        rf"\1 {to_word} \2",
        cleaned,
    )
    cleaned = re.sub(
        r"(?<![\w-])((?:₹|Rs\.?|INR)\s*)?(\d+(?:[.,]\d+)*)\s*-+\s*((?:₹|Rs\.?|INR)\s*)?(\d+(?:[.,]\d+)*)(?![\w-])",
        lambda m: f"{m.group(1) or ''}{m.group(2)} {to_word} {m.group(3) or ''}{m.group(4)}",
        cleaned,
    )

    # Speak common agricultural units cleanly before removing slashes
    unit_map = {
        r"/\s*(?:qtl|quintal)\b": f" {'క్వింటాల్‌కు' if is_te else 'per quintal'}",
        r"/\s*kg\b": f" {'కిలోకు' if is_te else 'per kg'}",
        r"/\s*acres?\b": f" {'ఎకరాకు' if is_te else 'per acre'}",
        r"/\s*(?:yr|year)\b": f" {'సంవత్సరానికి' if is_te else 'per year'}",
        r"/\s*km\b": f" {'కిలోమీటరుకు' if is_te else 'per km'}",
        r"/\s*(?:hr|h)\b": f" {'గంటకు' if is_te else 'per hour'}",
    }
    for pat, repl in unit_map.items():
        cleaned = re.sub(pat, repl, cleaned, flags=re.IGNORECASE)

    # Convert word pairs like ON/OFF cleanly
    cleaned = re.sub(
        r"([A-Za-z\u0C00-\u0C7F]{2,})\s*/\s*([A-Za-z\u0C00-\u0C7F]{2,})",
        rf"\1 {or_word} \2",
        cleaned,
    )

    # Speak rupee amounts and currency markers naturally
    cleaned = re.sub(r"(?:₹|Rs\.?|INR)\s*(?=\d)", f" {rupee_word} ", cleaned)
    cleaned = cleaned.replace("₹", f" {rupee_word} ")

    # Preserve genuine negative numbers (-5°C) before removing dashes
    cleaned = re.sub(r"(^|[\s(:=,])-(\d+(?:\.\d+)?)", rf"\1{minus_word} \2", cleaned)

    # Speak percentages and temperature degrees cleanly
    cleaned = re.sub(r"(\d+(?:\.\d+)?)\s*°\s*C\b", rf"\1 {deg_c_word}", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"(\d+(?:\.\d+)?)\s*°\s*F\b", rf"\1 {deg_f_word}", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"(\d+(?:\.\d+)?)\s*°", rf"\1 {deg_word}", cleaned)
    cleaned = re.sub(r"(\d+(?:\.\d+)?)\s*%", rf"\1 {pct_word}", cleaned)
    cleaned = cleaned.replace("%", " ")
    cleaned = re.sub(r"\s*&\s*", f" {and_word} ", cleaned)

    # Remove bullet dashes, standalone/separator dashes, and compound hyphens so TTS never reads "dash"
    cleaned = re.sub(r"(?:^|\s)-+(?:\s|$)", ", ", cleaned)
    cleaned = re.sub(r"-+", " ", cleaned)

    # Replace brackets/parentheses with gentle pauses and drop noisy formatting characters
    cleaned = re.sub(r"[()\[\]{}]+", ", ", cleaned)
    cleaned = re.sub(r"[#*_`~>|/•·▪▸●◦─=^\\@+\"\u201C\u201D<>]+", " ", cleaned)

    # Clean repeated punctuation & whitespace while preserving numeric thousands separators (1,800)
    cleaned = re.sub(r"(?:,\s*){2,}", ", ", cleaned)
    cleaned = re.sub(r"\s+([:.,!?])", r"\1", cleaned)
    cleaned = re.sub(r"\s*,\s*\.", ".", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,;:-")
    if max_chars > 0 and len(cleaned) > max_chars:
        snippet = cleaned[:max_chars]
        last_stop = max(snippet.rfind(". "), snippet.rfind("? "), snippet.rfind("! "), snippet.rfind("।"))
        if last_stop > max_chars // 2:
            cleaned = snippet[: last_stop + 1].strip()
        else:
            cleaned = snippet.rsplit(" ", 1)[0].strip()
    return cleaned


def resolve_tts_voice(language: str, custom_voice: Optional[str] = None) -> str:
    if custom_voice:
        return custom_voice
    settings = get_settings()
    if language == "te":
        return settings.tts_voice_te or DEFAULT_TTS_VOICES["te"]
    return settings.tts_voice_en or DEFAULT_TTS_VOICES["en"]


async def _synthesize_edge_tts(text: str, voice: str, output_path: Path) -> Path:
    import aiohttp
    import edge_tts

    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Force IPv4 TCP connection to avoid Windows IPv6 happy-eyeballs DNS stalls (~2.6-8s -> ~1.1s)
    connector = aiohttp.TCPConnector(family=socket.AF_INET)
    try:
        try:
            communicate = edge_tts.Communicate(text=text, voice=voice, rate="+8%", connector=connector)
        except TypeError:
            communicate = edge_tts.Communicate(text=text, voice=voice, rate="+8%")
        await asyncio.wait_for(communicate.save(str(output_path)), timeout=25.0)
    finally:
        await connector.close()
    return output_path


def _synthesize_pyttsx3(text: str, output_path: Path) -> Path:
    import pyttsx3  # type: ignore

    engine = pyttsx3.init()
    engine.save_to_file(text, str(output_path))
    engine.runAndWait()
    return output_path


async def synthesize_speech_async(
    text: str,
    language: str = "en",
    output_path: Optional[Path] = None,
    voice: Optional[str] = None,
) -> TTSResult:
    """Async TTS synthesis suitable for FastAPI routes and async pipelines."""
    settings = get_settings()
    spoken_text = clean_text_for_speech(text, language=language)
    selected_voice = resolve_tts_voice(language, voice)

    if not spoken_text:
        return TTSResult(
            audio_path=None,
            voice=selected_voice,
            language=language,
            backend="none",
            success=False,
            error="Empty text provided for speech synthesis.",
        )

    if settings.tts_backend == "silent":
        return TTSResult(
            audio_path=None,
            voice=selected_voice,
            language=language,
            backend="silent",
            success=True,
        )

    if settings.tts_backend == "edge_tts":
        mp3_path = output_path or generate_audio_filename(prefix="tts_reply", ext="mp3")
        try:
            await _synthesize_edge_tts(spoken_text, selected_voice, mp3_path)
            return TTSResult(
                audio_path=mp3_path,
                voice=selected_voice,
                language=language,
                backend="edge_tts",
                success=True,
            )
        except Exception as exc:
            logger.warning("edge-tts failed (%s); attempting offline fallback.", exc)

    # Offline fallback via pyttsx3 if installed
    wav_path = (output_path.with_suffix(".wav") if output_path else generate_audio_filename("tts_reply", "wav"))
    try:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, _synthesize_pyttsx3, spoken_text, wav_path)
        return TTSResult(
            audio_path=wav_path,
            voice="pyttsx3_local",
            language=language,
            backend="pyttsx3",
            success=True,
        )
    except Exception as exc:
        logger.warning("Offline TTS fallback unavailable: %s", exc)
        return TTSResult(
            audio_path=None,
            voice=selected_voice,
            language=language,
            backend="unavailable",
            success=False,
            error=str(exc),
        )


def synthesize_speech(
    text: str,
    language: str = "en",
    output_path: Optional[Path] = None,
    voice: Optional[str] = None,
    raise_on_error: bool = False,
) -> TTSResult:
    """
    Synchronous wrapper around synthesize_speech_async.
    Safe even when invoked inside an active asyncio event loop.
    """
    coro = synthesize_speech_async(
        text=text,
        language=language,
        output_path=output_path,
        voice=voice,
    )
    try:
        asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(asyncio.run, coro).result()
    except RuntimeError:
        result = asyncio.run(coro)

    if raise_on_error and not result.success:
        raise TextToSpeechError(result.error or "Speech synthesis failed.")
    return result
