"""
High-Speed, Strictly Telugu / English / Tanglish Speech-to-Text Engine (Member 1).

Guarantees:
  - ONLY Telugu (తెలుగు script), English, or Tanglish are accepted.
  - Never passes unconstrained 99-language Whisper auto-detection (which misdetects
    Telugu as Kannada, Hindi, or Tamil).
  - Normalizes audio amplitude & strips DC offset before transcription.
"""

from __future__ import annotations

import base64
import logging
import re
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import requests

from config.settings import get_settings
from shared.exceptions import SpeechToTextError
from voice.audio_utils import read_wav, save_wav

logger = logging.getLogger(__name__)

_WHISPER_MODEL_CACHE: dict[tuple[str, str, str], object] = {}
_WHISPER_LOAD_LOCK = threading.Lock()

# Disallowed Indic/foreign script ranges (Devanagari, Bengali, Gurmukhi, Gujarati,
# Oriya, Tamil, Kannada, Malayalam, Sinhala, Arabic, CJK, Cyrillic)
_DISALLOWED_SCRIPT_RE = re.compile(
    r"[\u0900-\u0BFF\u0C80-\u0DFF\u0600-\u06FF\u0400-\u04FF\u4E00-\u9FFF]"
)

COMMON_ENGLISH_WORDS = {
    "what", "which", "where", "when", "who", "why", "how", "is", "are", "was",
    "were", "will", "would", "can", "could", "should", "do", "does", "did",
    "the", "a", "an", "for", "from", "to", "in", "on", "at", "of", "and", "or",
    "my", "me", "i", "you", "your", "this", "that", "these", "those", "today",
    "tomorrow", "yesterday", "tell", "explain", "give", "show", "check",
    "calculate", "compare", "please", "help", "about", "with", "without",
    "price", "mandi", "profit", "maximum", "weather", "rain", "forecast",
    "scheme", "schemes", "eligible", "eligibility", "soil", "moisture",
    "motor", "water", "irrigate", "irrigation", "tomato", "paddy", "chilli",
    "cotton", "onion", "crop", "crops", "plant", "plants", "leaves", "leaf",
    "curl", "curling", "treat", "treatment", "fertilizer", "farming", "farmer",
    "hello", "hi", "hey", "best", "good", "bad", "need", "want", "know",
    "many", "much", "time", "day", "days", "week", "year", "name", "make",
    "use", "used", "using", "work", "works", "like", "than", "then", "also",
}

TANGLISH_CUES = {
    "eroju", "eeroju", "repu", "dhara", "entha", "cheyyi", "cheyandi",
    "pettala", "pettandi", "aapeyyi", "aapandi", "polam", "neeru", "neellu",
    "varsham", "padutunda", "cheppu", "cheppandi", "choodu", "undi", "ledu",
    "kavali", "naa", "ekkada", "ela", "manchi", "labham", "pathakam",
}


@dataclass
class TranscriptionResult:
    text: str
    language: str
    language_probability: float
    duration_seconds: float
    backend: str = "google_sr"


def contains_disallowed_script(text: str) -> bool:
    """Return True if text contains Hindi/Kannada/Tamil/Malayalam/other non-EN/TE scripts."""
    return bool(_DISALLOWED_SCRIPT_RE.search(text or ""))


def _normalize_to_wav16k(audio_path: Path) -> tuple[Path, float, bool]:
    """
    Decode any audio format (wav, mp3, webm, ogg, m4a), remove DC offset,
    normalize volume so quiet speech is clear, and return (wav_path, duration_s, is_temp).
    """
    settings = get_settings()
    settings.ensure_directories()

    arr: np.ndarray
    sr: int
    if audio_path.suffix.lower() == ".wav":
        sr, arr = read_wav(audio_path)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if sr != 16000 and arr.size > 0:
            new_len = max(1, int(round(len(arr) * (16000 / sr))))
            arr = np.interp(
                np.linspace(0, len(arr) - 1, new_len),
                np.arange(len(arr)),
                arr,
            ).astype(np.float32)
            sr = 16000
    else:
        import av  # type: ignore

        frames: list[np.ndarray] = []
        with av.open(str(audio_path)) as container:
            stream = next((s for s in container.streams if s.type == "audio"), None)
            if stream is None:
                raise SpeechToTextError(f"No audio stream found in {audio_path}")
            resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
            for frame in container.decode(stream):
                for resampled in resampler.resample(frame):
                    frames.append(resampled.to_ndarray().reshape(-1))
        sr = 16000
        arr = np.concatenate(frames).astype(np.float32) if frames else np.zeros(0, dtype=np.float32)

    if arr.size == 0:
        raise SpeechToTextError("Audio recording is empty.")

    arr = arr - float(np.mean(arr))
    peak = float(np.max(np.abs(arr)))
    if peak > 0.003:
        arr = (arr / peak) * 0.90

    duration_s = round(len(arr) / float(sr), 2)
    temp_wav = settings.audio_cache_dir / f"norm_{uuid.uuid4().hex[:10]}.wav"
    save_wav(arr, sr, temp_wav)
    return temp_wav, duration_s, True


TANGLISH_WHISPER_PROMPT = (
    "Indian Telugu-English (Tanglish) speech: motor on cheyyi, motor off cheyyi, "
    "naa polam lo water pettala, neeru pettala, soil moisture entha undi, "
    "tomato price entha, Guntur lo, Vijayawada lo, repu varsham padutunda, "
    "PM KISAN scheme eligibility cheppu, Rythu Bharosa gurinchi cheppandi, "
    "ee roju mandi dhara entha, labham ekkuva ekkada vastundi."
)


def _transcribe_groq_english(wav_path: Path, duration_s: float) -> TranscriptionResult:
    """Use Groq whisper-large-v3-turbo locked to English/Tanglish vocabulary."""
    settings = get_settings()
    with open(wav_path, "rb") as f:
        resp = requests.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {settings.groq_api_key.strip()}"},
            files={"file": (wav_path.name, f, "audio/wav")},
            data={
                "model": "whisper-large-v3-turbo",
                "language": "en",
                "prompt": TANGLISH_WHISPER_PROMPT,
                "response_format": "verbose_json",
            },
            timeout=10.0,
        )
    resp.raise_for_status()
    text = str(resp.json().get("text") or "").strip()
    if contains_disallowed_script(text):
        text = ""
    return TranscriptionResult(
        text=text,
        language="en",
        language_probability=0.95,
        duration_seconds=duration_s,
        backend="groq_whisper_en",
    )


def _transcribe_gemini_audio(
    wav_path: Path, duration_s: float, language: Optional[str]
) -> TranscriptionResult:
    """Transcribe speech using Gemini Flash with strict Telugu/English/Tanglish constraint."""
    from agent.llm_client import (
        build_gemini_thinking_config,
        discover_gemini_models,
        is_model_in_cooldown,
        is_provider_in_cooldown,
        mark_model_cooldown,
        mark_provider_cooldown,
    )

    if is_provider_in_cooldown("gemini"):
        raise SpeechToTextError("Gemini temporarily in cooldown.")

    settings = get_settings()
    api_key = settings.gemini_api_key.strip()
    b64_audio = base64.b64encode(wav_path.read_bytes()).decode("ascii")
    lang_hint = (
        "The speaker is speaking Telugu. Output Telugu script (తెలుగు)."
        if language == "te"
        else (
            "The speaker is speaking English. Output clean English."
            if language == "en"
            else "The speaker is speaking Telugu, English, or Tanglish (Telugu + English)."
        )
    )
    prompt = (
        f"Transcribe the spoken audio verbatim. {lang_hint} "
        "CRITICAL RULE: ONLY Telugu script (తెలుగు), English, or Tanglish (Telugu in English letters) "
        "are permitted. NEVER output Hindi, Devanagari, Kannada, Tamil, Malayalam, or any other language. "
        "Return ONLY the exact transcript text."
    )

    models = [
        m for m in discover_gemini_models(api_key, preferred_model=settings.gemini_model)
        if "gemma" not in m.lower() and not is_model_in_cooldown(m)
    ]
    if not models:
        mark_provider_cooldown("gemini", 180.0)
        raise SpeechToTextError("No active Gemini models outside cooldown.")

    last_err = None
    for model_name in models[:3]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        gen_cfg: dict[str, object] = {"temperature": 0.0}
        thinking_cfg = build_gemini_thinking_config(model_name)
        if thinking_cfg:
            gen_cfg["thinkingConfig"] = thinking_cfg

        try:
            resp = requests.post(
                url,
                params={"key": api_key},
                json={
                    "contents": [
                        {
                            "role": "user",
                            "parts": [
                                {"text": prompt},
                                {"inlineData": {"mimeType": "audio/wav", "data": b64_audio}},
                            ],
                        }
                    ],
                    "generationConfig": gen_cfg,
                },
                timeout=10.0,
            )
            if resp.status_code >= 400:
                last_err = f"{model_name}: HTTP {resp.status_code}"
                if resp.status_code == 429:
                    mark_model_cooldown(model_name, 300.0)
                elif resp.status_code == 503:
                    mark_model_cooldown(model_name, 60.0)
                continue
            parts = ((resp.json().get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
            text = (
                "".join(str(p.get("text", "")) for p in parts if not p.get("thought"))
                .strip()
                .strip('"')
                .strip("'")
            )
            if text and not contains_disallowed_script(text):
                has_telugu = any(0x0C00 <= ord(ch) <= 0x0C7F for ch in text)
                detected = language or ("te" if has_telugu else "en")
                return TranscriptionResult(
                    text=text,
                    language=detected,
                    language_probability=0.97,
                    duration_seconds=duration_s,
                    backend=f"gemini_audio:{model_name}",
                )
        except Exception as exc:
            last_err = str(exc)

    raise SpeechToTextError(f"Gemini audio STT failed: {last_err}")


def _google_sr_single(wav_path: Path, locale: str) -> tuple[str, float]:
    import speech_recognition as sr

    recognizer = sr.Recognizer()
    with sr.AudioFile(str(wav_path)) as source:
        audio = recognizer.record(source)

    try:
        raw = recognizer.recognize_google(audio, language=locale, show_all=True)
    except sr.UnknownValueError:
        return "", 0.0
    except sr.RequestError as exc:
        raise ConnectionError(f"Google STT unreachable: {exc}") from exc

    if not isinstance(raw, dict):
        return "", 0.0
    alts = raw.get("alternative") or []
    if not alts:
        return "", 0.0
    best = alts[0]
    transcript = str(best.get("transcript") or "").strip()
    if contains_disallowed_script(transcript):
        return "", 0.0
    conf = float(best.get("confidence") or 0.75)
    return transcript, conf


def _pick_best_google_candidate(
    en_res: tuple[str, float],
    te_res: tuple[str, float],
) -> tuple[str, str, float]:
    """Choose between parallel English/Tanglish and Telugu candidates accurately."""
    en_text, en_conf = en_res
    te_text, te_conf = te_res

    if en_text and not te_text:
        return en_text, "en", en_conf
    if te_text and not en_text:
        return te_text, "te", te_conf
    if not en_text and not te_text:
        return "", "en", 0.0

    en_tokens = re.findall(r"[a-zA-Z]+", en_text.lower())
    te_words = te_text.split()
    english_hits = sum(1 for t in en_tokens if t in COMMON_ENGLISH_WORDS)
    tanglish_hits = sum(1 for t in en_tokens if t in TANGLISH_CUES)
    english_ratio = english_hits / max(1, len(en_tokens))

    if tanglish_hits >= 1 and english_hits <= 1:
        return te_text, "te", te_conf
    if english_hits >= 2 and english_ratio >= 0.45 and len(en_tokens) >= len(te_words):
        return en_text, "en", en_conf
    if english_hits >= 1 and len(en_tokens) > len(te_words) + 2:
        return en_text, "en", en_conf
    if te_conf >= 0.70 and english_ratio < 0.45:
        return te_text, "te", te_conf
    if english_ratio >= 0.50:
        return en_text, "en", en_conf
    return te_text, "te", te_conf


def _transcribe_google_sr(
    wav_path: Path, duration_s: float, language: Optional[str]
) -> TranscriptionResult:
    if language == "te":
        text, conf = _google_sr_single(wav_path, "te-IN")
        return TranscriptionResult(
            text=text, language="te", language_probability=conf, duration_seconds=duration_s, backend="google_sr_te"
        )
    if language == "en":
        text, conf = _google_sr_single(wav_path, "en-IN")
        return TranscriptionResult(
            text=text, language="en", language_probability=conf, duration_seconds=duration_s, backend="google_sr_en"
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_en = pool.submit(_google_sr_single, wav_path, "en-IN")
        f_te = pool.submit(_google_sr_single, wav_path, "te-IN")
        en_res = f_en.result()
        te_res = f_te.result()

    text, lang, conf = _pick_best_google_candidate(en_res, te_res)
    return TranscriptionResult(
        text=text,
        language=lang,
        language_probability=round(conf, 3),
        duration_seconds=duration_s,
        backend="google_sr_dual",
    )


def _reconcile_tanglish_views(en_view: str, te_view: str) -> tuple[str, str]:
    """
    Fuse English/Tanglish ASR and Telugu ASR views of the same audio so
    code-switched Tanglish queries (e.g. 'Naa polam lo soil moisture entha undi?')
    preserve both Telugu grammar and English technical terms accurately.
    """
    settings = get_settings()
    api_key = settings.groq_api_key.strip()
    if not api_key:
        text, lang, _ = _pick_best_google_candidate((en_view, 0.85), (te_view, 0.78))
        return text, lang

    prompt = (
        "Reconstruct the exact spoken Telugu, Tanglish, or English sentence from two ASR views of the same audio.\n"
        f"View A (English/Tanglish ASR): {en_view}\n"
        f"View B (Telugu ASR): {te_view}\n"
        "Rules:\n"
        "1. NEVER translate pure English into Telugu.\n"
        "2. Keep English words (like soil moisture, PM-KISAN, motor, price, Guntur) in clean English or clean Telugu — "
        "NEVER mix Telugu and English letters inside the same single word.\n"
        "3. Fix phonetic mishearings (e.g. 'scent/and the' -> 'entha'/'ఎంత', 'Napoleon/Napolano' -> 'నా పొలంలో', 'low' -> 'లో', 'సాల్ మాస్టర్' -> 'soil moisture').\n"
        "4. Output ONLY one line:\n"
        "te: <reconstructed Telugu or Tanglish text>\n"
        "OR\n"
        "en: <reconstructed pure English text>"
    )
    try:
        from agent.llm_client import discover_groq_models

        models = discover_groq_models(api_key, preferred_model="openai/gpt-oss-20b")
        model_id = "openai/gpt-oss-20b" if "openai/gpt-oss-20b" in models else models[0]
        r = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": 150,
                "reasoning_effort": "low",
            },
            timeout=3.5,
        )
        if r.status_code == 200:
            raw = (r.json()["choices"][0]["message"].get("content") or "").strip()
            if ":" in raw and not contains_disallowed_script(raw):
                prefix, _, rest = raw.partition(":")
                code = "te" if prefix.strip().lower().startswith("te") else "en"
                cleaned = rest.strip()
                if cleaned:
                    return cleaned, code
    except Exception as exc:
        logger.debug("Tanglish reconciler fallback (%s)", exc)

    text, lang, _ = _pick_best_google_candidate((en_view, 0.85), (te_view, 0.78))
    return text, lang


def _needs_tanglish_reconciliation(en_text: str, te_text: str, force_tanglish: bool = False) -> bool:
    if not te_text or not en_text:
        return False
    if force_tanglish:
        return True
    en_tokens = re.findall(r"[a-zA-Z]+", en_text.lower())
    if not en_tokens:
        return True
    english_hits = sum(1 for t in en_tokens if t in COMMON_ENGLISH_WORDS)
    tanglish_hits = sum(1 for t in en_tokens if t in TANGLISH_CUES)
    english_ratio = english_hits / len(en_tokens)
    if tanglish_hits >= 1:
        return True
    return english_ratio < 0.72


def _transcribe_parallel_groq_en_google_te(
    wav_path: Path, duration_s: float, force_tanglish: bool = False
) -> TranscriptionResult:
    """Fast parallel EN/Tanglish (Groq Turbo) + TE (Google te-IN) with dual-view Tanglish fusion."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_en = pool.submit(_transcribe_groq_english, wav_path, duration_s)
        f_te = pool.submit(_google_sr_single, wav_path, "te-IN")
        en_res_obj = f_en.result()
        te_res = f_te.result()

    en_text = en_res_obj.text
    te_text, te_conf = te_res

    if _needs_tanglish_reconciliation(en_text, te_text, force_tanglish=force_tanglish):
        fused_text, fused_lang = _reconcile_tanglish_views(en_text, te_text)
        return TranscriptionResult(
            text=fused_text,
            language=fused_lang,
            language_probability=round(max(0.85, te_conf), 3),
            duration_seconds=duration_s,
            backend="tanglish_dual_fusion",
        )

    text, lang, conf = _pick_best_google_candidate(
        (en_text, en_res_obj.language_probability),
        te_res,
    )
    return TranscriptionResult(
        text=text,
        language=lang,
        language_probability=round(conf, 3),
        duration_seconds=duration_s,
        backend="groq_en+google_te",
    )


def _get_whisper_model():
    settings = get_settings()
    key = (
        settings.whisper_model_size,
        settings.whisper_device,
        settings.whisper_compute_type,
    )
    if key in _WHISPER_MODEL_CACHE:
        return _WHISPER_MODEL_CACHE[key]

    with _WHISPER_LOAD_LOCK:
        if key not in _WHISPER_MODEL_CACHE:
            from faster_whisper import WhisperModel

            logger.info("Loading offline faster-whisper '%s'...", key[0])
            try:
                _WHISPER_MODEL_CACHE[key] = WhisperModel(
                    key[0],
                    device=key[1],
                    compute_type=key[2],
                    cpu_threads=4,
                    local_files_only=True,
                )
            except Exception:
                _WHISPER_MODEL_CACHE[key] = WhisperModel(
                    key[0],
                    device=key[1],
                    compute_type=key[2],
                    cpu_threads=4,
                )
    return _WHISPER_MODEL_CACHE[key]


def warmup_stt_model() -> None:
    """Pre-load Whisper only if STT_BACKEND=faster_whisper."""
    if get_settings().stt_backend == "faster_whisper":
        try:
            _get_whisper_model()
        except Exception as exc:
            logger.warning("Whisper warmup skipped: %s", exc)


def _transcribe_faster_whisper(
    wav_path: Path, duration_s: float, language: Optional[str]
) -> TranscriptionResult:
    # Restrict offline fallback to English or Telugu only (never arbitrary languages)
    forced = language if language in ("te", "en") else "en"
    model = _get_whisper_model()
    segments, info = model.transcribe(
        str(wav_path),
        language=forced,
        beam_size=1,
        best_of=1,
        vad_filter=False,
        condition_on_previous_text=False,
    )
    full_text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
    if contains_disallowed_script(full_text):
        full_text = ""
    return TranscriptionResult(
        text=full_text,
        language=forced,
        language_probability=float(getattr(info, "language_probability", 0.0) or 0.0),
        duration_seconds=duration_s,
        backend="faster_whisper_offline",
    )


def transcribe_audio(
    audio_path: Path | str,
    language: Optional[str] = None,
) -> TranscriptionResult:
    """
    Transcribe WAV/MP3/WebM/OGG audio rapidly & accurately ONLY in Telugu, English, or Tanglish.
    """
    path = Path(audio_path)
    if not path.exists():
        raise SpeechToTextError(f"Audio file not found: {path}")
    if path.stat().st_size == 0:
        raise SpeechToTextError(f"Audio file is empty: {path}")

    settings = get_settings()
    if settings.stt_backend == "mock":
        return TranscriptionResult(
            text="What is today's tomato price?",
            language=language or "en",
            language_probability=1.0,
            duration_seconds=1.0,
            backend="mock",
        )

    temp_wav, duration_s, is_temp = _normalize_to_wav16k(path)
    try:
        backend = settings.stt_backend

        if backend == "faster_whisper":
            return _transcribe_faster_whisper(temp_wav, duration_s, language)

        # Explicit Tanglish mode -> Dual-view Tanglish fusion
        if language == "tanglish" and settings.groq_api_key.strip() and backend in ("auto", "groq"):
            try:
                return _transcribe_parallel_groq_en_google_te(temp_wav, duration_s, force_tanglish=True)
            except Exception as exc:
                logger.warning("Tanglish dual-fusion fallback (%s)", exc)

        # Telugu-locked fast path (~0.9-2.5s exact Telugu script)
        if language == "te" and backend in ("auto", "google_sr"):
            try:
                res = _transcribe_google_sr(temp_wav, duration_s, "te")
                if res.text:
                    return res
            except Exception as exc:
                logger.warning("Google te-IN STT fallback (%s)", exc)

        # English-locked fast path (~0.8-2.0s)
        if language == "en" and settings.groq_api_key.strip() and backend in ("auto", "groq"):
            try:
                res = _transcribe_groq_english(temp_wav, duration_s)
                if res.text:
                    return res
            except Exception as exc:
                logger.warning("Groq EN STT fallback (%s)", exc)

        # Auto-detect (Telugu / English / Tanglish): Fast Parallel Groq-EN + Google-TE first (preserves Gemini quota),
        # then Gemini Audio, then Dual Google SR
        if backend == "auto" and language is None and settings.groq_api_key.strip():
            try:
                return _transcribe_parallel_groq_en_google_te(temp_wav, duration_s)
            except Exception as exc:
                logger.warning("Parallel Groq+Google STT fallback (%s)", exc)

        from agent.llm_client import is_provider_in_cooldown

        if backend in ("auto", "gemini") and settings.gemini_api_key.strip() and (
            backend == "gemini" or not is_provider_in_cooldown("gemini")
        ):
            try:
                return _transcribe_gemini_audio(temp_wav, duration_s, language)
            except Exception as exc:
                logger.warning("Gemini audio STT failed (%s); falling back.", exc)
                if backend == "gemini":
                    raise SpeechToTextError(f"Gemini audio STT failed: {exc}") from exc

        if backend in ("google_sr", "auto", "groq"):
            try:
                return _transcribe_google_sr(temp_wav, duration_s, language)
            except ConnectionError as exc:
                logger.warning("%s; falling back to offline faster-whisper.", exc)
                return _transcribe_faster_whisper(temp_wav, duration_s, language)

        return _transcribe_faster_whisper(temp_wav, duration_s, language)
    except SpeechToTextError:
        raise
    except Exception as exc:
        raise SpeechToTextError(f"Speech-to-text transcription failed: {exc}") from exc
    finally:
        if is_temp and temp_wav.exists():
            try:
                temp_wav.unlink()
            except OSError:
                pass
