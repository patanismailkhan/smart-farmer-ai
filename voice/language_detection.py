"""Language detection supporting Telugu script, English, and Romanized Telugu (Tanglish)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, Optional

from config.constants import (
    LANGUAGE_LABELS,
    TANGLISH_KEYWORDS,
    TELUGU_UNICODE_END,
    TELUGU_UNICODE_START,
)


@dataclass
class LanguageDetectionResult:
    code: Literal["te", "en"]
    label: str
    confidence: float
    script: Literal["telugu", "latin", "mixed"]
    is_tanglish: bool = False


def _count_telugu_chars(text: str) -> int:
    return sum(1 for ch in text if TELUGU_UNICODE_START <= ord(ch) <= TELUGU_UNICODE_END)


def _count_latin_chars(text: str) -> int:
    return sum(1 for ch in text if ("a" <= ch.lower() <= "z"))


def detect_language(
    text: str,
    stt_language: Optional[str] = None,
    stt_probability: float = 0.0,
    language_hint: Optional[Literal["te", "en"]] = None,
) -> LanguageDetectionResult:
    """
    Detect whether the farmer's query should be answered in Telugu ('te') or English ('en').
    Handles:
      1. Explicit language_hint from UI/API
      2. Telugu Unicode script (e.g., 'ఈరోజు టమాటా ధర ఎంత?')
      3. Romanized Telugu / Tanglish (e.g., 'Motor on cheyyi', 'Na polam lo water pettala?')
      4. Whisper STT language metadata fallback
    """
    if language_hint in ("te", "en"):
        return LanguageDetectionResult(
            code=language_hint,
            label=LANGUAGE_LABELS[language_hint],
            confidence=1.0,
            script="telugu" if _count_telugu_chars(text) > 0 else "latin",
            is_tanglish=False,
        )

    cleaned = text.strip()
    te_chars = _count_telugu_chars(cleaned)
    en_chars = _count_latin_chars(cleaned)

    if te_chars > 0:
        total = max(1, te_chars + en_chars)
        ratio = te_chars / total
        script: Literal["telugu", "latin", "mixed"] = "mixed" if en_chars > 3 else "telugu"
        return LanguageDetectionResult(
            code="te",
            label="Telugu",
            confidence=round(min(1.0, 0.75 + 0.25 * ratio), 3),
            script=script,
            is_tanglish=False,
        )

    # Check Romanized Telugu (Tanglish) tokens
    tokens = set(re.findall(r"[a-zA-Z]+", cleaned.lower()))
    tanglish_hits = tokens.intersection(TANGLISH_KEYWORDS)

    # Strong Telugu verbs/markers alone (even 1 hit + context) or >=2 Tanglish words
    strong_markers = {
        "cheyyi", "cheyandi", "cheppu", "cheppandi", "pettala", "pettandi",
        "aapeyyi", "aapandi", "padutunda", "polam", "neeru", "neellu",
        "varsham", "dhara", "eeroju", "repu", "entha", "choodu", "pathakam",
    }
    if len(tanglish_hits) >= 2 or len(tokens.intersection(strong_markers)) >= 1:
        conf = min(0.95, 0.70 + 0.08 * len(tanglish_hits))
        return LanguageDetectionResult(
            code="te",
            label="Telugu",
            confidence=round(conf, 3),
            script="latin",
            is_tanglish=True,
        )

    if stt_language and stt_language.lower().startswith("te") and stt_probability >= 0.6:
        return LanguageDetectionResult(
            code="te",
            label="Telugu",
            confidence=round(float(stt_probability), 3),
            script="latin",
            is_tanglish=True,
        )

    return LanguageDetectionResult(
        code="en",
        label="English",
        confidence=round(max(0.75, float(stt_probability or 0.9)), 3),
        script="latin",
        is_tanglish=False,
    )
