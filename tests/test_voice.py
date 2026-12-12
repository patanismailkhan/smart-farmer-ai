"""Unit tests for Member 1 Voice Processing Layer."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from voice.audio_utils import compute_rms_level, read_wav, save_wav, trim_silence
from voice.language_detection import detect_language
from voice.speech_to_text import (
    _needs_tanglish_reconciliation,
    _normalize_to_wav16k,
    _pick_best_google_candidate,
    contains_disallowed_script,
)
from voice.text_to_speech import clean_text_for_speech


def test_detect_language_english():
    res = detect_language("What is today's tomato price in Guntur?")
    assert res.code == "en"
    assert res.label == "English"
    assert res.is_tanglish is False


def test_detect_language_telugu_unicode():
    res = detect_language("ఈరోజు టమాటా ధర ఎంత?")
    assert res.code == "te"
    assert res.label == "Telugu"
    assert res.script == "telugu"


def test_detect_language_tanglish():
    res = detect_language("Motor on cheyyi")
    assert res.code == "te"
    assert res.is_tanglish is True

    res2 = detect_language("Na polam lo water pettala?")
    assert res2.code == "te"
    assert res2.is_tanglish is True


def test_detect_language_explicit_hint():
    res = detect_language("Tomato price", language_hint="te")
    assert res.code == "te"


def test_clean_text_for_speech():
    raw = "**Best Mandi**: Vijayawada — Profit ₹12,466 `net` #farming https://pmkisan.gov.in"
    cleaned = clean_text_for_speech(raw)
    assert "**" not in cleaned
    assert "`" not in cleaned
    assert "rupees" in cleaned
    assert "https://" not in cleaned

    # Ensure long multi-sentence explanations (e.g. > 900 chars) are NOT cut off at 550 chars
    long_reply = "Sentence one gives market advice. " * 30
    full_cleaned = clean_text_for_speech(long_reply)
    assert len(full_cleaned) > 900


def test_audio_wav_roundtrip_and_trim(tmp_path: Path):
    sr = 16000
    silence = np.zeros(sr, dtype=np.float32)
    tone = 0.25 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr).astype(np.float32)
    combined = np.concatenate([silence, tone, silence])

    wav_file = tmp_path / "test.wav"
    trimmed = trim_silence(combined, threshold=0.02, sample_rate=sr, pad_seconds=0.05)
    assert len(trimmed) < len(combined)

    save_wav(trimmed, sr, wav_file)
    read_sr, loaded = read_wav(wav_file)
    assert read_sr == sr
    assert compute_rms_level(loaded) > 0.05


def test_google_candidate_language_selection():
    text, lang, _ = _pick_best_google_candidate(
        ("which Mandi gives maximum profit for 500 kg tomato from Guntur", 0.90),
        ("విచ్ మండి గివ్స్ మాక్సిమం", 0.78),
    )
    assert lang == "en"
    assert "maximum profit" in text

    text2, lang2, _ = _pick_best_google_candidate(
        ("eroju tomato dharayn", 0.60),
        ("ఈరోజు టమాటా ధర ఎంత", 0.79),
    )
    assert lang2 == "te"
    assert "ఈరోజు టమాటా ధర ఎంత" in text2


def test_normalize_to_wav16k_boosts_quiet_audio(tmp_path: Path):
    sr = 44100
    quiet_tone = 0.02 * np.sin(2 * np.pi * 440 * np.arange(sr // 2) / sr).astype(np.float32)
    src = tmp_path / "quiet.wav"
    save_wav(quiet_tone, sr, src)

    norm_path, duration, is_temp = _normalize_to_wav16k(src)
    try:
        out_sr, out_samples = read_wav(norm_path)
        assert out_sr == 16000
        assert duration > 0.4
        assert float(np.max(np.abs(out_samples))) > 0.7
    finally:
        if is_temp and norm_path.exists():
            norm_path.unlink()


def test_strict_telugu_english_script_filter():
    assert contains_disallowed_script("ఈరోజు టమాటా ధర ఎంత?") is False
    assert contains_disallowed_script("Motor on cheyyi") is False
    assert contains_disallowed_script("Today's tomato price is ₹2680") is False
    assert contains_disallowed_script("आज टमाटर का भाव क्या है") is True  # Hindi Devanagari blocked
    assert contains_disallowed_script("ಇಂದಿನ ಟೊಮೆಟೊ ಬೆಲೆ ಎಷ್ಟು") is True  # Kannada blocked
    assert contains_disallowed_script("இன்று தக்காளி விலை என்ன") is True  # Tamil blocked


def test_tanglish_reconciliation_trigger():
    # Pure English should skip reconciliation for 0ms overhead
    assert (
        _needs_tanglish_reconciliation(
            "Why do tomato leaves curl and how to treat it?",
            "",
        )
        is False
    )
    assert (
        _needs_tanglish_reconciliation(
            "Why do tomato leaves curl and how to treat it?",
            "వై డు టొమాటో లీవ్స్ కర్ల్",
        )
        is False
    )
    # Mixed Tanglish phrases MUST trigger dual-view reconciliation
    assert (
        _needs_tanglish_reconciliation(
            "Motor on cheyyi",
            "మోటో ఆన్ చెయ్",
        )
        is True
    )
    assert (
        _needs_tanglish_reconciliation(
            "Tomato price scent Guntur low",
            "టొమాటో ప్రైస్ ఇన్ గుంటూరులో",
        )
        is True
    )


def test_tts_symbol_sanitization_and_important_units():
    sample_en = (
        "- **PM-KISAN**: ₹1,800-₹2,200/qtl & 85% moisture · Temp 28°C–32°C (Guntur) — -5°C alert! ⚠️"
    )
    out_en = clean_text_for_speech(sample_en, language="en")
    for bad in ("-", "–", "—", "•", "·", "**", "#", "/", "⚠️"):
        assert bad not in out_en
    assert "rupees 1,800 to rupees 2,200 per quintal" in out_en
    assert "85 percent" in out_en
    assert "28 degrees Celsius to 32 degrees Celsius" in out_en
    assert "minus 5 degrees Celsius" in out_en
    assert "PM KISAN" in out_en

    sample_te = "- రైతు భరోసా: ₹6,000/yr · తేమ 42% — ఉష్ణోగ్రత 30°C ✅"
    out_te = clean_text_for_speech(sample_te, language="te")
    for bad in ("-", "—", "·", "✅"):
        assert bad not in out_te
    assert "రూపాయలు 6,000" in out_te
    assert "42 శాతం" in out_te
    assert "30 డిగ్రీల సెల్సియస్" in out_te
