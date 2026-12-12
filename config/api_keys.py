"""API key accessors, Ollama detection, and masked diagnostics (never logs raw secrets)."""

from __future__ import annotations

import requests

from config.settings import get_settings


def has_gemini_key() -> bool:
    return bool(get_settings().gemini_api_key.strip())


def has_groq_key() -> bool:
    return bool(get_settings().groq_api_key.strip())


def has_openai_key() -> bool:
    return bool(get_settings().openai_api_key.strip())


def detect_ollama_model() -> str:
    """Check if a local Ollama server is running and return the selected/first model name."""
    settings = get_settings()
    base = settings.ollama_base_url.strip().rstrip("/")
    if not base:
        return ""
    try:
        resp = requests.get(f"{base}/api/tags", timeout=0.6)
        if resp.status_code == 200:
            models = [m.get("name", "") for m in (resp.json().get("models") or []) if m.get("name")]
            if not models:
                return ""
            if settings.ollama_model and settings.ollama_model in models:
                return settings.ollama_model
            return models[0]
    except Exception:
        pass
    return ""


def get_active_llm_provider() -> str:
    """Resolve the active real LLM provider based on config and available credentials."""
    settings = get_settings()
    pref = settings.llm_provider

    if pref == "offline_tool_router":
        return "offline_tool_router"
    if pref == "gemini" and has_gemini_key():
        return "gemini"
    if pref == "groq" and has_groq_key():
        return "groq"
    if pref == "openai" and has_openai_key():
        return "openai"
    if pref == "ollama" and detect_ollama_model():
        return "ollama"

    if pref == "auto":
        if has_groq_key():
            return "groq"
        if has_gemini_key():
            return "gemini"
        if has_openai_key():
            return "openai"
        if detect_ollama_model():
            return "ollama"

    return "unconfigured"


def masked_key_status() -> dict[str, str]:
    """Safe status summary for health checks and startup banners."""
    settings = get_settings()

    def _mask(k: str) -> str:
        k = k.strip()
        if not k:
            return "not_set"
        if len(k) <= 8:
            return "set (****)"
        return f"set ({k[:4]}...{k[-4:]})"

    return {
        "gemini_api_key": _mask(settings.gemini_api_key),
        "groq_api_key": _mask(settings.groq_api_key),
        "openai_api_key": _mask(settings.openai_api_key),
        "active_llm_provider": get_active_llm_provider(),
    }
