"""Centralized runtime settings loaded from environment variables and .env."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv_file(env_path: Path) -> None:
    """Lightweight .env loader so settings work even without python-dotenv."""
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(dotenv_path=env_path, override=False)
        return
    except ImportError:
        pass

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _env_bool(key: str, default: bool) -> bool:
    val = os.getenv(key)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(key: str, default: int) -> int:
    val = os.getenv(key)
    if val is None or not val.strip():
        return default
    return int(val.strip())


def _env_float(key: str, default: float) -> float:
    val = os.getenv(key)
    if val is None or not val.strip():
        return default
    return float(val.strip())


@dataclass
class Settings:
    """Application settings shared across voice, agent, tools, and API layers."""

    base_dir: Path = field(default_factory=lambda: BASE_DIR)

    # LLM
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "auto").lower())
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3-flash-preview"))
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    groq_model: str = field(default_factory=lambda: os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b"))
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    ollama_base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"))
    ollama_model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", ""))

    # Voice STT / TTS
    stt_backend: str = field(default_factory=lambda: os.getenv("STT_BACKEND", "auto").lower())
    whisper_model_size: str = field(default_factory=lambda: os.getenv("WHISPER_MODEL_SIZE", "small"))
    whisper_device: str = field(default_factory=lambda: os.getenv("WHISPER_DEVICE", "cpu"))
    whisper_compute_type: str = field(default_factory=lambda: os.getenv("WHISPER_COMPUTE_TYPE", "int8"))

    tts_backend: str = field(default_factory=lambda: os.getenv("TTS_BACKEND", "edge_tts").lower())
    tts_voice_te: str = field(default_factory=lambda: os.getenv("TTS_VOICE_TE", "te-IN-ShrutiNeural"))
    tts_voice_en: str = field(default_factory=lambda: os.getenv("TTS_VOICE_EN", "en-IN-NeerjaNeural"))

    # Audio recording & cache
    audio_sample_rate: int = field(default_factory=lambda: _env_int("AUDIO_SAMPLE_RATE", 16000))
    audio_channels: int = field(default_factory=lambda: _env_int("AUDIO_CHANNELS", 1))
    audio_cache_dir: Path = field(
        default_factory=lambda: BASE_DIR / os.getenv("AUDIO_CACHE_DIR", "audio_cache")
    )

    # Integration & defaults
    allow_demo_fallback: bool = field(default_factory=lambda: _env_bool("ALLOW_DEMO_FALLBACK", True))
    default_farmer_location: str = field(
        default_factory=lambda: os.getenv("DEFAULT_FARMER_LOCATION", "Guntur")
    )

    # API Server
    api_host: str = field(
        default_factory=lambda: os.getenv("API_HOST", "0.0.0.0" if os.getenv("PORT") else "127.0.0.1")
    )
    api_port: int = field(default_factory=lambda: _env_int("PORT", _env_int("API_PORT", 8000)))

    def ensure_directories(self) -> None:
        self.audio_cache_dir.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    """Return fresh Settings instance after loading .env if present."""
    _load_dotenv_file(BASE_DIR / ".env")
    settings = Settings()
    settings.ensure_directories()
    return settings


def save_env_key(key: str, value: str) -> Path:
    """Persist an API key or config setting to .env and update os.environ immediately."""
    env_path = BASE_DIR / ".env"
    clean_val = value.strip()
    os.environ[key] = clean_val

    lines: list[str] = []
    if env_path.exists():
        lines = env_path.read_text(encoding="utf-8").splitlines()

    updated = False
    new_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith(f"{key}=") or stripped.startswith(f"{key} ="):
            new_lines.append(f"{key}={clean_val}")
            updated = True
        else:
            new_lines.append(line)
    if not updated:
        new_lines.append(f"{key}={clean_val}")

    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    return env_path
