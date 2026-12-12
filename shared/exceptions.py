"""Typed domain exceptions shared across Voice, Agent, Tools, and API layers."""

from __future__ import annotations


class SmartFarmerError(Exception):
    """Base exception for Smart Farmer AI."""


class VoiceProcessingError(SmartFarmerError):
    """Base exception for audio recording, STT, language detection, and TTS."""


class AudioRecordingError(VoiceProcessingError):
    """Raised when microphone recording fails or no input device is available."""


class SpeechToTextError(VoiceProcessingError):
    """Raised when audio transcription fails."""


class TextToSpeechError(VoiceProcessingError):
    """Raised when speech synthesis fails."""


class ToolExecutionError(SmartFarmerError):
    """Raised when a Member 2 or Member 3 tool encounters a runtime error."""


class ToolNotImplementedError(ToolExecutionError, NotImplementedError):
    """Raised when a teammate tool stub has not yet been implemented."""


class LLMConfigurationError(SmartFarmerError):
    """Raised when no LLM provider key (Gemini/Groq/OpenAI) or local Ollama is configured."""
