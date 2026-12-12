"""Member 1 Voice Processing Layer: recording, STT, language detection, and TTS."""

from voice.audio_utils import play_audio_file, read_wav, save_wav
from voice.language_detection import LanguageDetectionResult, detect_language
from voice.recording import list_input_devices, record_audio, record_until_silence
from voice.speech_to_text import TranscriptionResult, transcribe_audio
from voice.text_to_speech import TTSResult, synthesize_speech, synthesize_speech_async

__all__ = [
    "record_audio",
    "record_until_silence",
    "list_input_devices",
    "transcribe_audio",
    "TranscriptionResult",
    "detect_language",
    "LanguageDetectionResult",
    "synthesize_speech",
    "synthesize_speech_async",
    "TTSResult",
    "play_audio_file",
    "save_wav",
    "read_wav",
]
