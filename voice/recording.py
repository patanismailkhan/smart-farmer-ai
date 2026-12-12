"""Microphone recording utilities with fixed-duration and smart silence detection."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np

from config.settings import get_settings
from shared.exceptions import AudioRecordingError
from voice.audio_utils import compute_rms_level, generate_audio_filename, save_wav, trim_silence

logger = logging.getLogger(__name__)


def list_input_devices() -> list[dict[str, object]]:
    """Return available microphone input devices."""
    try:
        import sounddevice as sd

        devices = sd.query_devices()
        result: list[dict[str, object]] = []
        for idx, dev in enumerate(devices):
            if int(dev.get("max_input_channels", 0)) > 0:
                result.append(
                    {
                        "index": idx,
                        "name": dev.get("name", f"Device {idx}"),
                        "channels": dev.get("max_input_channels"),
                        "default_samplerate": dev.get("default_samplerate"),
                    }
                )
        return result
    except Exception as exc:
        raise AudioRecordingError(f"Unable to query audio input devices: {exc}") from exc


def record_audio(
    duration_seconds: float = 5.0,
    sample_rate: Optional[int] = None,
    output_path: Optional[Path] = None,
) -> Path:
    """Record audio from the default microphone for a fixed number of seconds."""
    if duration_seconds <= 0:
        raise AudioRecordingError("duration_seconds must be positive.")

    settings = get_settings()
    sr = sample_rate or settings.audio_sample_rate
    channels = settings.audio_channels
    target = output_path or generate_audio_filename(prefix="farmer_input", ext="wav")

    try:
        import sounddevice as sd

        logger.info("Recording microphone input for %.1f seconds...", duration_seconds)
        num_frames = int(duration_seconds * sr)
        recording = sd.rec(
            num_frames,
            samplerate=sr,
            channels=channels,
            dtype="float32",
        )
        sd.wait()
        cleaned = trim_silence(recording, sample_rate=sr)
        return save_wav(cleaned, sr, target)
    except Exception as exc:
        raise AudioRecordingError(f"Microphone recording failed: {exc}") from exc


def record_until_silence(
    max_duration: float = 12.0,
    silence_duration: float = 1.6,
    silence_threshold: float = 0.012,
    min_speech_duration: float = 0.6,
    sample_rate: Optional[int] = None,
    output_path: Optional[Path] = None,
) -> Path:
    """
    Record from microphone and stop automatically once the farmer pauses speaking.
    Falls back cleanly if no speech threshold is crossed before max_duration.
    """
    settings = get_settings()
    sr = sample_rate or settings.audio_sample_rate
    channels = settings.audio_channels
    target = output_path or generate_audio_filename(prefix="farmer_input", ext="wav")

    block_duration = 0.1
    block_size = int(sr * block_duration)
    chunks: list[np.ndarray] = []

    speech_started = False
    speech_elapsed = 0.0
    silence_elapsed = 0.0
    start_time = time.monotonic()

    try:
        import sounddevice as sd

        with sd.InputStream(
            samplerate=sr,
            channels=channels,
            dtype="float32",
            blocksize=block_size,
        ) as stream:
            while (time.monotonic() - start_time) < max_duration:
                data, _ = stream.read(block_size)
                chunks.append(data.copy())
                rms = compute_rms_level(data)

                if rms >= silence_threshold:
                    speech_started = True
                    speech_elapsed += block_duration
                    silence_elapsed = 0.0
                elif speech_started:
                    silence_elapsed += block_duration
                    if (
                        speech_elapsed >= min_speech_duration
                        and silence_elapsed >= silence_duration
                    ):
                        logger.info(
                            "Silence detected after %.1fs of speech; stopping recording.",
                            speech_elapsed,
                        )
                        break

        if not chunks:
            raise AudioRecordingError("No audio frames captured from microphone.")

        full_audio = np.concatenate(chunks, axis=0)
        cleaned = trim_silence(full_audio, threshold=silence_threshold * 0.7, sample_rate=sr)
        return save_wav(cleaned, sr, target)
    except AudioRecordingError:
        raise
    except Exception as exc:
        raise AudioRecordingError(f"Smart voice recording failed: {exc}") from exc
