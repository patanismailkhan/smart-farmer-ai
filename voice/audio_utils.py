"""Audio file I/O, silence trimming, and playback helpers."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from config.settings import get_settings

logger = logging.getLogger(__name__)


def generate_audio_filename(prefix: str = "audio", ext: str = "wav") -> Path:
    """Create a unique audio file path inside the configured audio cache dir."""
    settings = get_settings()
    settings.ensure_directories()
    clean_ext = ext.lstrip(".")
    filename = f"{prefix}_{uuid.uuid4().hex[:10]}.{clean_ext}"
    return settings.audio_cache_dir / filename


def save_wav(samples: np.ndarray, sample_rate: int, output_path: Path) -> Path:
    """Save float32 or int16 numpy audio samples as a PCM16 WAV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(samples)
    if arr.ndim > 1 and arr.shape[1] == 1:
        arr = arr.squeeze(axis=1)

    if np.issubdtype(arr.dtype, np.floating):
        clipped = np.clip(arr, -1.0, 1.0)
        pcm16 = (clipped * 32767.0).astype(np.int16)
    elif arr.dtype == np.int16:
        pcm16 = arr
    else:
        pcm16 = arr.astype(np.int16)

    wavfile.write(str(output_path), int(sample_rate), pcm16)
    return output_path


def read_wav(wav_path: Path) -> tuple[int, np.ndarray]:
    """Read a WAV file and return (sample_rate, normalized float32 samples)."""
    sample_rate, data = wavfile.read(str(wav_path))
    if data.dtype == np.int16:
        samples = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        samples = data.astype(np.float32) / 2147483648.0
    else:
        samples = data.astype(np.float32)
    return int(sample_rate), samples


def compute_rms_level(samples: np.ndarray) -> float:
    """Compute root-mean-square energy of an audio buffer."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(arr))))


def trim_silence(
    samples: np.ndarray,
    threshold: float = 0.01,
    sample_rate: int = 16000,
    pad_seconds: float = 0.2,
) -> np.ndarray:
    """Trim leading and trailing silence while retaining a small natural pad."""
    arr = np.asarray(samples)
    if arr.size == 0:
        return arr

    mono = arr.mean(axis=1) if arr.ndim > 1 else arr
    active = np.where(np.abs(mono) > threshold)[0]
    if active.size == 0:
        return arr

    pad = int(pad_seconds * sample_rate)
    start = max(0, int(active[0]) - pad)
    end = min(len(arr), int(active[-1]) + pad)
    return arr[start:end]


def _decode_with_pyav(audio_path: Path) -> tuple[int, np.ndarray]:
    """Decode compressed audio (mp3, ogg, webm) to float32 PCM using PyAV."""
    import av  # type: ignore

    frames: list[np.ndarray] = []
    sample_rate = 24000
    with av.open(str(audio_path)) as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise ValueError(f"No audio stream found in {audio_path}")
        sample_rate = stream.rate or 24000
        resampler = av.AudioResampler(format="flt", layout="mono", rate=sample_rate)
        for frame in container.decode(stream):
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray()
                frames.append(arr.reshape(-1))

    if not frames:
        return sample_rate, np.zeros(0, dtype=np.float32)
    return sample_rate, np.concatenate(frames).astype(np.float32)


def play_audio_file(audio_path: Path) -> bool:
    """Play a WAV or MP3 audio file through the default speaker."""
    path = Path(audio_path)
    if not path.exists():
        logger.warning("Audio file does not exist for playback: %s", path)
        return False

    try:
        import sounddevice as sd

        if path.suffix.lower() == ".wav":
            sr, samples = read_wav(path)
        else:
            sr, samples = _decode_with_pyav(path)

        if samples.size == 0:
            return False

        sd.play(samples, samplerate=sr)
        sd.wait()
        return True
    except Exception as exc:
        logger.warning("Audio playback failed (%s): %s", path.name, exc)
        return False
