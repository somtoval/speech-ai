"""Audio loading and utility functions."""

import numpy as np
import librosa
import soundfile as sf
import io
import struct
import wave


def load_audio(file_obj, target_sr=None):
    """Load audio from a file-like object. Returns (samples, sample_rate)."""
    file_obj.seek(0)
    data, sr = sf.read(file_obj, dtype="float32", always_2d=False)
    if data.ndim == 2:
        data = data.mean(axis=1)  # stereo → mono
    if target_sr and sr != target_sr:
        data = librosa.resample(data, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
    return data.astype(np.float32), sr


def audio_to_bytes(samples: np.ndarray, sr: int, fmt: str = "WAV") -> bytes:
    """Convert numpy float32 samples to WAV bytes for Streamlit audio widget."""
    buf = io.BytesIO()
    pcm = np.clip(samples, -1.0, 1.0)
    pcm_int16 = (pcm * 32767).astype(np.int16)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm_int16.tobytes())
    buf.seek(0)
    return buf.read()


def trim_silence(samples, sr, top_db=30):
    trimmed, _ = librosa.effects.trim(samples, top_db=top_db)
    return trimmed


def normalize(samples):
    peak = np.abs(samples).max()
    if peak > 0:
        return samples / peak
    return samples


def get_duration(samples, sr):
    return len(samples) / sr


def time_axis(samples, sr):
    return np.linspace(0, len(samples) / sr, num=len(samples))
