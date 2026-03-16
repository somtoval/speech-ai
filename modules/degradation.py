"""Speech degradation simulator: noise, reverb, codec, speed, pitch shift."""

import numpy as np
import scipy.signal as signal
import librosa
import io
import tempfile
import os
from typing import Tuple


# ───────────────────────── NOISE ADDITION ────────────────────────────────────

def add_white_noise(samples: np.ndarray, snr_db: float) -> np.ndarray:
    """Add white Gaussian noise at a given SNR."""
    signal_power = np.mean(samples ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = np.random.randn(len(samples)) * np.sqrt(noise_power)
    return np.clip(samples + noise, -1.0, 1.0).astype(np.float32)


def add_pink_noise(samples: np.ndarray, snr_db: float) -> np.ndarray:
    """Add pink (1/f) noise at a given SNR."""
    white = np.random.randn(len(samples))
    # Voss-McCartney pink noise approximation via FFT
    f = np.fft.rfftfreq(len(white))
    f[0] = 1e-10  # avoid div by zero
    power = 1 / np.sqrt(f)
    pink = np.fft.irfft(np.fft.rfft(white) * power, n=len(white)).astype(np.float32)
    pink = pink / (np.abs(pink).max() + 1e-8)

    signal_power = np.mean(samples ** 2)
    noise_power_target = signal_power / (10 ** (snr_db / 10))
    pink_power = np.mean(pink ** 2)
    pink *= np.sqrt(noise_power_target / (pink_power + 1e-10))
    return np.clip(samples + pink, -1.0, 1.0).astype(np.float32)


def add_babble_noise(samples: np.ndarray, snr_db: float, n_speakers: int = 4) -> np.ndarray:
    """Simulate babble noise by overlapping random-phase noise bursts."""
    babble = np.zeros(len(samples), dtype=np.float32)
    chunk = len(samples) // n_speakers
    for _ in range(n_speakers):
        noise = np.random.randn(len(samples)).astype(np.float32)
        # random band-pass to make it speech-like
        b, a = signal.butter(4, [200, 3400], btype="bandpass", fs=16000)
        noise = signal.filtfilt(b, a, noise).astype(np.float32)
        # random offset
        offset = np.random.randint(0, max(1, len(samples) - chunk))
        babble += np.roll(noise, offset)
    babble = babble / (np.abs(babble).max() + 1e-8)
    signal_power = np.mean(samples ** 2)
    noise_power_target = signal_power / (10 ** (snr_db / 10))
    babble_power = np.mean(babble ** 2)
    babble *= np.sqrt(noise_power_target / (babble_power + 1e-10))
    return np.clip(samples + babble, -1.0, 1.0).astype(np.float32)


# ───────────────────────── REVERB ────────────────────────────────────────────

def add_synthetic_reverb(samples: np.ndarray, sr: int,
                          room_size: float = 0.5, damping: float = 0.5,
                          wet_level: float = 0.3) -> np.ndarray:
    """Synthesize a simple RIR via exponentially-decaying noise and convolve."""
    # Approximate room impulse response length
    rt60 = 0.1 + room_size * 1.5  # 0.1 – 1.6 seconds
    rir_len = int(rt60 * sr)

    # Generate RIR: exponential decay + damping filter
    t_rir = np.arange(rir_len) / sr
    decay = np.exp(-6.91 * t_rir / rt60)  # -60 dB at rt60
    rir = (np.random.randn(rir_len) * decay).astype(np.float32)
    # Low-pass to simulate air absorption
    cutoff = max(0.01, 1.0 - damping * 0.5)
    b, a = signal.butter(2, cutoff, btype="low")
    rir = signal.lfilter(b, a, rir).astype(np.float32)
    rir /= np.abs(rir).max() + 1e-8

    reverbed = signal.fftconvolve(samples, rir, mode="full")[:len(samples)].astype(np.float32)
    reverbed /= np.abs(reverbed).max() + 1e-8

    out = (1 - wet_level) * samples + wet_level * reverbed
    return np.clip(out, -1.0, 1.0).astype(np.float32)


# ───────────────────────── CODEC SIMULATION ──────────────────────────────────

def simulate_telephone(samples: np.ndarray, sr: int) -> np.ndarray:
    """Telephone-quality: resample to 8 kHz, bandpass 300–3400 Hz, resample back."""
    tel_sr = 8000
    down = librosa.resample(samples, orig_sr=sr, target_sr=tel_sr)
    b, a = signal.butter(4, [300, 3400], btype="bandpass", fs=tel_sr)
    filtered = signal.filtfilt(b, a, down).astype(np.float32)
    out = librosa.resample(filtered, orig_sr=tel_sr, target_sr=sr)
    # Truncate / pad to original length
    if len(out) > len(samples):
        out = out[:len(samples)]
    else:
        out = np.pad(out, (0, len(samples) - len(out)))
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def simulate_mp3(samples: np.ndarray, sr: int, bitrate_kbps: int = 32) -> np.ndarray:
    """Approximate MP3 artifacts via low-pass filter + quantisation noise."""
    # Low-pass mimicking lossy codec
    cutoff = min(0.99, bitrate_kbps * 500 / (sr / 2))
    b, a = signal.butter(6, cutoff, btype="low")
    filtered = signal.filtfilt(b, a, samples).astype(np.float32)
    # Quantisation noise (lower bits → more noise)
    bits = max(4, 16 - int(16 * (1 - bitrate_kbps / 320)))
    levels = 2 ** bits
    quantised = (np.round(filtered * (levels / 2)) / (levels / 2)).astype(np.float32)
    return np.clip(quantised, -1.0, 1.0)


def simulate_clipping(samples: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Hard clipping distortion."""
    return np.clip(samples, -threshold, threshold).astype(np.float32)


# ───────────────────────── SPEED & PITCH ─────────────────────────────────────

def change_speed(samples: np.ndarray, rate: float) -> np.ndarray:
    """Time-stretch without pitch change (librosa phase vocoder)."""
    stretched = librosa.effects.time_stretch(samples, rate=rate)
    return stretched.astype(np.float32)


def change_pitch(samples: np.ndarray, sr: int, n_steps: float) -> np.ndarray:
    """Pitch shift without tempo change."""
    shifted = librosa.effects.pitch_shift(samples, sr=sr, n_steps=n_steps)
    return shifted.astype(np.float32)


# ───────────────────────── BAND-LIMITING ─────────────────────────────────────

def apply_bandpass(samples: np.ndarray, sr: int,
                   flo: float, fhi: float, order: int = 6) -> np.ndarray:
    """Band-pass filter."""
    nyq = sr / 2
    flo_n = max(0.001, flo / nyq)
    fhi_n = min(0.999, fhi / nyq)
    if flo_n >= fhi_n:
        return samples
    b, a = signal.butter(order, [flo_n, fhi_n], btype="bandpass")
    return signal.filtfilt(b, a, samples).astype(np.float32)


def apply_lowpass(samples: np.ndarray, sr: int,
                  cutoff: float, order: int = 6) -> np.ndarray:
    b, a = signal.butter(order, cutoff / (sr / 2), btype="low")
    return signal.filtfilt(b, a, samples).astype(np.float32)


# ───────────────────────── PIPELINE ──────────────────────────────────────────

def apply_degradation_pipeline(samples: np.ndarray, sr: int,
                                 config: dict) -> np.ndarray:
    """Apply a sequence of degradations from a config dict."""
    out = samples.copy()

    if config.get("noise_type") and config.get("snr_db") is not None:
        noise_fn = {
            "White": add_white_noise,
            "Pink": add_pink_noise,
            "Babble": add_babble_noise,
        }.get(config["noise_type"])
        if noise_fn:
            out = noise_fn(out, config["snr_db"])

    if config.get("reverb"):
        out = add_synthetic_reverb(out, sr,
                                    room_size=config.get("room_size", 0.5),
                                    damping=config.get("damping", 0.5),
                                    wet_level=config.get("wet_level", 0.3))

    if config.get("codec"):
        codec_fn = {
            "Telephone": lambda s: simulate_telephone(s, sr),
            "MP3 Low": lambda s: simulate_mp3(s, sr, bitrate_kbps=32),
            "MP3 Med": lambda s: simulate_mp3(s, sr, bitrate_kbps=64),
            "Clipping": lambda s: simulate_clipping(s, config.get("clip_threshold", 0.5)),
        }.get(config["codec"])
        if codec_fn:
            out = codec_fn(out)

    if config.get("speed_rate") and abs(config["speed_rate"] - 1.0) > 0.01:
        out = change_speed(out, config["speed_rate"])
        # Align length
        if len(out) > len(samples):
            out = out[:len(samples)]
        else:
            out = np.pad(out, (0, len(samples) - len(out)))

    if config.get("pitch_steps") and abs(config["pitch_steps"]) > 0.01:
        out = change_pitch(out, sr, config["pitch_steps"])

    if config.get("bandpass"):
        out = apply_bandpass(out, sr, config.get("bp_low", 300), config.get("bp_high", 3400))

    return out
