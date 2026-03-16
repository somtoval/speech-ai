"""Feature extraction: MFCC, pitch (F0), formants, spectral features."""

import numpy as np
import librosa
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Optional, Tuple


# ─────────────────────────────── MFCC ────────────────────────────────────────

def compute_mfcc(samples: np.ndarray, sr: int,
                 n_mfcc: int = 13, n_fft: int = 2048,
                 hop_length: int = 512, n_mels: int = 128,
                 fmin: float = 0.0, fmax: float = None,
                 lifter: int = 0, deltas: bool = True) -> dict:
    """Compute MFCCs + optional delta and delta-delta."""
    mfcc = librosa.feature.mfcc(y=samples, sr=sr, n_mfcc=n_mfcc,
                                  n_fft=n_fft, hop_length=hop_length,
                                  n_mels=n_mels, fmin=fmin,
                                  fmax=fmax if fmax else sr // 2,
                                  lifter=lifter)
    result = {"mfcc": mfcc}
    if deltas:
        result["delta"] = librosa.feature.delta(mfcc)
        result["delta2"] = librosa.feature.delta(mfcc, order=2)
    result["times"] = librosa.frames_to_time(np.arange(mfcc.shape[1]),
                                              sr=sr, hop_length=hop_length)
    return result


def plot_mfcc(mfcc_data: dict, sr: int,
              show_delta: bool = True, show_delta2: bool = False,
              colorscale: str = "RdBu") -> go.Figure:
    """Heat-map of MFCCs (+ optionally delta, delta-delta)."""
    rows = 1 + int(show_delta and "delta" in mfcc_data) + int(show_delta2 and "delta2" in mfcc_data)
    subplot_titles = ["MFCCs"]
    if show_delta and "delta" in mfcc_data:
        subplot_titles.append("Δ MFCCs")
    if show_delta2 and "delta2" in mfcc_data:
        subplot_titles.append("ΔΔ MFCCs")

    fig = make_subplots(rows=rows, cols=1, subplot_titles=subplot_titles,
                        vertical_spacing=0.08)
    t = mfcc_data["times"]

    def _add_heatmap(z, row, name):
        fig.add_trace(go.Heatmap(
            x=t, y=list(range(1, z.shape[0] + 1)), z=z,
            colorscale=colorscale,
            showscale=True,
            colorbar=dict(len=0.3, y=1 - (row - 1) / rows - 0.15, thickness=10),
            hovertemplate="Time: %{x:.3f}s<br>Coeff: %{y}<br>%{z:.2f}<extra>" + name + "</extra>"
        ), row=row, col=1)

    _add_heatmap(mfcc_data["mfcc"], 1, "MFCC")
    r = 2
    if show_delta and "delta" in mfcc_data:
        _add_heatmap(mfcc_data["delta"], r, "ΔMFCC")
        r += 1
    if show_delta2 and "delta2" in mfcc_data:
        _add_heatmap(mfcc_data["delta2"], r, "ΔΔMFCC")

    fig.update_layout(
        template="plotly_dark",
        height=220 * rows,
        margin=dict(l=60, r=20, t=50, b=40),
    )
    for i in range(1, rows + 1):
        fig.update_xaxes(title_text="Time (s)", row=i, col=1)
        fig.update_yaxes(title_text="Coefficient", row=i, col=1)
    return fig


def plot_mfcc_stats(mfcc_data: dict) -> go.Figure:
    """Box plot of per-coefficient statistics."""
    mfcc = mfcc_data["mfcc"]
    n = mfcc.shape[0]
    fig = go.Figure()
    for i in range(n):
        fig.add_trace(go.Box(
            y=mfcc[i], name=f"C{i+1}",
            boxmean="sd", marker_color=f"hsl({int(i*360/n)},70%,55%)"
        ))
    fig.update_layout(
        title="MFCC Distribution (per coefficient)",
        xaxis_title="Coefficient", yaxis_title="Value",
        template="plotly_dark", height=300,
        margin=dict(l=60, r=20, t=50, b=40),
        showlegend=False,
    )
    return fig


# ─────────────────────────────── PITCH ───────────────────────────────────────

def compute_pitch_yin(samples: np.ndarray, sr: int,
                      fmin: float = 80, fmax: float = 400,
                      frame_length: int = 2048, hop_length: int = 256) -> dict:
    """YIN pitch tracker."""
    f0 = librosa.yin(samples, fmin=fmin, fmax=fmax,
                     sr=sr, frame_length=frame_length, hop_length=hop_length)
    times = librosa.frames_to_time(np.arange(len(f0)), sr=sr, hop_length=hop_length)
    voiced = f0 > 0
    return {"f0": f0, "times": times, "voiced": voiced}


def compute_pitch_pyin(samples: np.ndarray, sr: int,
                       fmin: float = 80, fmax: float = 400,
                       hop_length: int = 256) -> dict:
    """pYIN pitch tracker (probabilistic)."""
    f0, voiced_flag, voiced_prob = librosa.pyin(
        samples, fmin=fmin, fmax=fmax, sr=sr, hop_length=hop_length)
    times = librosa.times_like(f0, sr=sr, hop_length=hop_length)
    return {"f0": f0, "voiced_flag": voiced_flag,
            "voiced_prob": voiced_prob, "times": times}


def plot_pitch(pitch_data: dict, method: str = "pYIN") -> go.Figure:
    """F0 contour plot."""
    t = pitch_data["times"]
    f0 = pitch_data["f0"].copy()
    voiced = pitch_data.get("voiced_flag", pitch_data.get("voiced", np.ones_like(f0, dtype=bool)))
    f0_voiced = np.where(voiced, f0, np.nan)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=t, y=f0_voiced,
        mode="lines+markers",
        marker=dict(size=3, color="#55efc4"),
        line=dict(color="#55efc4", width=1.5),
        name=f"F0 ({method})",
        connectgaps=False,
        hovertemplate="Time: %{x:.3f}s<br>F0: %{y:.1f}Hz<extra></extra>"
    ))

    if "voiced_prob" in pitch_data:
        fig.add_trace(go.Scatter(
            x=t, y=pitch_data["voiced_prob"] * f0_voiced.max(skipnan=True if hasattr(np, "nanmax") else True),
            mode="lines", name="Voiced Probability (scaled)",
            line=dict(color="rgba(253,203,110,0.5)", width=1, dash="dot"),
            hoverinfo="skip"
        ))

    fig.update_layout(
        title=f"Pitch Contour — {method}",
        xaxis_title="Time (s)", yaxis_title="Frequency (Hz)",
        template="plotly_dark", height=280,
        margin=dict(l=60, r=20, t=50, b=40),
    )
    return fig


# ─────────────────────────────── FORMANTS ────────────────────────────────────

def compute_formants_lpc(samples: np.ndarray, sr: int,
                          hop_length: int = 256, lpc_order: int = None,
                          n_formants: int = 4) -> dict:
    """LPC-based formant estimation (no Praat dependency)."""
    if lpc_order is None:
        lpc_order = 2 + sr // 1000  # rule of thumb

    frame_len = 1024
    formant_tracks = {f"F{i+1}": [] for i in range(n_formants)}
    times = []

    for start in range(0, len(samples) - frame_len, hop_length):
        frame = samples[start:start + frame_len]
        frame = frame * np.hamming(len(frame))

        # LPC analysis
        try:
            a = librosa.lpc(frame, order=lpc_order)
            roots = np.roots(a)
            roots = roots[np.imag(roots) >= 0]
            angles = np.angle(roots)
            freqs_hz = sorted(angles * (sr / (2 * np.pi)))
            freqs_hz = [f for f in freqs_hz if 90 < f < sr / 2 - 100]

            for i in range(n_formants):
                formant_tracks[f"F{i+1}"].append(freqs_hz[i] if i < len(freqs_hz) else np.nan)
        except Exception:
            for i in range(n_formants):
                formant_tracks[f"F{i+1}"].append(np.nan)

        times.append((start + frame_len / 2) / sr)

    return {"formants": formant_tracks, "times": np.array(times)}


def plot_formants(formant_data: dict, n_formants: int = 4) -> go.Figure:
    """Formant frequency tracks over time."""
    t = formant_data["times"]
    colors = ["#e17055", "#fdcb6e", "#6c5ce7", "#00b894"]
    fig = go.Figure()
    for i in range(n_formants):
        key = f"F{i+1}"
        if key in formant_data["formants"]:
            vals = np.array(formant_data["formants"][key], dtype=float)
            fig.add_trace(go.Scatter(
                x=t, y=vals, mode="markers",
                marker=dict(size=3, color=colors[i % len(colors)]),
                name=key,
                hovertemplate=f"{key}: %{{y:.0f}}Hz @ %{{x:.3f}}s<extra></extra>"
            ))

    fig.update_layout(
        title="Formant Frequencies (LPC)",
        xaxis_title="Time (s)", yaxis_title="Frequency (Hz)",
        template="plotly_dark", height=300,
        margin=dict(l=60, r=20, t=50, b=40),
    )
    return fig


def plot_vowel_space(formant_data: dict) -> go.Figure:
    """F1-F2 vowel space scatter."""
    F1 = np.array(formant_data["formants"].get("F1", []), dtype=float)
    F2 = np.array(formant_data["formants"].get("F2", []), dtype=float)
    t = formant_data["times"]

    valid = ~(np.isnan(F1) | np.isnan(F2))
    fig = go.Figure(go.Scatter(
        x=F2[valid], y=F1[valid],
        mode="markers",
        marker=dict(
            size=5, color=t[valid],
            colorscale="Rainbow",
            colorbar=dict(title="Time (s)", thickness=10),
            showscale=True
        ),
        hovertemplate="F2: %{x:.0f}Hz<br>F1: %{y:.0f}Hz<extra></extra>"
    ))
    fig.update_layout(
        title="Vowel Space (F1 vs F2)",
        xaxis=dict(title="F2 (Hz)", autorange="reversed"),
        yaxis=dict(title="F1 (Hz)", autorange="reversed"),
        template="plotly_dark", height=360,
        margin=dict(l=60, r=20, t=50, b=40),
    )
    return fig


# ──────────────────────── SPECTRAL FEATURES ──────────────────────────────────

def compute_spectral_features(samples: np.ndarray, sr: int,
                               hop_length: int = 512) -> dict:
    """Compute spectral centroid, bandwidth, rolloff, flatness."""
    return {
        "centroid": librosa.feature.spectral_centroid(y=samples, sr=sr, hop_length=hop_length)[0],
        "bandwidth": librosa.feature.spectral_bandwidth(y=samples, sr=sr, hop_length=hop_length)[0],
        "rolloff": librosa.feature.spectral_rolloff(y=samples, sr=sr, hop_length=hop_length)[0],
        "flatness": librosa.feature.spectral_flatness(y=samples, hop_length=hop_length)[0],
        "times": librosa.frames_to_time(
            np.arange(librosa.feature.spectral_centroid(y=samples, sr=sr, hop_length=hop_length).shape[1]),
            sr=sr, hop_length=hop_length),
    }


def plot_spectral_features(feat: dict) -> go.Figure:
    """4-panel spectral feature plots."""
    fig = make_subplots(rows=4, cols=1,
                        subplot_titles=["Spectral Centroid", "Spectral Bandwidth",
                                        "Spectral Rolloff (85%)", "Spectral Flatness"],
                        vertical_spacing=0.06)
    pairs = [
        ("centroid", "#74b9ff"), ("bandwidth", "#a29bfe"),
        ("rolloff", "#fd79a8"), ("flatness", "#55efc4"),
    ]
    t = feat["times"]
    for i, (key, color) in enumerate(pairs):
        fig.add_trace(go.Scatter(
            x=t, y=feat[key], mode="lines",
            line=dict(color=color, width=1.2),
            name=key, fill="tozeroy",
            fillcolor=color.replace("#", "rgba(").replace(")", ",0.15)") if "#" in color else color,
        ), row=i + 1, col=1)
    fig.update_layout(
        template="plotly_dark", height=600,
        margin=dict(l=60, r=20, t=50, b=40),
        showlegend=False,
    )
    for i in range(1, 5):
        fig.update_xaxes(title_text="Time (s)" if i == 4 else "", row=i, col=1)
    return fig
