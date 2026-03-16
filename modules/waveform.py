"""Waveform visualisation module."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import librosa


def plot_waveform(samples: np.ndarray, sr: int, title: str = "Waveform",
                  color: str = "#00d4ff", show_envelope: bool = True,
                  zoom_start: float = 0.0, zoom_end: float = None) -> go.Figure:
    """Interactive waveform plot with optional amplitude envelope."""
    duration = len(samples) / sr
    t = np.linspace(0, duration, num=len(samples))

    if zoom_end is None:
        zoom_end = duration

    mask = (t >= zoom_start) & (t <= zoom_end)
    t_zoom = t[mask]
    s_zoom = samples[mask]

    # Downsample for display performance (keep ≤ 50k points)
    max_pts = 50_000
    if len(t_zoom) > max_pts:
        step = len(t_zoom) // max_pts
        t_zoom = t_zoom[::step]
        s_zoom = s_zoom[::step]

    fig = go.Figure()

    # Waveform trace
    fig.add_trace(go.Scatter(
        x=t_zoom, y=s_zoom,
        mode="lines",
        name="Waveform",
        line=dict(color=color, width=0.8),
        hovertemplate="Time: %{x:.4f}s<br>Amplitude: %{y:.4f}<extra></extra>"
    ))

    # Amplitude envelope
    if show_envelope and len(samples) > 0:
        frame = max(1, sr // 50)
        hop = frame // 4
        env = np.array([
            np.abs(samples[i:i + frame]).max()
            for i in range(0, len(samples), hop)
        ])
        t_env = np.linspace(0, duration, num=len(env))
        env_mask = (t_env >= zoom_start) & (t_env <= zoom_end)
        fig.add_trace(go.Scatter(
            x=t_env[env_mask], y=env[env_mask],
            mode="lines", name="Envelope (+)",
            line=dict(color="rgba(255,165,0,0.7)", width=1.5, dash="dot"),
            hoverinfo="skip"
        ))
        fig.add_trace(go.Scatter(
            x=t_env[env_mask], y=-env[env_mask],
            mode="lines", name="Envelope (−)",
            line=dict(color="rgba(255,165,0,0.7)", width=1.5, dash="dot"),
            showlegend=False, hoverinfo="skip"
        ))

    fig.update_layout(
        title=title,
        xaxis_title="Time (s)",
        yaxis_title="Amplitude",
        template="plotly_dark",
        height=280,
        margin=dict(l=60, r=20, t=40, b=40),
        legend=dict(orientation="h", y=1.08),
        xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.1)"),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.1)", range=[-1.05, 1.05]),
        hovermode="x unified",
    )
    return fig


def plot_rms_energy(samples: np.ndarray, sr: int,
                    frame_length: int = 2048, hop_length: int = 512) -> go.Figure:
    """RMS energy over time."""
    rms = librosa.feature.rms(y=samples, frame_length=frame_length, hop_length=hop_length)[0]
    t = librosa.times_like(rms, sr=sr, hop_length=hop_length)
    fig = go.Figure(go.Scatter(
        x=t, y=librosa.amplitude_to_db(rms, ref=np.max),
        fill="tozeroy", mode="lines",
        line=dict(color="#ff6b6b", width=1.5),
        name="RMS Energy (dB)"
    ))
    fig.update_layout(
        title="RMS Energy",
        xaxis_title="Time (s)", yaxis_title="dB",
        template="plotly_dark", height=220,
        margin=dict(l=60, r=20, t=40, b=40),
    )
    return fig


def plot_zcr(samples: np.ndarray, sr: int,
             frame_length: int = 2048, hop_length: int = 512) -> go.Figure:
    """Zero-crossing rate over time."""
    zcr = librosa.feature.zero_crossing_rate(samples,
                                              frame_length=frame_length,
                                              hop_length=hop_length)[0]
    t = librosa.times_like(zcr, sr=sr, hop_length=hop_length)
    fig = go.Figure(go.Scatter(
        x=t, y=zcr, fill="tozeroy", mode="lines",
        line=dict(color="#a29bfe", width=1.5),
        name="ZCR"
    ))
    fig.update_layout(
        title="Zero-Crossing Rate",
        xaxis_title="Time (s)", yaxis_title="ZCR",
        template="plotly_dark", height=220,
        margin=dict(l=60, r=20, t=40, b=40),
    )
    return fig
