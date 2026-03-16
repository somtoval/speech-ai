"""Spectrogram and frequency-domain visualisation module."""

import numpy as np
import librosa
import plotly.graph_objects as go


def _db(S, ref=np.max, top_db=80):
    return librosa.amplitude_to_db(np.abs(S), ref=ref, top_db=top_db)


def plot_stft(samples: np.ndarray, sr: int,
              n_fft: int = 2048, hop_length: int = 512,
              window: str = "hann", freq_scale: str = "linear",
              colorscale: str = "Viridis", top_db: float = 80) -> go.Figure:
    """STFT spectrogram (linear or log frequency axis)."""
    D = librosa.stft(samples, n_fft=n_fft, hop_length=hop_length, window=window)
    D_db = _db(D, top_db=top_db)

    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    times = librosa.frames_to_time(np.arange(D_db.shape[1]), sr=sr, hop_length=hop_length)

    if freq_scale == "log":
        # Mel-log frequency axis using mel spectrogram
        n_mels = 256
        mel_S = librosa.feature.melspectrogram(y=samples, sr=sr, n_fft=n_fft,
                                                hop_length=hop_length, n_mels=n_mels)
        mel_db = librosa.power_to_db(mel_S, ref=np.max, top_db=top_db)
        mel_freqs = librosa.mel_frequencies(n_mels=n_mels, fmin=0, fmax=sr // 2)
        z = mel_db
        y_axis = mel_freqs
        y_title = "Frequency (Mel Hz)"
    else:
        z = D_db
        y_axis = freqs
        y_title = "Frequency (Hz)"

    fig = go.Figure(go.Heatmap(
        x=times, y=y_axis, z=z,
        colorscale=colorscale,
        colorbar=dict(title="dB", thickness=12),
        hovertemplate="Time: %{x:.3f}s<br>Freq: %{y:.1f}Hz<br>%{z:.1f} dB<extra></extra>"
    ))
    fig.update_layout(
        title=f"STFT Spectrogram  [n_fft={n_fft}, hop={hop_length}, window={window}]",
        xaxis_title="Time (s)", yaxis_title=y_title,
        template="plotly_dark", height=380,
        margin=dict(l=60, r=20, t=50, b=40),
    )
    return fig


def plot_mel_spectrogram(samples: np.ndarray, sr: int,
                         n_fft: int = 2048, hop_length: int = 512,
                         n_mels: int = 128, fmin: float = 0.0, fmax: float = None,
                         colorscale: str = "Plasma", top_db: float = 80) -> go.Figure:
    """Mel-filterbank spectrogram."""
    if fmax is None:
        fmax = sr / 2
    mel_S = librosa.feature.melspectrogram(y=samples, sr=sr, n_fft=n_fft,
                                            hop_length=hop_length, n_mels=n_mels,
                                            fmin=fmin, fmax=fmax)
    mel_db = librosa.power_to_db(mel_S, ref=np.max, top_db=top_db)
    mel_freqs = librosa.mel_frequencies(n_mels=n_mels, fmin=fmin, fmax=fmax)
    times = librosa.frames_to_time(np.arange(mel_db.shape[1]), sr=sr, hop_length=hop_length)

    fig = go.Figure(go.Heatmap(
        x=times, y=mel_freqs, z=mel_db,
        colorscale=colorscale,
        colorbar=dict(title="dB", thickness=12),
        hovertemplate="Time: %{x:.3f}s<br>Mel Freq: %{y:.1f}Hz<br>%{z:.1f} dB<extra></extra>"
    ))
    fig.update_layout(
        title=f"Mel Spectrogram  [n_mels={n_mels}, fmin={fmin:.0f}Hz, fmax={fmax:.0f}Hz]",
        xaxis_title="Time (s)", yaxis_title="Mel Frequency (Hz)",
        template="plotly_dark", height=380,
        margin=dict(l=60, r=20, t=50, b=40),
    )
    return fig


def plot_cqt(samples: np.ndarray, sr: int,
             hop_length: int = 512, n_bins: int = 84,
             bins_per_octave: int = 12, colorscale: str = "Hot") -> go.Figure:
    """Constant-Q Transform spectrogram."""
    try:
        C = librosa.cqt(samples, sr=sr, hop_length=hop_length,
                        n_bins=n_bins, bins_per_octave=bins_per_octave)
        C_db = librosa.amplitude_to_db(np.abs(C), ref=np.max)
        freqs = librosa.cqt_frequencies(n_bins=n_bins, fmin=librosa.note_to_hz("C1"),
                                         bins_per_octave=bins_per_octave)
        times = librosa.frames_to_time(np.arange(C_db.shape[1]), sr=sr, hop_length=hop_length)
        fig = go.Figure(go.Heatmap(
            x=times, y=freqs, z=C_db,
            colorscale=colorscale,
            colorbar=dict(title="dB", thickness=12),
            hovertemplate="Time: %{x:.3f}s<br>Freq: %{y:.1f}Hz<br>%{z:.1f} dB<extra></extra>"
        ))
        fig.update_layout(
            title=f"Constant-Q Transform  [{n_bins} bins, {bins_per_octave} bpo]",
            xaxis_title="Time (s)", yaxis_title="Frequency (Hz)",
            template="plotly_dark", height=380,
            margin=dict(l=60, r=20, t=50, b=40),
        )
        return fig
    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(text=f"CQT failed: {e}", showarrow=False,
                           xref="paper", yref="paper", x=0.5, y=0.5)
        fig.update_layout(template="plotly_dark", height=380)
        return fig


def plot_spectrum_slice(samples: np.ndarray, sr: int,
                        t_start: float, t_end: float,
                        n_fft: int = 4096) -> go.Figure:
    """Average magnitude spectrum for a selected time window."""
    start_idx = int(t_start * sr)
    end_idx = int(t_end * sr)
    segment = samples[start_idx:end_idx]
    if len(segment) < n_fft:
        n_fft = max(256, 2 ** int(np.floor(np.log2(len(segment)))))
    window = np.hanning(min(len(segment), n_fft))
    seg = segment[:len(window)] * window
    mag = np.abs(np.fft.rfft(seg, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    mag_db = 20 * np.log10(mag + 1e-10)

    fig = go.Figure(go.Scatter(
        x=freqs, y=mag_db, mode="lines",
        line=dict(color="#fd79a8", width=1.2),
        name="Spectrum"
    ))
    fig.update_layout(
        title=f"Spectrum Slice  [{t_start:.2f}s – {t_end:.2f}s]",
        xaxis_title="Frequency (Hz)", yaxis_title="Magnitude (dB)",
        template="plotly_dark", height=280,
        margin=dict(l=60, r=20, t=50, b=40),
        xaxis=dict(type="log", range=[np.log10(20), np.log10(sr / 2)])
    )
    return fig
