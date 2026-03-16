"""
Speech Visualizer — Comprehensive Interactive Dashboard
=======================================================
Tabs:
  1. Waveform Explorer
  2. Spectrogram Analyzer
  3. Feature Extraction Suite  (MFCC · Pitch · Formants · Spectral)
  4. Degradation Simulator
  5. SSL Embedding Explorer
"""

import io
import numpy as np
import streamlit as st

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Speech Visualizer",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .main { background-color: #0e1117; }
  .block-container { padding-top: 1.5rem; }
  h1 { color: #00d4ff; letter-spacing: 2px; }
  h2, h3 { color: #a29bfe; }
  .stTabs [data-baseweb="tab-list"] { gap: 8px; }
  .stTabs [data-baseweb="tab"] {
    background: #1e2130; border-radius: 8px 8px 0 0;
    padding: 8px 20px; color: #dfe6e9;
  }
  .stTabs [aria-selected="true"] {
    background: #2d3561 !important; color: #00d4ff !important; font-weight: 600;
  }
  div[data-testid="metric-container"] {
    background: #1e2130; border-radius: 8px; padding: 10px 16px;
    border: 1px solid #2d3561;
  }
</style>
""", unsafe_allow_html=True)

# ── Imports (deferred so page renders fast) ───────────────────────────────────
from modules.audio_loader import load_audio, audio_to_bytes, normalize, get_duration, time_axis
from modules.waveform import plot_waveform, plot_rms_energy, plot_zcr
from modules.spectrogram import (plot_stft, plot_mel_spectrogram,
                                  plot_cqt, plot_spectrum_slice)
from modules.features import (
    compute_mfcc, plot_mfcc, plot_mfcc_stats,
    compute_pitch_pyin, compute_pitch_yin, plot_pitch,
    compute_formants_lpc, plot_formants, plot_vowel_space,
    compute_spectral_features, plot_spectral_features,
)
from modules.degradation import apply_degradation_pipeline
from modules.audio_loader import audio_to_bytes

# ── Session state helpers ─────────────────────────────────────────────────────

def _init_state():
    defaults = {
        "samples": None, "sr": None,
        "deg_samples": None, "deg_sr": None,
        "ssl_embeddings": None, "ssl_model_loaded": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# ── Sidebar — Audio Input ─────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎙️ Speech Visualizer")
    st.divider()
    st.markdown("### Audio Source")
    source = st.radio("", ["Upload file", "Generate tone", "Record (browser)"],
                      label_visibility="collapsed")

    if source == "Upload file":
        uploaded = st.file_uploader("Drop a WAV / FLAC / MP3 / OGG",
                                     type=["wav", "flac", "mp3", "ogg", "m4a"])
        if uploaded:
            with st.spinner("Loading…"):
                samples, sr = load_audio(uploaded)
                samples = normalize(samples)
                st.session_state.samples = samples
                st.session_state.sr = sr
                st.session_state.deg_samples = None
                st.session_state.ssl_embeddings = None

    elif source == "Generate tone":
        st.markdown("#### Synthesise test signal")
        sig_type = st.selectbox("Signal", ["Sine", "Chirp", "White noise", "Speech-like"])
        freq = st.slider("Frequency (Hz)", 50, 4000, 440)
        dur  = st.slider("Duration (s)", 0.5, 5.0, 2.0, step=0.5)
        sr_gen = st.selectbox("Sample rate", [8000, 16000, 22050, 44100], index=1)

        if st.button("Generate", use_container_width=True):
            t = np.linspace(0, dur, int(dur * sr_gen), endpoint=False)
            if sig_type == "Sine":
                y = np.sin(2 * np.pi * freq * t).astype(np.float32)
            elif sig_type == "Chirp":
                from scipy.signal import chirp
                y = chirp(t, f0=freq, f1=freq * 4, t1=dur, method="linear").astype(np.float32)
            elif sig_type == "White noise":
                y = np.random.randn(len(t)).astype(np.float32)
            else:
                # Multi-harmonic speech-like signal
                y = sum(np.sin(2 * np.pi * freq * k * t) / k for k in range(1, 8))
                y = y.astype(np.float32)
            y = normalize(y)
            st.session_state.samples = y
            st.session_state.sr = sr_gen
            st.session_state.deg_samples = None
            st.session_state.ssl_embeddings = None
            st.success("Generated!")

    elif source == "Record (browser)":
        st.info("Use the audio_recorder_streamlit component or upload a recording.")

    # Global info
    if st.session_state.samples is not None:
        sr = st.session_state.sr
        samples = st.session_state.samples
        dur = get_duration(samples, sr)
        st.divider()
        st.markdown("### Signal Info")
        c1, c2 = st.columns(2)
        c1.metric("Duration", f"{dur:.2f}s")
        c2.metric("Sample Rate", f"{sr:,} Hz")
        c1.metric("Samples", f"{len(samples):,}")
        c2.metric("Peak dB", f"{20*np.log10(np.abs(samples).max()+1e-10):.1f}")
        st.audio(audio_to_bytes(samples, sr), format="audio/wav")


# ── Main content ──────────────────────────────────────────────────────────────
st.markdown("# 🎙️ Speech Visualizer")

if st.session_state.samples is None:
    st.info("👈  Load or generate audio from the sidebar to begin.")
    st.stop()

samples = st.session_state.samples
sr      = st.session_state.sr
dur     = get_duration(samples, sr)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Waveform", "🌈 Spectrogram",
    "🔬 Features", "⚡ Degradation", "🤖 SSL Embeddings"
])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — WAVEFORM EXPLORER
# ═══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("### Waveform Explorer")
    col_ctrl, col_main = st.columns([1, 4])

    with col_ctrl:
        st.markdown("#### Display")
        wv_color = st.color_picker("Waveform colour", "#00d4ff")
        show_env = st.checkbox("Show envelope", True)
        st.markdown("#### Zoom")
        z_start = st.slider("Start (s)", 0.0, max(0.0, dur - 0.1),
                             0.0, step=0.01, key="wz_start")
        z_end   = st.slider("End (s)", 0.1, dur, dur, step=0.01, key="wz_end")
        z_end   = max(z_start + 0.05, z_end)

    with col_main:
        fig = plot_waveform(samples, sr, color=wv_color, show_envelope=show_env,
                            zoom_start=z_start, zoom_end=z_end)
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### RMS Energy")
        frame_ms  = st.slider("Frame (ms)", 10, 100, 46, key="rms_frame")
        hop_ms_rms = st.slider("Hop (ms)", 5, 50, 11, key="rms_hop")
        fl = int(frame_ms * sr / 1000)
        hl = int(hop_ms_rms * sr / 1000)
        st.plotly_chart(plot_rms_energy(samples, sr, fl, hl), use_container_width=True)

    with c2:
        st.markdown("##### Zero-Crossing Rate")
        frame_ms_z = st.slider("Frame (ms)", 10, 100, 46, key="zcr_frame")
        hop_ms_z   = st.slider("Hop (ms)", 5, 50, 11, key="zcr_hop")
        fl_z = int(frame_ms_z * sr / 1000)
        hl_z = int(hop_ms_z * sr / 1000)
        st.plotly_chart(plot_zcr(samples, sr, fl_z, hl_z), use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — SPECTROGRAM ANALYZER
# ═══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### Spectrogram Analyzer")
    spec_type = st.radio("Type", ["STFT", "Mel", "CQT"], horizontal=True)
    col_s, col_p = st.columns([1, 4])

    with col_s:
        st.markdown("#### Parameters")
        if spec_type in ("STFT", "Mel"):
            n_fft = st.select_slider("n_fft", [256, 512, 1024, 2048, 4096], 2048)
            hop_length = st.select_slider("hop_length",
                                          [64, 128, 256, 512, 1024], 512)
            window = st.selectbox("Window", ["hann", "hamming", "blackman", "bartlett"])
            top_db = st.slider("Dynamic range (dB)", 40, 120, 80)
            colorscale = st.selectbox("Colorscale",
                                       ["Viridis", "Plasma", "Inferno", "Magma",
                                        "Hot", "Jet", "RdBu"])
        if spec_type == "STFT":
            freq_scale = st.radio("Freq axis", ["linear", "log"])
        if spec_type == "Mel":
            n_mels = st.slider("n_mels", 32, 512, 128, step=16)
            fmin_m = st.slider("f_min (Hz)", 0, 500, 0)
            fmax_m = st.slider("f_max (Hz)", 1000, sr // 2, sr // 2)
        if spec_type == "CQT":
            n_bins_cqt = st.slider("Bins", 36, 120, 84)
            bpo = st.selectbox("Bins/octave", [12, 24, 36], index=0)
            hop_length_cqt = st.select_slider("hop_length",
                                               [64, 128, 256, 512], 512, key="cqt_hop")
            colorscale_cqt = st.selectbox("Colorscale",
                                           ["Hot", "Viridis", "Plasma", "Inferno"], key="cqt_cs")

        st.divider()
        st.markdown("#### Spectrum Slice")
        s_start = st.slider("Slice start (s)", 0.0, dur - 0.05, 0.0, step=0.01)
        s_end   = st.slider("Slice end (s)", s_start + 0.05, dur, min(dur, s_start + 0.5), step=0.01)

    with col_p:
        if spec_type == "STFT":
            fig = plot_stft(samples, sr, n_fft=n_fft, hop_length=hop_length,
                            window=window, freq_scale=freq_scale,
                            colorscale=colorscale, top_db=top_db)
        elif spec_type == "Mel":
            fig = plot_mel_spectrogram(samples, sr, n_fft=n_fft, hop_length=hop_length,
                                        n_mels=n_mels, fmin=fmin_m, fmax=fmax_m,
                                        colorscale=colorscale, top_db=top_db)
        else:
            fig = plot_cqt(samples, sr, hop_length=hop_length_cqt,
                           n_bins=n_bins_cqt, bins_per_octave=bpo,
                           colorscale=colorscale_cqt)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("##### Spectrum Slice")
        st.plotly_chart(plot_spectrum_slice(samples, sr, s_start, s_end),
                        use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — FEATURE EXTRACTION SUITE
# ═══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### Feature Extraction Suite")
    feat_tab = st.radio("", ["MFCC", "Pitch (F0)", "Formants", "Spectral"],
                        horizontal=True, label_visibility="collapsed")

    # ── MFCC ──
    if feat_tab == "MFCC":
        col_m, col_mp = st.columns([1, 4])
        with col_m:
            n_mfcc   = st.slider("n_mfcc",    4, 40, 13)
            n_fft_m  = st.select_slider("n_fft", [512, 1024, 2048, 4096], 2048, key="mfcc_nfft")
            hop_m    = st.select_slider("hop", [128, 256, 512], 512, key="mfcc_hop")
            n_mels_m = st.slider("n_mels", 32, 256, 128, key="mfcc_mels")
            lifter   = st.slider("Lifter", 0, 50, 0)
            show_d   = st.checkbox("Δ MFCC", True)
            show_d2  = st.checkbox("ΔΔ MFCC", False)
            cs_mfcc  = st.selectbox("Colorscale", ["RdBu", "Viridis", "Plasma"], key="mfcc_cs")
        with col_mp:
            with st.spinner("Computing MFCCs…"):
                mfcc_data = compute_mfcc(samples, sr, n_mfcc=n_mfcc, n_fft=n_fft_m,
                                          hop_length=hop_m, n_mels=n_mels_m, lifter=lifter)
            st.plotly_chart(plot_mfcc(mfcc_data, sr, show_d, show_d2, cs_mfcc),
                            use_container_width=True)
            st.plotly_chart(plot_mfcc_stats(mfcc_data), use_container_width=True)

    # ── Pitch ──
    elif feat_tab == "Pitch (F0)":
        col_p, col_pp = st.columns([1, 4])
        with col_p:
            method    = st.radio("Algorithm", ["pYIN", "YIN"])
            fmin_p    = st.slider("f_min (Hz)", 50, 300, 80)
            fmax_p    = st.slider("f_max (Hz)", 200, 800, 400)
            hop_pitch = st.select_slider("hop", [128, 256, 512], 256, key="pitch_hop")
        with col_pp:
            with st.spinner("Computing pitch…"):
                if method == "pYIN":
                    pitch_data = compute_pitch_pyin(samples, sr,
                                                    fmin=fmin_p, fmax=fmax_p,
                                                    hop_length=hop_pitch)
                else:
                    pitch_data = compute_pitch_yin(samples, sr,
                                                   fmin=fmin_p, fmax=fmax_p,
                                                   hop_length=hop_pitch)
            st.plotly_chart(plot_pitch(pitch_data, method), use_container_width=True)

            # Statistics
            f0 = pitch_data["f0"]
            voiced_mask = pitch_data.get("voiced_flag", pitch_data.get("voiced",
                                         np.ones_like(f0, dtype=bool)))
            voiced_f0 = f0[voiced_mask & ~np.isnan(f0)]
            if len(voiced_f0) > 0:
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Mean F0",   f"{voiced_f0.mean():.1f} Hz")
                c2.metric("Median F0", f"{np.median(voiced_f0):.1f} Hz")
                c3.metric("F0 Range",  f"{voiced_f0.min():.0f}–{voiced_f0.max():.0f} Hz")
                voiced_pct = voiced_mask.mean() * 100
                c4.metric("Voiced %",  f"{voiced_pct:.1f}%")

    # ── Formants ──
    elif feat_tab == "Formants":
        col_f, col_fp = st.columns([1, 4])
        with col_f:
            n_formants = st.slider("Number of formants", 2, 5, 4)
            lpc_order  = st.slider("LPC order", 6, 30,
                                   min(20, 2 + sr // 1000))
            hop_f      = st.select_slider("hop (samples)",
                                           [128, 256, 512], 256, key="form_hop")
        with col_fp:
            with st.spinner("Computing formants (LPC)…"):
                form_data = compute_formants_lpc(samples, sr,
                                                  hop_length=hop_f,
                                                  lpc_order=lpc_order,
                                                  n_formants=n_formants)
            st.plotly_chart(plot_formants(form_data, n_formants), use_container_width=True)
            if n_formants >= 2:
                st.plotly_chart(plot_vowel_space(form_data), use_container_width=True)

    # ── Spectral ──
    elif feat_tab == "Spectral":
        hop_spec = st.select_slider("hop_length", [128, 256, 512], 512, key="spec_hop")
        with st.spinner("Computing spectral features…"):
            spec_feat = compute_spectral_features(samples, sr, hop_length=hop_spec)
        st.plotly_chart(plot_spectral_features(spec_feat), use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 — DEGRADATION SIMULATOR
# ═══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("### Degradation Simulator")
    col_d, col_dp = st.columns([1, 3])

    with col_d:
        st.markdown("#### Noise")
        noise_type = st.selectbox("Noise type",
                                   ["None", "White", "Pink", "Babble"])
        snr_db = st.slider("SNR (dB)", -5, 40, 20) if noise_type != "None" else 20

        st.markdown("#### Reverb")
        add_reverb = st.checkbox("Add reverb", False)
        room_size  = st.slider("Room size", 0.0, 1.0, 0.4) if add_reverb else 0.4
        damping    = st.slider("Damping",   0.0, 1.0, 0.5) if add_reverb else 0.5
        wet_level  = st.slider("Wet level", 0.0, 1.0, 0.3) if add_reverb else 0.3

        st.markdown("#### Codec / Distortion")
        codec = st.selectbox("Codec", ["None", "Telephone", "MP3 Low", "MP3 Med", "Clipping"])
        clip_thr = st.slider("Clip threshold", 0.1, 1.0, 0.5) if codec == "Clipping" else 0.5

        st.markdown("#### Time / Pitch")
        speed_rate  = st.slider("Speed rate",  0.5, 2.0, 1.0, step=0.05)
        pitch_steps = st.slider("Pitch shift (semitones)", -12, 12, 0)

        st.markdown("#### Band-limiting")
        use_bp  = st.checkbox("Band-pass filter", False)
        bp_low  = st.slider("Low cut (Hz)",  20,  2000, 300) if use_bp else 300
        bp_high = st.slider("High cut (Hz)", 500, sr // 2, 3400) if use_bp else 3400

        apply_btn = st.button("⚡  Apply Degradations", use_container_width=True, type="primary")

    with col_dp:
        if apply_btn:
            cfg = {
                "noise_type":  noise_type if noise_type != "None" else None,
                "snr_db":      snr_db,
                "reverb":      add_reverb,
                "room_size":   room_size,
                "damping":     damping,
                "wet_level":   wet_level,
                "codec":       codec if codec != "None" else None,
                "clip_threshold": clip_thr,
                "speed_rate":  speed_rate,
                "pitch_steps": pitch_steps,
                "bandpass":    use_bp,
                "bp_low":      bp_low,
                "bp_high":     bp_high,
            }
            with st.spinner("Applying degradations…"):
                deg = apply_degradation_pipeline(samples, sr, cfg)
            st.session_state.deg_samples = deg
            st.session_state.deg_sr = sr

        deg_samples = st.session_state.deg_samples
        deg_sr      = st.session_state.deg_sr

        if deg_samples is not None:
            st.markdown("#### Original vs Degraded")
            st.plotly_chart(
                plot_waveform(samples, sr, title="Original",
                              color="#00d4ff", show_envelope=False),
                use_container_width=True)
            st.plotly_chart(
                plot_waveform(deg_samples, deg_sr, title="Degraded",
                              color="#ff7675", show_envelope=False),
                use_container_width=True)

            c1, c2 = st.columns(2)
            c1.markdown("**Original**")
            c1.audio(audio_to_bytes(samples, sr), format="audio/wav")
            c2.markdown("**Degraded**")
            c2.audio(audio_to_bytes(deg_samples, deg_sr), format="audio/wav")

            # SNR estimate
            diff_power = np.mean((samples - deg_samples[:len(samples)]) ** 2)
            sig_power  = np.mean(samples ** 2)
            snr_est = 10 * np.log10(sig_power / (diff_power + 1e-10))
            st.metric("Estimated SNR (original vs degraded)", f"{snr_est:.1f} dB")

            # Spectrograms side by side
            st.markdown("#### Spectrogram Comparison")
            sc1, sc2 = st.columns(2)
            with sc1:
                st.plotly_chart(
                    plot_stft(samples, sr, title="Original Spectrogram"),
                    use_container_width=True)
            with sc2:
                st.plotly_chart(
                    plot_stft(deg_samples, deg_sr, title="Degraded Spectrogram"),
                    use_container_width=True)
        else:
            st.info("Configure degradations and click **Apply Degradations**.")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5 — SSL EMBEDDING EXPLORER
# ═══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown("### SSL Embedding Explorer")
    st.caption("Requires `transformers` + `torch`. Models are downloaded on first use (~380 MB).")

    col_ssl, col_sslp = st.columns([1, 3])

    with col_ssl:
        st.markdown("#### Model")
        model_name = st.selectbox("Pre-trained model", [
            "facebook/wav2vec2-base",
            "facebook/wav2vec2-large",
            "facebook/hubert-base-ls960",
            "facebook/hubert-large-ls960-ft",
        ])
        layer_idx = st.slider("Hidden layer index  (−1 = last)", -1, 23, -1)

        st.markdown("#### Dimensionality Reduction")
        dr_method  = st.selectbox("Method", ["PCA", "UMAP", "t-SNE"])
        n_dims_vis = st.radio("Visualise", ["2D", "3D"])

        if dr_method == "UMAP":
            n_neighbors = st.slider("n_neighbors", 5, 50, 15)
            min_dist    = st.slider("min_dist", 0.0, 1.0, 0.1)
        if dr_method == "t-SNE":
            perplexity = st.slider("Perplexity", 5.0, 50.0, 30.0)

        st.markdown("#### Extras")
        show_heatmap = st.checkbox("Embedding heatmap", True)
        show_cosine  = st.checkbox("Cosine similarity matrix", False)

        extract_btn = st.button("🤖  Extract Embeddings", use_container_width=True, type="primary")

    with col_sslp:
        if extract_btn:
            try:
                from modules.ssl_explorer import (
                    extract_ssl_embeddings, reduce_pca, reduce_umap, reduce_tsne,
                    plot_embedding_heatmap, plot_embedding_2d, plot_embedding_3d,
                    plot_cosine_similarity_matrix,
                )
                with st.spinner(f"Loading {model_name} and extracting embeddings…"):
                    emb = extract_ssl_embeddings(samples, sr,
                                                  model_name=model_name,
                                                  layer=layer_idx)
                st.session_state.ssl_embeddings = emb
                st.session_state.ssl_model_loaded = model_name
                st.success(f"Extracted embeddings: {emb.shape[0]} frames × {emb.shape[1]} dims")
            except Exception as e:
                st.error(f"Embedding extraction failed: {e}")
                st.stop()

        emb = st.session_state.ssl_embeddings
        if emb is not None:
            from modules.ssl_explorer import (
                reduce_pca, reduce_umap, reduce_tsne,
                plot_embedding_heatmap, plot_embedding_2d, plot_embedding_3d,
                plot_cosine_similarity_matrix,
            )

            if show_heatmap:
                st.plotly_chart(plot_embedding_heatmap(emb), use_container_width=True)

            # Reduce
            n_comp = 3 if n_dims_vis == "3D" else 2
            with st.spinner(f"Running {dr_method}…"):
                if dr_method == "PCA":
                    red = reduce_pca(emb, n_components=n_comp)
                elif dr_method == "UMAP":
                    red = reduce_umap(emb, n_components=n_comp,
                                       n_neighbors=n_neighbors, min_dist=min_dist)
                else:
                    red = reduce_tsne(emb, n_components=n_comp, perplexity=perplexity)

            if n_dims_vis == "2D":
                st.plotly_chart(plot_embedding_2d(red, dr_method), use_container_width=True)
            else:
                st.plotly_chart(plot_embedding_3d(red, dr_method), use_container_width=True)

            if show_cosine:
                st.plotly_chart(plot_cosine_similarity_matrix(emb), use_container_width=True)
        else:
            st.info("Click **Extract Embeddings** to load a model and visualise frame representations.")
