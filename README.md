# 🎙️ Speech Visualizer

After 6 days of deep-diving into Speech AI — covering everything from raw waveforms and spectrograms to SSL models like wav2vec2 and HuBERT — this is the tool I built to bring it all together.

It's not about high-level abstractions. It's about zooming into the fundamentals: what does a pitch contour actually look like, how does reverb reshape a spectrogram, what does an SSL model "see" in a frame of speech. Every concept we covered, made interactive and visual.

---

An interactive dashboard for exploring and analyzing speech audio — built with Streamlit and Plotly.

---

## Features

| Tab | What you get |
|-----|-------------|
| **Waveform Explorer** | Zoomable waveform with amplitude envelope, RMS energy, zero-crossing rate |
| **Spectrogram Analyzer** | STFT, Mel spectrogram, and CQT with live parameter controls + spectrum slice |
| **Feature Extraction** | MFCCs (Δ, ΔΔ), pYIN/YIN pitch contour, LPC formants + vowel space, spectral features |
| **Degradation Simulator** | Add noise (white/pink/babble), reverb, codec artifacts (telephone, MP3, clipping), speed/pitch shift |
| **SSL Embedding Explorer** | Extract wav2vec2 / HuBERT frame embeddings, reduce with PCA/UMAP/t-SNE, visualise in 2D or 3D |

---

## Setup

```bash
pip install -r requirements.txt
```

For the SSL Embedding tab (optional, ~1–2 GB download):
```bash
pip install torch torchaudio transformers umap-learn
```

---

## Run

```bash
streamlit run app.py
```

---

## Audio Input

- **Upload** — WAV, FLAC, MP3, OGG, M4A
- **Generate** — sine, chirp, white noise, or speech-like test signal
