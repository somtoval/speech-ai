"""SSL Embedding Explorer: wav2vec2 / HuBERT frame embeddings + PCA/UMAP."""

import numpy as np
from typing import Optional, Tuple
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ─────────────────────── Model Loading (lazy) ────────────────────────────────

_model_cache = {}


def _get_model(model_name: str):
    """Lazily load a HuggingFace feature extractor + model."""
    if model_name in _model_cache:
        return _model_cache[model_name]
    try:
        import torch
        from transformers import (
            Wav2Vec2FeatureExtractor, Wav2Vec2Model,
            HubertModel
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"

        if "hubert" in model_name.lower():
            extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
            model = HubertModel.from_pretrained(model_name).to(device).eval()
        else:
            extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
            model = Wav2Vec2Model.from_pretrained(model_name).to(device).eval()

        _model_cache[model_name] = (extractor, model, device)
        return extractor, model, device
    except Exception as e:
        raise RuntimeError(f"Could not load model '{model_name}': {e}")


def extract_ssl_embeddings(samples: np.ndarray, sr: int,
                            model_name: str = "facebook/wav2vec2-base",
                            layer: int = -1) -> np.ndarray:
    """
    Extract per-frame SSL embeddings from a given hidden layer.
    Returns array of shape (T, D).
    """
    import torch
    from transformers import Wav2Vec2FeatureExtractor

    target_sr = 16000
    if sr != target_sr:
        import librosa
        samples = librosa.resample(samples, orig_sr=sr, target_sr=target_sr)

    extractor, model, device = _get_model(model_name)

    inputs = extractor(samples, sampling_rate=target_sr,
                       return_tensors="pt", padding=True)
    input_values = inputs["input_values"].to(device)

    with torch.no_grad():
        outputs = model(input_values, output_hidden_states=True)

    hidden_states = outputs.hidden_states  # tuple of (1, T, D)
    if layer == -1 or layer >= len(hidden_states):
        layer = len(hidden_states) - 1
    emb = hidden_states[layer].squeeze(0).cpu().numpy()  # (T, D)
    return emb


# ─────────────────────── Dimensionality Reduction ────────────────────────────

def reduce_pca(embeddings: np.ndarray, n_components: int = 3) -> np.ndarray:
    from sklearn.decomposition import PCA
    pca = PCA(n_components=min(n_components, embeddings.shape[1]))
    return pca.fit_transform(embeddings)


def reduce_umap(embeddings: np.ndarray, n_components: int = 3,
                n_neighbors: int = 15, min_dist: float = 0.1) -> np.ndarray:
    try:
        import umap
        reducer = umap.UMAP(n_components=n_components, n_neighbors=n_neighbors,
                            min_dist=min_dist, random_state=42)
        return reducer.fit_transform(embeddings)
    except ImportError:
        return reduce_pca(embeddings, n_components)


def reduce_tsne(embeddings: np.ndarray, n_components: int = 2,
                perplexity: float = 30) -> np.ndarray:
    from sklearn.manifold import TSNE
    n = embeddings.shape[0]
    perp = min(perplexity, n - 1)
    tsne = TSNE(n_components=n_components, perplexity=perp, random_state=42)
    return tsne.fit_transform(embeddings)


# ─────────────────────── Plots ────────────────────────────────────────────────

def plot_embedding_heatmap(embeddings: np.ndarray,
                            sr: int = 16000, hop_ms: float = 20) -> go.Figure:
    """Heatmap of raw embedding dimensions over time."""
    T, D = embeddings.shape
    hop_s = hop_ms / 1000
    times = np.arange(T) * hop_s

    # Show first 128 dims (or all if D ≤ 128)
    show_d = min(D, 128)
    fig = go.Figure(go.Heatmap(
        x=times, y=list(range(show_d)),
        z=embeddings[:, :show_d].T,
        colorscale="RdBu",
        colorbar=dict(title="Value", thickness=12),
        hovertemplate="Time: %{x:.3f}s<br>Dim: %{y}<br>%{z:.3f}<extra></extra>"
    ))
    fig.update_layout(
        title=f"SSL Embeddings Heatmap  (first {show_d} of {D} dims)",
        xaxis_title="Time (s)", yaxis_title="Embedding Dimension",
        template="plotly_dark", height=380,
        margin=dict(l=60, r=20, t=50, b=40),
    )
    return fig


def plot_embedding_2d(reduced: np.ndarray, method: str = "PCA",
                       sr: int = 16000, hop_ms: float = 20) -> go.Figure:
    """2-D scatter of reduced embeddings coloured by time."""
    T = reduced.shape[0]
    times = np.arange(T) * hop_ms / 1000

    fig = go.Figure(go.Scatter(
        x=reduced[:, 0], y=reduced[:, 1],
        mode="markers+lines",
        marker=dict(size=6, color=times, colorscale="Plasma",
                    colorbar=dict(title="Time (s)", thickness=10), showscale=True),
        line=dict(color="rgba(255,255,255,0.15)", width=0.5),
        hovertemplate=f"{method}1: %{{x:.3f}}<br>{method}2: %{{y:.3f}}<br>Time: %{{marker.color:.3f}}s<extra></extra>"
    ))
    fig.update_layout(
        title=f"SSL Embeddings — {method} 2D",
        xaxis_title=f"{method} 1", yaxis_title=f"{method} 2",
        template="plotly_dark", height=420,
        margin=dict(l=60, r=20, t=50, b=40),
    )
    return fig


def plot_embedding_3d(reduced: np.ndarray, method: str = "PCA",
                       sr: int = 16000, hop_ms: float = 20) -> go.Figure:
    """3-D scatter of reduced embeddings coloured by time."""
    T = reduced.shape[0]
    times = np.arange(T) * hop_ms / 1000

    fig = go.Figure(go.Scatter3d(
        x=reduced[:, 0], y=reduced[:, 1], z=reduced[:, 2],
        mode="markers+lines",
        marker=dict(size=4, color=times, colorscale="Viridis",
                    colorbar=dict(title="Time (s)", thickness=10), showscale=True),
        line=dict(color="rgba(255,255,255,0.1)", width=1),
        hovertemplate=(f"{method}1: %{{x:.3f}}<br>{method}2: %{{y:.3f}}<br>"
                       f"{method}3: %{{z:.3f}}<br>Time: %{{marker.color:.3f}}s<extra></extra>")
    ))
    fig.update_layout(
        title=f"SSL Embeddings — {method} 3D",
        scene=dict(
            xaxis_title=f"{method} 1",
            yaxis_title=f"{method} 2",
            zaxis_title=f"{method} 3",
            bgcolor="rgb(17,17,17)",
        ),
        template="plotly_dark", height=500,
        margin=dict(l=0, r=0, t=50, b=0),
    )
    return fig


def plot_cosine_similarity_matrix(embeddings: np.ndarray,
                                   max_frames: int = 200) -> go.Figure:
    """Cosine similarity matrix between frames (sampled for performance)."""
    step = max(1, len(embeddings) // max_frames)
    sampled = embeddings[::step]
    # Normalise rows
    norms = np.linalg.norm(sampled, axis=1, keepdims=True) + 1e-8
    normed = sampled / norms
    sim = normed @ normed.T

    times = np.arange(len(sampled)) * step * 20 / 1000  # approx seconds

    fig = go.Figure(go.Heatmap(
        x=times, y=times, z=sim,
        colorscale="RdBu", zmid=0,
        colorbar=dict(title="Cosine Sim", thickness=12),
        hovertemplate="t1: %{x:.2f}s<br>t2: %{y:.2f}s<br>sim: %{z:.3f}<extra></extra>"
    ))
    fig.update_layout(
        title="Frame-level Cosine Similarity Matrix",
        xaxis_title="Time (s)", yaxis_title="Time (s)",
        template="plotly_dark", height=420,
        margin=dict(l=60, r=20, t=50, b=40),
    )
    return fig
