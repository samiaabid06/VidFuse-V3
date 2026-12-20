"""Text features: sentence-transformers embeddings of transcript segments, aligned to the grid."""

import numpy as np

from app.media.errors import MediaError
from app.ml.devices import free_gpu_memory
from app.ml.grid import overlap_matrix


def embed_texts(texts: list[str], model_name: str, device: str) -> np.ndarray:
    """L2-normalised embeddings, one row per text."""
    from sentence_transformers import SentenceTransformer

    try:
        model = SentenceTransformer(model_name, device=device)
    except Exception as error:
        raise MediaError(
            "The text AI model (sentence-transformers) could not be loaded. On the first run it "
            "is downloaded from the Hugging Face hub, so check the internet connection, then use "
            "Retry analysis. See 'Model downloads' in the README."
        ) from error
    try:
        return np.asarray(
            model.encode(texts, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )
    finally:
        del model
        free_gpu_memory()


def align_text(
    segments: list[dict], embeddings: np.ndarray, step: float, n_bins: int
) -> tuple[np.ndarray, np.ndarray]:
    """Embedding of each bin: the average of the segments that overlap it, weighted by the
    seconds of overlap. Bins with no speech are masked (False)."""
    overlap = overlap_matrix([(s["start"], s["end"]) for s in segments], step, n_bins)
    weight = overlap.sum(axis=1)
    mask = weight > 1e-6
    out = np.zeros((n_bins, embeddings.shape[1]), dtype=np.float32)
    out[mask] = (overlap[mask] @ embeddings) / weight[mask][:, None]
    norms = np.linalg.norm(out[mask], axis=1, keepdims=True)
    out[mask] = out[mask] / np.maximum(norms, 1e-9)
    return out, mask
