"""Extractive text summary of the transcript: real sentences from the video, nothing written
by a language model. Selection uses sentence embeddings (relevance to the transcript's
centre, with a penalty for repeating what is already chosen)."""

import numpy as np

_MMR_LAMBDA = 0.7
_SHORT_TRANSCRIPT_WORDS = 40  # shorter than this is shown in full


def extractive_summary(
    texts: list[str], embeddings: np.ndarray, max_sentences: int
) -> tuple[str | None, list[int]]:
    """Return (summary, chosen indices). Embeddings must be L2-normalised, one per text."""
    texts = [t.strip() for t in texts]
    if not any(texts):
        return None, []
    if sum(len(t.split()) for t in texts) <= _SHORT_TRANSCRIPT_WORDS or len(texts) <= max_sentences:
        keep = [i for i, t in enumerate(texts) if t]
        return " ".join(texts[i] for i in keep), keep
    centre = embeddings.mean(0)
    centre /= max(np.linalg.norm(centre), 1e-9)
    relevance = embeddings @ centre
    chosen: list[int] = []
    while len(chosen) < max_sentences:
        best, best_score = None, -np.inf
        for i in range(len(texts)):
            if i in chosen or len(texts[i].split()) < 3:
                continue
            redundancy = max((float(embeddings[i] @ embeddings[j]) for j in chosen), default=0.0)
            score = _MMR_LAMBDA * float(relevance[i]) - (1 - _MMR_LAMBDA) * redundancy
            if score > best_score:
                best, best_score = i, score
        if best is None:
            break
        chosen.append(best)
    chosen.sort()
    return " ".join(texts[i] for i in chosen), chosen
