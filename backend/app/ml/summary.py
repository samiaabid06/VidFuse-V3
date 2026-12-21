"""Extractive text summary of the transcript: real sentences from the video, nothing written
by a language model.

The whole transcript is considered, independently of which moments the highlight keeps.
Whisper lines are first joined into sentences. Sentences are then chosen one at a time for
how well they represent the transcript, how much they say, and whether their part of the
video is still missing from the summary, with a penalty for repeating what is already there."""

import math
import re

import numpy as np

_SHORT_TRANSCRIPT_WORDS = 40  # shorter than this is shown in full
_MAX_SENTENCE_WORDS = 60  # speech without punctuation is cut here
_SENTENCE_GAP_SECONDS = 2.0  # a pause this long ends a sentence even without punctuation

_ABBREVIATION = r"(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bDr)(?<!\bProf)(?<!\bSt)(?<!\bvs)(?<!\be\.g)(?<!\bi\.e)"
_CLOSING = r"[\"'”’)\]]*"
_ENDS = re.compile(rf"(?:{_ABBREVIATION}\.|[!?…。！？।]){_CLOSING}$")
_BREAK = re.compile(rf"((?:{_ABBREVIATION}\.|[!?…।]){_CLOSING})\s+(?=[^a-z\s])|([。！？])(?=\S)")
_WORD = re.compile(r"\w+(?:['’.-]\w+)*")


def _pieces(text: str) -> list[str]:
    """Split one transcript line where a sentence ends inside it."""
    out, start = [], 0
    for found in _BREAK.finditer(text):
        end = found.end(1) if found.group(1) else found.end(2)
        out.append(text[start:end].strip())
        start = found.end()
    out.append(text[start:].strip())
    return [p for p in out if p]


def build_sentences(segments: list[dict]) -> list[dict]:
    """Join transcript lines into sentences: [{start, end, text, sources}].

    `sources` maps the index of each transcript line used to the number of words taken from it.
    When a line holds the end of one sentence and the start of the next, the time of the split
    is estimated from the text length; every other time is the transcript's own."""
    sentences: list[dict] = []
    current: dict | None = None
    for index, segment in enumerate(segments):
        text, position = segment["text"].strip(), 0
        pieces = _pieces(text)
        total = sum(map(len, pieces)) or 1
        length = segment["end"] - segment["start"]
        for piece in pieces:
            start = segment["start"] + length * position / total
            position += len(piece)
            end = segment["start"] + length * position / total
            words = len(piece.split())
            if current and (start - current["end"] > _SENTENCE_GAP_SECONDS or
                            len(current["text"].split()) + words > _MAX_SENTENCE_WORDS):
                sentences.append(current)
                current = None
            if current is None:
                current = {"start": start, "end": end, "text": piece, "sources": {index: words}}
            else:
                current["text"] += " " + piece
                current["end"] = max(current["end"], end)
                current["sources"][index] = current["sources"].get(index, 0) + words
            if _ENDS.search(piece):
                sentences.append(current)
                current = None
    if current:
        sentences.append(current)
    return sentences


def sentence_embeddings(sentences: list[dict], embeddings: np.ndarray) -> np.ndarray:
    """One unit vector per sentence: its lines' embeddings, weighted by words used."""
    out = np.zeros((len(sentences), embeddings.shape[1]), dtype=np.float64)
    for row, sentence in zip(out, sentences):
        for index, words in sentence["sources"].items():
            row += words * embeddings[index]
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def _unit_range(values: np.ndarray) -> np.ndarray:
    spread = float(np.ptp(values)) if len(values) else 0.0
    return (values - values.min()) / spread if spread > 1e-9 else np.full(len(values), 0.5)


def _information(text: str) -> float:
    """How much a sentence can be telling, 0 to 1: distinct longer words, with names and
    numbers counting double. No word lists, so it does not depend on the language."""
    seen: dict[str, float] = {}
    for i, word in enumerate(_WORD.findall(text)):
        concrete = any(c.isdigit() for c in word) or (i > 0 and word[0].isupper() and len(word) > 2)
        if concrete or len(word) > 3:
            seen[word.lower()] = 2.0 if concrete else 1.0
    return 1 - math.exp(-sum(seen.values()) / 6)


def content_scores(texts: list[str], embeddings: np.ndarray) -> np.ndarray:
    """Importance of every sentence for the transcript as a whole, 0 to 1."""
    if not texts:
        return np.zeros(0)
    words = np.array([max(len(t.split()), 1) for t in texts], dtype=float)
    similarity = np.clip(embeddings @ embeddings.T, 0, 1)
    typical = _unit_range(similarity @ (words / words.sum()))
    information = np.array([_information(t) for t in texts])
    scores = 0.35 * typical + 0.65 * information
    # A sentence cut off by the end of the video or by a pause is a poor thing to quote.
    complete = np.array([bool(_ENDS.search(t)) for t in texts])
    if complete.any():
        scores = np.where(complete, scores, 0.6 * scores)
    return scores


def _normalised(text: str) -> str:
    return " ".join(_WORD.findall(text.lower()))


def _distinct(texts: list[str]) -> list[int]:
    seen, keep = set(), []
    for i, text in enumerate(texts):
        key = _normalised(text)
        if key and key not in seen:
            seen.add(key)
            keep.append(i)
    return keep


def extractive_summary(
    texts: list[str], embeddings: np.ndarray, max_sentences: int
) -> tuple[str | None, list[int]]:
    """Return (summary, chosen indices). Embeddings must be L2-normalised, one per text."""
    texts = [t.strip() for t in texts]
    distinct = _distinct(texts)
    if not distinct:
        return None, []
    if sum(len(texts[i].split()) for i in distinct) <= _SHORT_TRANSCRIPT_WORDS \
            or len(distinct) <= max_sentences:
        return " ".join(texts[i] for i in distinct), distinct
    scores = content_scores(texts, embeddings)
    # Which part of the transcript each sentence belongs to, by words spoken before its middle.
    words = np.array([len(t.split()) for t in texts], dtype=float)
    middle = (np.cumsum(words) - words / 2) / words.sum()
    part = np.minimum((middle * max_sentences).astype(int), max_sentences - 1)
    chosen: list[int] = []
    candidates = [i for i in distinct if len(texts[i].split()) >= 3] or list(distinct)
    while len(chosen) < max_sentences and len(chosen) < len(candidates):
        used = set(part[chosen].tolist())

        def gain(i: int) -> float:
            repeated = max((float(embeddings[i] @ embeddings[j]) for j in chosen), default=0.0)
            return (scores[i] + (0.15 if part[i] not in used else 0.0)
                    - 0.8 * max(repeated - 0.5, 0.0))

        chosen.append(max((i for i in candidates if i not in chosen), key=gain))
    chosen.sort()
    return " ".join(texts[i] for i in chosen), chosen


def sentence_count(available: int, max_sentences: int) -> int:
    """How many sentences to keep: more for longer transcripts, never above the setting."""
    return min(max(math.ceil(2 * math.sqrt(available)) - 1, 1), max_sentences)
