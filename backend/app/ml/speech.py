"""Speech to text with faster-whisper (local, CPU or GPU). Segments carry real timestamps.
Nothing is invented: no speech gives an empty list and status "no_speech"."""

from pathlib import Path

from app.core.config import Settings
from app.media.errors import CancelCheck, Cancelled

# Segments Whisper itself believes are not speech are dropped (a known source of made-up text).
_MAX_NO_SPEECH_PROB = 0.6


def load_whisper(settings: Settings, device: str):
    from faster_whisper import WhisperModel

    compute = "float16" if device == "cuda" else "int8"
    return WhisperModel(settings.whisper_model_size, device=device, compute_type=compute)


def transcribe(
    wav: Path, settings: Settings, device: str, cancel: CancelCheck, loader=load_whisper
) -> dict:
    """Returns {status, language, segments: [{start, end, text}]}. A failure of the speech
    model is reported as status "failed" so the rest of the analysis can still run."""
    try:
        model = loader(settings, device)
        found, info = model.transcribe(
            str(wav), language=settings.whisper_language, vad_filter=True, beam_size=5,
        )
        segments = []
        for segment in found:  # a generator: the work happens while iterating
            if cancel():
                raise Cancelled
            text = segment.text.strip()
            if text and segment.no_speech_prob <= _MAX_NO_SPEECH_PROB:
                segments.append({"start": round(segment.start, 2), "end": round(segment.end, 2),
                                 "text": text})
    except Cancelled:
        raise
    except Exception as error:  # model download, decoding, memory...
        return {"status": "failed", "language": None, "segments": [],
                "error": type(error).__name__}
    if not segments:
        return {"status": "no_speech", "language": None, "segments": []}
    return {"status": "ok", "language": info.language, "segments": segments}
