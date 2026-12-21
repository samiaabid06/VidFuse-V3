"""The complete AI analysis of one processed video: features, scores, important moments,
transcript, extractive summary, keyframes and the highlight video.

Everything written here comes from the video itself. Output goes to `out_dir`; the worker
moves that folder into place only if it still owns the job."""

import json
import logging
import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np

from app.core.config import Settings
from app.media import ffmpeg
from app.media.errors import CancelCheck, MediaError
from app.ml import checkpoint, features, scoring, selection, summary
from app.ml.devices import resolve_device
from app.ml.grid import bin_count

logger = logging.getLogger("vidfuse.ml")

ANALYSIS_VERSION = "2"  # 2: whole-transcript summary, sentence-based highlight


def format_time(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 3600:d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}" if seconds >= 3600 \
        else f"{seconds // 60:02d}:{seconds % 60:02d}"


def _speech_inside(segments: list[dict], embeddings, duration: float):
    """The transcript lines that lie inside the video, with their embeddings.

    Speech recognition can end the last line a moment after the video does, or (rarely) place
    a line completely outside it; the saved transcript itself is not changed."""
    kept = [i for i, s in enumerate(segments) if 0 <= s["start"] < min(s["end"], duration)]
    inside = [{**segments[i], "end": min(segments[i]["end"], duration)} for i in kept]
    return inside, (embeddings[kept] if kept else None)


# Below this share of speech a video is about what is seen and heard, not what is said.
_SPOKEN_VIDEO_SHARE = 0.25


def run_analysis(
    *, settings: Settings, tools: ffmpeg.Tools, video: Path, media_dir: Path, media: dict,
    out_dir: Path, on_stage: Callable[[str], None], cancel: CancelCheck, models=None,
    predictor_loader=checkpoint.load_checkpoint,
) -> dict:
    """`media` needs duration_seconds and has_audio. Returns the VideoAnalysis result fields."""
    step = settings.frame_sample_interval_seconds
    duration = media["duration_seconds"]
    n_bins = bin_count(duration, step)
    out_dir.mkdir(parents=True, exist_ok=True)

    on_stage("loading")
    device = resolve_device(settings.ml_device)
    fs, transcript, seg_embeddings = features.extract_features(
        settings=settings, tools=tools, video=video, media_dir=media_dir, work_dir=out_dir,
        n_bins=n_bins, has_audio=media["has_audio"], device=device, on_stage=on_stage,
        cancel=cancel, models=models,
    )
    features.save_features(fs, out_dir / "features.npz")
    segments = transcript["segments"]
    warnings: list[str] = []
    if transcript["status"] == "failed":
        warnings.append(
            f"Speech recognition failed ({transcript.get('error', 'error')}); "
            "the analysis continued without a transcript."
        )
    if not fs.visual_mask.any() and not fs.audio_mask.any():
        raise MediaError("No usable visual or audio signal could be extracted from this video.")
    if not fs.visual_mask.all():
        warnings.append(f"{int((~fs.visual_mask).sum())} time bins have no video frame.")

    on_stage("scoring")
    coverage = features.speech_coverage(segments, step, n_bins)
    ckpt_file = settings.checkpoint_file
    model_info = None
    if ckpt_file.is_file():
        try:
            loaded = predictor_loader(ckpt_file, fs.signature, device)
        except checkpoint.CheckpointError as error:
            # ENV-CONTRACT.md section H: an extractor mismatch is an error, never a silent switch.
            raise MediaError(str(error)) from error
        try:
            result = scoring.model_scores(fs, loaded.predictor())
        except checkpoint.CheckpointError as error:
            raise MediaError(str(error)) from error
        except (scoring.InvalidScoresError, RuntimeError) as error:
            # The checkpoint fits but could not score this video (for example, the GPU ran out
            # of memory). Continue with the heuristic, and say so everywhere.
            logger.exception("The trained model could not score this video")
            result = scoring.heuristic_scores(
                fs, coverage, reason="The trained model could not score this video.")
            warnings.append(
                f"The trained model could not score this video ({type(error).__name__}); "
                "the unsupervised heuristic was used instead.")
        else:
            model_info = {"training": loaded.info["training"],
                          "evaluation": loaded.info["evaluation"],
                          "code_commit": loaded.info["code_commit"]}
    else:
        result = scoring.heuristic_scores(fs, coverage)
    (out_dir / "scores.json").write_text(json.dumps({
        "method": result.method, "step": step, "weights": result.weights,
        "scores": [round(float(x), 4) for x in result.scores],
        "components": {k: [None if not np.isfinite(x) else round(float(x), 4) for x in v]
                       for k, v in result.components.items()},
    }), encoding="utf-8")

    on_stage("selection")
    speech, speech_embeddings = _speech_inside(segments, seg_embeddings, duration)
    sentences = summary.build_sentences(speech)
    texts = [s["text"] for s in sentences]
    vectors = content = None
    summary_text, key_sentences = None, []
    if sentences:
        vectors = summary.sentence_embeddings(sentences, speech_embeddings)
        content = summary.content_scores(texts, vectors)
        # From the whole transcript, whatever the highlight goes on to keep.
        summary_text, key_sentences = summary.extractive_summary(
            texts, vectors,
            summary.sentence_count(len(sentences), settings.summary_max_sentences))

    budget = max(settings.summary_budget_ratio * duration, settings.highlight_min_seconds)
    selection_info = {"method": "scores"}
    spoken_seconds = sum(s["end"] - s["start"] for s in sentences)
    if spoken_seconds >= _SPOKEN_VIDEO_SHARE * duration:
        budget = selection.speech_budget(
            duration, settings.summary_budget_ratio, settings.highlight_min_seconds,
            sum(sentences[i]["end"] - sentences[i]["start"] for i in key_sentences))
        times = selection.select_spoken_moments(
            result.scores, sentences, content, vectors, budget, settings.highlight_min_seconds,
            settings.segment_max_seconds, step, duration)
        selection_info = {"method": "scores_and_transcript"}
        scoring_note = (result.note + " Moments are whole sentences, chosen by combining these "
                        "scores with how informative the transcript is at that point.")
    else:
        scenes = json.loads((media_dir / "scenes.json").read_text(encoding="utf-8"))
        # Units of at most a third of the budget: with longer ones only a single block of a short
        # video fits, and most of the budget is left unused.
        pieces = selection.build_segments(
            [(s["start"], s["end"]) for s in scenes], n_bins, step,
            min(settings.segment_max_seconds, budget / 3), settings.highlight_min_seconds)
        clips = selection.select_clips(
            result.scores, pieces, settings.summary_budget_ratio, settings.highlight_min_seconds,
            step, visual=fs.visual, visual_mask=fs.visual_mask)
        clips = selection.align_clips_to_speech(
            clips, speech, step, duration, max_total_seconds=budget)
        times = selection.clip_times(clips, step, duration)
        scoring_note = result.note
    selection_info["budget_seconds"] = round(budget, 2)
    frames = json.loads((media_dir / "frames.json").read_text(encoding="utf-8"))
    (out_dir / "keyframes").mkdir(exist_ok=True)
    moments = []
    for i, (start, end) in enumerate(times):
        a, b = selection.bins_of(start, end, step, n_bins)
        middle = (start + end) / 2
        nearest = min(frames, key=lambda f: abs(f["time"] - middle))
        shutil.copyfile(media_dir / nearest["file"], out_dir / "keyframes" / f"{i:02d}.jpg")
        moments.append({
            "index": i, "start": round(start, 2), "end": round(end, 2),
            "score": round(float(result.scores[a: b + 1].mean()), 3),
            "reasons": scoring.explain(result, a, b), "has_keyframe": True,
        })

    on_stage("summary")
    note = None
    if segments:
        if not summary_text:
            note = ("The transcript has no speech to summarise inside this video, so there is no "
                    "text summary. The full transcript is still available.")
    elif transcript["status"] == "no_audio":
        note = "This video has no audio track, so there is no transcript or text summary."
    elif transcript["status"] == "failed":
        note = "Speech recognition failed, so there is no transcript or text summary."
    else:
        note = "No speech was detected, so there is no transcript or text summary."

    on_stage("highlight")
    ffmpeg.render_highlight(tools, video, out_dir / "highlight.mp4", times, media["has_audio"],
                            settings.media_command_timeout_seconds, cancel)
    ffmpeg.verify_highlight(tools, out_dir / "highlight.mp4", sum(e - s for s, e in times),
                            media["has_audio"], settings.media_command_timeout_seconds, cancel)

    on_stage("saving")
    (out_dir / "transcript.json").write_text(json.dumps(
        {"status": transcript["status"], "language": transcript["language"], "segments": segments},
        ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "transcript.txt").write_text(
        "\n".join(f"[{format_time(s['start'])}] {s['text']}" for s in segments)
        or (note or ""), encoding="utf-8")
    lines = ["VIDEO SUMMARY", "", summary_text or note or "", "", "IMPORTANT MOMENTS"]
    for m in moments:
        why = ", ".join(r["label"].lower() for r in m["reasons"]) or "highest-scoring segment"
        lines.append(f"{format_time(m['start'])} - {format_time(m['end'])}  "
                     f"(score {m['score']:.2f}; {why})")
    lines += ["", f"Scoring: {result.method}. {scoring_note}"]
    (out_dir / "summary.txt").write_text("\n".join(lines), encoding="utf-8")

    return {
        "scoring_method": result.method,
        "transcript_status": transcript["status"],
        "transcript_language": transcript["language"],
        "summary_text": summary_text,
        "summary_note": note,
        "moments": moments,
        "highlight_duration_seconds": round(sum(e - s for s, e in times), 2),
        "warnings": warnings,
        "extractor": {
            "analysis": ANALYSIS_VERSION, "signature": fs.signature, "device": device,
            "whisper_model_size": settings.whisper_model_size,
            "summary_budget_ratio": settings.summary_budget_ratio,
            "segment_max_seconds": settings.segment_max_seconds,
            "scoring_note": scoring_note, "model": model_info,
            "selection": selection_info,
        },
    }
