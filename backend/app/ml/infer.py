"""Run the complete pipeline on one video file from the command line, without the web app.

    python -m app.ml.infer path\\to\\video.mp4 --output-dir ..\\data\\demo

Writes the media artifacts, transcript, summary, moments, keyframes and highlight.mp4.
Uses the trained checkpoint if one exists (CHECKPOINT_PATH), otherwise the unsupervised
heuristic, and says which."""

import argparse
import json
from pathlib import Path

from app.core.config import get_settings
from app.media import ffmpeg, pipeline
from app.ml.analysis import run_analysis


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarise one video file.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    settings = get_settings()
    tools = ffmpeg.find_tools(settings.ffmpeg_path)
    never = lambda: False  # noqa: E731
    stage = lambda name: print(f"[{name}]", flush=True)  # noqa: E731
    media_dir = args.output_dir / "media"
    meta = pipeline.process_video(tools, settings, args.video, media_dir, stage, never)
    result = run_analysis(settings=settings, tools=tools, video=args.video, media_dir=media_dir,
                          media=meta, out_dir=args.output_dir / "analysis", on_stage=stage,
                          cancel=never)
    print(json.dumps({k: result[k] for k in ("scoring_method", "transcript_status", "summary_text",
                                             "summary_note", "moments", "warnings")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
