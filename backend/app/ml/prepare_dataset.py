"""Turn SumMe or TVSum videos plus their annotations into prepared records (features + labels).

    python -m app.ml.prepare_dataset --dataset tvsum --root ../data/datasets/tvsum \\
        --output-dir ../data/features/tvsum

Expected layout (see README.md, 'Datasets', for where to download):
  TVSum  <root>/ydata-tvsum50-anno.tsv   and   <root>/video/<video id>.mp4
  SumMe  <root>/GT/<name>.mat            and   <root>/videos/<name>.mp4 (or .mov/.webm/.mkv)
Uses the same media pipeline and feature extractors as the application. Videos in formats the
pipeline does not accept (for example .avi) are skipped with a message: convert them with
FFmpeg. Already prepared videos are skipped, so an interrupted run can be repeated."""

import argparse
import json
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

import numpy as np

from app.core.config import Settings, get_settings
from app.media import ffmpeg, pipeline
from app.ml import datasets, features, selection
from app.ml.devices import resolve_device
from app.ml.grid import bin_count

ACCEPTED = (".mp4", ".mov", ".webm", ".mkv")


def find_video(folder: Path, name: str) -> Path | None:
    for ext in ACCEPTED:
        path = folder / f"{name}{ext}"
        if path.is_file():
            return path
    return None


def prepare_video(
    *, dataset: str, name: str, video: Path, annotation, settings: Settings, tools, device: str,
    out_file: Path, transcribe: bool, models=None,
) -> None:
    never = lambda: False  # noqa: E731  (no cancellation in an offline script)
    with tempfile.TemporaryDirectory(prefix="vidfuse-prep-") as tmp:
        work = Path(tmp) / f"run-{uuid.uuid4().hex[:8]}"
        meta = pipeline.process_video(tools, settings, video, work, lambda _s: None, never)
        step = settings.frame_sample_interval_seconds
        n = bin_count(meta["duration_seconds"], step)
        fs, transcript, _ = features.extract_features(
            settings=settings, tools=tools, video=video, media_dir=work, work_dir=Path(tmp), n_bins=n,
            has_audio=meta["has_audio"], device=device, on_stage=lambda _s: None, cancel=never,
            transcribe=transcribe, models=models)
        scenes = json.loads((work / "scenes.json").read_text(encoding="utf-8"))
        segments = selection.build_segments(
            [(s["start"], s["end"]) for s in scenes], n, step, settings.segment_max_seconds,
            settings.highlight_min_seconds)
        if dataset == "tvsum":
            users, target = datasets.tvsum_labels(annotation, meta["duration_seconds"], step)
            from app.ml.evaluate import reference_summaries
            refs = reference_summaries(users, segments, 0.15, settings.highlight_min_seconds, step)
        else:
            users, target = datasets.summe_labels(annotation, meta["duration_seconds"], step)
            refs = users >= 0.5
        record = datasets.VideoRecord(
            name, dataset, fs, target, users, refs, segments,
            features.speech_coverage(transcript["segments"], step, n))
        datasets.save_record(out_file, record)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare SumMe or TVSum records.")
    parser.add_argument("--dataset", choices=["tvsum", "summe"], required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-speech", action="store_true",
                        help="skip transcription (text stays masked). Faster, but then train "
                             "and use the model without the text modality only")
    args = parser.parse_args(argv)
    settings = get_settings()
    tools = ffmpeg.find_tools(settings.ffmpeg_path)
    device = resolve_device(settings.ml_device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset == "tvsum":
        annotations = datasets.load_tvsum_annotations(args.root / "ydata-tvsum50-anno.tsv")
        video_dir = args.root / "video"
    else:
        annotations = datasets.load_summe_annotations(args.root / "GT")
        video_dir = args.root / "videos"
    done = skipped = 0
    for name, annotation in sorted(annotations.items()):
        out_file = args.output_dir / f"{name}.npz"
        if out_file.exists():
            continue
        video = find_video(video_dir, name)
        if video is None:
            print(f"SKIP {name}: no .mp4/.mov/.webm/.mkv file in {video_dir}", file=sys.stderr)
            skipped += 1
            continue
        try:
            prepare_video(dataset=args.dataset, name=name, video=video, annotation=annotation,
                          settings=settings, tools=tools, device=device, out_file=out_file,
                          transcribe=not args.no_speech)
            done += 1
            print(f"prepared {name}")
        except Exception as error:  # one bad video must not stop the whole run
            print(f"FAILED {name}: {type(error).__name__}: {error}", file=sys.stderr)
            out_file.unlink(missing_ok=True)
            skipped += 1
    print(f"Done: {done} prepared, {skipped} skipped or failed.")
    return 0 if done or not skipped else 1


if __name__ == "__main__":
    raise SystemExit(main())
