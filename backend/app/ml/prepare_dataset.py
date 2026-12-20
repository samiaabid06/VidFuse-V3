"""Turn SumMe or TVSum videos plus their annotations into prepared records (features + labels).

    python -m app.ml.prepare_dataset --dataset tvsum --root ../data/datasets/tvsum \\
        --output-dir ../data/features/tvsum

Pass --convert-unsupported to re-encode .avi files (SumMe) automatically.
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
CONVERTIBLE = (".avi", ".flv", ".m4v", ".mpg", ".mpeg")


def locate_dataset(dataset: str, root: Path) -> tuple[Path, Path]:
    """Return (annotation file or GT folder, video folder). Accepts the layout documented
    above and also the layouts the official archives unpack to (one extra folder level)."""
    if dataset == "tvsum":
        tsv = next(iter(sorted(root.rglob("ydata-tvsum50-anno.tsv"))), None)
        if tsv is None:
            raise FileNotFoundError(f"ydata-tvsum50-anno.tsv not found under {root}")
        videos = next((d for d in sorted(root.rglob("video")) if d.is_dir()), root / "video")
        return tsv, videos
    gt = next((d for d in sorted(root.rglob("GT")) if d.is_dir()), None)
    if gt is None:
        raise FileNotFoundError(f"No GT folder found under {root}")
    videos = next((d for d in sorted(root.rglob("videos")) if d.is_dir()), gt.parent / "videos")
    return gt, videos


def convert_to_mp4(tools, source: Path, target: Path) -> bool:
    """Re-encode a format the pipeline does not accept (for example .avi) to H.264/AAC MP4."""
    import subprocess

    args = [tools.ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-i",
            str(source), "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", str(target)]
    return subprocess.run(args, capture_output=True, timeout=3600).returncode == 0 \
        and target.is_file()


def find_video(folder: Path, name: str, extensions: tuple[str, ...] = ACCEPTED) -> Path | None:
    for ext in extensions:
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
    parser.add_argument("--convert-unsupported", action="store_true",
                        help="re-encode .avi/.flv/... videos to MP4 with FFmpeg before preparing "
                             "them (converted copies go to <output-dir>/_converted)")
    parser.add_argument("--limit", type=int, help="prepare at most this many videos (smoke runs)")
    parser.add_argument("--no-speech", action="store_true",
                        help="skip transcription (text stays masked). Faster, but then train "
                             "and use the model without the text modality only")
    args = parser.parse_args(argv)
    settings = get_settings()
    try:  # check the dataset folder first: no need for FFmpeg or PyTorch to say it is missing
        source, video_dir = locate_dataset(args.dataset, args.root)
    except FileNotFoundError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    tools = ffmpeg.find_tools(settings.ffmpeg_path)
    device = resolve_device(settings.ml_device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.dataset == "tvsum":
        annotations = datasets.load_tvsum_annotations(source)
    else:
        annotations = datasets.load_summe_annotations(source)
    (args.output_dir / "preparation.json").write_text(json.dumps({
        "dataset": args.dataset, "root": str(args.root), "n_annotated_videos": len(annotations),
        "signature": features.signature(settings, features.library_versions()),
        "speech": not args.no_speech, "device": device,
    }, indent=2), encoding="utf-8")
    done = skipped = attempted = 0
    for name, annotation in sorted(annotations.items()):
        if args.limit is not None and attempted >= args.limit:
            break
        out_file = args.output_dir / f"{name}.npz"
        if out_file.exists():
            continue
        attempted += 1
        video = find_video(video_dir, name)
        if video is None and args.convert_unsupported:
            original = find_video(video_dir, name, CONVERTIBLE)
            if original is not None:
                converted = args.output_dir / "_converted" / f"{name}.mp4"
                converted.parent.mkdir(exist_ok=True)
                if convert_to_mp4(tools, original, converted):
                    video = converted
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
