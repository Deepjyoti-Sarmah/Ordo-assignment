#!/usr/bin/env python3
"""Reconstruct a local phone video with CPU pycolmap; outputs stay on this machine."""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TypedDict

MAX_FRAMES = 120
THREADS = 2
MAX_IMAGE_SIZE = 1280
MAX_FEATURES = 3072
SEQUENTIAL_OVERLAP = 5


def run(command: list[str], *, stage: str) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(command, check=True, text=True, capture_output=True)
    except subprocess.CalledProcessError as error:
        detail = (error.stderr or error.stdout or str(error)).strip()
        raise RuntimeError(f"{stage} failed: {detail}") from error


class SampledFrame(TypedDict):
    image: str
    requested_time_seconds: float
    source_time_seconds: float


def sample_frames(
    ffmpeg: str, video: Path, images: Path, *, interval: float, max_frames: int,
) -> list[SampledFrame]:
    """Write bounded JPEG samples into an empty directory; times are seconds on FFmpeg's input timeline."""
    # Select the first available frame at or after each sampling target. Cap the
    # filter output before showinfo so encoder lookahead cannot log extra samples.
    filters = (
        f"select='gte(t,selected_n*{interval:.17g})',trim=end_frame={max_frames},"
        f"scale={MAX_IMAGE_SIZE}:{MAX_IMAGE_SIZE}:force_original_aspect_ratio=decrease:"
        "force_divisible_by=2,showinfo"
    )
    extraction = run([
        ffmpeg, "-hide_banner", "-nostats", "-loglevel", "info", "-threads", str(THREADS),
        "-i", str(video), "-map", "0:v:0", "-filter_threads", str(THREADS), "-vf", filters,
        "-fps_mode", "passthrough", "-q:v", "3", "-threads:v", str(THREADS),
        "-frames:v", str(max_frames), str(images / "frame_%05d.jpg"),
    ], stage="sequential frame extraction")
    rows = re.findall(r"\[Parsed_showinfo_[^\]]+\]\s+n:\s*(\d+)\s+pts:\s*\S+\s+pts_time:\s*(\S+)", extraction.stderr)
    paths = sorted(images.glob("frame_*.jpg"))
    if len(rows) != len(paths):
        raise RuntimeError(f"frame sampling failed: FFmpeg wrote {len(paths)} images but logged {len(rows)} timestamps")
    if len(paths) < 2:
        raise RuntimeError("frame sampling failed: fewer than two requested samples decoded")
    manifest: list[SampledFrame] = []
    for index, (path, (ordinal, source_time)) in enumerate(zip(paths, rows, strict=True)):
        timestamp = float(source_time)
        if (int(ordinal) != index or path.name != f"frame_{index + 1:05d}.jpg"
                or not math.isfinite(timestamp) or timestamp < 0
                or (manifest and timestamp <= manifest[-1]["source_time_seconds"])):
            raise RuntimeError(f"frame sampling failed: unexpected FFmpeg image order or timestamp at {path.name}: {source_time}")
        manifest.append({"image": path.name, "requested_time_seconds": index * interval, "source_time_seconds": timestamp})
    return manifest


def _require_private_output(parser: argparse.ArgumentParser, output: Path) -> None:
    """Reject output inside this checkout unless Git ignores the resolved path."""
    repository = Path(__file__).resolve().parents[2]
    try:
        output.relative_to(repository)
    except ValueError:
        return
    result = subprocess.run(
        ["git", "-C", str(repository), "check-ignore", "--quiet", "--no-index", "--", str(output)],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        parser.error(f"output is inside the checkout but not Git-ignored: {output}; use an ignored directory or an external path")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=1.0, help="source sampling interval (seconds)")
    parser.add_argument("--max-frames", type=int, default=MAX_FRAMES)
    args = parser.parse_args()
    video = args.video.expanduser().resolve()
    root = args.output.expanduser().resolve()
    if not video.is_file():
        parser.error(f"input video does not exist or is not a file: {video}")
    if not math.isfinite(args.interval) or args.interval <= 0 or not 2 <= args.max_frames <= MAX_FRAMES:
        parser.error(f"interval must be finite and positive; max-frames must be 2..{MAX_FRAMES}")
    if root == video.parent or root in video.parents:
        parser.error("output directory must not contain the input video")
    _require_private_output(parser, root)
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        parser.error(f"output must be an empty directory: {root}")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        parser.error("install ffmpeg and retry")
    try:
        import pycolmap
    except ImportError:
        parser.error("pycolmap is missing; use Python 3.12 and run: python -m pip install -r scripts/phone/requirements.txt")

    root.mkdir(parents=True, exist_ok=True)
    images = root / "images"
    images.mkdir()
    try:
        manifest = sample_frames(ffmpeg, video, images, interval=args.interval, max_frames=args.max_frames)
        source_times = {frame["image"]: frame["source_time_seconds"] for frame in manifest}
        (root / "frames.json").write_text(json.dumps(manifest, indent=2) + "\n")

        database = root / "database.db"
        extraction_options = pycolmap.SiftExtractionOptions()
        extraction_options.num_threads = THREADS
        extraction_options.max_image_size = MAX_IMAGE_SIZE
        extraction_options.max_num_features = MAX_FEATURES
        matching_options = pycolmap.SiftMatchingOptions()
        matching_options.num_threads = THREADS
        mapping_options = pycolmap.IncrementalPipelineOptions()
        mapping_options.num_threads = THREADS
        mapping_options.mapper.num_threads = THREADS
        pycolmap.extract_features(database_path=str(database), image_path=str(images), camera_mode=pycolmap.CameraMode.SINGLE, sift_options=extraction_options, device=pycolmap.Device.cpu)
        sequential_options = pycolmap.SequentialMatchingOptions()
        sequential_options.overlap = SEQUENTIAL_OVERLAP
        sequential_options.quadratic_overlap = True  # Also test bounded longer temporal offsets.
        sequential_options.loop_detection = False
        pycolmap.match_sequential(database_path=str(database), sift_options=matching_options, matching_options=sequential_options, device=pycolmap.Device.cpu)
        models = pycolmap.incremental_mapping(database_path=str(database), image_path=str(images), output_path=str(root / "sparse"), options=mapping_options)
        if not models:
            raise RuntimeError("mapping failed: no sparse models; increase texture/parallax or adjust sampling")
        model = max(models.values(), key=lambda reconstruction: reconstruction.num_reg_images())
        registered = int(model.num_reg_images())
        coverage = [{"image": model.images[image_id].name, "source_time_seconds": source_times[model.images[image_id].name]} for image_id in model.reg_image_ids()]
        if registered < 2:
            raise RuntimeError(f"mapping failed: only {registered} images registered; need at least 2")
        text_path = root / "model.txt"
        text_path.mkdir()
        model.write_text(str(text_path))
        ply_path = root / "sparse.ply"
        model.export_PLY(str(ply_path))
        if not ply_path.is_file() or ply_path.stat().st_size == 0:
            raise RuntimeError("PLY export failed: output is missing or empty")
        report = {"status": "registered", "sampled_frames": len(manifest), "registered_images": registered, "model_coverage": coverage, "source_times_seconds": [item["source_time_seconds"] for item in manifest], "matching": {"strategy": "sequential", "overlap": SEQUENTIAL_OVERLAP, "quadratic_overlap": True, "loop_detection": False}, "ply": "sparse.ply", "poses": "model.txt/images.txt (COLMAP world-to-camera quaternion and translation)", "scale": "unscaled arbitrary SfM units"}
        (root / "registration.json").write_text(json.dumps(report, indent=2) + "\n")
        return 0
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"sfm_pilot: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
