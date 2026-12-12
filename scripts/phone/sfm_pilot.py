#!/usr/bin/env python3
"""Reconstruct a local phone video with CPU pycolmap; outputs stay on this machine."""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

MAX_FRAMES = 120
THREADS = 2


def run(command: list[str], *, stage: str) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(command, check=True, text=True, capture_output=True)
    except subprocess.CalledProcessError as error:
        detail = (error.stderr or error.stdout or str(error)).strip()
        raise RuntimeError(f"{stage} failed: {detail}") from error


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
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        parser.error("install ffmpeg (including ffprobe) and retry")
    try:
        import pycolmap
    except ImportError:
        parser.error("pycolmap is missing; use Python 3.12 and run: python -m pip install -r scripts/phone/requirements.txt")

    root.mkdir(parents=True, exist_ok=True)
    images = root / "images"
    images.mkdir()
    try:
        probed = run([ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(video)], stage="video probe")
        duration = float(probed.stdout.strip())
        if not math.isfinite(duration) or duration <= 0:
            raise RuntimeError("video probe failed: duration is not finite and positive")
        timestamps = [i * args.interval for i in range(min(args.max_frames, math.ceil(duration / args.interval))) if i * args.interval < duration]
        if len(timestamps) < 2:
            raise RuntimeError("frame sampling failed: video must contain at least two requested source sample times")
        manifest: list[dict[str, object]] = []
        for index, seconds in enumerate(timestamps):
            filename = f"frame_{index:05d}_t{seconds:010.3f}.jpg"
            run([ffmpeg, "-hide_banner", "-loglevel", "error", "-ss", f"{seconds:.6f}", "-i", str(video), "-frames:v", "1", "-q:v", "2", str(images / filename)], stage=f"frame extraction at {seconds:.3f}s")
            if not (images / filename).is_file() or (images / filename).stat().st_size == 0:
                raise RuntimeError(f"frame extraction failed at {seconds:.3f}s: no image was written")
            manifest.append({"image": filename, "source_time_seconds": seconds})
        (root / "frames.json").write_text(json.dumps(manifest, indent=2) + "\n")

        database = root / "database.db"
        extraction_options = pycolmap.SiftExtractionOptions()
        extraction_options.num_threads = THREADS
        matching_options = pycolmap.SiftMatchingOptions()
        matching_options.num_threads = THREADS
        mapping_options = pycolmap.IncrementalPipelineOptions()
        mapping_options.num_threads = THREADS
        mapping_options.mapper.num_threads = THREADS
        pycolmap.extract_features(database_path=str(database), image_path=str(images), camera_mode=pycolmap.CameraMode.SINGLE, sift_options=extraction_options, device=pycolmap.Device.cpu)
        pycolmap.match_exhaustive(database_path=str(database), sift_options=matching_options, device=pycolmap.Device.cpu)
        models = pycolmap.incremental_mapping(database_path=str(database), image_path=str(images), output_path=str(root / "sparse"), options=mapping_options)
        if not models:
            raise RuntimeError("mapping failed: no sparse models; increase texture/parallax or adjust sampling")
        model = max(models.values(), key=lambda reconstruction: reconstruction.num_reg_images())
        registered = int(model.num_reg_images())
        coverage = [{"image": model.images[image_id].name, "source_time_seconds": next(item["source_time_seconds"] for item in manifest if item["image"] == model.images[image_id].name)} for image_id in model.reg_image_ids()]
        if registered < 2:
            raise RuntimeError(f"mapping failed: only {registered} images registered; need at least 2")
        text_path = root / "model.txt"
        text_path.mkdir()
        model.write_text(str(text_path))
        ply_path = root / "sparse.ply"
        model.export_PLY(str(ply_path))
        if not ply_path.is_file() or ply_path.stat().st_size == 0:
            raise RuntimeError("PLY export failed: output is missing or empty")
        report = {"status": "registered", "sampled_frames": len(manifest), "registered_images": registered, "model_coverage": coverage, "source_times_seconds": timestamps, "ply": "sparse.ply", "poses": "model.txt/images.txt (COLMAP world-to-camera quaternion and translation)", "scale": "unscaled arbitrary SfM units"}
        (root / "registration.json").write_text(json.dumps(report, indent=2) + "\n")
        return 0
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"sfm_pilot: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
