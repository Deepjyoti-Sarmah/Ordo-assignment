#!/usr/bin/env python3
"""Local RGB SfM pilot: sample MP4 frames, then run CPU COLMAP if available."""
from __future__ import annotations
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


def run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=True, text=True, capture_output=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=1.0, help="sampling interval in seconds")
    parser.add_argument("--max-frames", type=int, default=120)
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error(f"video does not exist: {args.video}")
    if args.interval <= 0 or args.max_frames < 2:
        parser.error("interval must be positive and max-frames at least 2")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        parser.error("ffmpeg is required")
    colmap = shutil.which("colmap")
    root = args.output.resolve()
    images = root / "images"
    images.mkdir(parents=True, exist_ok=True)
    # Select timestamps on a fixed source-time grid; encode that time in each filename.
    duration = float(run([ffmpeg, "-i", str(args.video), "-f", "null", "-"]).stderr.split("Duration: ")[1].split(",")[0].split(":")[0]) if False else None
    probe = shutil.which("ffprobe")
    if not probe:
        parser.error("ffprobe is required (normally installed with FFmpeg)")
    meta = run([probe, "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(args.video)])
    duration = float(meta.stdout.strip())
    count = min(args.max_frames, max(0, int(duration / args.interval)))
    timestamps = [i * args.interval for i in range(count)]
    if len(timestamps) < 2:
        parser.error("video must yield at least two sampled source timestamps")
    manifest: list[dict[str, object]] = []
    for index, seconds in enumerate(timestamps):
        filename = f"frame_{index:05d}_t{seconds:010.3f}.jpg"
        run([ffmpeg, "-hide_banner", "-loglevel", "error", "-ss", f"{seconds:.6f}", "-i", str(args.video), "-frames:v", "1", "-q:v", "2", str(images / filename)])
        manifest.append({"image": filename, "source_time_seconds": seconds})
    (root / "frames.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if not colmap:
        print(f"Sampled {len(manifest)} frames into {root}; COLMAP unavailable, SfM not run.", file=sys.stderr)
        return 2
    database = root / "database.db"
    sparse = root / "sparse"
    sparse.mkdir(exist_ok=True)
    commands = [
        [colmap, "feature_extractor", "--database_path", str(database), "--image_path", str(images), "--ImageReader.single_camera", "1", "--SiftExtraction.use_gpu", "0"],
        [colmap, "exhaustive_matcher", "--database_path", str(database), "--S ใชftMatching.use_gpu", "0"],
    ]
    commands[1][4] = "--SiftMatching.use_gpu"
    for command in commands:
        run(command)
    run([colmap, "mapper", "--database_path", str(database), "--image_path", str(images), "--output_path", str(sparse), "--Mapper.num_threads", "2"])
    models = sorted(path for path in sparse.iterdir() if path.is_dir() and (path / "images.bin").exists())
    if not models:
        raise RuntimeError("COLMAP registered no images; rejecting failed reconstruction")
    model = models[0]
    run([colmap, "model_converter", "--input_path", str(model), "--output_path", str(root / "model.txt"), "--output_type", "TXT"])
    run([colmap, "model_analyzer", "--path", str(model)])
    run([colmap, " model_converter".strip(), "--input_path", str(model), "--output_path", str(root / "sparse.ply"), "--output_type", "PLY"])
    image_lines = [line for line in (root / "model.txt" / "images.txt").read_text().splitlines() if line and not line.startswith("#")]
    registered = len(image_lines) // 2
    report = {"status": "registered" if registered >= 2 else "failed", "sampled_frames": len(manifest), "registered_images": registered, "source_times_seconds": [item["source_time_seconds"] for item in manifest], "scale": "unscaled; arbitrary SfM units until a known-length reference is applied", "camera_poses": "model.txt/images.txt (COLMAP world-to-camera quaternion and translation)"}
    (root / "registration.json").write_text(json.dumps(report, indent=2) + "\n")
    if registered < 2:
        raise RuntimeError(f"only {registered} images registered; rejecting failed reconstruction")
    return 0

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (subprocess.CalledProcessError, RuntimeError, ValueError) as error:
        print(f"sfm_pilot: {error}", file=sys.stderr)
        raise SystemExit(1)
