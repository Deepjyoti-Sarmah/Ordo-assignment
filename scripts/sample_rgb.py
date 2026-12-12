#!/usr/bin/env python3
"""Audit RGB/depth timing hypotheses without extracting or pairing images.

The audit reports stream counts and candidate explanations only. It does not
verify RGB/depth alignment or extract RGB by source frame ID; both are deferred
until source evidence establishes a pairing. On the pinned sample, earlier
probing found 412 HEVC packets, 411 decoded frames, and 412 depth/odometry IDs.
The first packet PTS is -0.066667 and first decoded PTS is 0. Odometry begins
at 387169.130312708 seconds. These clocks are not established as shared.

Usage: python3 scripts/sample_rgb.py --source DIR --audit
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import subprocess
import sys
from pathlib import Path


def run(args: list[str]) -> str:
    result = subprocess.run(args, check=True, capture_output=True, text=True)
    return result.stdout


def inspect(source: Path) -> dict[str, object]:
    """Validate capture metadata and return a compact, explicitly unverified audit."""
    depth_dir = source / "depth"
    ids = sorted(int(path.stem) for path in depth_dir.glob("*.png") if re.fullmatch(r"\d{6}", path.stem))
    if not ids:
        raise ValueError(f"No six-digit depth frame IDs in {depth_dir}")
    if ids != list(range(ids[0], ids[-1] + 1)):
        raise ValueError("Depth frame IDs must be contiguous for count-based audit")
    try:
        probe: object = json.loads(run(["ffprobe", "-v", "error", "-show_packets", "-select_streams", "v:0", "-show_entries", "packet=pts_time,dts_time,flags", "-of", "json", str(source / "rgb.mp4")]))
        if not isinstance(probe, dict) or not isinstance(probe.get("packets"), list):
            raise ValueError("ffprobe packet JSON must contain a packets array")
        packets: list[object] = probe["packets"]
        if not packets or any(not isinstance(packet, dict) for packet in packets):
            raise ValueError("ffprobe packets must be a nonempty array of objects")
        packet_values = packets
        first_packet = packet_values[0]
        if not isinstance(first_packet, dict):
            raise ValueError("first ffprobe packet is not an object")
        frames_text = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames", "-show_entries", "frame=best_effort_timestamp_time", "-of", "csv=p=0", str(source / "rgb.mp4")])
        frame_lines = [line.strip() for line in frames_text.splitlines() if line.strip()]
        if not frame_lines:
            raise ValueError("ffprobe returned no decoded frames")
        first_frame_pts = frame_lines[0].split(",")[0]
        first_packet_pts = first_packet.get("pts_time")
        if not isinstance(first_packet_pts, str) or not isinstance(first_packet.get("flags"), str):
            raise ValueError("first ffprobe packet is missing pts_time or flags")
        float(first_packet_pts)
        float(first_frame_pts)
    except (json.JSONDecodeError, TypeError, KeyError, IndexError, ValueError) as exc:
        raise ValueError(f"Invalid ffprobe metadata: {exc}") from exc

    try:
        with (source / "odometry.csv").open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or "timestamp" not in reader.fieldnames:
                raise ValueError("odometry.csv must have a timestamp column")
            raw_timestamps = [row.get("timestamp") for row in reader]
        if len(raw_timestamps) < 2:
            raise ValueError("odometry.csv needs at least two timestamp rows")
        timestamps = [float(value) for value in raw_timestamps if value is not None and value.strip()]
        if len(timestamps) != len(raw_timestamps) or any(not math.isfinite(value) for value in timestamps):
            raise ValueError("odometry timestamps must be present, numeric, and finite")
    except (csv.Error, OSError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid odometry.csv: {exc}") from exc
    steps = [later - earlier for earlier, later in zip(timestamps, timestamps[1:])]
    return {"source": str(source), "depth_id_count": len(ids), "depth_id_range": [ids[0], ids[-1]],
            "packet_count": len(packets), "decoded_frame_count": len(frame_lines),
            "first_packet_pts_seconds": first_packet_pts, "first_packet_flags": first_packet["flags"],
            "first_decoded_pts_seconds": first_frame_pts, "odometry_row_count": len(timestamps),
            "odometry_first_timestamp": timestamps[0], "odometry_last_timestamp": timestamps[-1],
            "odometry_step_min_seconds": min(steps), "odometry_step_max_seconds": max(steps),
            "verified_pair_count": 0, "ambiguous_pair_count": len(ids),
            "hypotheses": ["retained packet ordinal to depth ID is a candidate, not verified",
                           "PTS pairing needs an unproven common clock/offset",
                           "skipped or preroll frames may explain count/timing differences"],
            "confidence": "unresolved; image-based alignment not assessed",
            "deferred": ["verified RGB/depth alignment", "RGB extraction by source frame ID"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--audit", action="store_true", required=True, help="emit counts and hypotheses only")
    args = parser.parse_args()
    try:
        print(json.dumps(inspect(args.source), indent=2))
    except (ValueError, subprocess.CalledProcessError, OSError) as exc:
        print(f"sample_rgb: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
