#!/usr/bin/env python3
"""Extract Stray Scanner RGB frames against source frame IDs.

Evidence note: the sample HEVC stream has 412 packets; the first packet is
keyframe PTS -0.066667 and is discarded by FFmpeg, while decoded frames start
at PTS 0. The odometry timestamps start at 387169.130312708 and advance about
0.066667 s, but do not encode a demonstrable common clock with video PTS.
Thus both packet-ordinal alignment (first retained packet -> ID 0) and
presentation-time alignment remain hypotheses, not verified associations.
The default is deliberately fail-closed. --allow-ambiguous permits extraction
for local inspection, and the JSON labels each association as uncertain.
Outputs contain unredacted capture media; keep them local and unpublished.

Usage: python3 scripts/sample_rgb.py [--source DIR] --output DIR [--allow-ambiguous]
Requires ffmpeg and ffprobe. Does not alter depth or perform projection.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

DEFAULT_SOURCE = Path("/home/deepjyoti/Documents/Assigment/Ordo-assignment/data/external/stray-scanner/8653a2142b")


def run(args: list[str]) -> str:
    result = subprocess.run(args, check=True, capture_output=True, text=True)
    return result.stdout


def extract(source: Path, output: Path, *, allow_ambiguous: bool = False) -> int:
    """Extract ordinal-preserving RGB PNGs; refuse unverified pairing by default."""
    depth_dir = source / "depth"
    ids = sorted(int(p.stem) for p in depth_dir.glob("*.png") if re.fullmatch(r"\d{6}", p.stem))
    if not ids:
        raise ValueError(f"No six-digit depth frame IDs in {depth_dir}")
    probe = json.loads(run(["ffprobe", "-v", "error", "-show_packets", "-select_streams", "v:0", "-show_entries", "packet=pts_time,dts_time,flags", "-of", "json", str(source / "rgb.mp4")]))
    packets = probe.get("packets", [])
    frames_text = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames", "-show_entries", "frame=best_effort_timestamp_time", "-of", "csv=p=0", str(source / "rgb.mp4")])
    frame_pts = [line.split(",")[0] for line in frames_text.splitlines() if line.strip()]
    if not allow_ambiguous:
        raise ValueError("RGB/depth associations are unverified; pass --allow-ambiguous only for local inspection")
    output.mkdir(parents=True, exist_ok=True)
    pattern = output / "%06d.png"
    run(["ffmpeg", "-v", "error", "-y", "-i", str(source / "rgb.mp4"), "-vsync", "0", "-start_number", "0", str(pattern)])
    images = sorted(output.glob("*.png"))
    # Explicit candidate maps retain the two plausible clocks; neither is promoted to truth.
    rows = []
    for frame_index, image in enumerate(images):
        rows.append({"rgb_frame_index": frame_index, "rgb_file": image.name,
                     "decoded_pts_seconds": frame_pts[frame_index] if frame_index < len(frame_pts) else None,
                     "packet_pts_seconds": packets[frame_index + 1].get("pts_time") if frame_index + 1 < len(packets) else None,
                     "candidate_depth_id_by_retained_packet_ordinal": ids[frame_index] if frame_index < len(ids) else None,
                     "candidate_depth_id_by_pts": None,
                     "association": "ambiguous_unverified"})
    report = {"source": str(source), "depth_ids": len(ids), "video_packets": len(packets),
              "decoded_frames": len(images), "discarded_packet": packets[0] if packets else None,
              "mapping_confidence": "low; no shared-clock proof; local RGB-depth boundary comparison required",
              "warnings": ["PTS and odometry clocks are not established as common", "Packet ordinal is a hypothesis; skipped/preroll interpretation remains unresolved", "Outputs are unredacted and local-only"],
              "frames": rows}
    (output / "rgb_depth_map.json").write_text(json.dumps(report, indent=2) + "\n")
    return len(images)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-ambiguous", action="store_true")
    args = parser.parse_args()
    try:
        count = extract(args.source, args.output, allow_ambiguous=args.allow_ambiguous)
    except (ValueError, subprocess.CalledProcessError, OSError) as exc:
        print(f"sample_rgb: {exc}", file=sys.stderr)
        return 2
    print(f"Extracted {count} local RGB frames; mapping is explicitly uncertain.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
