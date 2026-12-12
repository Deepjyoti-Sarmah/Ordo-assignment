"""Command line for local reconstruction."""

import argparse
import json
import sys
from pathlib import Path

from ordo.bonn import BonnError, convert_bonn
from ordo.capture import CaptureError
from ordo.mapping import MapOptions, map_capture
from ordo.reconstruction import reconstruct
from ordo.video import VideoError


def main() -> int:
    """Generate local artifacts; nonzero indicates processing failure, not a gate verdict."""
    parser = argparse.ArgumentParser(prog="python -m ordo")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser(
        "reconstruct", help="write a local cloud and geometry report"
    )
    command.add_argument("--capture", required=True, type=Path)
    command.add_argument("--output", required=True, type=Path)
    mapper = commands.add_parser(
        "map",
        help="write a dense coloured cloud, ledger, trajectory, top-down PNG and report",
    )
    mapper.add_argument("--capture", required=True, type=Path)
    mapper.add_argument("--output", required=True, type=Path)
    defaults = MapOptions()
    mapper.add_argument("--frame-stride", type=int, default=defaults.frame_stride)
    mapper.add_argument("--voxel-size-m", type=float, default=defaults.voxel_size_m)
    mapper.add_argument(
        "--min-confidence", type=int, choices=(0, 1, 2), default=defaults.min_confidence
    )
    mapper.add_argument(
        "--min-view-support", type=int, default=defaults.min_view_support
    )
    mapper.add_argument("--max-depth-m", type=float, default=defaults.max_depth_m)
    bonn = commands.add_parser(
        "convert-bonn",
        help="convert a Bonn RGB-D (TUM-format) sequence into the layout `map` reads",
    )
    bonn.add_argument("--sequence", required=True, type=Path)
    bonn.add_argument("--output", required=True, type=Path)
    bonn.add_argument("--max-rgb-gap-s", type=float, default=0.02)
    bonn.add_argument("--max-pose-bracket-s", type=float, default=0.1)
    bonn.add_argument(
        "--scale-policy", choices=("publisher", "rigid"), default="publisher"
    )
    args = parser.parse_args()
    if args.command == "convert-bonn":
        sequence: object = args.sequence
        target: object = args.output
        if not isinstance(sequence, Path) or not isinstance(target, Path):
            parser.error("sequence and output must be paths")
        try:
            provenance = convert_bonn(
                sequence,
                output=target,
                max_rgb_gap_s=float(args.max_rgb_gap_s),
                max_pose_bracket_s=float(args.max_pose_bracket_s),
                scale_policy="rigid" if args.scale_policy == "rigid" else "publisher",
            )
        except (BonnError, OSError) as exc:
            print(f"convert-bonn: {exc}", file=sys.stderr)
            return 1
        frames = provenance["frames"]
        association = provenance["association"]
        assert isinstance(frames, dict) and isinstance(association, dict)
        summary: dict[str, object] = {
            "frames_written": frames["written"],
            "frames_posed": frames["posed"],
            "rgb_gap_s_max": association["gap_s_max"],
            "rgb_gap_s_median": association["gap_s_median"],
        }
        print(json.dumps(summary))
        return 0
    capture: object = args.capture
    output: object = args.output
    if not isinstance(capture, Path) or not isinstance(output, Path):
        parser.error("capture and output must be paths")
    if args.command == "map":
        try:
            options = MapOptions(
                frame_stride=int(args.frame_stride),
                voxel_size_m=float(args.voxel_size_m),
                min_confidence=int(args.min_confidence),
                min_view_support=int(args.min_view_support),
                max_depth_m=float(args.max_depth_m),
            )
            report = map_capture(capture, output=output, options=options)
        except (CaptureError, VideoError, ValueError, OSError) as exc:
            print(f"map: {exc}", file=sys.stderr)
            return 1
        print(json.dumps({k: report[k] for k in ("frames", "runtime_s")}))
        return 0
    try:
        reconstruct(capture, output=output)
    except (CaptureError, OSError) as exc:
        print(f"reconstruct: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
