"""Command line for local reconstruction."""

import argparse
import json
import sys
from pathlib import Path

from ordo.capture import CaptureError
from ordo.lamar import ConvertOptions, LamarError, convert_session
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
    lamar = commands.add_parser(
        "convert-lamar", help="convert a LaMAR HoloLens session to the Stray layout"
    )
    lamar.add_argument("--session", required=True, type=Path)
    lamar.add_argument("--output", required=True, type=Path)
    lamar.add_argument("--camera", default=None)
    lamar.add_argument("--stride", type=int, default=ConvertOptions().stride)
    lamar.add_argument(
        "--max-depth-dt-ms", type=float, default=ConvertOptions().max_depth_dt_ms
    )
    args = parser.parse_args()
    if args.command == "convert-lamar":
        camera: object = args.camera
        try:
            provenance = convert_session(
                Path(str(args.session)),
                Path(str(args.output)),
                options=ConvertOptions(
                    camera=camera if isinstance(camera, str) else None,
                    stride=int(args.stride),
                    max_depth_dt_ms=float(args.max_depth_dt_ms),
                ),
            )
        except (LamarError, OSError) as exc:
            print(f"convert-lamar: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(provenance["counts"]))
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
