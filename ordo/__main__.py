"""Command line for local reconstruction."""

import argparse
import json
import sys
from pathlib import Path

from ordo.capture import CaptureError
from ordo.change import ChangeInputError, detect_changes
from ordo.mapping import MapOptions, map_capture
from ordo.reconstruction import reconstruct
from ordo.video import VideoError
from ordo.walk_outputs import WalkOutputError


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
    change = commands.add_parser(
        "change", help="register walk 2 to walk 1 and report object changes"
    )
    for name in ("walk1", "walk2", "output"):
        change.add_argument(f"--{name}", required=True, type=Path)
    # Without inventories only the geometry-level change is reported.
    for name in ("objects1", "objects2"):
        change.add_argument(f"--{name}", type=Path)
    change.add_argument(
        "--common-frame",
        action="store_true",
        help="walks share one frame (joint SfM): skip coarse registration",
    )
    change.add_argument(
        "--scale-unknown",
        action="store_true",
        help="map units are not metres; use a nominal chest-height scale",
    )
    args = parser.parse_args()
    if args.command == "change":
        return _change(args)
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


def _change(args: argparse.Namespace) -> int:
    paths: dict[str, Path | None] = {}
    for name in ("walk1", "objects1", "walk2", "objects2", "output"):
        value: object = getattr(args, name)
        if value is not None and not isinstance(value, Path):
            raise SystemExit(f"change: --{name} must be a path")
        paths[name] = value
    walk1, walk2, output = paths["walk1"], paths["walk2"], paths["output"]
    assert walk1 is not None and walk2 is not None and output is not None
    if (paths["objects1"] is None) != (paths["objects2"] is None):
        raise SystemExit("change: give both --objects1 and --objects2, or neither")
    try:
        report = detect_changes(
            walk1=walk1,
            objects1=paths["objects1"],
            walk2=walk2,
            objects2=paths["objects2"],
            output=output,
            common_frame=bool(args.common_frame),
            scale_unknown=bool(args.scale_unknown),
        )
    except (WalkOutputError, ChangeInputError, OSError) as exc:
        print(f"change: {exc}", file=sys.stderr)
        return 1
    print(f"change: wrote {output / 'change_report.json'}; {report['summary']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
