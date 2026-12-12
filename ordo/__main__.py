"""Command line for local reconstruction."""

import argparse
import json
import sys
from pathlib import Path

from ordo.capture import CaptureError
from ordo.change import ChangeInputError, detect_changes
from ordo.depth_estimation import SCALE_MODES, ScaleMode, estimate_capture_depth
from ordo.depth_model import MODEL_CHOICES, DepthModelError, load_depth_anything
from ordo.mapping import MapOptions, map_capture
from ordo.multiscan import convert_multiscan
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
    depth = commands.add_parser(
        "depth",
        help="estimate scale-checked monocular depth into a new capture directory",
    )
    depth.add_argument("--capture", required=True, type=Path)
    depth.add_argument("--output", required=True, type=Path)
    depth.add_argument("--stride", type=int, default=1)
    depth.add_argument("--scale", choices=SCALE_MODES, default="capture")
    depth.add_argument("--model", choices=MODEL_CHOICES, default=MODEL_CHOICES[0])
    depth.add_argument(
        "--model-cache", type=Path, help="Hugging Face cache (default: user cache)"
    )
    convert = commands.add_parser(
        "convert-multiscan",
        help="convert a MultiScan Android export to the Stray Scanner layout",
    )
    convert.add_argument("--input", required=True, type=Path)
    convert.add_argument("--output", required=True, type=Path)
    convert.add_argument(
        "--intrinsics-size",
        help="WIDTHxHEIGHT image domain of the recorded intrinsics, if metadata is missing",
    )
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
    if args.command == "depth":
        return _run_depth(args)
    if args.command == "convert-multiscan":
        return _run_convert(args)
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


def _run_depth(args: argparse.Namespace) -> int:
    capture: object = args.capture
    output: object = args.output
    stride: object = args.stride
    scale: object = args.scale
    cache: object = args.model_cache
    if (
        not isinstance(capture, Path)
        or not isinstance(output, Path)
        or not isinstance(stride, int)
        or (cache is not None and not isinstance(cache, Path))
    ):
        raise SystemExit("depth: invalid arguments")
    modes: dict[object, ScaleMode] = {m: m for m in SCALE_MODES}
    if scale not in modes:
        raise SystemExit("depth: invalid --scale")
    mode = modes[scale]
    try:
        estimator = load_depth_anything(cache_dir=cache)
        report = estimate_capture_depth(
            capture,
            output=output,
            estimator=estimator,
            stride=stride,
            scale_mode=mode,
        )
    except (CaptureError, DepthModelError, VideoError, OSError, ValueError) as exc:
        print(f"depth: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "rgb_pairing",
                    "scale",
                    "neighbour_consistency",
                    "sensor_depth_comparison",
                    "runtime",
                )
            },
            indent=2,
        )
    )
    return 0


def _run_convert(args: argparse.Namespace) -> int:
    source: object = args.input
    output: object = args.output
    size_text: object = args.intrinsics_size
    if not isinstance(source, Path) or not isinstance(output, Path):
        raise SystemExit("convert-multiscan: invalid arguments")
    size: tuple[int, int] | None = None
    if isinstance(size_text, str):
        width, _, height = size_text.partition("x")
        if not (width.isdecimal() and height.isdecimal()):
            raise SystemExit(
                "convert-multiscan: --intrinsics-size must be WIDTHxHEIGHT"
            )
        size = (int(width), int(height))
    try:
        report = convert_multiscan(source, output=output, intrinsics_size=size)
    except (CaptureError, OSError, ValueError) as exc:
        print(f"convert-multiscan: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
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
