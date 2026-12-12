"""Command line for local reconstruction."""

import argparse
import json
import sys
from pathlib import Path

from ordo.capture import CaptureError
from ordo.depth_estimation import SCALE_MODES, ScaleMode, estimate_capture_depth
from ordo.depth_model import MODEL_CHOICES, DepthModelError, load_depth_anything
from ordo.multiscan import convert_multiscan
from ordo.reconstruction import reconstruct


def main() -> int:
    """Generate local artifacts; nonzero indicates processing failure, not a gate verdict."""
    parser = argparse.ArgumentParser(prog="python -m ordo")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser(
        "reconstruct", help="write a local cloud and geometry report"
    )
    command.add_argument("--capture", required=True, type=Path)
    command.add_argument("--output", required=True, type=Path)
    depth = commands.add_parser(
        "depth",
        help="estimate scale-checked monocular depth into a new capture directory",
    )
    depth.add_argument("--capture", required=True, type=Path)
    depth.add_argument("--output", required=True, type=Path)
    depth.add_argument("--stride", type=int, default=1)
    depth.add_argument("--scale", choices=SCALE_MODES, default="capture")
    depth.add_argument(
        "--rgb-frame-offset",
        type=int,
        help="pose ID = decoded RGB index + N (default: vote from triangulation)",
    )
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
    args = parser.parse_args()
    if args.command == "depth":
        return _run_depth(args)
    if args.command == "convert-multiscan":
        return _run_convert(args)
    capture: object = args.capture
    output: object = args.output
    if not isinstance(capture, Path) or not isinstance(output, Path):
        parser.error("capture and output must be paths")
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
    rgb_offset: object = args.rgb_frame_offset
    if (
        not isinstance(capture, Path)
        or not isinstance(output, Path)
        or not isinstance(stride, int)
        or (cache is not None and not isinstance(cache, Path))
        or (rgb_offset is not None and not isinstance(rgb_offset, int))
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
            rgb_frame_offset=rgb_offset,
        )
    except (CaptureError, DepthModelError, OSError, ValueError) as exc:
        print(f"depth: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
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


if __name__ == "__main__":
    raise SystemExit(main())
