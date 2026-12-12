"""Command line for local reconstruction and object inventory."""

import argparse
import sys
from collections.abc import Iterator
from pathlib import Path

from ordo.capture import CaptureError
from ordo.reconstruction import reconstruct
from ordo.video import RgbFrame

DEFAULT_WEIGHTS = Path(".cache/models/yolo11m-seg.pt")


def main() -> int:
    """Generate local artifacts; nonzero indicates processing failure, not a gate verdict."""
    parser = argparse.ArgumentParser(prog="python -m ordo")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser(
        "reconstruct", help="write a local cloud and geometry report"
    )
    command.add_argument("--capture", required=True, type=Path)
    command.add_argument("--output", required=True, type=Path)
    objects = commands.add_parser(
        "objects",
        help="detect, localize and deduplicate Object Instances with redacted evidence",
    )
    objects.add_argument("--capture", required=True, type=Path)
    objects.add_argument("--output", required=True, type=Path)
    objects.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    objects.add_argument(
        "--stride", type=int, default=5, help="every Nth decoded frame"
    )
    objects.add_argument("--min-score", type=float, default=0.4)
    objects.add_argument(
        "--person-score",
        type=float,
        default=0.1,
        help="blur people detected at or above this score",
    )
    objects.add_argument("--merge-distance-m", type=float, default=0.5)
    objects.add_argument("--min-views", type=int, default=2)
    objects.add_argument("--max-depth-m", type=float, default=5.0)
    objects.add_argument("--min-points", type=int, default=20)
    objects.add_argument("--image-size", type=int, default=960)
    objects.add_argument(
        "--depth-offset",
        type=int,
        default=0,
        help="assumed pairing: decoded RGB frame n uses depth/pose frame n+OFFSET",
    )
    objects.add_argument("--no-cloud", action="store_true")
    args = parser.parse_args()
    capture: object = args.capture
    output: object = args.output
    if not isinstance(capture, Path) or not isinstance(output, Path):
        parser.error("capture and output must be paths")
    if args.command == "objects":
        return _objects(args, capture=capture, output=output)
    try:
        reconstruct(capture, output=output)
    except (CaptureError, OSError) as exc:
        print(f"reconstruct: {exc}", file=sys.stderr)
        return 1
    return 0


def _objects(args: argparse.Namespace, *, capture: Path, output: Path) -> int:
    # Imported here so `reconstruct` never pays for (or requires) the detector.
    from ordo.inventory import InventoryError, InventorySettings, build_inventory
    from ordo.video import VideoError, probe_video, read_frames
    from ordo.yolo import YoloDetector

    settings = InventorySettings(
        stride=int(args.stride),
        min_score=float(args.min_score),
        person_score=float(args.person_score),
        merge_distance_m=float(args.merge_distance_m),
        min_views=int(args.min_views),
        max_depth_m=float(args.max_depth_m),
        min_points=int(args.min_points),
        depth_offset=int(args.depth_offset),
        write_cloud=not bool(args.no_cloud),
    )
    video = capture / "rgb.mp4"
    try:
        detector = YoloDetector(
            Path(args.weights),
            min_score=min(settings.min_score, settings.person_score),
            image_size=int(args.image_size),
        )
        info = probe_video(video)
        result = build_inventory(
            capture,
            output=output,
            frames=_with_progress(
                read_frames(video, info=info, stride=settings.stride),
                total=len(info.pts_s),
            ),
            video_frame_count=len(info.pts_s),
            detector=detector,
            settings=settings,
        )
    except (CaptureError, InventoryError, VideoError, OSError, RuntimeError) as exc:
        print(f"objects: {exc}", file=sys.stderr)
        return 1
    classes = ", ".join(f"{k}={v}" for k, v in result.per_class.items())
    print(
        f"objects: {result.supported} supported instances ({classes}); "
        f"{result.unsupported} single-view candidates excluded; see {output}/report.json"
    )
    return 0


def _with_progress(frames: Iterator[RgbFrame], *, total: int) -> Iterator[RgbFrame]:
    for frame in frames:
        print(
            f"objects: frame {frame.decoded_index}/{total}", file=sys.stderr, flush=True
        )
        yield frame


if __name__ == "__main__":
    raise SystemExit(main())
