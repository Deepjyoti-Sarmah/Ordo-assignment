"""Command line for local reconstruction and object inventory."""

import argparse
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from ordo.capture import CaptureError
from ordo.mapping import MapOptions, map_capture
from ordo.reconstruction import reconstruct
from ordo.vocabulary import VOCABULARIES

if TYPE_CHECKING:
    from ordo.inventory import RgbSample
from ordo.video import VideoError

MODELS = Path(".cache/models")
DEFAULT_WEIGHTS = {
    "coco": MODELS / "yolo11m-seg.pt",
    "store": MODELS / "yoloe-11s-seg-pf.pt",
}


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
    objects = commands.add_parser(
        "objects",
        help="detect, localize and deduplicate Object Instances with redacted evidence",
    )
    source = objects.add_mutually_exclusive_group(required=True)
    source.add_argument("--capture", type=Path, help="Stray Scanner export directory")
    source.add_argument(
        "--walk", type=Path, help="`ordo sfm` walk output (ledger.json + cloud.ply)"
    )
    objects.add_argument("--output", required=True, type=Path)
    objects.add_argument(
        "--images",
        type=Path,
        help="root for ledger image names (default: ../work/images)",
    )
    objects.add_argument(
        "--view", help="walk view (default: the ledger's reference view)"
    )
    objects.add_argument("--vocabulary", choices=sorted(VOCABULARIES), default="coco")
    objects.add_argument(
        "--weights",
        type=Path,
        help="default: yolo11m-seg (coco), yoloe-11s-seg-pf (store)",
    )
    objects.add_argument(
        "--person-weights",
        type=Path,
        default=MODELS / "yolo11n-seg.pt",
        help="COCO model whose people are always blurred too (non-coco vocabularies)",
    )
    objects.add_argument(
        "--stride", type=int, default=5, help="detect on frame IDs divisible by N"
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
    objects.add_argument("--no-cloud", action="store_true")
    args = parser.parse_args()
    if args.command == "objects":
        return _objects(args)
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


def _objects(args: argparse.Namespace) -> int:
    # Imported here so other commands never pay for (or require) the detector.
    from ordo.inventory import (
        InventoryError,
        InventorySettings,
        build_inventory,
        build_walk_inventory,
    )
    from ordo.objects import Detector, WithPersonDetector
    from ordo.video import iter_rgb, probe_video
    from ordo.walk_source import WalkError, read_walk
    from ordo.yolo import YoloDetector

    output = Path(args.output)
    vocabulary = str(args.vocabulary)
    settings = InventorySettings(
        stride=int(args.stride),
        min_score=float(args.min_score),
        person_score=float(args.person_score),
        merge_distance_m=float(args.merge_distance_m),
        min_views=int(args.min_views),
        max_depth_m=float(args.max_depth_m),
        min_points=int(args.min_points),
        write_cloud=not bool(args.no_cloud),
    )
    floor = min(settings.min_score, settings.person_score)
    try:
        detector: Detector = YoloDetector(
            Path(args.weights or DEFAULT_WEIGHTS[vocabulary]),
            min_score=floor,
            image_size=int(args.image_size),
            label_map=VOCABULARIES[vocabulary],
            vocabulary=vocabulary,
        )
        if vocabulary != "coco":
            people = YoloDetector(
                Path(args.person_weights),
                min_score=settings.person_score,
                image_size=int(args.image_size),
                label_map={"person": "person"},
                vocabulary="coco people",
            )
            detector = WithPersonDetector(detector, people)
        if args.walk is not None:
            walk_dir = Path(args.walk)
            images = Path(args.images or walk_dir.parent / "work" / "images")
            walk = read_walk(walk_dir, images_root=images, view=args.view)
            result = build_walk_inventory(
                walk,
                output=output,
                detector=detector,
                settings=settings,
                progress=lambda done, total: print(
                    f"objects: frame {done}/{total}", file=sys.stderr, flush=True
                ),
            )
        else:
            capture = Path(args.capture)
            video = probe_video(capture / "rgb.mp4")
            result = build_inventory(
                capture,
                output=output,
                samples=_samples(
                    iter_rgb(video.path, width=video.width, height=video.height),
                    pts_s=video.sample_pts_s,
                ),
                sample_count=len(video.sample_pts_s),
                detector=detector,
                settings=settings,
            )
    except (
        CaptureError,
        InventoryError,
        VideoError,
        WalkError,
        OSError,
        RuntimeError,
    ) as exc:
        print(f"objects: {exc}", file=sys.stderr)
        return 1
    classes = ", ".join(f"{k}={v}" for k, v in result.per_class.items())
    print(
        f"objects: {result.supported} supported instances ({classes}); "
        f"{result.unsupported} single-view candidates excluded; see {output}/report.json"
    )
    return 0


def _samples(
    images: Iterator[NDArray[np.uint8]], *, pts_s: tuple[float, ...]
) -> Iterator["RgbSample"]:
    """Number raw video samples and report progress every 25 samples."""
    from ordo.inventory import RgbSample

    for ordinal, image in enumerate(images):
        if ordinal % 25 == 0:
            print(
                f"objects: sample {ordinal}/{len(pts_s)}", file=sys.stderr, flush=True
            )
        pts = pts_s[ordinal] if ordinal < len(pts_s) else None
        yield RgbSample(ordinal=ordinal, pts_s=pts, image=image)


if __name__ == "__main__":
    raise SystemExit(main())
