"""Command line for local reconstruction and object inventory."""

import argparse
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from ordo.bonn import BonnError, convert_bonn
from ordo.capture import CaptureError
from ordo.change import DEFAULT_STRUCTURAL_CLASSES, ChangeInputError, detect_changes
from ordo.depth_estimation import SCALE_MODES, ScaleMode, estimate_capture_depth
from ordo.depth_model import MODEL_CHOICES, DepthModelError, load_depth_anything
from ordo.lamar import ConvertOptions, LamarError, convert_session
from ordo.map_redaction import PersonMasker, detector_person_masker
from ordo.mapping import MapOptions, map_capture
from ordo.multiscan import convert_multiscan
from ordo.reconstruction import reconstruct
from ordo.vocabulary import VOCABULARIES

if TYPE_CHECKING:
    from ordo.inventory import RgbSample
from ordo.video import VideoError
from ordo.walk_cli import SFM_DESCRIPTION, SFM_HELP, add_sfm_arguments, run_sfm_command
from ordo.walk_outputs import WalkOutputError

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
    mapper.add_argument(
        "--blur-people",
        action="store_true",
        help="blur people before they colour the cloud (needs the `detect` group)",
    )
    mapper.add_argument(
        "--person-weights",
        type=Path,
        default=MODELS / "yolo11n-seg.pt",
        help="COCO segmentation weights used by --blur-people",
    )
    mapper.add_argument("--person-score", type=float, default=0.1)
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
    # Capture dirs give per-frame depth for visibility instead of the proxy.
    for name in ("capture1", "capture2"):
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
    change.add_argument(
        "--structural-classes",
        default=",".join(sorted(DEFAULT_STRUCTURAL_CLASSES)),
        help="comma-separated anchor classes replacing the defaults (%(default)s); empty disables",
    )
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
    add_sfm_arguments(
        commands.add_parser("sfm", help=SFM_HELP, description=SFM_DESCRIPTION)
    )
    args = parser.parse_args()
    if args.command == "sfm":
        return run_sfm_command(args)
    if args.command == "depth":
        return _run_depth(args)
    if args.command == "convert-multiscan":
        return _run_convert(args)
    if args.command == "change":
        return _change(args)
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
            masker = (
                _person_masker(Path(args.person_weights), float(args.person_score))
                if args.blur_people
                else None
            )
            report = map_capture(
                capture, output=output, options=options, person_masker=masker
            )
        except (CaptureError, VideoError, ValueError, OSError) as exc:
            print(f"map: {exc}", file=sys.stderr)
            return 1
        print(json.dumps({k: report[k] for k in ("frames", "privacy", "runtime_s")}))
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


def _person_masker(weights: Path, min_score: float) -> PersonMasker:
    # Imported lazily: torch and ultralytics come only with the `detect` group.
    from ordo.yolo import YoloDetector

    detector = YoloDetector(
        weights,
        min_score=min_score,
        image_size=960,
        label_map={"person": "person"},
        vocabulary="coco people",
    )
    return detector_person_masker(detector, min_score=min_score)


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
    structural_classes: object = args.structural_classes
    assert isinstance(structural_classes, str)
    try:
        report = detect_changes(
            walk1=walk1,
            objects1=paths["objects1"],
            walk2=walk2,
            objects2=paths["objects2"],
            output=output,
            common_frame=bool(args.common_frame),
            scale_unknown=bool(args.scale_unknown),
            capture1=_optional_path(args.capture1),
            capture2=_optional_path(args.capture2),
            structural_classes=frozenset(structural_classes.split(",")),
        )
    except (WalkOutputError, ChangeInputError, OSError) as exc:
        print(f"change: {exc}", file=sys.stderr)
        return 1
    print(f"change: wrote {output / 'change_report.json'}; {report['summary']}")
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


def _optional_path(value: object) -> Path | None:
    if value is None or isinstance(value, Path):
        return value
    raise SystemExit(f"change: expected a path, got {value!r}")


if __name__ == "__main__":
    raise SystemExit(main())
