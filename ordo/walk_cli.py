"""Argument parsing for `python -m ordo sfm` (worn-camera walk SfM)."""

import argparse
import json
import sys
from pathlib import Path

from ordo.redaction import RedactionError
from ordo.video import VideoError
from ordo.walk_frames import Layout
from ordo.walk_run import KnownLength, SfmOptions, WalkInput, run_sfm
from ordo.walk_sfm import SfmError

SFM_HELP = "joint fisheye SfM of walk videos, stereo dense map, ledger and plan"
SFM_DESCRIPTION = (
    "Give --video/--layout/--name once per walk, in matching order. "
    "Scale stays UNKNOWN unless --baseline-m or --known-length is given."
)


def add_sfm_arguments(sfm: argparse.ArgumentParser) -> None:
    """Add the `sfm` subcommand's arguments to its parser."""
    sfm.add_argument("--video", action="append", required=True, type=Path)
    sfm.add_argument(
        "--layout", action="append", required=True, choices=("mono", "sbs")
    )
    sfm.add_argument("--name", action="append", required=True)
    sfm.add_argument("--output", required=True, type=Path)
    sfm.add_argument("--vocab-tree", required=True, type=Path)
    sfm.add_argument(
        "--person-model",
        type=Path,
        help="YOLOX-S COCO ONNX; people are masked from the cloud and blurred in frames",
    )
    sfm.add_argument("--rate-hz", type=float, default=3.0)
    sfm.add_argument(
        "--baseline-m", type=float, help="physical stereo baseline in metres"
    )
    sfm.add_argument("--baseline-walk", help="stereo walk the baseline belongs to")
    sfm.add_argument(
        "--known-length",
        help="X1,Y1,Z1,X2,Y2,Z2,METRES: a tape-measured length between joint SfM points",
    )
    sfm.add_argument("--dense-stride", type=int, default=2)
    sfm.add_argument("--min-disparity-px", type=float, default=3.0)
    sfm.add_argument("--write-blurred-frames", action="store_true")
    sfm.add_argument(
        "--no-rig-refine",
        action="store_true",
        help="skip the rig-constrained bundle adjustment (one extra global BA)",
    )


def parse_known_length(text: str) -> KnownLength:
    """Parse `X1,Y1,Z1,X2,Y2,Z2,METRES`; raises ValueError on malformed input."""
    fields = [float(v) for v in text.split(",")]
    if len(fields) != 7:
        raise ValueError("known length must be X1,Y1,Z1,X2,Y2,Z2,METRES")
    return KnownLength(
        start=(fields[0], fields[1], fields[2]),
        end=(fields[3], fields[4], fields[5]),
        length_m=fields[6],
    )


def parse_walks(
    videos: list[Path], layouts: list[str], names: list[str]
) -> list[WalkInput]:
    """Zip repeated --video/--layout/--name; raises ValueError on count mismatch."""
    if not len(videos) == len(layouts) == len(names):
        raise ValueError("give --video, --layout and --name once per walk")
    walks: list[WalkInput] = []
    for video, layout, name in zip(videos, layouts, names, strict=True):
        checked: Layout = "mono" if layout == "mono" else "sbs"
        walks.append(WalkInput(name=name, video=video, layout=checked))
    return walks


def run_sfm_command(args: argparse.Namespace) -> int:
    """Run the pipeline; returns 1 on input or stage failure."""
    try:
        walks = parse_walks(list(args.video), list(args.layout), list(args.name))
        known = (
            parse_known_length(str(args.known_length)) if args.known_length else None
        )
        options = SfmOptions(
            vocab_tree=Path(args.vocab_tree),
            person_model=Path(args.person_model) if args.person_model else None,
            rate_hz=float(args.rate_hz),
            baseline_m=float(args.baseline_m) if args.baseline_m is not None else None,
            baseline_walk=str(args.baseline_walk) if args.baseline_walk else None,
            known_length=known,
            dense_stride=int(args.dense_stride),
            min_disparity_px=float(args.min_disparity_px),
            write_blurred_frames=bool(args.write_blurred_frames),
            rig_refine=not bool(args.no_rig_refine),
        )
        report = run_sfm(walks, output=Path(args.output), options=options)
    except (ValueError, SfmError, VideoError, RedactionError, OSError) as exc:
        print(f"sfm: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({k: report[k] for k in ("units", "runtime_s")}))
    return 0
