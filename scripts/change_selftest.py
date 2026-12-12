#!/usr/bin/env python3
"""Registration self-test for `ordo change` on one real Stray Scanner capture.

NOT a change result. Splits one capture into two overlapping frame ranges,
re-expresses the second range's poses in a world moved by a known rigid
transform, runs `ordo map` on both and `ordo change` (geometry only), then
compares the recovered walk2->walk1 transform with the known one. Any
"changes" it reports come from range coverage and noise, not physical edits.

Usage:
    uv run python scripts/change_selftest.py CAPTURE_DIR WORK_DIR \
        [--split 0:260,150:412] [--yaw-deg 73] [--translation 0.8,-0.3,1.5]

WORK_DIR receives symlinked pseudo-captures, map outputs and the change
report. Keep it outside Git; it links to (never copies) capture media.
"""

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def _make_capture(
    source: Path, target: Path, *, first: int, stop: int, world: np.ndarray
) -> None:
    target.mkdir(parents=True)
    (target / "camera_matrix.csv").symlink_to((source / "camera_matrix.csv").resolve())
    for folder in ("depth", "confidence"):
        if not (source / folder).is_dir():
            continue
        (target / folder).mkdir()
        for path in sorted((source / folder).iterdir()):
            if path.stem.isdecimal() and first <= int(path.stem) < stop:
                (target / folder / path.name).symlink_to(path.resolve())
    with (source / "odometry.csv").open(newline="") as stream:
        rows = list(csv.reader(stream, skipinitialspace=True))
    with (target / "odometry.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(rows[0])
        for row in rows[1:]:
            if not first <= int(row[1]) < stop:
                continue
            t = np.array([float(v) for v in row[2:5]])
            q = Rotation.from_quat([float(v) for v in row[5:9]])  # x, y, z, w
            rotation = Rotation.from_matrix(world[:3, :3]) * q
            position = world[:3, :3] @ t + world[:3, 3]
            writer.writerow(
                [row[0], row[1], *(f"{v:.8f}" for v in position)]
                + [f"{v:.8f}" for v in rotation.as_quat()]
            )


def _run(args: list[str]) -> None:
    print("+", " ".join(args), flush=True)
    result = subprocess.run(args, check=False)
    if result.returncode != 0:
        raise SystemExit(f"command failed with exit code {result.returncode}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("capture", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--split", default="0:260,150:412")
    parser.add_argument("--yaw-deg", type=float, default=73.0)
    parser.add_argument("--translation", default="0.8,-0.3,1.5")
    args = parser.parse_args()
    (a0, a1), (b0, b1) = (
        tuple(int(v) for v in part.split(":")) for part in args.split.split(",")
    )
    yaw = math.radians(args.yaw_deg)
    # Applied to walk 2's world; ARKit up is +Y so yaw is about +Y.
    moved = np.eye(4)
    moved[:3, :3] = Rotation.from_rotvec([0.0, yaw, 0.0]).as_matrix()
    moved[:3, 3] = [float(v) for v in args.translation.split(",")]
    work: Path = args.work
    _make_capture(
        args.capture, work / "walk1-capture", first=a0, stop=a1, world=np.eye(4)
    )
    _make_capture(args.capture, work / "walk2-capture", first=b0, stop=b1, world=moved)
    for walk in ("walk1", "walk2"):
        _run(
            [
                sys.executable,
                "-m",
                "ordo",
                "map",
                "--capture",
                str(work / f"{walk}-capture"),
                "--output",
                str(work / f"{walk}-map"),
            ]
        )
    _run(
        [
            sys.executable,
            "-m",
            "ordo",
            "change",
            "--walk1",
            str(work / "walk1-map"),
            "--walk2",
            str(work / "walk2-map"),
            "--output",
            str(work / "change"),
            "--capture1",
            str(work / "walk1-capture"),
            "--capture2",
            str(work / "walk2-capture"),
        ]
    )
    report = json.loads((work / "change" / "change_report.json").read_text())
    registration = report["registration"]
    recovered = np.array(registration["transform_walk2_to_walk1"])
    truth = np.linalg.inv(moved)
    error = np.linalg.inv(truth) @ recovered
    angle = math.degrees(math.acos(np.clip((np.trace(error[:3, :3]) - 1) / 2, -1, 1)))
    translation_cm = float(np.linalg.norm(recovered[:3, 3] - truth[:3, 3]) * 100)
    summary = {
        "kind": "registration self-test (single capture split; NOT a change result)",
        "frames": {"walk1": [a0, a1], "walk2": [b0, b1]},
        "applied_yaw_deg": args.yaw_deg,
        "applied_translation_m": moved[:3, 3].tolist(),
        "rotation_error_deg": round(angle, 4),
        "translation_error_cm": round(translation_cm, 3),
        "registration_status": registration["status"],
        "fitness": registration["fitness"],
        "inlier_rmse_cm": registration["inlier_rmse_cm"],
        "uncertainty_cm": registration["uncertainty_cm"],
        "held_out_folds": registration["held_out"]["folds"],
        "negative_control_clusters": [
            {k: c[k] for k in ("kind", "voxels", "centroid_m", "transient")}
            for c in report["geometry_changes"]["clusters"]
        ],
        "estimated_up": registration["estimated_up"],
    }
    (work / "selftest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
