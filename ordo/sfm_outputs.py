"""Write one walk's (or the joint) map in the `ordo map` file layout.

Files: cloud.ply, trajectory.csv, ledger.json, scene.json, report.json and
topdown.png. Coordinates are in the output frame chosen by the caller (here:
floor-aligned, +Z up, floor at z = 0). Lengths are metres only when the
scale is metric; otherwise they are SfM units and every file says so
(trajectory columns `x_sfm`, scene `path_sfm`, PLY comment, report `units`).
"""

import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.typing import NDArray

from ordo.fusion import VoxelCloud
from ordo.ledger import JsonValue
from ordo.topdown import PlanBasis, TopDownImage, render_top_down

OUTPUT_FILES = (
    "cloud.ply",
    "trajectory.csv",
    "ledger.json",
    "topdown.png",
    "scene.json",
    "report.json",
)


@dataclass(frozen=True, slots=True, kw_only=True)
class TrajectoryRow:
    """One posed frame of a walk's reference view in the output frame."""

    walk: str
    frame_id: int
    timestamp_s: float
    position: tuple[float, float, float]


def units_suffix(metric: bool) -> str:
    """Column/key suffix for lengths: `m` when metric, else `sfm`."""
    return "m" if metric else "sfm"


def write_map(
    output: Path,
    *,
    title: str,
    metric: bool,
    cloud: VoxelCloud,
    cloud_comment: str,
    trajectory: Sequence[TrajectoryRow],
    ledger: dict[str, JsonValue],
    report: dict[str, JsonValue],
    plan_height_window: tuple[float, float],
) -> TopDownImage:
    """Write all six files atomically; returns the plan raster description.

    The output frame must be floor-aligned with +Z up and the floor at z = 0
    (the plan looks down +Z). `report` gains `plan` and `viewer_manifest`.
    Raises OSError on I/O failure; nothing is replaced unless all are written.
    """
    output.mkdir(parents=True, exist_ok=True)
    unit = units_suffix(metric)
    path = np.array([row.position for row in trajectory], dtype=np.float64).reshape(
        -1, 3
    )
    with TemporaryDirectory(dir=output) as staging_name:
        staging = Path(staging_name)
        _write_ply(staging / "cloud.ply", cloud, comment=cloud_comment)
        _write_trajectory(staging / "trajectory.csv", trajectory, unit=unit)
        _write_json(staging / "ledger.json", ledger)
        basis = PlanBasis(
            right=(1.0, 0.0, 0.0),
            forward=(0.0, 1.0, 0.0),
            up=(0.0, 0.0, 1.0),
            floor_offset_m=0.0,
        )
        plan = render_top_down(
            staging / "topdown.png",
            points_m=cloud.xyz_m,
            colours=cloud.rgb,
            camera_path_m=path if len(path) else np.zeros((1, 3)),
            basis=basis,
            height_window_m=plan_height_window,
            title=f"{title}; yellow path, green start, red end; units: {unit}",
            unit_label="m" if metric else "SfM units",
        )
        scene: dict[str, JsonValue] = {
            "version": 1,
            "title": f"{title} · floor-aligned, +Z up, units {unit}",
            "up_axis": "z",
            "units": "metres" if metric else "SfM units (scale unknown)",
        }
        scene[f"path_{unit}"] = [[float(v) for v in p] for p in path]
        _write_json(staging / "scene.json", scene)
        report["plan"] = {
            "basis": "output frame: +X right, +Y forward, +Z up (floor normal), floor z = 0",
            "pixel_size": plan.pixel_m,
            "pixel_size_units": unit,
            "size_px": [plan.width_px, plan.height_px],
            "plan_origin": list(plan.plan_origin_m),
            "height_window": list(plan.height_window_m),
            "points_drawn": plan.points_drawn,
        }
        report["viewer_manifest"] = {
            "file": "scene.json",
            "up_axis": "z",
            "path_key": f"path_{unit}",
            "note": "the viewer draws a path only from path_m (metric scale)",
        }
        _write_json(staging / "report.json", report)
        for name in OUTPUT_FILES:
            (staging / name).replace(output / name)
    return plan


def _write_ply(path: Path, cloud: VoxelCloud, *, comment: str) -> None:
    n = len(cloud.xyz_m)
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if cloud.rgb is not None:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    fields += [("view_support", "<u2")]
    vertices = np.zeros(n, dtype=fields)
    for axis, name in enumerate("xyz"):
        vertices[name] = cloud.xyz_m[:, axis]
    if cloud.rgb is not None:
        for channel, name in enumerate(("red", "green", "blue")):
            vertices[name] = cloud.rgb[:, channel]
    vertices["view_support"] = np.minimum(cloud.view_support, np.iinfo(np.uint16).max)
    types = {"<f4": "float", "u1": "uchar", "<u2": "ushort"}
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"comment {comment}\n"
        f"comment voxel_size {cloud.voxel_size_m}\n"
        "comment view_support = distinct source frames observing the voxel\n"
        f"element vertex {n}\n"
        + "".join(f"property {types[t]} {name}\n" for name, t in fields)
        + "end_header\n"
    )
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        stream.write(vertices.tobytes())


def _write_trajectory(path: Path, rows: Sequence[TrajectoryRow], *, unit: str) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "walk",
                "frame_id",
                "timestamp_s",
                f"x_{unit}",
                f"y_{unit}",
                f"z_{unit}",
                f"height_above_plan_floor_{unit}",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row.walk,
                    row.frame_id,
                    f"{row.timestamp_s:.6f}",
                    *(f"{v:.6f}" for v in row.position),
                    f"{row.position[2]:.6f}",
                ]
            )


def _write_json(path: Path, value: JsonValue) -> None:
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def cloud_from_points(
    xyz: NDArray[np.float64],
    rgb: NDArray[np.uint8] | None,
    support: NDArray[np.int64],
    *,
    voxel_size: float,
) -> VoxelCloud:
    """Wrap already-fused points (e.g. SfM tracks) as a read-only VoxelCloud."""
    xyz = np.ascontiguousarray(xyz, dtype=np.float64)
    support = np.ascontiguousarray(support, dtype=np.int64)
    for array in (xyz, support):
        array.setflags(write=False)
    colour = None
    if rgb is not None:
        colour = np.ascontiguousarray(rgb, dtype=np.uint8)
        colour.setflags(write=False)
    return VoxelCloud(
        voxel_size_m=voxel_size,
        xyz_m=xyz,
        rgb=colour,
        view_support=support,
        point_support=support,
    )
