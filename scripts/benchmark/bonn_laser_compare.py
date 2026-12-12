#!/usr/bin/env python3
"""Compare an `ordo map` cloud with the Bonn Leica laser section (method: laser_scan).

Follows docs/validation/bonn-benchmark-protocol.md: no registration (the map is
already in the laser frame through the publisher's pose chain), cloud-to-reference
nearest-neighbour distances on map points inside the section bounds, and
point-to-point distances between room corners. Each corner is the intersection of
three planes that are fitted independently in each cloud inside the same frozen
laser-frame boxes (see `CORNER_BOXES`), so no endpoint is copied between clouds.

Needs scipy, which is not a project dependency:

    uv run --with scipy python scripts/benchmark/bonn_laser_compare.py \
        --map-cloud MAP/cloud.ply --laser-xyz laser_xyz_f32.npy --output result.json

`--laser-xyz` is a float32 (N, 3) .npy of the section PLY's x y z columns, in metres.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

THIN_VOXEL_M = 0.005
SEARCH_CAP_M = 0.15  # above the p90 gate (8 cm); farther points count as the cap
# Frozen before evaluation; planes are named by the laser-frame boxes that select
# them: (min xyz, max xyz) in metres. Box selection is by geometry only.
PLANE_BOXES: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {}
CORNERS: dict[str, tuple[str, str, str]] = {}


def read_map_ply(path: Path) -> NDArray[np.float64]:
    """XYZ of an `ordo map` binary little-endian cloud.ply (float x y z first)."""
    with path.open("rb") as stream:
        header: list[str] = []
        while (line := stream.readline().decode("ascii").strip()) != "end_header":
            header.append(line)
        count = next(int(h.split()[2]) for h in header if h.startswith("element vertex"))
        sizes = {"float": "<f4", "uchar": "u1", "ushort": "<u2", "double": "<f8"}
        fields = [(h.split()[2], sizes[h.split()[1]]) for h in header if h.startswith("property")]
        data = np.fromfile(stream, dtype=np.dtype(fields), count=count)
    return np.column_stack([data["x"], data["y"], data["z"]]).astype(np.float64)


def thin(points: NDArray[np.float32], voxel_m: float) -> NDArray[np.float32]:
    """Keep one point per occupied voxel (the first seen)."""
    keys = np.floor(points / voxel_m).astype(np.int64)
    keys -= keys.min(axis=0)
    span = keys.max(axis=0) + 1
    flat = (keys[:, 0] * span[1] + keys[:, 1]) * span[2] + keys[:, 2]
    _, first = np.unique(flat, return_index=True)
    return points[first]


def fit_plane(points: NDArray[np.float64]) -> tuple[NDArray[np.float64], float, float, int]:
    """Least-squares plane after two 2 cm-trimmed refits: (unit normal, offset, rms m, n)."""
    keep = np.ones(len(points), dtype=bool)
    normal, offset = np.zeros(3), 0.0
    for _ in range(3):
        centre = points[keep].mean(axis=0)
        _, _, vt = np.linalg.svd(points[keep] - centre, full_matrices=False)
        normal = vt[2]
        offset = float(normal @ centre)
        residual = np.abs(points @ normal - offset)
        keep = residual < max(0.02, 2.5 * float(np.median(residual[keep])))
    rms = float(np.sqrt(np.mean((points[keep] @ normal - offset) ** 2)))
    return normal, offset, rms, int(keep.sum())


def in_box(points: NDArray[np.float64], box: tuple[tuple[float, float, float], tuple[float, float, float]]) -> NDArray[np.bool_]:
    low, high = np.array(box[0]), np.array(box[1])
    return np.all((points >= low) & (points <= high), axis=1)


def corners(points: NDArray[np.float64], *, min_points: int = 500) -> dict[str, object]:
    planes: dict[str, tuple[NDArray[np.float64], float, float, int]] = {}
    for name, box in PLANE_BOXES.items():
        selected = points[in_box(points, box)]
        if len(selected) >= min_points:
            planes[name] = fit_plane(selected)
    result: dict[str, object] = {}
    for corner, names in CORNERS.items():
        if not all(n in planes for n in names):
            result[corner] = {"status": "blocked", "reason": "a plane has too few points"}
            continue
        normals = np.array([planes[n][0] for n in names])
        offsets = np.array([planes[n][1] for n in names])
        conditioning = float(np.linalg.cond(normals))
        result[corner] = {
            "status": "ok",
            "xyz_m": np.linalg.solve(normals, offsets).tolist(),
            "normal_matrix_condition": conditioning,
            "plane_rms_m": [planes[n][2] for n in names],
            "plane_points": [planes[n][3] for n in names],
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--map-cloud", type=Path, required=True)
    parser.add_argument("--laser-xyz", type=Path, required=True)
    parser.add_argument("--boxes", type=Path, help="JSON {planes: {name: [min, max]}, corners: {name: [p1, p2, p3]}}")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.boxes:
        spec = json.loads(args.boxes.read_text(encoding="utf-8"))
        PLANE_BOXES.update({k: (tuple(v[0]), tuple(v[1])) for k, v in spec["planes"].items()})
        CORNERS.update({k: tuple(v) for k, v in spec["corners"].items()})
    laser = np.load(args.laser_xyz)
    if laser.ndim != 2 or laser.shape[1] != 3:
        print(f"{args.laser_xyz}: expected an (N, 3) array", file=sys.stderr)
        return 2
    low, high = laser.min(axis=0).astype(np.float64), laser.max(axis=0).astype(np.float64)
    reference = thin(laser, THIN_VOXEL_M).astype(np.float64)
    del laser
    print(f"reference thinned to {len(reference)} points", flush=True)
    tree = cKDTree(reference)
    print("tree built", flush=True)
    cloud = read_map_ply(args.map_cloud)
    inside = np.all((cloud >= low) & (cloud <= high), axis=1)
    # Bounded search keeps the query fast; anything farther counts as the cap.
    distance_m = tree.query(cloud[inside], distance_upper_bound=SEARCH_CAP_M, workers=-1)[0]
    distance_cm = np.minimum(distance_m, SEARCH_CAP_M) * 100.0
    result: dict[str, object] = {
        "method": "laser_scan",
        "registration": "none (publisher pose chain)",
        "reference_thin_voxel_m": THIN_VOXEL_M,
        "distance_cap_m": SEARCH_CAP_M,
        "reference_points_after_thinning": len(reference),
        "map_points": len(cloud),
        "map_points_inside_section_bounds": int(inside.sum()),
        "coverage_fraction": float(inside.mean()),
        "cloud_to_reference_cm": {
            "median": float(np.median(distance_cm)),
            "p90": float(np.percentile(distance_cm, 90)),
            "under_5cm_fraction": float(np.mean(distance_cm < 5.0)),
            "at_cap_fraction": float(np.mean(distance_cm >= SEARCH_CAP_M * 100.0)),
        },
    }
    if CORNERS:
        laser_corners = corners(reference)
        map_corners = corners(cloud)
        result["corners"] = {"laser": laser_corners, "map": map_corners}
        rows: list[dict[str, object]] = []
        for a, b in itertools.combinations(sorted(CORNERS), 2):
            la, lb, ma, mb = (laser_corners[a], laser_corners[b], map_corners[a], map_corners[b])
            if not all(isinstance(c, dict) and c.get("status") == "ok" for c in (la, lb, ma, mb)):
                rows.append({"pair": [a, b], "status": "blocked"})
                continue
            d_laser = float(np.linalg.norm(np.subtract(la["xyz_m"], lb["xyz_m"])))  # type: ignore[index]
            d_map = float(np.linalg.norm(np.subtract(ma["xyz_m"], mb["xyz_m"])))  # type: ignore[index]
            rows.append(
                {
                    "pair": [a, b],
                    "laser_m": d_laser,
                    "map_m": d_map,
                    "signed_error_cm": (d_map - d_laser) * 100,
                    "abs_error_cm": abs(d_map - d_laser) * 100,
                }
            )
        result["distances"] = rows
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["cloud_to_reference_cm"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
