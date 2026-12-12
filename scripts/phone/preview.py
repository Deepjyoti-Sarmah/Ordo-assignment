#!/usr/bin/env python3
"""Export a local COLMAP text model's registered camera centres as ASCII PLY."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def load_json(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read manifest {path}: {error}") from error


def read_frames(path: Path) -> dict[str, float]:
    value = load_json(path)
    if not isinstance(value, list):
        raise ValueError(f"{path}: expected a list of frame records")
    frames: dict[str, float] = {}
    for record in value:
        if not isinstance(record, dict) or not isinstance(record.get("image"), str):
            raise ValueError(f"{path}: invalid frame record")
        name, time = record["image"], record.get("source_time_seconds")
        if name in frames or not isinstance(time, (int, float)) or isinstance(time, bool) or not math.isfinite(time):
            raise ValueError(f"{path}: duplicate image or invalid source time for {name}")
        frames[name] = float(time)
    return frames


def read_poses(path: Path) -> list[tuple[int, str, tuple[float, float, float]]]:
    result: list[tuple[int, str, tuple[float, float, float]]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise ValueError(f"cannot read poses {path}: {error}") from error
    index = 0
    ids: set[int] = set()
    names: set[str] = set()
    while index < len(lines):
        line = lines[index].strip()
        index += 1
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 10:
            raise ValueError(f"{path}:{index}: expected COLMAP image pose with 10 fields")
        try:
            image_id = int(fields[0]); qw, qx, qy, qz, tx, ty, tz = map(float, fields[1:8])
        except ValueError as error:
            raise ValueError(f"{path}:{index}: malformed pose values") from error
        name = fields[9]
        norm = math.hypot(qw, qx, qy, qz)
        if image_id <= 0 or image_id in ids or name in names or not all(math.isfinite(v) for v in (norm, tx, ty, tz)) or norm == 0:
            raise ValueError(f"{path}:{index}: invalid/duplicate image ID, name, or quaternion")
        ids.add(image_id); names.add(name)
        qw,qx,qy,qz = qw/norm,qx/norm,qy/norm,qz/norm
        # Each component is a column of the world-to-camera rotation dotted with -t.
        cx = -((1-2*(qy*qy+qz*qz))*tx + 2*(qx*qy+qw*qz)*ty + 2*(qx*qz-qw*qy)*tz)
        cy = -(2*(qx*qy-qw*qz)*tx + (1-2*(qx*qx+qz*qz))*ty + 2*(qy*qz+qw*qx)*tz)
        cz = -(2*(qx*qz+qw*qy)*tx + 2*(qy*qz-qw*qx)*ty + (1-2*(qx*qx+qy*qy))*tz)
        if not all(math.isfinite(value) for value in (cx, cy, cz)):
            raise ValueError(f"{path}:{index}: nonfinite camera centre")
        result.append((image_id, name, (cx, cy, cz)))
        # COLMAP writes exactly one observation row per pose, even with zero keypoints.
        if index == len(lines) or lines[index].lstrip().startswith("#") or len(lines[index].split()) % 3:
            raise ValueError(f"{path}:{index + 1}: expected COLMAP observation row after pose for {name}")
        index += 1
    if not result:
        raise ValueError(f"{path}: no registered poses")
    return result


def read_points(path: Path) -> list[tuple[float, float, float, int, int, int]]:
    points = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise ValueError(f"cannot read points {path}: {error}") from error
    for line_no, line in enumerate(lines, 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) < 8:
            raise ValueError(f"{path}:{line_no}: malformed point")
        try:
            x,y,z = map(float, fields[1:4]); r,g,b = map(int, fields[4:7])
        except ValueError as error:
            raise ValueError(f"{path}:{line_no}: malformed point") from error
        if not all(math.isfinite(v) for v in (x,y,z)) or any(c < 0 or c > 255 for c in (r,g,b)):
            raise ValueError(f"{path}:{line_no}: invalid point coordinates/color")
        points.append((x,y,z,r,g,b))
    return points


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="P01 run directory")
    parser.add_argument("--output", type=Path, required=True, help="ASCII PLY path")
    parser.add_argument("--points", action="store_true", help="include points3D.txt vertices")
    args = parser.parse_args()
    try:
        root = args.run.expanduser().resolve()
        frames = read_frames(root / "frames.json")
        reg = load_json(root / "registration.json")
        if not isinstance(reg, dict) or not isinstance(reg.get("model_coverage"), list):
            raise ValueError(f"{root}/registration.json: expected model_coverage list")
        times: dict[str, float] = {}
        for row in reg["model_coverage"]:
            if not isinstance(row, dict) or not isinstance(row.get("image"), str) or row["image"] in times:
                raise ValueError("registration manifest has invalid or duplicate registered image")
            t = row.get("source_time_seconds")
            if not isinstance(t, (int,float)) or isinstance(t,bool) or not math.isfinite(t):
                raise ValueError(f"invalid registered source time: {row['image']}")
            times[row["image"]] = float(t)
        poses = read_poses(root / "model.txt" / "images.txt")
        if set(times) != {name for _,name,_ in poses} or not set(times) <= frames.keys():
            raise ValueError("registered names disagree across poses and manifests")
        if any(times[name] != frames[name] for name in times):
            raise ValueError("registered source times disagree with frames manifest")
        poses.sort(key=lambda pose: (times[pose[1]], pose[0]))
        points = read_points(root / "model.txt" / "points3D.txt") if args.points else []
        vertices = [(centre, (255,80,35)) for _,_,centre in poses] + [((x,y,z),(r,g,b)) for x,y,z,r,g,b in points]
        output = args.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="ascii") as stream:
            stream.write("ply\nformat ascii 1.0\n")
            stream.write(f"element vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
            for (x,y,z),(r,g,b) in vertices:
                stream.write(f"{x:.9g} {y:.9g} {z:.9g} {r} {g} {b}\n")
        print(f"Registered coverage: {len(poses)}/{len(frames)} frames; times use source_time_seconds. Coordinates: unscaled arbitrary SfM units (not metric, not gravity-aligned). Exported {len(poses)} visible camera centres and {len(points)} sparse points to {output}.")
        return 0
    except (OSError, ValueError) as error:
        print(f"phone preview: {error}", file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())
